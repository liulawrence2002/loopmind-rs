//! Huginn-style stack: embedding, dense prelude, looped MoE core, dense coda, tied head.
//!
//! ```text
//! e = Prelude(Embed(tokens))
//! s = e
//! for pass in 0..r:
//!     s = Core(s) + e          # prelude state is added again every pass
//! logits = FinalRMSNorm(Coda(s)) @ Eᵀ
//! ```
//!
//! `Core` is the two shared MoE layers. Each layer is pre-norm attention, then pre-norm SwiGLU.
//! Training samples `r` per sequence from a clamped Poisson and detaches passes that sit outside
//! the last `bptt_passes` iterations. Each row of a sampled batch has its own loop count; rows
//! that drew the same count run together in one forward.
//!
//! Optional variants, all off by default: [`LoopMindConfig::inject`] drops the `+ e`,
//! [`LoopMindConfig::residual_scale`] shrinks the core's residual branches,
//! [`LoopMindConfig::routing`] changes how experts are picked,
//! [`LoopMindConfig::deep_supervision`] adds a training loss on an earlier pass, and
//! [`LoopMindConfig::balance_over_passes`] averages the balance loss over passes.

use std::path::Path;

use burn::module::{Module, ModuleMapper, ModuleVisitor};
use burn::nn::{Embedding, EmbeddingConfig, Initializer, RmsNorm};
use burn::tensor::{Int, Tensor, TensorData};
use serde::Serialize;

use crate::blocks::{rms_norm, AttnContext, DenseBlock, FusedExperts, MoeBlock};
use crate::config::{Inject, LoopMindConfig};
use crate::rng::TrainRng;

/// Logits and the scaled load-balancing loss for one forward.
#[derive(Debug)]
pub struct ForwardOutput {
    /// `[batch, seq, vocab]`.
    pub logits: Tensor<3>,
    /// Scalar load-balancing loss already multiplied by [`LoopMindConfig::aux_loss_coef`]:
    /// summed over core layers, and summed or averaged over loop passes as
    /// [`LoopMindConfig::balance_over_passes`] says.
    pub aux_loss: Tensor<1>,
    /// Loop count used for each batch row.
    pub loops: Vec<usize>,
    /// Mean fraction of top-k slots per expert, one vector per core layer, averaged over loop
    /// passes. Under `"soft"` routing it is each expert's mean router probability instead.
    pub expert_slots: Vec<Vec<f32>>,
    /// Logits read from an earlier loop pass, for [`LoopMindConfig::deep_supervision`].
    /// `None` at inference, when the option is off, and when no row had an earlier pass.
    pub earlier: Option<EarlierLogits>,
}

/// Logits of the state after an earlier loop pass, sent through the coda and the head.
#[derive(Debug)]
pub struct EarlierLogits {
    /// `[rows.len(), seq, vocab]`.
    pub logits: Tensor<3>,
    /// The batch row behind each row of `logits`, ascending. A row is missing when its
    /// backprop window held a single pass, which leaves no earlier pass to read.
    /// Rows that ran together read the same earlier pass.
    pub rows: Vec<usize>,
}

/// The LoopMind network. Burn types stay in this crate's API.
#[derive(Module, Debug)]
pub struct LoopMind {
    pub embed: Embedding,
    pub prelude: Vec<DenseBlock>,
    pub core: Vec<MoeBlock>,
    pub coda: Vec<DenseBlock>,
    pub final_norm: RmsNorm,
    /// The state norm of [`LoopMindConfig::state_norm`]. `None` when it is off.
    pub state_norm: Option<RmsNorm>,
    #[module(skip)]
    pub config: LoopMindConfig,
}

impl LoopMind {
    /// Build the network on `device`. Parameters require gradients when `device` has autodiff.
    pub fn init(config: &LoopMindConfig, device: &burn::tensor::Device) -> Self {
        config.validate().expect("LoopMindConfig failed validation");
        let embed = EmbeddingConfig::new(config.vocab_size, config.d_model)
            .with_initializer(Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            })
            .init(device);
        let prelude = (0..config.n_prelude_layers)
            .map(|_| DenseBlock::new(config, device))
            .collect();
        let core = (0..config.n_core_layers)
            .map(|_| MoeBlock::new(config, device))
            .collect();
        let coda = (0..config.n_coda_layers)
            .map(|_| DenseBlock::new(config, device))
            .collect();
        let final_norm = rms_norm(config.d_model, config.rms_norm_eps, device);
        let state_norm = config
            .state_norm
            .then(|| rms_norm(config.d_model, config.rms_norm_eps, device));
        Self {
            embed,
            prelude,
            core,
            coda,
            final_norm,
            state_norm,
            config: config.clone(),
        }
    }

    /// Inference forward. `loops` is the dial `r` and is not truncated. Routing adds no
    /// noise and no earlier-pass logits are computed.
    pub fn forward(&self, tokens: Tensor<2, Int>, loops: usize) -> ForwardOutput {
        self.forward_opts(tokens, loops, false, None, None)
    }

    /// Training forward at a fixed `r`, detaching passes outside the last `bptt_passes`.
    ///
    /// It has no generator, so it leaves out the two training options that draw random
    /// numbers: `"sampled-top-k"` routes as plain top-k, and there are no earlier-pass
    /// logits. DPO trains through this path, so the policy routes by the same rule as
    /// its frozen reference. Use [`Self::forward_train_rng`] for the full training forward.
    pub fn forward_train_at(
        &self,
        tokens: Tensor<2, Int>,
        loops: usize,
        force_routes: Option<Tensor<3, Int>>,
    ) -> ForwardOutput {
        self.forward_opts(tokens, loops, true, force_routes, None)
    }

    /// [`Self::forward_train_at`] with the training generator: `"sampled-top-k"` routing
    /// draws its noise from `rng`, and [`LoopMindConfig::deep_supervision`] draws the
    /// earlier pass it reads. With both options off nothing is drawn.
    pub fn forward_train_rng(
        &self,
        tokens: Tensor<2, Int>,
        loops: usize,
        force_routes: Option<Tensor<3, Int>>,
        rng: &mut TrainRng,
    ) -> ForwardOutput {
        self.forward_opts(tokens, loops, true, force_routes, Some(rng))
    }

    /// Sample one loop count per sequence, then run truncated backprop through the tail.
    ///
    /// Every loop count is drawn first, in row order. Rows that drew the same count then
    /// run together as one batch, so a micro-batch costs one forward per distinct count
    /// and a single forward under [`LoopMindConfig::fixed_loops`]. Groups run in the order
    /// their count first appears, and the logits come back in the original row order.
    ///
    /// The balance loss and the expert shares are averaged over rows: each group's values
    /// are weighted by its row count. The shares come out the same as running the rows
    /// one at a time. The balance loss does not quite: within a group it multiplies usage
    /// and mean router probability taken over all the group's tokens, where separate rows
    /// would each multiply their own and then be averaged. A group of one row is exactly
    /// the single-row forward.
    ///
    /// The rows of a group also share their draws for the optional variants: one
    /// earlier pass for [`LoopMindConfig::deep_supervision`], and one block of routing
    /// noise covering the group's tokens.
    pub fn forward_sampled(&self, tokens: Tensor<2, Int>, rng: &mut TrainRng) -> ForwardOutput {
        let batch = tokens.dims()[0];
        let loops: Vec<usize> = (0..batch)
            .map(|_| rng.training_loops(&self.config))
            .collect();
        let mut logits = Vec::new();
        let mut earlier = Vec::new();
        let mut aux_sum: Option<Tensor<1>> = None;
        let mut slot_sum: Vec<Vec<f32>> = Vec::new();
        for (r, rows) in rows_by_loop_count(&loops) {
            let group = Tensor::cat(
                rows.iter()
                    .map(|row| tokens.clone().narrow(0, *row, 1))
                    .collect(),
                0,
            );
            let mut out = self.forward_opts(group, r, true, None, Some(&mut *rng));
            let mut aux = out.aux_loss;
            if rows.len() > 1 {
                let weight = rows.len() as f32;
                aux = aux.mul_scalar(weight);
                scale_slots(&mut out.expert_slots, weight);
            }
            aux_sum = Some(add_aux(aux_sum, aux));
            if slot_sum.is_empty() {
                slot_sum = out.expert_slots;
            } else {
                add_slots(&mut slot_sum, &out.expert_slots);
            }
            if let Some(read) = out.earlier {
                earlier.push((rows.clone(), read.logits));
            }
            logits.push((rows, out.logits));
        }
        scale_slots(&mut slot_sum, 1.0 / batch as f32);
        let aux_loss = aux_sum
            .unwrap_or_else(|| Tensor::<1>::zeros([1], &tokens.device()))
            .mul_scalar(1.0 / batch as f32);
        let (_, logits) = rows_in_order(logits).expect("a batch has at least one row");
        let earlier = rows_in_order(earlier).map(|(rows, logits)| EarlierLogits { logits, rows });
        ForwardOutput {
            logits,
            aux_loss,
            loops,
            expert_slots: slot_sum,
            earlier,
        }
    }

    /// Logits at the last position only, `[batch, vocab]`, at a fixed `r`.
    ///
    /// Generation needs nothing else, and the tied head over every position is the
    /// largest matmul in a forward. The expert-slot statistics are not read back.
    pub fn last_logits(&self, tokens: Tensor<2, Int>, loops: usize) -> Tensor<2> {
        assert!(loops >= 1, "loop count must be at least 1");
        let [batch, seq] = tokens.dims();
        let embedded = self.embed.forward(tokens);
        let ctx =
            AttnContext::new(&self.config, batch, seq, &embedded.device()).cast(embedded.dtype());
        let e = dense_stack(&self.prelude, embedded, &ctx);
        let state = self
            .recur(e, loops, usize::MAX, None, &ctx, None, None)
            .state;
        let hidden = self
            .final_norm
            .forward(dense_stack(&self.coda, state, &ctx))
            .narrow(1, seq - 1, 1);
        tied_logits(hidden, &self.embed).reshape([batch, self.config.vocab_size])
    }

    /// `truncate` marks a training forward. `rng` is the training generator, present
    /// only on training forwards; the routing noise and the earlier-pass logits both
    /// need it, so inference, validation, scoring, and generation never get either.
    fn forward_opts(
        &self,
        tokens: Tensor<2, Int>,
        loops: usize,
        truncate: bool,
        force_routes: Option<Tensor<3, Int>>,
        mut rng: Option<&mut TrainRng>,
    ) -> ForwardOutput {
        assert!(loops >= 1, "loop count must be at least 1");
        assert!(
            truncate || rng.is_none(),
            "only a training forward takes the training generator"
        );
        let bptt = if truncate {
            self.config.bptt_passes
        } else {
            usize::MAX
        };
        let [batch, seq] = tokens.dims();
        let embedded = self.embed.forward(tokens);
        let ctx =
            AttnContext::new(&self.config, batch, seq, &embedded.device()).cast(embedded.dtype());
        let e = dense_stack(&self.prelude, embedded, &ctx);
        // Deep supervision reads one pass of the backprop window other than the last,
        // each with equal chance. A window of one pass has no such pass.
        let window = loops.min(bptt);
        let tap = match rng.as_deref_mut() {
            Some(rng) if self.config.deep_supervision > 0.0 && window >= 2 => {
                Some(rng.below(window - 1))
            }
            _ => None,
        };
        let run = self.recur(e, loops, bptt, force_routes, &ctx, rng, tap);
        let logits = self.read_out(run.state, &ctx);
        let earlier = run.tapped.map(|state| EarlierLogits {
            logits: self.read_out(state, &ctx),
            rows: (0..batch).collect(),
        });
        // `"mean"` divides the summed balance loss by the passes run, tracked or not.
        let mean_over_passes = self
            .config
            .balance_mean_over_passes()
            .expect("balance_over_passes failed validation");
        let aux_scale = if mean_over_passes {
            self.config.aux_loss_coef / loops as f64
        } else {
            self.config.aux_loss_coef
        };
        let aux_loss = run.aux.mul_scalar(aux_scale);
        ForwardOutput {
            logits,
            aux_loss,
            loops: vec![loops],
            expert_slots: slots_to_host(run.slot_sums, loops),
            earlier,
        }
    }

    /// Coda, final norm, and the tied head: the logits a loop state stands for.
    fn read_out(&self, state: Tensor<3>, ctx: &AttnContext) -> Tensor<3> {
        let hidden = self.final_norm.forward(dense_stack(&self.coda, state, ctx));
        tied_logits(hidden, &self.embed)
    }

    /// Run the loop. `noise` is the training generator for `"sampled-top-k"` routing.
    /// `tap` is the index, among the passes inside the backprop window, of a pass whose
    /// state is also returned.
    #[allow(clippy::too_many_arguments)]
    fn recur(
        &self,
        e: Tensor<3>,
        loops: usize,
        bptt: usize,
        force_routes: Option<Tensor<3, Int>>,
        ctx: &AttnContext,
        mut noise: Option<&mut TrainRng>,
        tap: Option<usize>,
    ) -> LoopRun {
        let inject = self.config.inject_mode().expect("inject failed validation");
        let tracked = loops.min(bptt);
        let untracked = loops - tracked;
        let mut state = e.clone();
        let mut aux: Option<Tensor<1>> = None;
        let mut slot_sum: Vec<Tensor<1>> = Vec::new();
        let mut tapped = None;
        if untracked > 0 {
            // Passes before the backprop window get no gradient. Detaching their output was not
            // enough: autodiff still held their activations until backward, so memory grew with
            // `r` and an r = 14 sequence ran the 8 GB card out of memory. The plain copy of the
            // model records nothing, and its output re-enters autodiff as a constant.
            let plain = self.valid();
            let plain_ctx = ctx.clone().inner();
            let plain_fused: Vec<FusedExperts> =
                plain.core.iter().map(|layer| layer.moe.fuse()).collect();
            let plain_e = e.clone().inner();
            let routes = force_routes.clone().map(Tensor::inner);
            let mut plain_state = plain_e.clone();
            let mut plain_aux: Option<Tensor<1>> = None;
            for _ in 0..untracked {
                let (core_out, pass_aux, pass_slots) = plain.apply_core(
                    plain_state,
                    routes.clone(),
                    &plain_ctx,
                    &plain_fused,
                    noise.as_deref_mut(),
                );
                plain_aux = Some(add_aux(plain_aux, pass_aux));
                slot_sum = add_slot_tensors(slot_sum, pass_slots);
                plain_state = plain.inject(inject, core_out, &plain_e);
            }
            let tracked_device = e.is_autodiff();
            state = if tracked_device {
                plain_state.autodiff()
            } else {
                plain_state
            };
            aux = plain_aux.map(|sum| if tracked_device { sum.autodiff() } else { sum });
        }
        // The core is shared across passes, so its expert weights are concatenated once.
        let fused: Vec<FusedExperts> = self.core.iter().map(|layer| layer.moe.fuse()).collect();
        for pass in 0..tracked {
            let (core_out, pass_aux, pass_slots) = self.apply_core(
                state,
                force_routes.clone(),
                ctx,
                &fused,
                noise.as_deref_mut(),
            );
            slot_sum = add_slot_tensors(slot_sum, pass_slots);
            aux = Some(add_aux(aux, pass_aux));
            state = self.inject(inject, core_out, &e);
            if tap == Some(pass) {
                tapped = Some(state.clone());
            }
        }
        let aux = aux.unwrap_or_else(|| Tensor::<1>::zeros([1], &state.device()));
        LoopRun {
            state,
            aux,
            slot_sums: slot_sum,
            tapped,
        }
    }

    /// The state after a pass: the core's output, with the prelude state added back
    /// unless [`LoopMindConfig::inject`] is `"none"`, then normalized when
    /// [`LoopMindConfig::state_norm`] is on.
    fn inject(&self, mode: Inject, core_out: Tensor<3>, e: &Tensor<3>) -> Tensor<3> {
        let state = match mode {
            Inject::Add => core_out + e.clone(),
            Inject::None => core_out,
        };
        match &self.state_norm {
            Some(norm) => norm.forward(state),
            None => state,
        }
    }

    fn apply_core(
        &self,
        mut hidden: Tensor<3>,
        force_routes: Option<Tensor<3, Int>>,
        ctx: &AttnContext,
        fused: &[FusedExperts],
        mut noise: Option<&mut TrainRng>,
    ) -> (Tensor<3>, Tensor<1>, Vec<Tensor<1>>) {
        let mut aux: Option<Tensor<1>> = None;
        let mut slots = Vec::with_capacity(self.core.len());
        for (layer, weights) in self.core.iter().zip(fused) {
            let (next, layer_aux, layer_slots) = layer.forward(
                hidden,
                force_routes.clone(),
                ctx,
                weights,
                noise.as_deref_mut(),
            );
            hidden = next;
            aux = Some(add_aux(aux, layer_aux));
            slots.push(layer_slots.detach());
        }
        let aux = aux.unwrap_or_else(|| Tensor::<1>::zeros([1], &hidden.device()));
        (hidden, aux, slots)
    }

    /// Number of stored scalar parameters, matching the census when embeddings are tied.
    pub fn parameter_elements(&self) -> u64 {
        struct Counter(u64);
        impl ModuleVisitor for Counter {
            fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<D>>) {
                let elements: u64 = param
                    .val()
                    .dims()
                    .iter()
                    .map(|dim| u64::try_from(*dim).expect("dim fits u64"))
                    .product();
                self.0 += elements;
            }
        }
        let mut counter = Counter(0);
        self.visit(&mut counter);
        counter.0
    }

    /// Names of parameters whose gradient is missing or entirely zero.
    pub fn parameters_missing_gradient(&self, grads: &burn::tensor::Gradients) -> Vec<String> {
        struct Check<'a> {
            grads: &'a burn::tensor::Gradients,
            path: Vec<String>,
            missing: Vec<String>,
        }
        impl ModuleVisitor for Check<'_> {
            fn enter_module(&mut self, name: &str, _container: &str) {
                self.path.push(name.to_string());
            }
            fn exit_module(&mut self, _name: &str, _container: &str) {
                self.path.pop();
            }
            fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<D>>) {
                let name = if self.path.is_empty() {
                    "parameter".to_string()
                } else {
                    self.path.join(".")
                };
                let value = param.val();
                match value.grad(self.grads) {
                    None => self.missing.push(format!("{name}: no gradient")),
                    Some(grad) => {
                        let values = grad.into_data().try_into_vec::<f32>().expect("grad f32");
                        if values.iter().all(|entry| *entry == 0.0) {
                            self.missing.push(format!("{name}: zero gradient"));
                        }
                    }
                }
            }
        }
        let mut check = Check {
            grads,
            path: Vec::new(),
            missing: Vec::new(),
        };
        self.visit(&mut check);
        check.missing
    }

    /// One SGD step. The returned module is a fresh leaf and still requires gradients.
    pub fn sgd_step(self, grads: &burn::tensor::Gradients, learning_rate: f64) -> Self {
        struct Step<'a> {
            grads: &'a burn::tensor::Gradients,
            learning_rate: f64,
        }
        impl ModuleMapper for Step<'_> {
            fn map_float<const D: usize>(
                &mut self,
                param: burn::module::Param<Tensor<D>>,
            ) -> burn::module::Param<Tensor<D>> {
                let value = param.val();
                let Some(grad) = value.grad(self.grads) else {
                    return param;
                };
                let device = value.device();
                let updated = (value.detach() - grad.mul_scalar(self.learning_rate)).into_data();
                let updated = Tensor::from_data(updated, &device).require_grad();
                param.map(|_| updated)
            }
        }
        let mut step = Step {
            grads,
            learning_rate,
        };
        self.map(&mut step)
    }
}

/// What [`LoopMind::recur`] hands back.
struct LoopRun {
    /// The state after the last pass.
    state: Tensor<3>,
    /// Unscaled balance loss summed over passes and core layers.
    aux: Tensor<1>,
    /// Per-layer expert shares summed over passes.
    slot_sums: Vec<Tensor<1>>,
    /// The state after the tapped pass, when one was asked for.
    tapped: Option<Tensor<3>>,
}

fn dense_stack(layers: &[DenseBlock], mut hidden: Tensor<3>, ctx: &AttnContext) -> Tensor<3> {
    for layer in layers {
        hidden = layer.forward(hidden, ctx);
    }
    hidden
}

fn tied_logits(hidden: Tensor<3>, embed: &Embedding) -> Tensor<3> {
    let [batch, seq, d_model] = hidden.dims();
    let weight = embed.weight.val().transpose();
    hidden
        .reshape([batch * seq, d_model])
        .matmul(weight)
        .reshape([batch, seq, embed.weight.dims()[0]])
}

/// Row indices grouped by loop count, in the order each count first appears. Rows
/// within a group are ascending.
fn rows_by_loop_count(loops: &[usize]) -> Vec<(usize, Vec<usize>)> {
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for (row, count) in loops.iter().enumerate() {
        match groups.iter_mut().find(|(r, _)| r == count) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((*count, vec![row])),
        }
    }
    groups
}

/// Logits computed group by group, put back in ascending row order. Each part is the
/// rows it holds and their `[rows.len(), seq, vocab]` logits. `None` when there are no parts.
fn rows_in_order(mut parts: Vec<(Vec<usize>, Tensor<3>)>) -> Option<(Vec<usize>, Tensor<3>)> {
    if parts.len() <= 1 {
        return parts.pop();
    }
    let mut slices: Vec<(usize, Tensor<3>)> = Vec::new();
    for (rows, logits) in parts {
        for (at, row) in rows.into_iter().enumerate() {
            slices.push((row, logits.clone().narrow(0, at, 1)));
        }
    }
    slices.sort_by_key(|(row, _)| *row);
    let (rows, slices): (Vec<usize>, Vec<Tensor<3>>) = slices.into_iter().unzip();
    Some((rows, Tensor::cat(slices, 0)))
}

fn add_slots(acc: &mut [Vec<f32>], next: &[Vec<f32>]) {
    for (layer, extra) in acc.iter_mut().zip(next) {
        for (value, add) in layer.iter_mut().zip(extra) {
            *value += *add;
        }
    }
}

fn scale_slots(slots: &mut [Vec<f32>], scale: f32) {
    for layer in slots {
        for value in layer {
            *value *= scale;
        }
    }
}

/// Per-layer slot fractions averaged over passes, read back in one device sync.
fn slots_to_host(sums: Vec<Tensor<1>>, loops: usize) -> Vec<Vec<f32>> {
    let layers = sums.len();
    if layers == 0 {
        return Vec::new();
    }
    let values: Vec<f32> = Tensor::stack::<2>(sums, 0)
        .mul_scalar(1.0 / loops as f32)
        .cast(burn::tensor::DType::F32)
        .into_data()
        .try_into_vec()
        .expect("expert slot fractions are f32");
    let width = values.len() / layers;
    values.chunks(width).map(<[f32]>::to_vec).collect()
}

/// Greedy continuation. `ids` is the prompt; returned ids include the prompt and the new tokens.
pub fn greedy_continue(
    model: &LoopMind,
    mut ids: Vec<u32>,
    loops: usize,
    max_new: usize,
    eos: u32,
    device: &burn::tensor::Device,
) -> Vec<u32> {
    let context = model.config.context_length.max(1);
    for _ in 0..max_new {
        if ids.is_empty() {
            break;
        }
        let window = if ids.len() > context {
            &ids[ids.len() - context..]
        } else {
            ids.as_slice()
        };
        let flat: Vec<i32> = window.iter().map(|id| *id as i32).collect();
        let tokens = Tensor::<2, Int>::from_data(TensorData::new(flat, [1, window.len()]), device);
        let out = model.forward(tokens, loops);
        let last = out
            .logits
            .narrow(1, window.len() - 1, 1)
            .reshape([1, model.config.vocab_size]);
        let next = last
            .argmax(1)
            .into_data()
            .try_into_vec::<i32>()
            .expect("argmax id")[0] as u32;
        ids.push(next);
        if next == eos {
            break;
        }
    }
    ids
}

/// How [`sample_continue`] picks each new token.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Fixed loop count `r`.
    pub loops: usize,
    pub max_new: usize,
    /// Softmax temperature. 0 is greedy.
    pub temperature: f32,
    /// Sample among the `top_k` most likely ids. 0 keeps the whole vocabulary.
    pub top_k: usize,
    /// Logits of ids already in the window are divided by this (multiplied when negative).
    /// 1.0 turns it off.
    pub repetition_penalty: f32,
    pub seed: u64,
}

/// Sampled continuation. Stops after `max_new` ids or on an id in `stop`.
/// Returns only the new ids, without the stop id.
pub fn sample_continue(
    model: &LoopMind,
    ids: Vec<u32>,
    options: &GenerateOptions,
    stop: &[u32],
    device: &burn::tensor::Device,
) -> Vec<u32> {
    sample_batch(model, &[ids], options, stop, device)
        .pop()
        .unwrap_or_default()
}

/// [`sample_continue`] that hands each new id to `on_token` as soon as it is picked.
/// Generation ends early when `on_token` returns false; the ids so far are returned.
pub fn sample_stream(
    model: &LoopMind,
    ids: Vec<u32>,
    options: &GenerateOptions,
    stop: &[u32],
    device: &burn::tensor::Device,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Vec<u32> {
    sample_rows(model, &[ids], options, stop, device, &mut |_, id| {
        on_token(id)
    })
    .pop()
    .unwrap_or_default()
}

/// Sampled continuations of prompts that all have the same length, in one batch.
///
/// There is no KV cache, so each step reruns the window. Equal lengths need no
/// padding mask: every unfinished row grows by one id per step, so the rows stay
/// aligned. A row leaves the batch when it emits an id in `stop`. Row `i` samples
/// with seed `options.seed + i`. Returns each row's new ids, without the stop id.
pub fn sample_batch(
    model: &LoopMind,
    prompts: &[Vec<u32>],
    options: &GenerateOptions,
    stop: &[u32],
    device: &burn::tensor::Device,
) -> Vec<Vec<u32>> {
    sample_rows(model, prompts, options, stop, device, &mut |_, _| true)
}

/// [`sample_batch`] with a callback for each new id of row `i`. The whole batch stops
/// after the step in which the callback returns false.
fn sample_rows(
    model: &LoopMind,
    prompts: &[Vec<u32>],
    options: &GenerateOptions,
    stop: &[u32],
    device: &burn::tensor::Device,
    on_token: &mut dyn FnMut(usize, u32) -> bool,
) -> Vec<Vec<u32>> {
    let Some(first) = prompts.first() else {
        return Vec::new();
    };
    assert!(
        prompts.iter().all(|prompt| prompt.len() == first.len()),
        "sample_batch needs prompts of one length"
    );
    let context = model.config.context_length.max(1);
    let vocab = model.config.vocab_size;
    let mut rows: Vec<Vec<u32>> = prompts.to_vec();
    let mut produced = vec![Vec::new(); prompts.len()];
    let mut rngs: Vec<TrainRng> = (0..prompts.len())
        .map(|index| TrainRng::new(options.seed.wrapping_add(index as u64)))
        .collect();
    let mut active: Vec<usize> = (0..prompts.len()).collect();
    if first.is_empty() {
        return produced;
    }
    for _ in 0..options.max_new {
        if active.is_empty() {
            break;
        }
        let len = rows[active[0]].len();
        let window = len.min(context);
        let start = len - window;
        let flat: Vec<i32> = active
            .iter()
            .flat_map(|row| rows[*row][start..].iter().map(|id| *id as i32))
            .collect();
        let tokens =
            Tensor::<2, Int>::from_data(TensorData::new(flat, [active.len(), window]), device);
        let logits: Vec<f32> = model
            .last_logits(tokens, options.loops)
            .cast(burn::tensor::DType::F32)
            .into_data()
            .try_into_vec()
            .expect("logits are f32");
        let mut still = Vec::with_capacity(active.len());
        let mut keep_going = true;
        for (slot, row) in active.iter().enumerate() {
            let mut row_logits = logits[slot * vocab..(slot + 1) * vocab].to_vec();
            penalize_repeats(
                &mut row_logits,
                &rows[*row][start..],
                options.repetition_penalty,
            );
            let next = pick_token(&row_logits, options, &mut rngs[*row]);
            if stop.contains(&next) {
                continue;
            }
            rows[*row].push(next);
            produced[*row].push(next);
            still.push(*row);
            keep_going &= on_token(*row, next);
        }
        active = still;
        if !keep_going {
            break;
        }
    }
    produced
}

/// Divide positive logits (multiply negative ones) of ids already in `window`.
fn penalize_repeats(logits: &mut [f32], window: &[u32], penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    let mut seen = vec![false; logits.len()];
    for id in window {
        if let Some(slot) = seen.get_mut(*id as usize) {
            *slot = true;
        }
    }
    for (logit, was_seen) in logits.iter_mut().zip(seen) {
        if was_seen {
            *logit = if *logit > 0.0 {
                *logit / penalty
            } else {
                *logit * penalty
            };
        }
    }
}

fn pick_token(logits: &[f32], options: &GenerateOptions, rng: &mut TrainRng) -> u32 {
    let argmax = || {
        logits
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index as u32)
            .unwrap_or(0)
    };
    if options.temperature <= 0.0 {
        return argmax();
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_unstable_by(|left, right| logits[*right].total_cmp(&logits[*left]));
    if options.top_k > 0 {
        order.truncate(options.top_k);
    }
    let top = logits[order[0]];
    let weights: Vec<f64> = order
        .iter()
        .map(|index| f64::from((logits[*index] - top) / options.temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        return argmax();
    }
    let mut draw = rng.uniform() * total;
    for (index, weight) in order.iter().zip(&weights) {
        if draw < *weight {
            return *index as u32;
        }
        draw -= weight;
    }
    order[order.len() - 1] as u32
}

fn add_slot_tensors(sum: Vec<Tensor<1>>, next: Vec<Tensor<1>>) -> Vec<Tensor<1>> {
    if sum.is_empty() {
        return next;
    }
    sum.into_iter()
        .zip(next)
        .map(|(sum, next)| sum.inner() + next.inner())
        .collect()
}

fn add_aux(sum: Option<Tensor<1>>, next: Tensor<1>) -> Tensor<1> {
    match sum {
        Some(sum) => sum + next,
        None => next,
    }
}

/// Write tiny-config weights and Rust logits for `python/parity.py`.
pub fn export_parity_fixture(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let config = LoopMindConfig::tiny();
    let device = burn::tensor::Device::flex();
    let mut model = LoopMind::init(&config, &device);
    let tensors = assign_parity_weights(&mut model, dir)?;
    let inputs = vec![vec![1, 5, 7, 2, 9], vec![0, 3, 4, 8, 6]];
    let flat: Vec<i32> = inputs.iter().flatten().copied().collect();
    let tokens = Tensor::<2, Int>::from_data(
        TensorData::new(flat, [inputs.len(), inputs[0].len()]),
        &device,
    );
    let mut logits = Vec::new();
    let mut aux = Vec::new();
    for loops in [1usize, 3] {
        let out = model.forward(tokens.clone(), loops);
        let shape = out.logits.dims();
        let values = out
            .logits
            .into_data()
            .try_into_vec::<f32>()
            .expect("logits");
        let file = format!("logits_r{loops}.f32");
        write_f32(&dir.join(&file), &values)?;
        logits.push(TensorFile {
            name: format!("logits_r{loops}"),
            shape: shape.as_slice().to_vec(),
            file,
        });
        let aux_value = out.aux_loss.into_data().try_into_vec::<f32>().expect("aux");
        aux.push(aux_value[0]);
    }
    let manifest = Manifest {
        config,
        inputs,
        loops: vec![1, 3],
        tensors,
        logits,
        aux,
    };
    std::fs::write(
        dir.join("manifest.toml"),
        toml::to_string_pretty(&manifest).expect("manifest toml"),
    )
}

fn assign_parity_weights(model: &mut LoopMind, dir: &Path) -> std::io::Result<Vec<TensorFile>> {
    let mut tensors = Vec::new();
    let mut counter = 0u64;
    overwrite(
        &mut model.embed.weight,
        "embed.weight",
        dir,
        &mut tensors,
        &mut counter,
        Fill::Weight,
    )?;
    for (index, block) in model.prelude.iter_mut().enumerate() {
        overwrite_dense(
            block,
            &format!("prelude.{index}"),
            dir,
            &mut tensors,
            &mut counter,
        )?;
    }
    for (index, block) in model.core.iter_mut().enumerate() {
        overwrite_moe(
            block,
            &format!("core.{index}"),
            dir,
            &mut tensors,
            &mut counter,
        )?;
    }
    for (index, block) in model.coda.iter_mut().enumerate() {
        overwrite_dense(
            block,
            &format!("coda.{index}"),
            dir,
            &mut tensors,
            &mut counter,
        )?;
    }
    overwrite(
        &mut model.final_norm.gamma,
        "final_norm.gamma",
        dir,
        &mut tensors,
        &mut counter,
        Fill::Norm,
    )?;
    Ok(tensors)
}

fn overwrite_dense(
    block: &mut DenseBlock,
    prefix: &str,
    dir: &Path,
    tensors: &mut Vec<TensorFile>,
    counter: &mut u64,
) -> std::io::Result<()> {
    overwrite(
        &mut block.attn_norm.gamma,
        &format!("{prefix}.attn_norm.gamma"),
        dir,
        tensors,
        counter,
        Fill::Norm,
    )?;
    overwrite_attn(
        &mut block.attn,
        &format!("{prefix}.attn"),
        dir,
        tensors,
        counter,
    )?;
    overwrite(
        &mut block.ffn_norm.gamma,
        &format!("{prefix}.ffn_norm.gamma"),
        dir,
        tensors,
        counter,
        Fill::Norm,
    )?;
    overwrite_swiglu(
        &mut block.ffn,
        &format!("{prefix}.ffn"),
        dir,
        tensors,
        counter,
    )
}

fn overwrite_moe(
    block: &mut MoeBlock,
    prefix: &str,
    dir: &Path,
    tensors: &mut Vec<TensorFile>,
    counter: &mut u64,
) -> std::io::Result<()> {
    overwrite(
        &mut block.attn_norm.gamma,
        &format!("{prefix}.attn_norm.gamma"),
        dir,
        tensors,
        counter,
        Fill::Norm,
    )?;
    overwrite_attn(
        &mut block.attn,
        &format!("{prefix}.attn"),
        dir,
        tensors,
        counter,
    )?;
    overwrite(
        &mut block.ffn_norm.gamma,
        &format!("{prefix}.ffn_norm.gamma"),
        dir,
        tensors,
        counter,
        Fill::Norm,
    )?;
    overwrite(
        &mut block.moe.router.weight,
        &format!("{prefix}.moe.router.weight"),
        dir,
        tensors,
        counter,
        Fill::Weight,
    )?;
    for (index, expert) in block.moe.experts.iter_mut().enumerate() {
        overwrite_swiglu(
            expert,
            &format!("{prefix}.moe.experts.{index}"),
            dir,
            tensors,
            counter,
        )?;
    }
    Ok(())
}

fn overwrite_attn(
    attn: &mut crate::blocks::Attention,
    prefix: &str,
    dir: &Path,
    tensors: &mut Vec<TensorFile>,
    counter: &mut u64,
) -> std::io::Result<()> {
    overwrite(
        &mut attn.q.weight,
        &format!("{prefix}.q.weight"),
        dir,
        tensors,
        counter,
        Fill::Weight,
    )?;
    overwrite(
        &mut attn.k.weight,
        &format!("{prefix}.k.weight"),
        dir,
        tensors,
        counter,
        Fill::Weight,
    )?;
    overwrite(
        &mut attn.v.weight,
        &format!("{prefix}.v.weight"),
        dir,
        tensors,
        counter,
        Fill::Weight,
    )?;
    overwrite(
        &mut attn.o.weight,
        &format!("{prefix}.o.weight"),
        dir,
        tensors,
        counter,
        Fill::Weight,
    )
}

fn overwrite_swiglu(
    ffn: &mut crate::blocks::SwiGlu,
    prefix: &str,
    dir: &Path,
    tensors: &mut Vec<TensorFile>,
    counter: &mut u64,
) -> std::io::Result<()> {
    overwrite(
        &mut ffn.gate.weight,
        &format!("{prefix}.gate.weight"),
        dir,
        tensors,
        counter,
        Fill::Weight,
    )?;
    overwrite(
        &mut ffn.up.weight,
        &format!("{prefix}.up.weight"),
        dir,
        tensors,
        counter,
        Fill::Weight,
    )?;
    overwrite(
        &mut ffn.down.weight,
        &format!("{prefix}.down.weight"),
        dir,
        tensors,
        counter,
        Fill::Weight,
    )
}

#[derive(Clone, Copy)]
enum Fill {
    Weight,
    Norm,
}

fn overwrite<const D: usize>(
    slot: &mut burn::module::Param<Tensor<D>>,
    name: &str,
    dir: &Path,
    tensors: &mut Vec<TensorFile>,
    counter: &mut u64,
    fill: Fill,
) -> std::io::Result<()> {
    let current = slot.clone();
    let value = current.val();
    let dims = value.dims();
    let count = dims.iter().copied().product::<usize>();
    let mut data = Vec::with_capacity(count);
    for _ in 0..count {
        *counter += 1;
        let wave = (*counter as f32 * 0.173).sin();
        data.push(match fill {
            Fill::Weight => wave * 0.05,
            Fill::Norm => 1.0 + wave * 0.01,
        });
    }
    write_f32(&dir.join(format!("{name}.f32")), &data)?;
    tensors.push(TensorFile {
        name: name.to_string(),
        shape: dims.as_slice().to_vec(),
        file: format!("{name}.f32"),
    });
    let tensor = Tensor::<D>::from_data(TensorData::new(data, dims), &value.device());
    *slot = current.map(|_| tensor);
    Ok(())
}

fn write_f32(path: &Path, values: &[f32]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes)
}

#[derive(Serialize)]
struct Manifest {
    config: LoopMindConfig,
    inputs: Vec<Vec<i32>>,
    loops: Vec<usize>,
    tensors: Vec<TensorFile>,
    logits: Vec<TensorFile>,
    aux: Vec<f32>,
}

#[derive(Serialize)]
struct TensorFile {
    name: String,
    shape: Vec<usize>,
    file: String,
}
