use std::path::Path;

use burn::module::Module;
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::{export_parity_fixture, token_cross_entropy, LoopMind, LoopMindConfig, TrainRng};

fn scalar(tensor: &Tensor<1>) -> f32 {
    tensor.clone().into_data().try_into_vec::<f32>().unwrap()[0]
}

fn max_abs_diff(left: &Tensor<3>, right: &Tensor<3>) -> f32 {
    let left = left.clone().into_data().try_into_vec::<f32>().unwrap();
    let right = right.clone().into_data().try_into_vec::<f32>().unwrap();
    left.into_iter()
        .zip(right)
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f32::max)
}

fn tokens(batch: usize, seq: usize, device: &Device) -> Tensor<2, Int> {
    let values: Vec<i32> = (0..batch * seq)
        .map(|index| (index % 7) as i32 + 1)
        .collect();
    Tensor::<2, Int>::from_data(TensorData::new(values, [batch, seq]), device)
}

#[test]
fn forward_shapes_and_loop_count_changes_logits() {
    let device = Device::flex();
    let config = LoopMindConfig::tiny();
    let model = LoopMind::init(&config, &device);
    let inputs = tokens(2, 5, &device);
    let once = model.forward(inputs.clone(), 1);
    let thrice = model.forward(inputs, 3);
    assert_eq!(once.logits.dims(), [2, 5, config.vocab_size]);
    assert_eq!(thrice.logits.dims(), [2, 5, config.vocab_size]);
    assert_eq!(once.aux_loss.dims(), [1]);
    assert!(scalar(&once.aux_loss).is_finite());
    assert!(scalar(&thrice.aux_loss).is_finite());
    assert!(max_abs_diff(&once.logits, &thrice.logits) > 1e-5);
}

#[test]
fn truncation_keeps_the_forward_values() {
    let device = Device::flex();
    let model = LoopMind::init(&LoopMindConfig::tiny(), &device);
    let inputs = tokens(1, 4, &device);
    let mut short = model.clone();
    short.config.bptt_passes = 1;
    let mut full = model;
    full.config.bptt_passes = 6;
    let short = short.forward_train_at(inputs.clone(), 6, None);
    let full = full.forward_train_at(inputs, 6, None);
    assert!(max_abs_diff(&short.logits, &full.logits) < 1e-6);
}

#[test]
fn every_routed_parameter_receives_a_gradient() {
    let device = Device::flex().autodiff();
    device.seed(3);
    let config = LoopMindConfig {
        d_model: 32,
        n_q_heads: 4,
        n_kv_heads: 2,
        vocab_size: 16,
        context_length: 8,
        dense_intermediate_size: 32,
        n_experts: 4,
        expert_intermediate_size: 16,
        ..LoopMindConfig::tiny()
    };
    let model = LoopMind::init(&config, &device).train();
    let inputs = tokens(1, 4, &device);
    // top-2 pairs that together cover experts 0, 1, 2, and 3.
    let routes = Tensor::<3, Int>::from_data(
        TensorData::new(vec![0, 1, 2, 3, 0, 2, 1, 3], [1, 4, 2]),
        &device,
    );
    let out = model.forward_train_at(inputs.clone(), 2, Some(routes));
    let loss = token_cross_entropy(out.logits, inputs) + out.aux_loss;
    let grads = loss.backward();
    let missing = model.parameters_missing_gradient(&grads);
    assert!(
        missing.is_empty(),
        "parameters without a gradient:\n{}",
        missing.join("\n")
    );
}

#[test]
fn tiny_batch_loss_decreases() {
    let device = Device::flex().autodiff();
    device.seed(11);
    let config = LoopMindConfig {
        d_model: 32,
        n_q_heads: 4,
        n_kv_heads: 2,
        vocab_size: 16,
        context_length: 8,
        dense_intermediate_size: 32,
        n_experts: 4,
        expert_intermediate_size: 16,
        aux_loss_coef: 0.0,
        ..LoopMindConfig::tiny()
    };
    let mut model = LoopMind::init(&config, &device).train();
    let inputs = tokens(2, 4, &device);
    let mut first = 0.0;
    let mut last = 0.0;
    for step in 0..40 {
        let out = model.forward_train_at(inputs.clone(), 2, None);
        let loss = token_cross_entropy(out.logits, inputs.clone()) + out.aux_loss;
        let value = scalar(&loss);
        assert!(value.is_finite(), "loss became non-finite at step {step}");
        if step == 0 {
            first = value;
        }
        last = value;
        let grads = loss.backward();
        model = model.sgd_step(&grads, 0.15);
    }
    assert!(
        last < first * 0.85,
        "expected the tiny-batch loss to fall, started at {first} and ended at {last}"
    );
}

#[test]
fn parameter_elements_match_the_census() {
    let device = Device::flex();
    for config in [LoopMindConfig::default(), LoopMindConfig::tiny()] {
        let model = LoopMind::init(&config, &device);
        let census = config.param_breakdown().unwrap();
        assert_eq!(model.parameter_elements(), census.total);
        assert_eq!(census.head, 0);
    }
}

#[test]
fn sampled_loop_counts_stay_in_range_near_the_mean() {
    let mut rng = TrainRng::new(1);
    let samples: Vec<usize> = (0..4_000).map(|_| rng.sample_loops(4.0, 16)).collect();
    assert!(samples.iter().all(|count| (1..=16).contains(count)));
    let mean = samples.iter().sum::<usize>() as f64 / samples.len() as f64;
    assert!(
        (3.6..4.5).contains(&mean),
        "sample mean {mean} is far from 4"
    );
}

#[test]
fn export_parity_fixture_writes_logits() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/parity");
    export_parity_fixture(&dir).unwrap();
    assert!(dir.join("manifest.toml").is_file());
    assert!(dir.join("logits_r1.f32").is_file());
    assert!(dir.join("logits_r3.f32").is_file());
    assert!(dir.join("embed.weight.f32").is_file());
}

#[test]
fn fused_experts_match_the_per_expert_loop() {
    let device = Device::flex().autodiff();
    device.seed(5);
    let config = LoopMindConfig::tiny();
    let moe = crate::Mixture::new(&config, &device).train();
    let values: Vec<f32> = (0..2 * 6 * config.d_model)
        .map(|index| ((index * 37 % 101) as f32 / 50.0) - 1.0)
        .collect();
    let x = Tensor::<3>::from_data(TensorData::new(values, [2, 6, config.d_model]), &device);
    let (fused, fused_aux, fused_slots) = moe.forward(x.clone(), None);
    let (looped, looped_aux, looped_slots) = moe.forward_unfused(x, None);
    assert!(max_abs_diff(&fused, &looped) < 1e-5);
    assert!((scalar(&fused_aux) - scalar(&looped_aux)).abs() < 1e-6);
    let fused_slots = fused_slots.into_data().try_into_vec::<f32>().unwrap();
    assert_eq!(
        fused_slots,
        looped_slots.into_data().try_into_vec::<f32>().unwrap()
    );
    let fused_grads = fused.sum().backward();
    let looped_grads = looped.sum().backward();
    for expert in &moe.experts {
        for weight in [&expert.gate.weight, &expert.up.weight, &expert.down.weight] {
            let left = weight.val().grad(&fused_grads).expect("fused grad");
            let right = weight.val().grad(&looped_grads).expect("looped grad");
            let left = left.into_data().try_into_vec::<f32>().unwrap();
            let right = right.into_data().try_into_vec::<f32>().unwrap();
            let gap = left
                .iter()
                .zip(&right)
                .map(|(lhs, rhs)| (lhs - rhs).abs())
                .fold(0.0, f32::max);
            assert!(gap < 1e-5, "expert weight gradient differs by {gap}");
        }
    }
}

#[test]
fn passes_before_the_window_run_untracked_but_keep_the_values() {
    let device = Device::flex().autodiff();
    device.seed(7);
    let mut config = LoopMindConfig::tiny();
    config.bptt_passes = 2;
    let model = LoopMind::init(&config, &device).train();
    let inputs = tokens(1, 6, &device);
    let truncated = model.forward_train_at(inputs.clone(), 5, None);
    let full = model.forward(inputs.clone(), 5);
    assert!(max_abs_diff(&truncated.logits, &full.logits) < 1e-5);
    assert!((scalar(&truncated.aux_loss) - scalar(&full.aux_loss)).abs() < 1e-6);
    let loss = token_cross_entropy(truncated.logits, inputs);
    let grads = loss.backward();
    let core = &model.core[0].attn.q.weight;
    let grad = core
        .val()
        .grad(&grads)
        .expect("core weights get a gradient from the window");
    let values = grad.into_data().try_into_vec::<f32>().unwrap();
    assert!(values.iter().any(|value| *value != 0.0));
}

#[test]
fn the_state_norm_adds_one_gain_and_keeps_truncation_exact() {
    let device = Device::flex();
    let config = LoopMindConfig {
        state_norm: true,
        ..LoopMindConfig::tiny()
    };
    let plain = LoopMind::init(&LoopMindConfig::tiny(), &device);
    let model = LoopMind::init(&config, &device);
    assert_eq!(
        model.parameter_elements(),
        plain.parameter_elements() + config.d_model as u64,
        "the state norm is one gain of d_model"
    );
    assert_eq!(
        model.parameter_elements(),
        config.param_breakdown().unwrap().total
    );
    let inputs = tokens(1, 4, &device);
    // The untracked and tracked passes must apply the same norm.
    let mut short = model.clone();
    short.config.bptt_passes = 1;
    let mut full = model;
    full.config.bptt_passes = 6;
    let short = short.forward_train_at(inputs.clone(), 6, None);
    let full = full.forward_train_at(inputs, 6, None);
    assert!(max_abs_diff(&short.logits, &full.logits) < 1e-6);
}

#[test]
fn fixed_loops_train_at_the_rounded_mean_without_drawing() {
    let config = LoopMindConfig {
        fixed_loops: true,
        loop_count_mean: 4.0,
        ..LoopMindConfig::default()
    };
    let mut rng = TrainRng::new(3);
    let before = rng.state();
    assert!((0..50).all(|_| rng.training_loops(&config) == 4));
    assert_eq!(rng.state(), before);
    let sampled = LoopMindConfig::default();
    let draws: Vec<usize> = (0..50).map(|_| rng.training_loops(&sampled)).collect();
    assert!(draws.iter().any(|loops| *loops != 4));
}

// Optional variants: `inject`, `residual_scale`, `routing`, `deep_supervision`,
// `balance_over_passes`, and the grouped sampled forward.

/// The 32-wide config of the gradient tests above.
fn small_config() -> LoopMindConfig {
    LoopMindConfig {
        d_model: 32,
        n_q_heads: 4,
        n_kv_heads: 2,
        vocab_size: 16,
        context_length: 8,
        dense_intermediate_size: 32,
        n_experts: 4,
        expert_intermediate_size: 16,
        ..LoopMindConfig::tiny()
    }
}

/// One config per variant, each changing a single option of `base`.
fn variants(base: &LoopMindConfig) -> Vec<(&'static str, LoopMindConfig)> {
    vec![
        (
            "inject none",
            LoopMindConfig {
                inject: "none".into(),
                ..base.clone()
            },
        ),
        (
            "residual scale",
            LoopMindConfig {
                residual_scale: 0.5,
                ..base.clone()
            },
        ),
        (
            "soft routing",
            LoopMindConfig {
                routing: "soft".into(),
                ..base.clone()
            },
        ),
        (
            "sampled top-k",
            LoopMindConfig {
                routing: "sampled-top-k".into(),
                router_noise: 4.0,
                ..base.clone()
            },
        ),
        (
            "deep supervision",
            LoopMindConfig {
                deep_supervision: 0.5,
                ..base.clone()
            },
        ),
    ]
}

/// The same weights under another routing mode.
fn with_routing(model: &LoopMind, routing: &str, router_noise: f64) -> LoopMind {
    let mut model = model.clone();
    model.config.routing = routing.into();
    model.config.router_noise = router_noise;
    let mode = model.config.routing_mode().unwrap();
    for layer in &mut model.core {
        layer.moe.routing = mode;
        layer.moe.router_noise = router_noise;
    }
    model
}

fn values<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.clone().into_data().try_into_vec::<f32>().unwrap()
}

/// The training loss of a forward: cross-entropy, balance loss, and the weighted
/// earlier-pass cross-entropy when the forward produced one.
fn train_loss(
    out: crate::ForwardOutput,
    inputs: &Tensor<2, Int>,
    config: &LoopMindConfig,
) -> Tensor<1> {
    let loss = token_cross_entropy(out.logits, inputs.clone()) + out.aux_loss;
    match out.earlier {
        Some(earlier) => {
            loss + token_cross_entropy(earlier.logits, inputs.clone())
                .mul_scalar(config.deep_supervision)
        }
        None => loss,
    }
}

/// Every parameter's gradient, by path. A parameter without one reads as empty.
fn gradients(model: &LoopMind, grads: &burn::tensor::Gradients) -> Vec<(String, Vec<f32>)> {
    struct Read<'a> {
        grads: &'a burn::tensor::Gradients,
        path: Vec<String>,
        out: Vec<(String, Vec<f32>)>,
    }
    impl burn::module::ModuleVisitor for Read<'_> {
        fn enter_module(&mut self, name: &str, _container: &str) {
            self.path.push(name.to_string());
        }
        fn exit_module(&mut self, _name: &str, _container: &str) {
            self.path.pop();
        }
        fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<D>>) {
            let grad = param
                .val()
                .grad(self.grads)
                .map(|grad| grad.into_data().try_into_vec::<f32>().unwrap())
                .unwrap_or_default();
            self.out.push((self.path.join("."), grad));
        }
    }
    let mut read = Read {
        grads,
        path: Vec::new(),
        out: Vec::new(),
    };
    model.visit(&mut read);
    read.out
}

#[test]
fn each_variant_runs_at_one_and_three_loops() {
    let device = Device::flex().autodiff();
    let base = small_config();
    for (name, config) in variants(&base) {
        let model = LoopMind::init(&config, &device).train();
        let inputs = tokens(2, 5, &device);
        for loops in [1usize, 3] {
            let inference = model.forward(inputs.clone(), loops);
            assert_eq!(inference.logits.dims(), [2, 5, config.vocab_size], "{name}");
            assert!(
                values(&inference.logits).iter().all(|v| v.is_finite()),
                "{name}"
            );
            assert!(inference.earlier.is_none(), "{name}: inference read a pass");

            let mut rng = TrainRng::new(5);
            let out = model.forward_train_rng(inputs.clone(), loops, None, &mut rng);
            assert_eq!(out.logits.dims(), [2, 5, config.vocab_size], "{name}");
            assert!(values(&out.logits).iter().all(|v| v.is_finite()), "{name}");
            assert!(scalar(&out.aux_loss).is_finite(), "{name}");
            assert_eq!(out.loops, vec![loops]);
            assert_eq!(out.expert_slots.len(), config.n_core_layers, "{name}");
            for layer in &out.expert_slots {
                assert_eq!(layer.len(), config.n_experts);
                let total: f32 = layer.iter().sum();
                assert!((total - 1.0).abs() < 1e-4, "{name}: shares sum to {total}");
            }
            let expects_earlier = config.deep_supervision > 0.0 && loops >= 2;
            assert_eq!(out.earlier.is_some(), expects_earlier, "{name} r={loops}");
            let loss = train_loss(out, &inputs, &config);
            assert!(scalar(&loss).is_finite(), "{name} r={loops}");
            let grads = loss.backward();
            assert!(
                model.embed.weight.val().grad(&grads).is_some(),
                "{name} r={loops}"
            );
        }
    }
}

#[test]
fn every_parameter_receives_a_gradient_under_each_variant() {
    let device = Device::flex().autodiff();
    let base = small_config();
    for (name, config) in variants(&base) {
        let model = LoopMind::init(&config, &device).train();
        let mut rng = TrainRng::new(17);
        let (inputs, out) = match config.routing.as_str() {
            // Soft routing uses every expert for every token, so nothing is forced.
            "soft" => {
                let inputs = tokens(1, 4, &device);
                let out = model.forward_train_rng(inputs.clone(), 2, None, &mut rng);
                (inputs, out)
            }
            // 16 tokens, 3 passes, and strong noise: each expert is drawn many times.
            "sampled-top-k" => {
                let inputs = tokens(2, 8, &device);
                let out = model.forward_train_rng(inputs.clone(), 3, None, &mut rng);
                (inputs, out)
            }
            // top-2 pairs that together cover experts 0, 1, 2, and 3.
            _ => {
                let inputs = tokens(1, 4, &device);
                let routes = Tensor::<3, Int>::from_data(
                    TensorData::new(vec![0, 1, 2, 3, 0, 2, 1, 3], [1, 4, 2]),
                    &device,
                );
                let out = model.forward_train_rng(inputs.clone(), 2, Some(routes), &mut rng);
                (inputs, out)
            }
        };
        let loss = train_loss(out, &inputs, &config);
        let grads = loss.backward();
        let missing = model.parameters_missing_gradient(&grads);
        assert!(
            missing.is_empty(),
            "{name}: parameters without a gradient:\n{}",
            missing.join("\n")
        );
    }
}

#[test]
fn truncation_keeps_the_forward_values_under_each_variant() {
    let base = LoopMindConfig::tiny();
    for (name, config) in variants(&base) {
        // The plain device, as in `truncation_keeps_the_forward_values`.
        let device = Device::flex();
        let model = LoopMind::init(&config, &device);
        let inputs = tokens(1, 4, &device);
        let mut short = model.clone();
        short.config.bptt_passes = 1;
        let mut full = model;
        full.config.bptt_passes = 6;
        // The same generator state on both sides, so sampled routing draws the same noise.
        let short = short.forward_train_rng(inputs.clone(), 6, None, &mut TrainRng::new(9));
        let full = full.forward_train_rng(inputs, 6, None, &mut TrainRng::new(9));
        assert!(
            max_abs_diff(&short.logits, &full.logits) < 1e-6,
            "{name}: plain device"
        );
        assert_eq!(short.expert_slots, full.expert_slots, "{name}");

        // On the training device the early passes run on the copy without autodiff.
        let device = Device::flex().autodiff();
        let mut model = LoopMind::init(&config, &device).train();
        model.config.bptt_passes = 2;
        let inputs = tokens(1, 6, &device);
        let truncated = model.forward_train_rng(inputs.clone(), 5, None, &mut TrainRng::new(9));
        let mut whole = model.clone();
        whole.config.bptt_passes = 5;
        let whole = whole.forward_train_rng(inputs, 5, None, &mut TrainRng::new(9));
        assert!(
            max_abs_diff(&truncated.logits, &whole.logits) < 1e-5,
            "{name}: training device"
        );
        assert!(
            (scalar(&truncated.aux_loss) - scalar(&whole.aux_loss)).abs() < 1e-6,
            "{name}"
        );
    }
}

#[test]
fn variants_add_no_parameters() {
    let device = Device::flex();
    let base = LoopMindConfig::tiny();
    let plain = LoopMind::init(&base, &device).parameter_elements();
    for (name, config) in variants(&base) {
        let model = LoopMind::init(&config, &device);
        assert_eq!(model.parameter_elements(), plain, "{name}");
        assert_eq!(
            model.parameter_elements(),
            config.param_breakdown().unwrap().total,
            "{name}"
        );
    }
}

/// `inject = "none"` is `s = Core(s)` from `s = e`: the input reaches the loop only
/// through the first pass.
#[test]
fn without_injection_the_prelude_learns_only_through_the_first_pass() {
    let device = Device::flex().autodiff();
    let config = LoopMindConfig {
        inject: "none".into(),
        bptt_passes: 2,
        ..small_config()
    };
    let model = LoopMind::init(&config, &device).train();
    let inputs = tokens(1, 4, &device);
    let prelude_gradient = |model: &LoopMind, loops: usize| -> Option<f32> {
        let out = model.forward_train_at(inputs.clone(), loops, None);
        let grads = token_cross_entropy(out.logits, inputs.clone()).backward();
        let weight = model.prelude[0].attn.q.weight.val();
        weight
            .grad(&grads)
            .map(|grad| values(&grad).iter().map(|v| v.abs()).fold(0.0, f32::max))
    };
    // Two passes fit the window, so the first pass is backpropagated.
    assert!(prelude_gradient(&model, 2).is_some_and(|largest| largest > 0.0));
    // Three passes put the first one outside the window. Nothing inside it reads `e`.
    assert!(prelude_gradient(&model, 3).is_none_or(|largest| largest == 0.0));
    // With the default injection every pass reads `e`, so the window always reaches it.
    let mut added = model.clone();
    added.config.inject = "add".into();
    assert!(prelude_gradient(&added, 3).is_some_and(|largest| largest > 0.0));

    // One pass without injection is the core alone; with it, the core plus `e`.
    let none = model.forward(inputs.clone(), 1);
    let add = added.forward(inputs.clone(), 1);
    assert!(max_abs_diff(&none.logits, &add.logits) > 1e-5);
}

#[test]
fn residual_scale_multiplies_both_core_branches() {
    let device = Device::flex();
    let config = LoopMindConfig {
        residual_scale: 0.5,
        ..LoopMindConfig::tiny()
    };
    let block = crate::blocks::MoeBlock::new(&config, &device);
    let inputs: Vec<f32> = (0..2 * 6 * config.d_model)
        .map(|index| ((index * 37 % 101) as f32 / 50.0) - 1.0)
        .collect();
    let x = Tensor::<3>::from_data(TensorData::new(inputs, [2, 6, config.d_model]), &device);
    let ctx = crate::blocks::AttnContext::new(&config, 2, 6, &device);
    let (out, _, _) = block.forward(x.clone(), None, &ctx, &block.moe.fuse(), None);

    let attn = block.attn.forward(block.attn_norm.forward(x.clone()), &ctx);
    let mid = x + attn.mul_scalar(0.5);
    let (ffn, _, _) = block.moe.forward(block.ffn_norm.forward(mid.clone()), None);
    let expected = mid + ffn.mul_scalar(0.5);
    assert!(max_abs_diff(&out, &expected) < 1e-6);

    // The prelude and coda have no scale: a dense block is still `x + f(norm(x))`.
    let mut unscaled = block.clone();
    unscaled.residual_scale = 1.0;
    let (plain, _, _) = unscaled.forward(expected.clone(), None, &ctx, &unscaled.moe.fuse(), None);
    let (scaled, _, _) = block.forward(expected, None, &ctx, &block.moe.fuse(), None);
    assert!(max_abs_diff(&plain, &scaled) > 1e-5);
}

#[test]
fn soft_routing_weights_every_expert_by_its_router_probability() {
    use burn::tensor::activation::softmax;
    let device = Device::flex().autodiff();
    let config = LoopMindConfig {
        routing: "soft".into(),
        ..LoopMindConfig::tiny()
    };
    let moe = crate::Mixture::new(&config, &device).train();
    let n = config.n_experts;
    let inputs: Vec<f32> = (0..2 * 6 * config.d_model)
        .map(|index| ((index * 37 % 101) as f32 / 50.0) - 1.0)
        .collect();
    let x = Tensor::<3>::from_data(TensorData::new(inputs, [2, 6, config.d_model]), &device);
    let (mixed, aux, slots) = moe.forward(x.clone(), None);

    let flat = x.clone().reshape([12, config.d_model]);
    let probs = softmax(moe.router.forward(flat.clone()), 1);
    let mut expected = Tensor::<2>::zeros([12, config.d_model], &device);
    for (index, expert) in moe.experts.iter().enumerate() {
        expected = expected + expert.forward(flat.clone()) * probs.clone().narrow(1, index, 1);
    }
    assert!(max_abs_diff(&mixed, &expected.reshape([2, 6, config.d_model])) < 1e-5);

    // The share is the mean probability and the balance loss is `n * sum_i P_i^2`.
    let mean = values(&probs.mean_dim(0).reshape([n]));
    let shares = values(&slots);
    for (share, prob) in shares.iter().zip(&mean) {
        assert!((share - prob).abs() < 1e-6);
    }
    let expected_aux = n as f32 * mean.iter().map(|p| p * p).sum::<f32>();
    assert!((scalar(&aux) - expected_aux).abs() < 1e-5);
    assert!(
        scalar(&aux) >= 1.0 - 1e-5,
        "the loss is 1 only at uniform use"
    );

    // Every token uses every expert, with and without the training generator.
    let mut rng = TrainRng::new(2);
    let before = rng.state();
    let chosen = moe.chosen_experts(x.clone(), Some(&mut rng));
    assert!(chosen.iter().all(|row| row.iter().all(|used| *used)));
    assert_eq!(rng.state(), before, "soft routing draws no noise");

    // Top-k with k set to every expert renormalizes nothing, so it is the same mixture.
    let mut all_k = moe.clone();
    all_k.routing = crate::config::Routing::TopK;
    all_k.top_k = n;
    let (dense, dense_aux, _) = all_k.forward(x.clone(), None);
    assert!(max_abs_diff(&mixed, &dense) < 1e-5);
    assert!((scalar(&dense_aux) - 1.0).abs() < 1e-5);

    // The fused path and the per-expert loop agree in this mode too.
    let (looped, looped_aux, _) = moe.forward_unfused(x, None);
    assert!(max_abs_diff(&mixed, &looped) < 1e-5);
    assert!((scalar(&aux) - scalar(&looped_aux)).abs() < 1e-6);

    // The balance loss alone trains the router: its gradient is not zero.
    let grads = aux.backward();
    let router = moe.router.weight.val().grad(&grads).expect("router grad");
    assert!(values(&router).iter().any(|v| *v != 0.0));
}

#[test]
fn sampled_top_k_is_top_k_at_inference() {
    let device = Device::flex().autodiff();
    let config = LoopMindConfig {
        routing: "sampled-top-k".into(),
        router_noise: 8.0,
        ..LoopMindConfig::tiny()
    };
    let sampled = LoopMind::init(&config, &device).train();
    let top_k = with_routing(&sampled, "top-k", 1.0);
    let inputs = tokens(2, 6, &device);
    for loops in [1usize, 3] {
        let left = sampled.forward(inputs.clone(), loops);
        let right = top_k.forward(inputs.clone(), loops);
        assert_eq!(values(&left.logits), values(&right.logits));
        assert_eq!(scalar(&left.aux_loss), scalar(&right.aux_loss));
        assert_eq!(left.expert_slots, right.expert_slots);
        // The copy that validation and generation run has no autodiff.
        let plain = sampled.valid().forward(inputs.clone().inner(), loops);
        let plain_top_k = top_k.valid().forward(inputs.clone().inner(), loops);
        assert_eq!(values(&plain.logits), values(&plain_top_k.logits));
        // Generation's last-position path.
        assert_eq!(
            values(&sampled.last_logits(inputs.clone(), loops)),
            values(&top_k.last_logits(inputs.clone(), loops))
        );
        // A training forward without the generator adds no noise either.
        let trained = sampled.forward_train_at(inputs.clone(), loops, None);
        assert_eq!(values(&trained.logits), values(&right.logits));
    }

    // With the generator, training routes differently, and the same seed repeats it.
    let noisy = sampled.forward_train_rng(inputs.clone(), 3, None, &mut TrainRng::new(4));
    let again = sampled.forward_train_rng(inputs.clone(), 3, None, &mut TrainRng::new(4));
    let other = sampled.forward_train_rng(inputs.clone(), 3, None, &mut TrainRng::new(5));
    let reference = top_k.forward(inputs.clone(), 3);
    assert!(max_abs_diff(&noisy.logits, &reference.logits) > 1e-6);
    assert_eq!(values(&noisy.logits), values(&again.logits));
    assert!(max_abs_diff(&noisy.logits, &other.logits) > 1e-6);

    // Zero noise is top-k and draws nothing.
    let quiet = with_routing(&sampled, "sampled-top-k", 0.0);
    let mut rng = TrainRng::new(4);
    let before = rng.state();
    let out = quiet.forward_train_rng(inputs.clone(), 3, None, &mut rng);
    assert_eq!(values(&out.logits), values(&reference.logits));
    assert_eq!(rng.state(), before);

    // Top-k and soft routing never draw from the generator.
    for routing in ["top-k", "soft"] {
        let model = with_routing(&sampled, routing, 8.0);
        let mut rng = TrainRng::new(4);
        model.forward_train_rng(inputs.clone(), 3, None, &mut rng);
        assert_eq!(rng.state(), before, "{routing}");
    }
}

#[test]
fn sampled_top_k_training_picks_other_experts_than_top_k() {
    let device = Device::flex();
    let config = LoopMindConfig {
        routing: "sampled-top-k".into(),
        router_noise: 8.0,
        ..LoopMindConfig::tiny()
    };
    let moe = crate::Mixture::new(&config, &device);
    let inputs: Vec<f32> = (0..4 * 8 * config.d_model)
        .map(|index| ((index * 37 % 101) as f32 / 50.0) - 1.0)
        .collect();
    let x = Tensor::<3>::from_data(TensorData::new(inputs, [4, 8, config.d_model]), &device);

    let mut top_k = moe.clone();
    top_k.routing = crate::config::Routing::TopK;
    let greedy = top_k.chosen_experts(x.clone(), None);
    // Without the generator the sampled mode is top-k.
    assert_eq!(moe.chosen_experts(x.clone(), None), greedy);

    let mut rng = TrainRng::new(21);
    let sampled = moe.chosen_experts(x.clone(), Some(&mut rng));
    assert_eq!(sampled.len(), 32);
    for row in &sampled {
        let picked = row.iter().filter(|used| **used).count();
        assert_eq!(
            picked, config.experts_per_token,
            "each token keeps k experts"
        );
    }
    let moved = sampled
        .iter()
        .zip(&greedy)
        .filter(|(left, right)| left != right)
        .count();
    assert!(
        moved > 0,
        "noise 8 left all 32 tokens on their top-k experts"
    );

    // The weights are the noise-free probabilities of the picked experts, renormalized:
    // forcing the sampled ids through top-k routing gives the same output.
    let ids: Vec<i32> = sampled
        .iter()
        .flat_map(|row| {
            row.iter()
                .enumerate()
                .filter(|(_, used)| **used)
                .map(|(expert, _)| expert as i32)
        })
        .collect();
    let routes = Tensor::<3, Int>::from_data(TensorData::new(ids, [4, 8, 2]), &device);
    let (forced, _, forced_slots) = top_k.forward(x.clone(), Some(routes));
    let (noisy, _, noisy_slots) =
        moe.forward_fused(x, None, &moe.fuse(), Some(&mut TrainRng::new(21)));
    assert!(max_abs_diff(&forced, &noisy) < 1e-6);
    assert_eq!(values(&forced_slots), values(&noisy_slots));
}

/// With one expert per token and noise 1, Gumbel-top-k is a draw from the router's
/// softmax, so pick frequencies match the probabilities.
#[test]
fn sampled_top_k_draws_experts_in_proportion_to_router_probabilities() {
    use burn::tensor::activation::softmax;
    let device = Device::flex();
    let config = LoopMindConfig {
        routing: "sampled-top-k".into(),
        router_noise: 1.0,
        experts_per_token: 1,
        ..LoopMindConfig::tiny()
    };
    let moe = crate::Mixture::new(&config, &device);
    let draws = 20_000;
    let row: Vec<f32> = (0..config.d_model)
        .map(|index| ((index * 37 % 101) as f32 / 12.0) - 4.0)
        .collect();
    let x = Tensor::<3>::from_data(TensorData::new(row, [1, 1, config.d_model]), &device)
        .repeat_dim(1, draws);
    let probs = values(&softmax(
        moe.router
            .forward(x.clone().narrow(1, 0, 1).reshape([1, config.d_model])),
        1,
    ));
    let (_, _, slots) = moe.forward_fused(x, None, &moe.fuse(), Some(&mut TrainRng::new(8)));
    let frequency = values(&slots);
    for (expert, (seen, prob)) in frequency.iter().zip(&probs).enumerate() {
        assert!(
            (seen - prob).abs() < 0.02,
            "expert {expert} was drawn {seen} of the time, its probability is {prob}"
        );
    }
}

#[test]
fn deep_supervision_reads_one_earlier_pass_of_the_window() {
    let device = Device::flex().autodiff();
    let config = LoopMindConfig {
        deep_supervision: 0.5,
        bptt_passes: 4,
        ..small_config()
    };
    let model = LoopMind::init(&config, &device).train();
    let inputs = tokens(2, 5, &device);
    let at = |loops: usize| values(&model.forward(inputs.clone(), loops).logits);
    let close = |left: &[f32], right: &[f32]| {
        left.iter()
            .zip(right)
            .all(|(lhs, rhs)| (lhs - rhs).abs() < 1e-5)
    };

    // One pass has no earlier pass. It must not panic or draw.
    let mut rng = TrainRng::new(1);
    let before = rng.state();
    let out = model.forward_train_rng(inputs.clone(), 1, None, &mut rng);
    assert!(out.earlier.is_none());
    assert_eq!(rng.state(), before);

    // The first draw of a small seed is close to 0, so the seeds are spread out first.
    let spread = |seed: u64| TrainRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));

    // r = 3 fits the window: the earlier pass is pass 1 or pass 2, and both come up.
    let (one, two, three) = (at(1), at(2), at(3));
    let mut seen = [0usize; 2];
    for seed in 1..=24 {
        let out = model.forward_train_rng(inputs.clone(), 3, None, &mut spread(seed));
        assert_eq!(values(&out.logits), three, "the main logits are unchanged");
        let earlier = out.earlier.expect("r = 3 has earlier passes");
        assert_eq!(earlier.rows, vec![0, 1]);
        let logits = values(&earlier.logits);
        if close(&logits, &one) {
            seen[0] += 1;
        } else {
            assert!(close(&logits, &two), "not the state after pass 1 or 2");
            seen[1] += 1;
        }
    }
    assert!(seen[0] > 0 && seen[1] > 0, "picked passes {seen:?} of 24");

    // r = 6 with a window of 4: passes 3, 4, 5 are candidates; 1, 2, and 6 are not.
    let candidates = [at(3), at(4), at(5)];
    let mut seen = [0usize; 3];
    for seed in 1..=24 {
        let out = model.forward_train_rng(inputs.clone(), 6, None, &mut spread(seed));
        let logits = values(&out.earlier.expect("the window holds 4 passes").logits);
        let pass = candidates.iter().position(|pass| close(&logits, pass));
        seen[pass.expect("not the state after pass 3, 4, or 5")] += 1;
    }
    assert!(seen.iter().all(|count| *count > 0), "picked {seen:?} of 24");

    // A window of one pass has only the last pass.
    let mut narrow = model.clone();
    narrow.config.bptt_passes = 1;
    let out = narrow.forward_train_rng(inputs.clone(), 3, None, &mut TrainRng::new(1));
    assert!(out.earlier.is_none());

    // Inference and the generator-free training forward never read an earlier pass.
    assert!(model.forward(inputs.clone(), 3).earlier.is_none());
    assert!(model
        .forward_train_at(inputs.clone(), 3, None)
        .earlier
        .is_none());

    // The sampled forward reports which rows have one.
    let mut rng = TrainRng::new(6);
    let out = model.forward_sampled(inputs, &mut rng);
    let expected: Vec<usize> = out
        .loops
        .iter()
        .enumerate()
        .filter(|(_, loops)| **loops >= 2)
        .map(|(row, _)| row)
        .collect();
    match out.earlier {
        Some(earlier) => {
            assert_eq!(earlier.rows, expected);
            assert_eq!(
                earlier.logits.dims(),
                [expected.len(), 5, config.vocab_size]
            );
        }
        None => assert!(expected.is_empty()),
    }
}

#[test]
fn deep_supervision_changes_the_gradient_only_when_its_weight_is_above_zero() {
    let device = Device::flex().autodiff();
    let base = small_config();
    let model = LoopMind::init(&base, &device).train();
    let inputs = tokens(2, 5, &device);

    // Weight 0: nothing is drawn, nothing extra is computed, and the gradient is the
    // one the generator-free training forward gives.
    let today = model.forward_train_at(inputs.clone(), 3, None);
    let today = gradients(&model, &train_loss(today, &inputs, &base).backward());
    let mut rng = TrainRng::new(3);
    let before = rng.state();
    let off = model.forward_train_rng(inputs.clone(), 3, None, &mut rng);
    assert!(off.earlier.is_none());
    assert_eq!(rng.state(), before);
    let off = gradients(&model, &train_loss(off, &inputs, &base).backward());
    assert_eq!(off, today);

    // Weight 0.5: the earlier pass adds its own gradient to the coda and the core.
    let mut deep = model.clone();
    deep.config.deep_supervision = 0.5;
    let out = deep.forward_train_rng(inputs.clone(), 3, None, &mut rng);
    assert!(out.earlier.is_some());
    let on = gradients(&deep, &train_loss(out, &inputs, &deep.config).backward());
    let differs = |prefix: &str| {
        on.iter()
            .zip(&today)
            .filter(|(left, _)| left.0.starts_with(prefix))
            .any(|(left, right)| {
                left.1
                    .iter()
                    .zip(&right.1)
                    .any(|(lhs, rhs)| (lhs - rhs).abs() > 1e-7)
            })
    };
    assert!(on.iter().any(|(name, _)| name.starts_with("coda")));
    assert!(differs("coda"), "the coda gradient did not change");
    assert!(differs("core"), "the core gradient did not change");
    assert!(
        differs("final_norm"),
        "the final norm gradient did not change"
    );
}

#[test]
fn the_mean_balance_loss_does_not_grow_with_the_loop_count() {
    let device = Device::flex().autodiff();
    for routing in ["top-k", "soft", "sampled-top-k"] {
        let config = LoopMindConfig {
            routing: routing.into(),
            bptt_passes: 2,
            ..LoopMindConfig::tiny()
        };
        let summed = LoopMind::init(&config, &device).train();
        let mut mean = summed.clone();
        mean.config.balance_over_passes = "mean".into();
        let inputs = tokens(2, 6, &device);

        // One pass: nothing to average.
        let left = summed.forward(inputs.clone(), 1);
        let right = mean.forward(inputs.clone(), 1);
        assert_eq!(scalar(&left.aux_loss), scalar(&right.aux_loss), "{routing}");

        // Four passes: a quarter of the sum, with the logits untouched.
        let left = summed.forward(inputs.clone(), 4);
        let right = mean.forward(inputs.clone(), 4);
        let (sum, quarter) = (scalar(&left.aux_loss), scalar(&right.aux_loss));
        assert!(sum > 0.0);
        assert!(
            (quarter * 4.0 - sum).abs() < 1e-6 * sum,
            "{routing}: {quarter} is not a quarter of {sum}"
        );
        assert_eq!(values(&left.logits), values(&right.logits), "{routing}");

        // A training forward with two of the four passes outside the backprop window:
        // their share of the loss is divided the same way.
        let left = summed.forward_train_rng(inputs.clone(), 4, None, &mut TrainRng::new(9));
        let right = mean.forward_train_rng(inputs.clone(), 4, None, &mut TrainRng::new(9));
        let (sum, quarter) = (scalar(&left.aux_loss), scalar(&right.aux_loss));
        assert!(
            (quarter * 4.0 - sum).abs() < 1e-6 * sum,
            "{routing}: truncated {quarter} is not a quarter of {sum}"
        );
        let left = summed.forward_train_rng(inputs.clone(), 1, None, &mut TrainRng::new(9));
        let right = mean.forward_train_rng(inputs.clone(), 1, None, &mut TrainRng::new(9));
        assert_eq!(scalar(&left.aux_loss), scalar(&right.aux_loss), "{routing}");

        // The sampled forward divides each row's loss by that row's own loop count.
        let row = inputs.clone().narrow(0, 0, 1);
        let mut rng = TrainRng::new(77);
        let out = mean.forward_sampled(row.clone(), &mut rng);
        let passes = out.loops[0];
        let whole = summed.forward_sampled(row, &mut TrainRng::new(77));
        assert_eq!(whole.loops, out.loops);
        let (sum, part) = (scalar(&whole.aux_loss), scalar(&out.aux_loss));
        assert!(
            (part * passes as f32 - sum).abs() < 1e-6 * sum,
            "{routing}: {part} x {passes} is not {sum}"
        );
    }
}

/// The loop counts a sampled forward will draw from `rng`, without advancing it.
fn upcoming_loops(rng: &TrainRng, config: &LoopMindConfig, rows: usize) -> Vec<usize> {
    let mut peek = rng.clone();
    (0..rows).map(|_| peek.training_loops(config)).collect()
}

/// Rows with different tokens, so logits put back in the wrong order cannot match.
fn distinct_rows(batch: usize, seq: usize, device: &Device) -> Tensor<2, Int> {
    let ids: Vec<i32> = (0..batch * seq)
        .map(|index| ((index * 37 + index / seq * 11) % 120) as i32 + 1)
        .collect();
    Tensor::<2, Int>::from_data(TensorData::new(ids, [batch, seq]), device)
}

fn mean_slots(rows: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
    let mut mean = rows[0].clone();
    for layer in &mut mean {
        layer.iter_mut().for_each(|value| *value = 0.0);
    }
    for row in rows {
        for (layer, extra) in mean.iter_mut().zip(row) {
            for (value, add) in layer.iter_mut().zip(extra) {
                *value += add / rows.len() as f32;
            }
        }
    }
    mean
}

fn assert_slots_close(left: &[Vec<f32>], right: &[Vec<f32>]) {
    assert_eq!(left.len(), right.len());
    for (left, right) in left.iter().zip(right) {
        for (lhs, rhs) in left.iter().zip(right) {
            assert!((lhs - rhs).abs() < 1e-5, "expert shares {lhs} and {rhs}");
        }
    }
}

#[test]
fn fixed_loops_run_the_whole_micro_batch_as_one_forward() {
    let device = Device::flex().autodiff();
    let config = LoopMindConfig {
        fixed_loops: true,
        loop_count_mean: 3.0,
        ..LoopMindConfig::tiny()
    };
    let model = LoopMind::init(&config, &device).train();
    let inputs = distinct_rows(3, 6, &device);
    let mut rng = TrainRng::new(12);
    let before = rng.state();
    let out = model.forward_sampled(inputs.clone(), &mut rng);
    assert_eq!(out.loops, vec![3, 3, 3]);
    assert_eq!(rng.state(), before, "fixed loops draw nothing");
    assert_eq!(out.logits.dims(), [3, 6, config.vocab_size]);

    let mut row_slots = Vec::new();
    for row in 0..3 {
        let single = model.forward_train_at(inputs.clone().narrow(0, row, 1), 3, None);
        let batched = out.logits.clone().narrow(0, row, 1);
        assert!(max_abs_diff(&batched, &single.logits) < 1e-5, "row {row}");
        row_slots.push(single.expert_slots);
    }
    assert_slots_close(&out.expert_slots, &mean_slots(&row_slots));

    // It is the batched training forward at r = 3, balance loss included.
    let whole = model.forward_train_at(inputs.clone(), 3, None);
    assert_eq!(values(&out.logits), values(&whole.logits));
    assert!((scalar(&out.aux_loss) - scalar(&whole.aux_loss)).abs() < 1e-7);

    // Every parameter still gets its gradient through the batched forward.
    let loss = token_cross_entropy(out.logits, inputs) + out.aux_loss;
    let grads = loss.backward();
    assert!(model.core[0].attn.q.weight.val().grad(&grads).is_some());
}

#[test]
fn sampled_rows_run_grouped_by_loop_count_and_keep_their_order() {
    let device = Device::flex().autodiff();
    let config = LoopMindConfig::tiny();
    let model = LoopMind::init(&config, &device).train();
    let inputs = distinct_rows(4, 6, &device);
    // A draw where two rows that are not neighbours share a count and the others differ,
    // so the groups interleave.
    let mut rng = (1..500u64)
        .map(|seed| TrainRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .find(|rng| {
            let loops = upcoming_loops(rng, &config, 4);
            loops[0] == loops[2] && loops[1] != loops[0] && loops[3] != loops[0]
        })
        .expect("a seed whose rows 0 and 2 share a loop count");
    let loops = upcoming_loops(&rng, &config, 4);
    let mut after_draws = rng.clone();
    for _ in 0..4 {
        after_draws.training_loops(&config);
    }
    let out = model.forward_sampled(inputs.clone(), &mut rng);
    assert_eq!(out.loops, loops);
    assert_eq!(
        rng.state(),
        after_draws.state(),
        "the default model draws only the loop counts"
    );

    let mut row_slots = Vec::new();
    for (row, count) in loops.iter().enumerate() {
        let single = model.forward_train_at(inputs.clone().narrow(0, row, 1), *count, None);
        let batched = out.logits.clone().narrow(0, row, 1);
        assert!(
            max_abs_diff(&batched, &single.logits) < 1e-5,
            "row {row} at r = {count}"
        );
        row_slots.push(single.expert_slots);
    }
    assert_slots_close(&out.expert_slots, &mean_slots(&row_slots));

    // The balance loss is each group's loss weighted by its rows.
    let mut expected = 0.0;
    let mut grouped: Vec<(usize, Vec<usize>)> = Vec::new();
    for (row, count) in loops.iter().enumerate() {
        match grouped.iter_mut().find(|(r, _)| r == count) {
            Some((_, rows)) => rows.push(row),
            None => grouped.push((*count, vec![row])),
        }
    }
    for (count, rows) in &grouped {
        let group = Tensor::cat(
            rows.iter()
                .map(|row| inputs.clone().narrow(0, *row, 1))
                .collect(),
            0,
        );
        let aux = scalar(&model.forward_train_at(group, *count, None).aux_loss);
        expected += aux * rows.len() as f32 / 4.0;
    }
    assert!((scalar(&out.aux_loss) - expected).abs() < 1e-6);
}

#[test]
fn a_micro_batch_without_shared_loop_counts_is_the_row_by_row_forward() {
    let device = Device::flex().autodiff();
    let config = LoopMindConfig::tiny();
    let model = LoopMind::init(&config, &device).train();

    // One row: the sampled forward is exactly the training forward at the drawn count.
    let row = distinct_rows(1, 6, &device);
    for seed in [3u64, 40, 500] {
        let mut rng = TrainRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut one_draw = rng.clone();
        let count = one_draw.training_loops(&config);
        let out = model.forward_sampled(row.clone(), &mut rng);
        assert_eq!(out.loops, vec![count]);
        assert_eq!(rng.state(), one_draw.state());
        let direct = model.forward_train_at(row.clone(), count, None);
        assert_eq!(values(&out.logits), values(&direct.logits));
        assert_eq!(scalar(&out.aux_loss), scalar(&direct.aux_loss));
        assert_eq!(out.expert_slots, direct.expert_slots);
    }

    // Three rows with three different counts: each row is its own forward, and the
    // balance loss is the plain mean of the rows' losses.
    let inputs = distinct_rows(3, 6, &device);
    let mut rng = (1..500u64)
        .map(|seed| TrainRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .find(|rng| {
            let loops = upcoming_loops(rng, &config, 3);
            loops[0] != loops[1] && loops[1] != loops[2] && loops[0] != loops[2]
        })
        .expect("a seed with three different loop counts");
    let loops = upcoming_loops(&rng, &config, 3);
    let out = model.forward_sampled(inputs.clone(), &mut rng);
    assert_eq!(out.loops, loops);
    let mut aux_sum: Option<Tensor<1>> = None;
    for (row, count) in loops.iter().enumerate() {
        let single = model.forward_train_at(inputs.clone().narrow(0, row, 1), *count, None);
        assert_eq!(
            values(&out.logits.clone().narrow(0, row, 1)),
            values(&single.logits),
            "row {row}"
        );
        aux_sum = Some(match aux_sum {
            Some(sum) => sum + single.aux_loss,
            None => single.aux_loss,
        });
    }
    let mean = aux_sum.unwrap().mul_scalar(1.0 / 3.0);
    assert_eq!(scalar(&out.aux_loss), scalar(&mean));
}

#[test]
fn grouped_rows_keep_their_earlier_pass_logits_in_row_order() {
    let device = Device::flex().autodiff();
    let config = LoopMindConfig {
        deep_supervision: 0.5,
        bptt_passes: 3,
        ..LoopMindConfig::tiny()
    };
    let model = LoopMind::init(&config, &device).train();
    let inputs = distinct_rows(4, 6, &device);
    // Rows 0 and 2 share a count of at least 2, and one of the others has a different
    // count of at least 2, so two groups hand back earlier-pass logits.
    let mut rng = (1..2000u64)
        .map(|seed| TrainRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .find(|rng| {
            let loops = upcoming_loops(rng, &config, 4);
            loops[0] == loops[2] && loops[0] >= 2 && loops[1] != loops[0] && loops[1] >= 2
        })
        .expect("a seed with two groups of at least 2 loops");
    let loops = upcoming_loops(&rng, &config, 4);
    let out = model.forward_sampled(inputs.clone(), &mut rng);
    assert_eq!(out.loops, loops);
    let earlier = out.earlier.expect("rows with 2 or more loops");
    let expected_rows: Vec<usize> = (0..4).filter(|row| loops[*row] >= 2).collect();
    assert_eq!(earlier.rows, expected_rows);
    assert_eq!(
        earlier.logits.dims(),
        [expected_rows.len(), 6, config.vocab_size]
    );
    for (at, row) in earlier.rows.iter().enumerate() {
        let read = earlier.logits.clone().narrow(0, at, 1);
        let tokens = inputs.clone().narrow(0, *row, 1);
        let count = loops[*row];
        let first = count.saturating_sub(config.bptt_passes) + 1;
        let matched = (first..count)
            .any(|pass| max_abs_diff(&read, &model.forward(tokens.clone(), pass).logits) < 1e-5);
        assert!(
            matched,
            "row {row}: not the state after a pass in {first}..{count}"
        );
    }
    // Rows that ran together read the same pass.
    let pass_of = |row: usize| {
        let at = earlier.rows.iter().position(|r| *r == row).unwrap();
        let read = earlier.logits.clone().narrow(0, at, 1);
        let tokens = inputs.clone().narrow(0, row, 1);
        (1..loops[row])
            .find(|pass| max_abs_diff(&read, &model.forward(tokens.clone(), *pass).logits) < 1e-5)
    };
    assert_eq!(pass_of(0), pass_of(2));
}
