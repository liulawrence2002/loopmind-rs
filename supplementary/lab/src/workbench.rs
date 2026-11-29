//! The workbench: one checkpoint, its test items, and everything needed to measure an edit.
//!
//! It is the weight study's `tune` setup turned into an object. An algorithm reads the
//! current weights and gradients from it and hands back new weights; the workbench then
//! measures them the same way for every algorithm: the edited items, unseen items of the
//! same groups, the other groups, held-out loss, routing, and sampling.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use loopmind_data::{SftBatch, SftRow};
use loopmind_model::{NamedTensor, PretrainEngine};
use loopmind_train::study::{
    accuracy, answer_scores, dot, edit_size, is_matrix, load, logistic_fitness, margin_gradient,
    margins, mean, routes, routing_change, split_targets, Contrast, EditScope, Loaded, Probe,
    SamplingDrift, TuneRound, PAD_MULTIPLE,
};
use loopmind_train::{load_inference, PerturbOptions, TrainError};

use crate::tensors::{norm, stepped, zeros_like, Weights};

#[derive(Debug, Clone)]
pub struct BenchOptions {
    /// Checkpoint, items, loop count, and the sampling probe's settings.
    pub probe: PerturbOptions,
    /// Groups whose name contains one of these are edited.
    pub targets: Vec<String>,
    /// Each round's change, as a fraction of the weight matrices' norm.
    pub step: f64,
    /// Above 0: take the step the gradient predicts will raise the edited items' mean
    /// margin by this much, capped by `step`.
    pub target_gain: f64,
    /// Engines for scoring population members in parallel. 1 scores on the main engine.
    pub threads: usize,
}

pub struct Workbench {
    pub engine: PretrainEngine,
    pub pad: u16,
    pub loops: usize,
    pub seed: u64,
    pub step: f64,
    pub target_gain: f64,
    pub contrasts: Vec<Contrast>,
    /// Indices into `contrasts`: the items edits are computed from, unseen items of the
    /// same groups, and every other group.
    pub tuned: Vec<usize>,
    pub held_out: Vec<usize>,
    pub other: Vec<usize>,
    pub checkpoint: PathBuf,
    /// The Euclidean norm of the unedited weight matrices. Steps are fractions of it.
    pub matrix_norm: f64,
    pub layers: usize,
    pub last_core: usize,
    /// The gradient of the edited items' plain mean margin at the current weights, set by
    /// the runner before each step. It prices a step: `plain · (new - current)` is the
    /// gain the gradient predicts.
    pub plain: Option<Weights>,
    base: Weights,
    current: Weights,
    probe: Probe,
    base_routes: Vec<Vec<f32>>,
    pool: Option<Pool>,
}

impl Workbench {
    pub fn open(options: &BenchOptions) -> Result<Self, TrainError> {
        let study = &options.probe.study;
        let Loaded {
            engine,
            pad,
            contrasts,
            checkpoint,
        } = load(study)?;
        let (tuned, held_out, other) = split_targets(&contrasts, &options.targets, study.seed);
        if tuned.is_empty() || held_out.is_empty() {
            return Err(TrainError::new(format!(
                "no group matches the targets {:?}; item ids look like {}",
                options.targets, contrasts[0].id
            )));
        }
        let base = engine.export_weights()?;
        let matrix_norm = norm(
            &base
                .iter()
                .filter(|tensor| is_matrix(tensor))
                .cloned()
                .collect::<Vec<_>>(),
        );
        let layers = engine.config().n_core_layers;
        let probe = Probe::new(&engine, &options.probe)?;
        let base_routes = routes(&engine, &contrasts, study.loops, pad);
        let pool = if options.threads > 1 {
            let items: Vec<Contrast> = tuned
                .iter()
                .map(|index| contrasts[*index].clone())
                .collect();
            Some(Pool::start(
                options.threads,
                checkpoint.clone(),
                study.device.clone(),
                items,
                study.loops,
                pad,
            ))
        } else {
            None
        };
        Ok(Self {
            engine,
            pad,
            loops: study.loops,
            seed: study.seed,
            step: options.step,
            target_gain: options.target_gain,
            contrasts,
            tuned,
            held_out,
            other,
            checkpoint,
            matrix_norm,
            layers,
            last_core: layers.saturating_sub(1),
            plain: None,
            current: base.clone(),
            base,
            probe,
            base_routes,
            pool,
        })
    }

    /// The unedited weights.
    pub fn base(&self) -> &[NamedTensor] {
        &self.base
    }

    /// The weights the engine holds now.
    pub fn current(&self) -> &[NamedTensor] {
        &self.current
    }

    /// Load `weights` into the engine.
    pub fn set_weights(&mut self, weights: Weights) -> Result<(), TrainError> {
        self.engine.import_weights(&weights)?;
        self.current = weights;
        Ok(())
    }

    /// Back to the unedited weights.
    pub fn reset(&mut self) -> Result<(), TrainError> {
        self.set_weights(self.base.clone())
    }

    pub fn tuned_items(&self) -> Vec<&Contrast> {
        self.tuned
            .iter()
            .map(|index| &self.contrasts[*index])
            .collect()
    }

    /// Up to `count` items of the other groups, evenly spaced, as a "keep" sample.
    pub fn other_sample(&self, count: usize) -> Vec<&Contrast> {
        let stride = (self.other.len() / count.max(1)).max(1);
        self.other
            .iter()
            .step_by(stride)
            .take(count)
            .map(|index| &self.contrasts[*index])
            .collect()
    }

    /// The first `tokens` tokens of up to `count` held-out sequences, every token supervised.
    pub fn keep_text(&self, count: usize, tokens: usize) -> Vec<SftRow> {
        self.probe
            .val_batches()
            .iter()
            .flat_map(|batch| batch.tokens.chunks(batch.seq_len))
            .take(count)
            .map(|sequence| {
                let tokens: Vec<u16> = sequence[..tokens.min(sequence.len())].to_vec();
                SftRow {
                    mask: vec![1; tokens.len()],
                    tokens,
                }
            })
            .collect()
    }

    /// The gradient that fixes wrong answers: of the logistic loss on the edited items'
    /// margins, sign flipped so a step along it helps. Also returns those margins.
    pub fn fix_gradient(&self) -> Result<(Weights, Vec<f32>), TrainError> {
        let pull = |margin: f32| 1.0 / (1.0 + margin.exp());
        margin_gradient(
            &self.engine,
            &self.tuned_items(),
            &pull,
            self.loops,
            self.pad,
        )
    }

    /// The gradient of the edited items' plain mean margin.
    pub fn plain_gradient(&self) -> Result<Weights, TrainError> {
        let (gradient, _) = margin_gradient(
            &self.engine,
            &self.tuned_items(),
            &|_| 1.0,
            self.loops,
            self.pad,
        )?;
        Ok(gradient)
    }

    /// The gradient that helps a sample of the other groups' items, by the same logistic
    /// objective. A step against it breaks other answers.
    pub fn other_gradient(&self, count: usize) -> Result<Weights, TrainError> {
        let pull = |margin: f32| 1.0 / (1.0 + margin.exp());
        let (gradient, _) = margin_gradient(
            &self.engine,
            &self.other_sample(count),
            &pull,
            self.loops,
            self.pad,
        )?;
        Ok(gradient)
    }

    /// The gradient of the mean log-probability per token of held-out text. A step against
    /// it raises the held-out loss.
    pub fn text_gradient(&self, count: usize, tokens: usize) -> Result<Weights, TrainError> {
        let rows = self.keep_text(count, tokens);
        if rows.is_empty() {
            return Ok(zeros_like(&self.current));
        }
        let targets: usize = rows
            .iter()
            .map(|row| row.tokens.len().saturating_sub(1))
            .sum();
        let batch = SftBatch::from_rows(&rows, self.pad, PAD_MULTIPLE);
        let coeffs = vec![1.0 / targets.max(1) as f32; rows.len()];
        let (_, gradient) = self.engine.logprob_gradients(&batch, &coeffs, self.loops)?;
        Ok(gradient)
    }

    /// A diagonal Fisher estimate at the current weights: the mean squared gradient over
    /// single "keep" samples, here `items` other-group margins and `texts` held-out text
    /// chunks. A large entry marks a weight those samples are sensitive to.
    pub fn keep_fisher(
        &self,
        items: usize,
        texts: usize,
        tokens: usize,
    ) -> Result<Weights, TrainError> {
        let mut fisher = zeros_like(&self.current);
        let mut count = 0usize;
        let mut add = |gradient: &[NamedTensor]| {
            for (into, from) in fisher.iter_mut().zip(gradient) {
                for (x, y) in into.values.iter_mut().zip(&from.values) {
                    *x += y * y;
                }
            }
            count += 1;
        };
        for contrast in self.other_sample(items) {
            let (gradient, _) =
                margin_gradient(&self.engine, &[contrast], &|_| 1.0, self.loops, self.pad)?;
            add(&gradient);
        }
        for row in self.keep_text(texts, tokens) {
            let scale = 1.0 / row.tokens.len().saturating_sub(1).max(1) as f32;
            let batch = SftBatch::from_rows(&[row], self.pad, PAD_MULTIPLE);
            let (_, gradient) = self
                .engine
                .logprob_gradients(&batch, &[scale], self.loops)?;
            add(&gradient);
        }
        let scale = 1.0 / count.max(1) as f32;
        for tensor in &mut fisher {
            tensor.values.iter_mut().for_each(|value| *value *= scale);
        }
        Ok(fisher)
    }

    /// Zero the entries of `gradient` that `scope` may not change.
    pub fn mask(&self, scope: EditScope, gradient: &mut [NamedTensor]) {
        scope.mask(gradient, self.last_core, self.loops, self.seed);
    }

    /// Indices of the tensors `scope` may change.
    pub fn in_scope(&self, scope: EditScope) -> Vec<usize> {
        (0..self.current.len())
            .filter(|index| scope.covers(&self.current[*index], self.last_core, self.loops))
            .collect()
    }

    /// The current weights moved along `direction` by this workbench's step: `step` of the
    /// weight matrices' norm, or less when `target_gain` is set and the gradient predicts
    /// the gain is reached sooner.
    pub fn stepped(&self, direction: &[NamedTensor]) -> Result<Weights, TrainError> {
        let size = norm(direction);
        if size <= 0.0 || !size.is_finite() {
            return Err(TrainError::new(
                "the update direction is empty or not finite",
            ));
        }
        let largest = self.step * self.matrix_norm / size;
        let slope = self
            .plain
            .as_ref()
            .map_or(0.0, |plain| dot(plain, direction));
        let scale = if self.target_gain > 0.0 && slope > 0.0 {
            (self.target_gain / slope).min(largest)
        } else {
            largest
        };
        Ok(stepped(&self.current, direction, scale as f32))
    }

    /// The edited items' margins under each weight list, without changing the current
    /// weights. Lists are scored in parallel when the workbench has a pool.
    pub fn tuned_margins_of(&mut self, lists: Vec<Weights>) -> Result<Vec<Vec<f32>>, TrainError> {
        if let Some(pool) = &self.pool {
            return pool.score(lists);
        }
        let items: Vec<Contrast> = self
            .tuned
            .iter()
            .map(|index| self.contrasts[*index].clone())
            .collect();
        let mut out = Vec::with_capacity(lists.len());
        for list in &lists {
            self.engine.import_weights(list)?;
            out.push(margins(&self.engine, &items, self.loops, self.pad)?);
        }
        self.engine.import_weights(&self.current)?;
        Ok(out)
    }

    /// The edit objective (see `logistic_fitness`) of each weight list.
    pub fn fitness_of(&mut self, lists: Vec<Weights>) -> Result<Vec<f64>, TrainError> {
        Ok(self
            .tuned_margins_of(lists)?
            .iter()
            .map(|margins| logistic_fitness(margins))
            .collect())
    }

    /// The edited items' mean margin at the current weights.
    pub fn tuned_mean_margin(&self) -> Result<f64, TrainError> {
        let items: Vec<Contrast> = self
            .tuned
            .iter()
            .map(|index| self.contrasts[*index].clone())
            .collect();
        Ok(mean(&margins(&self.engine, &items, self.loops, self.pad)?))
    }

    /// Everything a round is judged by, at the current weights.
    pub fn measure(&self, round: usize, gains: (f64, f64)) -> Result<TuneRound, TrainError> {
        let (all, correct) = answer_scores(&self.engine, &self.contrasts, self.loops, self.pad)?;
        let subset =
            |indices: &[usize]| -> Vec<f32> { indices.iter().map(|index| all[*index]).collect() };
        let correct_mean = |indices: &[usize]| -> f64 {
            mean(
                &indices
                    .iter()
                    .map(|index| correct[*index])
                    .collect::<Vec<f32>>(),
            )
        };
        let (changed, relative_change) = edit_size(&self.base, &self.current);
        let moved = routing_change(
            &self.base_routes,
            &routes(&self.engine, &self.contrasts, self.loops, self.pad),
            self.layers,
        );
        Ok(TuneRound {
            round,
            tuned: accuracy(&subset(&self.tuned)),
            held_out: accuracy(&subset(&self.held_out)),
            other: accuracy(&subset(&self.other)),
            val_loss: self.probe.val_loss(&self.engine)?,
            relative_change,
            changed,
            rerouted: moved.0,
            rerouted_slots: moved.1,
            predicted_gain: gains.0,
            measured_gain: gains.1,
            gradient_cosine: None,
            tuned_logprob: correct_mean(&self.tuned),
            held_out_logprob: correct_mean(&self.held_out),
        })
    }

    /// How far sampling at the current weights has moved from the unedited model.
    pub fn drift(&self) -> Result<SamplingDrift, TrainError> {
        self.probe.drift(&self.engine)
    }
}

/// Worker threads that score weight lists on the edited items. Each owns an engine loaded
/// from the checkpoint, so no engine crosses a thread.
struct Pool {
    jobs: Option<Sender<(usize, Weights)>>,
    results: Receiver<(usize, Result<Vec<f32>, String>)>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    fn start(
        threads: usize,
        checkpoint: PathBuf,
        device: String,
        items: Vec<Contrast>,
        loops: usize,
        pad: u16,
    ) -> Self {
        let (jobs, queue) = channel::<(usize, Weights)>();
        let queue = Arc::new(Mutex::new(queue));
        let (done, results) = channel();
        let workers = (0..threads)
            .map(|_| {
                let (queue, done) = (Arc::clone(&queue), done.clone());
                let (checkpoint, device, items) =
                    (checkpoint.clone(), device.clone(), items.clone());
                std::thread::spawn(move || {
                    let mut engine =
                        load_inference(&checkpoint, &device).map_err(|error| error.to_string());
                    loop {
                        let job = queue.lock().expect("job queue").recv();
                        let Ok((id, weights)) = job else {
                            break;
                        };
                        let result = match &mut engine {
                            Err(error) => Err(error.clone()),
                            Ok(engine) => engine.import_weights(&weights).and_then(|()| {
                                margins(engine, &items, loops, pad)
                                    .map_err(|error| error.to_string())
                            }),
                        };
                        if done.send((id, result)).is_err() {
                            break;
                        }
                    }
                })
            })
            .collect();
        Self {
            jobs: Some(jobs),
            results,
            workers,
        }
    }

    fn score(&self, lists: Vec<Weights>) -> Result<Vec<Vec<f32>>, TrainError> {
        let count = lists.len();
        let jobs = self.jobs.as_ref().expect("pool is running");
        for job in lists.into_iter().enumerate() {
            jobs.send(job)
                .map_err(|_| TrainError::new("the scoring pool stopped"))?;
        }
        let mut out: Vec<Option<Vec<f32>>> = vec![None; count];
        for _ in 0..count {
            let (id, result) = self
                .results
                .recv()
                .map_err(|_| TrainError::new("the scoring pool stopped"))?;
            out[id] = Some(result.map_err(TrainError::new)?);
        }
        Ok(out
            .into_iter()
            .map(|margins| margins.expect("every job answered"))
            .collect())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Closing the job channel ends every worker's loop.
        self.jobs.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
