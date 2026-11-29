//! The `Algorithm` trait, the runner that applies one for some rounds, and the registry of
//! algorithms the command line knows.
//!
//! To add an algorithm: write a struct, implement [`Algorithm`] for it (one method does the
//! work: given the workbench, return the new weights), and add a line to [`build`] and to
//! [`CATALOG`].

use std::time::Instant;

use loopmind_model::NamedTensor;
use loopmind_train::study::{dot, EditScope, TuneRound, TuneRun};
use loopmind_train::{TrainError, TuneReport};

use crate::edits::{Anchored, Gradient, LowRank, Projected, Quantized};
use crate::gradient_free::{Hybrid, Mirrored, Noise};
use crate::tensors::difference;
use crate::workbench::Workbench;

/// One way of changing the weights to fix wrong answers.
pub trait Algorithm {
    /// The name in the registry.
    fn name(&self) -> String;

    /// The name with its settings, for the report.
    fn label(&self) -> String {
        self.name()
    }

    /// The weights this algorithm may change.
    fn scope(&self) -> EditScope;

    /// One round. The workbench's engine holds `bench.current()`; return the full weight
    /// list to replace it. The runner loads and measures the result.
    fn step(&mut self, bench: &mut Workbench, round: usize)
        -> Result<Vec<NamedTensor>, TrainError>;
}

/// Settings every algorithm can read. Each uses the ones that apply to it.
#[derive(Debug, Clone)]
pub struct Knobs {
    pub scope: EditScope,
    /// `anchored`: how hard weights are pulled back toward their unedited values.
    pub anchor_strength: f64,
    /// `anchored` and `projected`: other-group items and held-out text chunks in the keep set.
    pub keep_items: usize,
    pub keep_texts: usize,
    /// `projected`: resolve conflicts tensor by tensor instead of once for the whole model.
    pub per_tensor: bool,
    /// `low-rank`: the rank each matrix's update is cut to.
    pub rank: usize,
    /// `quantized`: bits per weight, and the algorithm that proposes each step.
    pub bits: u32,
    pub inner: String,
    /// `evolution`, `zeroth-order`, `hybrid`: mirrored pairs per round, and the noise size
    /// as a fraction of each matrix's typical weight.
    pub pairs: usize,
    pub sigma: f64,
    /// `evolution`: rank of each perturbation.
    pub noise_rank: usize,
    /// `hybrid`: the routers' step, as a fraction of the router weights' norm.
    pub router_step: f64,
}

impl Default for Knobs {
    fn default() -> Self {
        Self {
            scope: EditScope::AfterRouting,
            anchor_strength: 0.5,
            keep_items: 32,
            keep_texts: 8,
            per_tensor: false,
            rank: 4,
            bits: 8,
            inner: "gradient".into(),
            pairs: 16,
            sigma: 0.02,
            noise_rank: 1,
            router_step: 0.005,
        }
    }
}

/// Every algorithm by name, with one line on what it does.
pub const CATALOG: &[(&str, &str)] = &[
    ("gradient", "Step along the gradient that fixes wrong answers, within a scope. The baseline."),
    ("anchored", "Gradient step, minus a pull back toward the unedited weights that is strongest where a keep set is sensitive (EWC-style)."),
    ("projected", "Gradient step with the part that conflicts with a keep set's gradient removed (gradient surgery)."),
    ("low-rank", "Gradient step with each matrix's update cut to a few rank-1 directions (a LoRA-shaped edit)."),
    ("quantized", "Any other step, then the weights snapped back onto an n-bit grid."),
    ("evolution", "No gradient: mirrored low-rank random changes scored forward-only (after EGGROLL)."),
    ("zeroth-order", "No gradient: mirrored full-rank random changes scored forward-only (SPSA / MeZO style)."),
    ("hybrid", "Gradient step after the last router, plus an evolution step on the routers."),
];

/// The algorithm called `name`.
pub fn build(name: &str, knobs: &Knobs) -> Result<Box<dyn Algorithm>, TrainError> {
    Ok(match name {
        "gradient" => Box::new(Gradient { scope: knobs.scope }),
        "anchored" => Box::new(Anchored::new(knobs)),
        "projected" => Box::new(Projected::new(knobs)),
        "low-rank" => Box::new(LowRank {
            scope: knobs.scope,
            rank: knobs.rank,
            iterations: 8,
        }),
        "quantized" => {
            if knobs.inner == "quantized" {
                return Err(TrainError::new("quantized cannot wrap itself"));
            }
            Box::new(Quantized::new(
                build(&knobs.inner, knobs)?,
                knobs.bits,
                true,
            ))
        }
        "evolution" => Box::new(Mirrored {
            scope: knobs.scope,
            noise: Noise::LowRank(knobs.noise_rank),
            pairs: knobs.pairs,
            sigma: knobs.sigma,
        }),
        "zeroth-order" => Box::new(Mirrored {
            scope: knobs.scope,
            noise: Noise::Full,
            pairs: knobs.pairs,
            sigma: knobs.sigma,
        }),
        "hybrid" => Box::new(Hybrid {
            pairs: knobs.pairs,
            sigma: knobs.sigma,
            noise_rank: knobs.noise_rank,
            router_step: knobs.router_step,
        }),
        other => {
            let known: Vec<&str> = CATALOG.iter().map(|(name, _)| *name).collect();
            return Err(TrainError::new(format!(
                "no algorithm called {other}; known: {}",
                known.join(", ")
            )));
        }
    })
}

/// Apply `algorithm` for `rounds` rounds from the unedited weights, measuring after each.
///
/// The predicted gain of a round is `plain · (new - current)`, where `plain` is the
/// gradient of the edited items' mean margin: what a first-order view says the step will
/// do, whatever produced the step. The measured gain is what it did.
pub fn run(
    bench: &mut Workbench,
    algorithm: &mut dyn Algorithm,
    rounds: usize,
) -> Result<TuneRun, TrainError> {
    let started = Instant::now();
    bench.reset()?;
    let mut results = Vec::new();
    for round in 1..=rounds {
        let before = bench.tuned_mean_margin()?;
        let plain = bench.plain_gradient()?;
        bench.plain = Some(plain);
        let next = algorithm.step(bench, round)?;
        let predicted = dot(
            bench.plain.as_ref().expect("set above"),
            &difference(&next, bench.current()),
        );
        bench.set_weights(next)?;
        let measured = bench.tuned_mean_margin()? - before;
        let result = bench.measure(round, (predicted, measured))?;
        println!(
            "lab {} round {round}: tuned {:.3}, held-out {:.3}, other {:.3}, val loss {:.4}, routing changed {:.3}, gain {:+.3} predicted {:+.3}, {:.0}s",
            algorithm.label(),
            result.tuned,
            result.held_out,
            result.other,
            result.val_loss,
            result.rerouted_slots,
            measured,
            predicted,
            started.elapsed().as_secs_f64()
        );
        results.push(result);
    }
    bench.plain = None;
    Ok(TuneRun {
        scope: algorithm.scope(),
        method: algorithm.name(),
        label: algorithm.label(),
        rounds: results,
        drift: bench.drift()?,
    })
}

/// The report for a set of runs, in the weight study's `study-tune` format so the two can
/// be read side by side.
pub fn report(bench: &Workbench, base: TuneRound, runs: Vec<TuneRun>, seconds: f64) -> TuneReport {
    TuneReport {
        checkpoint: bench.checkpoint.display().to_string(),
        loops: bench.loops,
        targets: Vec::new(),
        tuned_items: bench.tuned.len(),
        held_out_items: bench.held_out.len(),
        other_items: bench.other.len(),
        step: bench.step,
        target_gain: bench.target_gain,
        es: None,
        base,
        runs,
        seconds,
    }
}

/// `tune_markdown`'s tables, followed by what each algorithm in the report is.
pub fn report_markdown(report: &TuneReport) -> String {
    let mut out = loopmind_train::tune_markdown(report);
    out.push_str("\n## Algorithms\n\n| Name | What it does |\n| --- | --- |\n");
    let mut seen = Vec::new();
    for run in &report.runs {
        if seen.contains(&run.method) {
            continue;
        }
        seen.push(run.method.clone());
        let what = CATALOG
            .iter()
            .find(|(name, _)| *name == run.method)
            .map_or("See supplementary/lab.", |(_, what)| *what);
        out.push_str(&format!("| {} | {what} |\n", run.method));
    }
    out
}
