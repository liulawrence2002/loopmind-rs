//! `loopmind-lab`: run editing algorithms and gradient-free training modes on a checkpoint.
//!
//! Run it from the repository root, so the default paths resolve.

use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, Parser, Subcommand, ValueEnum};
use loopmind_lab::algorithm::{build, report, report_markdown, run, Algorithm, Knobs, CATALOG};
use loopmind_lab::guided::{guided, guided_markdown, GuidedOptions};
use loopmind_lab::task_vector;
use loopmind_lab::tensors::{add_scaled, Weights};
use loopmind_lab::workbench::{BenchOptions, Workbench};
use loopmind_model::NamedTensor;
use loopmind_tokenizer::LoopTokenizer;
use loopmind_train::study::{EditScope, TuneRound, TuneRun};
use loopmind_train::{load_inference, write_study, PerturbOptions, StudyOptions, TrainError};

#[derive(Parser)]
#[command(
    name = "loopmind-lab",
    about = "Editing algorithms and gradient-free training modes for LoopMind checkpoints."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List the algorithms.
    List,
    /// Run one or more algorithms from the unedited weights and compare them.
    Run {
        #[command(flatten)]
        bench: BenchArgs,
        /// Algorithm names, from `list`. Each starts from the unedited weights.
        #[arg(long, value_delimiter = ',', required = true)]
        algorithm: Vec<String>,
        #[arg(long, default_value_t = 6)]
        rounds: usize,
        #[command(flatten)]
        knobs: KnobArgs,
        /// Save each algorithm's final edit (edited minus unedited weights) in this
        /// directory as `<algorithm>.delta`, for `apply-delta`.
        #[arg(long)]
        save_delta: Option<PathBuf>,
    },
    /// Apply saved edits, scaled and summed, to the unedited weights and measure the result.
    ApplyDelta {
        #[command(flatten)]
        bench: BenchArgs,
        /// Files written by `run --save-delta`.
        #[arg(long, value_delimiter = ',', required = true)]
        deltas: Vec<PathBuf>,
        /// One multiplier per file. 1 applies the edit, -1 its opposite, 0.5 half of it.
        #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
        alphas: Vec<f32>,
    },
    /// Steer sampling with a positive and a negative prefix, without changing any weight.
    Guided {
        /// Checkpoint directory, or a run directory whose latest.json names one.
        #[arg(long)]
        checkpoint: PathBuf,
        /// Where to write the JSON report. A Markdown copy goes next to it.
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        positive: String,
        #[arg(long)]
        negative: String,
        /// Guidance strength. 0 is ordinary sampling.
        #[arg(long, default_value_t = 1.5, allow_hyphen_values = true)]
        alpha: f32,
        #[arg(long, default_value_t = 4)]
        loops: usize,
        #[arg(long, default_value_t = 32)]
        new_tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        /// Continuations to sample.
        #[arg(long, default_value_t = 4)]
        seeds: usize,
        #[arg(long, default_value = "tokenizer/tokenizer.json")]
        tokenizer: PathBuf,
        /// `cpu`, `cuda`, or `wgpu`.
        #[arg(long, default_value = "cpu")]
        device: String,
    },
}

/// The checkpoint and test items, as for `loopmind study-tune`.
#[derive(Args, Clone)]
struct BenchArgs {
    /// Checkpoint directory, or a run directory whose latest.json names one.
    #[arg(long)]
    checkpoint: PathBuf,
    /// Where to write the JSON report. A Markdown copy goes next to it.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "data/bench")]
    bench_dir: PathBuf,
    /// Benchmark tasks whose items are the answers studied.
    #[arg(long, value_delimiter = ',', default_value = "blimp")]
    tasks: Vec<String>,
    /// Items per task, spread across its groups. 0 takes all.
    #[arg(long, default_value_t = 1340)]
    limit: usize,
    /// The loop count the model runs at.
    #[arg(long, default_value_t = 4)]
    loops: usize,
    /// A prepared pretrain directory, for held-out loss and prompts.
    #[arg(long, default_value = "data/prepared-mix50m/pretrain")]
    data_dir: PathBuf,
    #[arg(long, default_value = "tokenizer/tokenizer.json")]
    tokenizer: PathBuf,
    /// `cpu`, `cuda`, or `wgpu`.
    #[arg(long, default_value = "cpu")]
    device: String,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Groups whose name contains one of these are edited (BLiMP groups are
    /// `blimp/<paradigm>`).
    #[arg(long, value_delimiter = ',', default_value = "agreement")]
    targets: Vec<String>,
    /// Each round's change, as a fraction of the weight matrices' norm.
    #[arg(long, default_value_t = 0.001)]
    step: f64,
    /// Above 0: each round takes the step predicted to raise the edited items' mean
    /// margin by this much, capped by --step.
    #[arg(long, default_value_t = 0.0)]
    target_gain: f64,
    /// Engines that score population members in parallel, for the gradient-free
    /// algorithms. Each loads its own copy of the checkpoint.
    #[arg(long, default_value_t = 4)]
    threads: usize,
}

impl BenchArgs {
    fn options(&self) -> BenchOptions {
        BenchOptions {
            probe: PerturbOptions {
                study: StudyOptions {
                    checkpoint: self.checkpoint.clone(),
                    bench_dir: self.bench_dir.clone(),
                    tasks: self.tasks.clone(),
                    limit: self.limit,
                    loops: self.loops,
                    device: self.device.clone(),
                    tokenizer: self.tokenizer.clone(),
                    data_dir: self.data_dir.clone(),
                    seed: self.seed,
                },
                prompts: 12,
                seeds_per_prompt: 3,
                prompt_tokens: 24,
                new_tokens: 24,
                temperature: 0.8,
                val_sequences: 8,
            },
            targets: self.targets.clone(),
            step: self.step,
            target_gain: self.target_gain,
            threads: self.threads.max(1),
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum ScopeArg {
    /// Every weight matrix.
    All,
    /// The 1% of weights with the largest gradient.
    TopGradient,
    /// A random 1% of weights.
    Random,
    /// Only weights after the last routing decision.
    AfterRouting,
    /// Only the routers.
    Routers,
}

/// Settings for the algorithms. Each algorithm reads the ones that apply to it.
#[derive(Args, Clone)]
struct KnobArgs {
    /// Which weights may change.
    #[arg(long, value_enum, default_value_t = ScopeArg::AfterRouting)]
    scope: ScopeArg,
    /// anchored: how hard weights are pulled back toward their unedited values.
    #[arg(long, default_value_t = 0.5)]
    anchor_strength: f64,
    /// anchored, projected: other-group items in the keep set.
    #[arg(long, default_value_t = 32)]
    keep_items: usize,
    /// anchored, projected: held-out text chunks in the keep set.
    #[arg(long, default_value_t = 8)]
    keep_texts: usize,
    /// projected: resolve conflicts tensor by tensor.
    #[arg(long)]
    per_tensor: bool,
    /// low-rank: the rank each matrix's update is cut to.
    #[arg(long, default_value_t = 4)]
    rank: usize,
    /// quantized: bits per weight.
    #[arg(long, default_value_t = 8)]
    bits: u32,
    /// quantized: the algorithm that proposes each step.
    #[arg(long, default_value = "gradient")]
    inner: String,
    /// evolution, zeroth-order, hybrid: mirrored pairs per round.
    #[arg(long, default_value_t = 16)]
    pairs: usize,
    /// evolution, zeroth-order, hybrid: noise size relative to each matrix's typical weight.
    #[arg(long, default_value_t = 0.02)]
    sigma: f64,
    /// evolution, hybrid: rank of each random change.
    #[arg(long, default_value_t = 1)]
    noise_rank: usize,
    /// hybrid: the routers' step, as a fraction of the router weights' norm.
    #[arg(long, default_value_t = 0.005)]
    router_step: f64,
}

impl KnobArgs {
    fn knobs(&self) -> Knobs {
        Knobs {
            scope: match self.scope {
                ScopeArg::All => EditScope::Dense,
                ScopeArg::TopGradient => EditScope::TopGradient,
                ScopeArg::Random => EditScope::Random,
                ScopeArg::AfterRouting => EditScope::AfterRouting,
                ScopeArg::Routers => EditScope::Routers,
            },
            anchor_strength: self.anchor_strength,
            keep_items: self.keep_items,
            keep_texts: self.keep_texts,
            per_tensor: self.per_tensor,
            rank: self.rank,
            bits: self.bits,
            inner: self.inner.clone(),
            pairs: self.pairs,
            sigma: self.sigma,
            noise_rank: self.noise_rank,
            router_step: self.router_step,
        }
    }
}

/// An "algorithm" whose one step is the unedited weights plus saved edits.
struct SavedEdit {
    total: Weights,
    label: String,
}

impl Algorithm for SavedEdit {
    fn name(&self) -> String {
        "task-vector".into()
    }

    fn label(&self) -> String {
        self.label.clone()
    }

    fn scope(&self) -> EditScope {
        EditScope::Dense
    }

    fn step(
        &mut self,
        bench: &mut Workbench,
        _round: usize,
    ) -> Result<Vec<NamedTensor>, TrainError> {
        Ok(task_vector::applied(bench.base(), &self.total))
    }
}

fn finish(
    bench: &Workbench,
    base: TuneRound,
    runs: Vec<TuneRun>,
    targets: &[String],
    out: &Path,
    started: Instant,
) -> Result<(), TrainError> {
    let mut full = report(bench, base, runs, started.elapsed().as_secs_f64());
    full.targets = targets.to_vec();
    write_study(&full, &report_markdown(&full), out)?;
    println!(
        "{} run(s) in {:.0}s; report {}",
        full.runs.len(),
        full.seconds,
        out.display()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    match Cli::parse().command {
        Command::List => {
            for (name, what) in CATALOG {
                println!("{name:14} {what}");
            }
        }
        Command::Run {
            bench: args,
            algorithm,
            rounds,
            knobs,
            save_delta,
        } => {
            let knobs = knobs.knobs();
            // Fail on a misspelt name before loading anything.
            let mut algorithms = algorithm
                .iter()
                .map(|name| build(name, &knobs))
                .collect::<Result<Vec<_>, _>>()?;
            let mut bench = Workbench::open(&args.options())?;
            let base = bench.measure(0, (0.0, 0.0))?;
            println!(
                "lab base: tuned {:.3}, held-out {:.3}, other {:.3}, val loss {:.4}",
                base.tuned, base.held_out, base.other, base.val_loss
            );
            let mut runs = Vec::new();
            for algorithm in &mut algorithms {
                runs.push(run(&mut bench, algorithm.as_mut(), rounds)?);
                if let Some(dir) = &save_delta {
                    let path = dir.join(format!("{}.delta", algorithm.name()));
                    task_vector::save(
                        &task_vector::task_vector(bench.current(), bench.base()),
                        &path,
                    )?;
                    println!("saved {}", path.display());
                }
            }
            finish(&bench, base, runs, &args.targets, &args.out, started)?;
        }
        Command::ApplyDelta {
            bench: args,
            deltas,
            alphas,
        } => {
            if !alphas.is_empty() && alphas.len() != deltas.len() {
                return Err("give one --alphas value per --deltas file, or none".into());
            }
            let mut bench = Workbench::open(&args.options())?;
            let base = bench.measure(0, (0.0, 0.0))?;
            let mut total = loopmind_lab::tensors::zeros_like(bench.base());
            let mut parts = Vec::new();
            for (index, path) in deltas.iter().enumerate() {
                let alpha = alphas.get(index).copied().unwrap_or(1.0);
                let delta = task_vector::load(path)?;
                if delta.len() != total.len()
                    || delta
                        .iter()
                        .zip(&total)
                        .any(|(a, b)| a.name != b.name || a.shape != b.shape)
                {
                    return Err(format!(
                        "{} does not match this checkpoint's weights",
                        path.display()
                    )
                    .into());
                }
                add_scaled(&mut total, &delta, alpha);
                let name = path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("delta");
                parts.push(format!("{alpha:+} x {name}"));
            }
            let mut edit = SavedEdit {
                total,
                label: format!("saved edits: {}", parts.join(" ")),
            };
            let result = run(&mut bench, &mut edit, 1)?;
            finish(
                &bench,
                base,
                vec![result],
                &args.targets,
                &args.out,
                started,
            )?;
        }
        Command::Guided {
            checkpoint,
            out,
            prompt,
            positive,
            negative,
            alpha,
            loops,
            new_tokens,
            temperature,
            seeds,
            tokenizer,
            device,
        } => {
            let tokenizer = LoopTokenizer::from_file(&tokenizer)?;
            let engine = load_inference(&checkpoint, &device)?;
            let result = guided(
                &engine,
                &tokenizer,
                &GuidedOptions {
                    prompt,
                    positive,
                    negative,
                    alpha,
                    loops,
                    new_tokens,
                    temperature,
                    seeds,
                },
            )?;
            write_study(&result, &guided_markdown(&result), &out)?;
            println!(
                "guidance changed {:.1}% of sampled tokens; report {}",
                100.0 * result.changed,
                out.display()
            );
        }
    }
    Ok(())
}
