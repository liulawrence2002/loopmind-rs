//! SFT driver: finetune a pretrain checkpoint on masked chat rows.
//!
//! Each row runs alone with its own sampled loop count, like a pretrain sequence.
//! A step is the token-mean next-token loss over every supervised target in its
//! `rows_per_step` rows (assistant content, its `<|im_end|>`, and the final
//! `<|eos|>`), plus the load-balancing term averaged over rows. With
//! `loss_weighting = "row"` the step is instead the mean over rows of each row's own
//! token-mean loss, so a short answer weighs as much as a long one. Checkpoints use the
//! pretrain layout, so `--resume`, `sample`, and `chat` read them the same way.

use std::collections::BTreeMap;
use std::fs;
use std::time::Instant;

use loopmind_data::{read_sft_eval, EpochCursor, SftBatch, SftEvalRow, SftLoader};
use loopmind_model::{EngineDevice, GenerateOptions, Precision, PretrainEngine};
use loopmind_tokenizer::{LoopTokenizer, EOS, IM_END, PAD};
use serde::Serialize;

use crate::config::{LossWeighting, SftConfig};
use crate::run::{
    add_slots, append_log, checkpoint_dir, checkpoint_model, loop_hist, mean, optim_settings,
    read_latest, resolve_checkpoint, save_checkpoint, scale_slots, RUN_LOCK,
};
use crate::schedule::learning_rate;
use crate::{RunOverrides, RunSummary, TrainError};

#[derive(Debug, Clone, Serialize)]
struct SftLogRow {
    step: u64,
    epoch: u64,
    /// Token-mean NLL over the step's supervised targets, under either
    /// `loss_weighting`, so runs compare.
    loss: f32,
    /// Mean over rows of each row's token-mean NLL: what `loss_weighting = "row"`
    /// trains on. Logged only in that mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    row_loss: Option<f32>,
    aux: f32,
    lr: f64,
    grad_norm: f32,
    rows: usize,
    targets: u64,
    /// Padded tokens fed to the model.
    tokens: u64,
    tokens_per_sec: f64,
    mfu: f64,
    tokens_seen: u64,
    mean_loops: f64,
    loop_counts: BTreeMap<String, u64>,
    expert_slots: Vec<Vec<f32>>,
    val_loss: BTreeMap<String, f32>,
    precision: String,
    device: String,
}

pub fn sft(config: &SftConfig, overrides: &RunOverrides) -> Result<RunSummary, TrainError> {
    let _run = RUN_LOCK.lock().expect("train lock");
    let device_name = overrides
        .device
        .clone()
        .unwrap_or_else(|| config.device.clone());
    let kind = EngineDevice::parse(&device_name)?;
    let max_steps = overrides.max_steps.unwrap_or(config.max_steps);
    let tokenizer = LoopTokenizer::from_file(&config.tokenizer)
        .map_err(|error| TrainError::new(error.to_string()))?;
    let special = |name: &str| -> Result<u32, TrainError> {
        tokenizer
            .token_id(name)
            .ok_or_else(|| TrainError::new(format!("tokenizer has no {name}")))
    };
    let pad_id =
        u16::try_from(special(PAD)?).map_err(|_| TrainError::new("pad id does not fit u16"))?;
    let stop = [special(IM_END)?, special(EOS)?];
    let mut loader = SftLoader::from_dir(&config.data_dir.join("train"), pad_id, config.seed)?;
    let eval_path = config.data_dir.join("eval.jsonl");
    let val_rows: Vec<SftBatch> = read_sft_eval(&eval_path, config.log.val_rows)?
        .iter()
        .map(|row| SftBatch::from_row(&row.row(), pad_id, config.pad_multiple))
        .collect();
    let rows_per_step = config.batch.rows_per_step;
    let steps_per_epoch = (loader.len() as u64).div_ceil(rows_per_step as u64).max(1);
    let settings = optim_settings(&config.optim);
    fs::create_dir_all(&config.run_dir)?;
    let (mut engine, model_config, mut cursor, mut step, mut tokens_seen, schedule_steps) =
        if overrides.resume {
            let meta = read_latest(&config.run_dir)?;
            let dir = checkpoint_dir(&config.run_dir, meta.step);
            let (_, model_config) = checkpoint_model(&dir)?;
            let engine = PretrainEngine::load(
                &model_config,
                config.seed,
                kind,
                settings,
                &dir.join("model.bpk"),
                &dir.join("optim.bpk"),
                meta.rng_state,
                meta.precision.clone(),
            )?;
            (
                engine,
                model_config,
                meta.cursor,
                meta.step,
                meta.tokens_seen,
                meta.schedule_steps,
            )
        } else {
            let init = resolve_checkpoint(&config.init)?;
            let (_, model_config) = checkpoint_model(&init)?;
            let engine = PretrainEngine::from_weights(
                &model_config,
                config.seed,
                kind,
                settings,
                &init.join("model.bpk"),
                Precision::parse(&config.precision)?,
            )?;
            println!("sft init {}", init.display());
            (
                engine,
                model_config,
                EpochCursor::new(config.seed),
                0,
                0,
                if config.total_steps > 0 {
                    config.total_steps
                } else {
                    steps_per_epoch.saturating_mul(config.epochs).max(1)
                },
            )
        };
    println!(
        "sft device {} precision {} rows {} val rows {} rows/step {} schedule {schedule_steps} steps",
        engine.device_name(),
        engine.precision(),
        loader.len(),
        val_rows.len(),
        rows_per_step,
    );
    if config.loss_weighting == LossWeighting::Row {
        println!("sft loss weighting: row (each row's mean loss, averaged over the step's rows)");
    }
    let mut last_loss = 0.0f32;
    let stop_at = if config.total_steps > 0 {
        config.total_steps
    } else {
        u64::MAX
    };
    while cursor.epoch < config.epochs && (max_steps == 0 || step < max_steps) && step < stop_at {
        let started = Instant::now();
        let mut rows = Vec::with_capacity(rows_per_step);
        while rows.len() < rows_per_step && cursor.epoch < config.epochs {
            rows.push(loader.next_row(&mut cursor, config.pad_multiple)?);
        }
        if rows.is_empty() {
            break;
        }
        let row_targets: Vec<u64> = rows.iter().map(SftBatch::supervised_targets).collect();
        let targets: u64 = row_targets.iter().sum();
        let token_scales = token_scales(config.loss_weighting, &row_targets);
        let aux_scale = 1.0 / rows.len() as f32;
        let mut nll_sum = 0.0f64;
        let mut row_means = 0.0f64;
        let mut auxes = Vec::with_capacity(rows.len());
        let mut loops = Vec::with_capacity(rows.len());
        let mut slots: Vec<Vec<f32>> = Vec::new();
        let mut step_tokens = 0u64;
        for ((row, token_scale), row_targets) in rows.iter().zip(&token_scales).zip(&row_targets) {
            let stats = engine.accumulate_sft(row, *token_scale, aux_scale)?;
            nll_sum += f64::from(stats.nll_sum);
            row_means += f64::from(stats.nll_sum) / (*row_targets).max(1) as f64;
            auxes.push(stats.aux);
            loops.extend(stats.loops);
            if slots.is_empty() {
                slots = stats.expert_slots;
            } else {
                add_slots(&mut slots, &stats.expert_slots);
            }
            step_tokens += stats.tokens;
        }
        scale_slots(&mut slots, 1.0 / rows.len() as f32);
        let lr = learning_rate(
            step,
            config.optim.warmup_steps,
            schedule_steps,
            config.optim.learning_rate,
            config.optim.min_learning_rate,
        );
        let applied = engine.apply_summed(lr)?;
        step += 1;
        tokens_seen += step_tokens;
        let elapsed = started.elapsed().as_secs_f64().max(1.0e-9);
        let loss = (nll_sum / targets.max(1) as f64) as f32;
        last_loss = loss;
        let row_loss = match config.loss_weighting {
            LossWeighting::Token => None,
            LossWeighting::Row => Some((row_means / rows.len() as f64) as f32),
        };
        let mean_loops = if loops.is_empty() {
            0.0
        } else {
            loops.iter().sum::<usize>() as f64 / loops.len() as f64
        };
        let flops = model_config.train_flops_per_token(mean_loops.max(1.0))?;
        let mfu = (flops * step_tokens as f64) / elapsed / (config.peak_tflops * 1.0e12);
        if config.checkpoint.every > 0 && step.is_multiple_of(config.checkpoint.every) {
            save_checkpoint(
                &config.run_dir,
                config.checkpoint.keep,
                &engine,
                &model_config,
                &cursor,
                step,
                tokens_seen,
                schedule_steps,
            )?;
        }
        let mut val_loss = BTreeMap::new();
        if config.log.val_every > 0 && step.is_multiple_of(config.log.val_every) {
            val_loss = validate(&engine, &val_rows, &config.val_loops)?;
        }
        let row = SftLogRow {
            step,
            epoch: cursor.epoch,
            loss,
            row_loss,
            aux: mean(&auxes),
            lr,
            grad_norm: applied.grad_norm,
            rows: rows.len(),
            targets,
            tokens: step_tokens,
            tokens_per_sec: step_tokens as f64 / elapsed,
            mfu,
            tokens_seen,
            mean_loops,
            loop_counts: loop_hist(&loops),
            expert_slots: slots,
            val_loss,
            precision: engine.precision().to_string(),
            device: engine.device_name().to_string(),
        };
        if config.log.every == 0 || step.is_multiple_of(config.log.every) {
            append_log(&config.run_dir.join("metrics.jsonl"), &row)?;
            print_row(&row);
        }
    }
    save_checkpoint(
        &config.run_dir,
        config.checkpoint.keep,
        &engine,
        &model_config,
        &cursor,
        step,
        tokens_seen,
        schedule_steps,
    )?;
    let final_val = validate(&engine, &val_rows, &config.val_loops)?;
    println!("sft final val {final_val:+.4?}");
    if config.log.samples > 0 {
        let rows = read_sft_eval(&eval_path, config.log.samples)?;
        let text = samples(&engine, &tokenizer, &rows, &stop)?;
        print!("{text}");
        fs::write(config.run_dir.join("samples.txt"), text)?;
    }
    Ok(RunSummary {
        steps: step,
        tokens_seen,
        final_loss: last_loss,
        precision: engine.precision().to_string(),
        device: engine.device_name().to_string(),
    })
}

/// What each row's masked NLL sum is multiplied by before backward. The step's gradient
/// is the sum over rows, so these are the rows' weights.
///
/// `Token`: one over the step's supervised targets, for every row, so the step is the
/// mean over targets and a row's weight grows with its answer. `Row`: one over (rows in
/// the step times that row's targets), so the step is the mean over rows of each row's
/// mean, and every row's total weight is one over the rows in the step.
fn token_scales(weighting: LossWeighting, row_targets: &[u64]) -> Vec<f32> {
    match weighting {
        LossWeighting::Token => {
            let targets: u64 = row_targets.iter().sum();
            vec![1.0 / targets.max(1) as f32; row_targets.len()]
        }
        LossWeighting::Row => {
            let rows = row_targets.len() as f32;
            row_targets
                .iter()
                .map(|targets| 1.0 / (rows * (*targets).max(1) as f32))
                .collect()
        }
    }
}

/// Token-mean masked loss over the validation rows at each fixed `r`.
fn validate(
    engine: &PretrainEngine,
    rows: &[SftBatch],
    val_loops: &[usize],
) -> Result<BTreeMap<String, f32>, TrainError> {
    let mut losses = BTreeMap::new();
    if rows.is_empty() {
        return Ok(losses);
    }
    for loops in val_loops {
        let mut nll = 0.0f64;
        let mut targets = 0u64;
        for row in rows {
            let (sum, count) = engine.validate_sft(row, *loops)?;
            nll += f64::from(sum);
            targets += count;
        }
        losses.insert(format!("r{loops}"), (nll / targets.max(1) as f64) as f32);
    }
    Ok(losses)
}

/// Greedy answers at `r = 4` to the first eval prompts, next to the references.
fn samples(
    engine: &PretrainEngine,
    tokenizer: &LoopTokenizer,
    rows: &[SftEvalRow],
    stop: &[u32],
) -> Result<String, TrainError> {
    let options = GenerateOptions {
        loops: 4,
        max_new: 160,
        temperature: 0.0,
        top_k: 0,
        repetition_penalty: 1.1,
        seed: 1,
    };
    let decode = |ids: &[u32]| {
        tokenizer
            .decode(ids)
            .map_err(|error| TrainError::new(error.to_string()))
    };
    let mut text = String::new();
    for row in rows {
        let prompt: Vec<u32> = row.prompt().iter().map(|id| u32::from(*id)).collect();
        let answer = engine.generate(prompt.clone(), &options, stop);
        let shown = decode(&prompt)?;
        let tail: String = shown
            .chars()
            .rev()
            .take(400)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        text.push_str(&format!(
            "=== {} ({})\n--- prompt (last 400 chars)\n{tail}\n--- model, r = 4, greedy\n{}\n--- reference\n{}\n\n",
            row.id,
            row.config,
            decode(&answer)?,
            row.reference
        ));
    }
    Ok(text)
}

fn print_row(row: &SftLogRow) {
    let val = if row.val_loss.is_empty() {
        String::new()
    } else {
        format!(" val {:+.4?}", row.val_loss)
    };
    println!(
        "sft {:>6}  ep {}  loss {:.4}  aux {:.4}  lr {:.3e}  grad {:.3}  targets {:>5}  {:.0} tok/s  mfu {:.2}%  r {:.2}{val}",
        row.step,
        row.epoch,
        row.loss,
        row.aux,
        row.lr,
        row.grad_norm,
        row.targets,
        row.tokens_per_sec,
        row.mfu * 100.0,
        row.mean_loops,
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::config::{
        BatchConfig, CheckpointConfig, LogConfig, OptimConfig, PretrainConfig, SftBatchConfig,
        SftLogConfig,
    };
    use crate::pretrain;
    use loopmind_data::{write_pretrain_shard, write_sft_shard, SftRow};
    use loopmind_model::LoopMindConfig;

    pub(crate) fn optim(learning_rate: f64) -> OptimConfig {
        OptimConfig {
            learning_rate,
            min_learning_rate: learning_rate / 10.0,
            weight_decay: 0.0,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1.0e-8,
            grad_clip: 1.0,
            warmup_steps: 2,
        }
    }

    /// A tiny pretrain run, so SFT has a real checkpoint to start from.
    pub(crate) fn pretrained(root: &Path) -> PathBuf {
        let data = root.join("pre");
        fs::create_dir_all(data.join("train")).unwrap();
        fs::create_dir_all(data.join("val")).unwrap();
        let sequences: Vec<Vec<u16>> = (0..4)
            .map(|copy| vec![10, 11, 12, 13, 14, 15, 16, 17 + copy])
            .collect();
        write_pretrain_shard(&data.join("train/a.bin"), 8, &sequences).unwrap();
        write_pretrain_shard(&data.join("val/a.bin"), 8, &sequences[..1]).unwrap();
        let mut model = LoopMindConfig::tiny();
        model.context_length = 16;
        fs::write(root.join("model.toml"), toml::to_string(&model).unwrap()).unwrap();
        let config = PretrainConfig {
            model: root.join("model.toml"),
            data_dir: data,
            run_dir: root.join("pretrain"),
            seed: 3,
            epochs: 10,
            max_steps: 2,
            total_steps: 0,
            device: "cpu".into(),
            precision: "f32".into(),
            peak_tflops: 1.0,
            optim: optim(1.0e-3),
            batch: BatchConfig {
                micro_batch: 2,
                tokens_per_step: 16,
            },
            log: LogConfig {
                every: 1,
                val_every: 0,
                val_sequences: 1,
            },
            checkpoint: CheckpointConfig { every: 0, keep: 1 },
            val_loops: vec![1],
        };
        pretrain(
            &config,
            &RunOverrides {
                resume: false,
                max_steps: None,
                device: None,
            },
        )
        .unwrap();
        config.run_dir
    }

    fn sft_fixture(root: &Path) -> SftConfig {
        let _ = fs::remove_dir_all(root);
        let init = pretrained(root);
        let data = root.join("sft");
        fs::create_dir_all(data.join("train")).unwrap();
        // bos, prompt, then a supervised answer that depends on the prompt.
        let rows: Vec<SftRow> = (0..6u16)
            .map(|row| SftRow {
                tokens: vec![0, 3, 20 + row, 4, 3, 7, 40 + row, 41 + row, 4, 1],
                mask: vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
            })
            .collect();
        write_sft_shard(&data.join("train/sft-00000.bin"), &rows).unwrap();
        let eval: String = (0..2u16)
            .map(|row| {
                format!(
                    "{}\n",
                    serde_json::json!({
                        "id": format!("e{row}"),
                        "config": "math_reasoning",
                        "license": "MIT",
                        "reference": "x",
                        "tokens": [0, 3, 20 + row, 4, 3, 7, 40 + row, 41 + row, 4, 9, 1],
                        "loss_mask": [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1],
                    })
                )
            })
            .collect();
        fs::write(data.join("eval.jsonl"), eval).unwrap();
        SftConfig {
            init,
            data_dir: data,
            run_dir: root.join("run"),
            tokenizer: Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tokenizer/tokenizer.json"),
            seed: 9,
            epochs: 50,
            max_steps: 30,
            total_steps: 0,
            device: "cpu".into(),
            precision: "f32".into(),
            peak_tflops: 1.0,
            pad_multiple: 4,
            val_loops: vec![1, 4],
            loss_weighting: LossWeighting::Token,
            optim: optim(1.0e-2),
            batch: SftBatchConfig { rows_per_step: 3 },
            log: SftLogConfig {
                every: 1,
                val_every: 10,
                val_rows: 2,
                samples: 1,
            },
            checkpoint: CheckpointConfig { every: 10, keep: 2 },
        }
    }

    fn column(path: &Path, key: &str) -> Vec<serde_json::Value> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap()[key].clone())
            .collect()
    }

    #[test]
    fn token_weighting_is_one_scale_and_row_weighting_gives_every_row_the_same_weight() {
        // A row with 2 supervised targets and a row with 20.
        let targets = [2u64, 20];
        let token = token_scales(LossWeighting::Token, &targets);
        // Today's scale, computed the way the step always computed it.
        let total: u64 = targets.iter().sum();
        assert_eq!(token, vec![1.0 / total.max(1) as f32; 2]);
        // Under it the long row carries ten times the weight of the short one.
        assert_eq!(token[1] * 20.0, 10.0 * (token[0] * 2.0));

        let row = token_scales(LossWeighting::Row, &targets);
        assert_eq!(row, vec![1.0 / (2.0 * 2.0), 1.0 / (2.0 * 20.0)]);
        // Each row's total weight (scale times targets) is one over the rows in the step.
        assert_eq!(row[0] * 2.0, 0.5);
        assert!((row[1] * 20.0 - 0.5).abs() < 1.0e-7);
        // Rows of equal length weigh the same under both, with the same scale.
        assert_eq!(
            token_scales(LossWeighting::Token, &[4, 4, 4]),
            token_scales(LossWeighting::Row, &[4, 4, 4])
        );
        // A row with nothing to train on does not divide by zero.
        assert!(token_scales(LossWeighting::Row, &[0, 5])
            .iter()
            .all(|scale| scale.is_finite()));
        assert!(token_scales(LossWeighting::Token, &[0, 0])[0].is_finite());
        assert_eq!(LossWeighting::default(), LossWeighting::Token);
    }

    /// Six rows whose answers are 1, 2, 3, 6, 9, and 12 tokens, each closed by two more
    /// supervised tokens.
    fn uneven_rows(root: &Path) {
        let rows: Vec<SftRow> = [1usize, 2, 3, 6, 9, 12]
            .iter()
            .enumerate()
            .map(|(row, answer)| {
                let mut tokens = vec![0, 3, 20 + row as u16, 4, 3, 7];
                tokens.extend((0..*answer).map(|token| 40 + row as u16 + token as u16));
                tokens.extend([4, 1]);
                let mut mask = vec![0u8; 6];
                mask.extend(vec![1u8; answer + 2]);
                SftRow { tokens, mask }
            })
            .collect();
        write_sft_shard(&root.join("sft/train/sft-00000.bin"), &rows).unwrap();
    }

    #[test]
    fn row_weighting_changes_the_step_only_when_rows_differ_in_length() {
        let root = std::env::temp_dir().join(format!("loopmind-sft-weight-{}", std::process::id()));
        let base = sft_fixture(&root);
        let overrides = RunOverrides {
            resume: false,
            max_steps: Some(4),
            device: None,
        };
        let run = |name: &str, weighting: LossWeighting| {
            let mut config = base.clone();
            config.run_dir = root.join(name);
            config.loss_weighting = weighting;
            config.log.val_every = 0;
            config.log.samples = 0;
            sft(&config, &overrides).unwrap();
            let metrics = config.run_dir.join("metrics.jsonl");
            let floats = |key: &str| -> Vec<f64> {
                column(&metrics, key)
                    .iter()
                    .map(|value| value.as_f64().unwrap())
                    .collect()
            };
            (
                floats("loss"),
                floats("grad_norm"),
                column(&metrics, "row_loss"),
            )
        };
        // The fixture's rows all have 4 targets, so both weightings are the same step.
        let (token_loss, token_grad, token_row_loss) = run("even-token", LossWeighting::Token);
        let (row_loss, row_grad, logged) = run("even-row", LossWeighting::Row);
        assert_eq!(token_loss, row_loss);
        assert_eq!(token_grad, row_grad);
        // Token runs log what they always logged; row runs add the mean of row means.
        assert!(token_row_loss.iter().all(serde_json::Value::is_null));
        for (loss, row_mean) in row_loss.iter().zip(&logged) {
            assert!((loss - row_mean.as_f64().unwrap()).abs() < 1.0e-4);
        }

        uneven_rows(&root);
        let (token_loss, token_grad, _) = run("uneven-token", LossWeighting::Token);
        let (row_loss, row_grad, logged) = run("uneven-row", LossWeighting::Row);
        // Step 1 starts from the same weights and sees the same rows, so the logged
        // token-mean loss is the same. The gradient is not: short rows now count as much
        // as long ones.
        assert_eq!(token_loss[0], row_loss[0]);
        assert!(
            (token_grad[0] - row_grad[0]).abs() > 1.0e-4 * token_grad[0],
            "{token_grad:?} vs {row_grad:?}"
        );
        assert_ne!(token_loss[1..], row_loss[1..]);
        assert!((logged[0].as_f64().unwrap() - row_loss[0]).abs() > 1.0e-4);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn total_steps_sets_the_schedule_and_the_stop() {
        let root = std::env::temp_dir().join(format!("loopmind-sft-total-{}", std::process::id()));
        let mut config = sft_fixture(&root);
        config.max_steps = 0;
        config.total_steps = 12;
        config.log.val_every = 0;
        config.log.samples = 0;
        let overrides = RunOverrides {
            resume: false,
            max_steps: None,
            device: None,
        };
        let summary = sft(&config, &overrides).unwrap();
        assert_eq!(summary.steps, 12);
        let lrs = column(&config.run_dir.join("metrics.jsonl"), "lr");
        let last = lrs[lrs.len() - 1].as_f64().unwrap();
        let min = config.optim.min_learning_rate;
        // The last step sits at the cosine floor of a 12-step schedule.
        assert!(
            (last - min) / config.optim.learning_rate < 0.05,
            "{last} vs {min}"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sft_from_a_pretrain_checkpoint_lowers_the_masked_loss_and_resumes() {
        let root = std::env::temp_dir().join(format!("loopmind-sft-{}", std::process::id()));
        let config = sft_fixture(&root);
        let overrides = |resume, max_steps| RunOverrides {
            resume,
            max_steps: Some(max_steps),
            device: None,
        };
        let summary = sft(&config, &overrides(false, 20)).unwrap();
        assert_eq!(summary.steps, 20);
        let metrics = config.run_dir.join("metrics.jsonl");
        let losses: Vec<f64> = column(&metrics, "loss")
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert!(
            losses[losses.len() - 1] < losses[0] * 0.8,
            "masked loss did not fall: {losses:?}"
        );
        // 3 rows of 4 supervised targets each (position 0 is never a target).
        assert_eq!(column(&metrics, "targets")[0].as_u64().unwrap(), 12);
        let val = &column(&metrics, "val_loss")[9];
        assert!(val["r1"].as_f64().unwrap().is_finite());
        assert!(val["r4"].as_f64().unwrap().is_finite());
        assert!(fs::read_to_string(config.run_dir.join("samples.txt"))
            .unwrap()
            .contains("=== e0 (math_reasoning)"));
        let resumed = sft(&config, &overrides(true, 25)).unwrap();
        assert_eq!(resumed.steps, 25);
        assert_eq!(column(&metrics, "step").len(), 25);
    }
}
