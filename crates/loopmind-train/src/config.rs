//! `configs/pretrain.toml`.

use std::fs;
use std::path::{Path, PathBuf};

use loopmind_model::{LoopMindConfig, Precision};
use serde::{Deserialize, Serialize};

use crate::TrainError;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PretrainConfig {
    pub model: PathBuf,
    pub data_dir: PathBuf,
    pub run_dir: PathBuf,
    pub seed: u64,
    pub epochs: u64,
    pub max_steps: u64,
    /// Train this many steps, with the learning-rate schedule spanning them, instead of
    /// `epochs` whole epochs. 0 keeps whole epochs. Sequences come from the same seeded
    /// shuffle, so a short run sees a random sample of the train split. `epochs` still
    /// caps the run, so it must cover `total_steps`. As in SFT.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub total_steps: u64,
    pub device: String,
    /// `f32` (default) or `auto`, which lets CUDA pick bf16 or f16 weights.
    #[serde(default = "default_precision")]
    pub precision: String,
    pub peak_tflops: f64,
    pub optim: OptimConfig,
    pub batch: BatchConfig,
    pub log: LogConfig,
    pub checkpoint: CheckpointConfig,
    #[serde(default)]
    pub val_loops: Vec<usize>,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimConfig {
    pub learning_rate: f64,
    pub min_learning_rate: f64,
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub grad_clip: f64,
    pub warmup_steps: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchConfig {
    pub micro_batch: usize,
    pub tokens_per_step: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogConfig {
    pub every: u64,
    pub val_every: u64,
    pub val_sequences: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointConfig {
    pub every: u64,
    pub keep: usize,
}

impl PretrainConfig {
    pub fn from_path(path: &Path) -> Result<Self, TrainError> {
        let text = fs::read_to_string(path)?;
        let mut config: Self = toml::from_str(&text)?;
        if config.val_loops.is_empty() {
            config.val_loops = vec![1, 2, 4, 8];
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), TrainError> {
        if self.epochs == 0 {
            return Err(TrainError::new("epochs must be greater than 0"));
        }
        if self.batch.micro_batch == 0 || self.batch.tokens_per_step == 0 {
            return Err(TrainError::new("batch sizes must be greater than 0"));
        }
        if !(self.optim.learning_rate.is_finite() && self.optim.learning_rate > 0.0) {
            return Err(TrainError::new("learning_rate must be greater than 0"));
        }
        if !(self.optim.min_learning_rate.is_finite()
            && self.optim.min_learning_rate >= 0.0
            && self.optim.min_learning_rate <= self.optim.learning_rate)
        {
            return Err(TrainError::new(
                "min_learning_rate must sit between 0 and learning_rate",
            ));
        }
        if self.optim.grad_clip < 0.0 {
            return Err(TrainError::new("grad_clip must be at least 0"));
        }
        if self.checkpoint.keep == 0 {
            return Err(TrainError::new("checkpoint.keep must be at least 1"));
        }
        Precision::parse(&self.precision).map_err(TrainError::new)?;
        if self.peak_tflops <= 0.0 {
            return Err(TrainError::new("peak_tflops must be greater than 0"));
        }
        for loops in &self.val_loops {
            if *loops == 0 {
                return Err(TrainError::new("val loop counts must be at least 1"));
            }
        }
        Ok(())
    }

    pub fn load_model(&self) -> Result<LoopMindConfig, TrainError> {
        Ok(LoopMindConfig::from_path(&self.model)?)
    }
}

fn default_precision() -> String {
    "f32".to_string()
}

/// `configs/sft.toml`: finetune a pretrain checkpoint on the English chat split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SftConfig {
    /// Pretrain checkpoint directory, or a run directory whose `latest.json` names one.
    pub init: PathBuf,
    /// `data/prepared/sft`: `train/*.bin` and `eval.jsonl`.
    pub data_dir: PathBuf,
    pub run_dir: PathBuf,
    pub tokenizer: PathBuf,
    pub seed: u64,
    pub epochs: u64,
    pub max_steps: u64,
    /// Train this many steps, with the learning-rate schedule spanning them, instead of
    /// `epochs` whole epochs. 0 keeps whole epochs. Rows come from the same seeded
    /// shuffle, so a short run sees a random sample of the train split. `epochs` still
    /// caps the run, so it must cover `total_steps`.
    #[serde(default)]
    pub total_steps: u64,
    pub device: String,
    #[serde(default = "default_precision")]
    pub precision: String,
    pub peak_tflops: f64,
    /// Rows are padded to a multiple of this many tokens.
    pub pad_multiple: usize,
    #[serde(default)]
    pub val_loops: Vec<usize>,
    /// How a step weighs its rows: `"token"` (the default) or `"row"`.
    #[serde(default)]
    pub loss_weighting: LossWeighting,
    pub optim: OptimConfig,
    pub batch: SftBatchConfig,
    pub log: SftLogConfig,
    pub checkpoint: CheckpointConfig,
}

/// What an SFT step averages its loss over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LossWeighting {
    /// The mean over every supervised target in the step. A row with a long answer
    /// weighs more than a row with a short one.
    #[default]
    Token,
    /// Each row's own mean over its supervised targets, averaged over the step's rows.
    /// Every row weighs the same, whatever the length of its answer.
    Row,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SftBatchConfig {
    /// Conversations per optimizer step. Each runs alone with its own loop count.
    pub rows_per_step: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SftLogConfig {
    pub every: u64,
    pub val_every: u64,
    /// Leading rows of `eval.jsonl` used for the validation loss.
    pub val_rows: usize,
    /// Greedy answers to the first eval prompts, printed at the end of the run.
    pub samples: usize,
}

/// `configs/dpo.toml`: DPO on self-generated preference pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DpoConfig {
    /// Starting weights, also the frozen reference. A checkpoint or a run directory.
    pub init: PathBuf,
    /// JSON lines written by `loopmind dpo-pairs`.
    pub pairs: PathBuf,
    pub run_dir: PathBuf,
    pub tokenizer: PathBuf,
    pub seed: u64,
    pub epochs: u64,
    pub max_steps: u64,
    pub device: String,
    #[serde(default = "default_precision")]
    pub precision: String,
    pub pad_multiple: usize,
    /// DPO temperature on the log-probability ratios.
    pub beta: f64,
    /// Weight of the chosen answer's token-mean NLL added to the DPO loss.
    pub nll_weight: f64,
    /// Leading pairs held out for validation.
    pub val_pairs: usize,
    /// Fixed loop count for validation.
    pub val_loops: usize,
    pub optim: OptimConfig,
    pub batch: DpoBatchConfig,
    pub log: DpoLogConfig,
    pub checkpoint: CheckpointConfig,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DpoBatchConfig {
    pub pairs_per_step: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DpoLogConfig {
    pub every: u64,
    pub val_every: u64,
}

impl DpoConfig {
    pub fn from_path(path: &Path) -> Result<Self, TrainError> {
        let config: Self = toml::from_str(&fs::read_to_string(path)?)?;
        if config.epochs == 0 || config.batch.pairs_per_step == 0 || config.pad_multiple == 0 {
            return Err(TrainError::new(
                "epochs, pairs_per_step, and pad_multiple must be greater than 0",
            ));
        }
        if !(config.beta.is_finite() && config.beta > 0.0) || config.nll_weight < 0.0 {
            return Err(TrainError::new(
                "beta must be positive and nll_weight at least 0",
            ));
        }
        if !(config.optim.learning_rate > 0.0
            && config.optim.min_learning_rate >= 0.0
            && config.optim.min_learning_rate <= config.optim.learning_rate)
        {
            return Err(TrainError::new(
                "learning rates must satisfy 0 <= min_learning_rate <= learning_rate",
            ));
        }
        if config.val_loops == 0 || config.checkpoint.keep == 0 {
            return Err(TrainError::new(
                "val_loops and checkpoint.keep must be at least 1",
            ));
        }
        Precision::parse(&config.precision).map_err(TrainError::new)?;
        Ok(config)
    }
}

impl SftConfig {
    pub fn from_path(path: &Path) -> Result<Self, TrainError> {
        let text = fs::read_to_string(path)?;
        let mut config: Self = toml::from_str(&text)?;
        if config.val_loops.is_empty() {
            config.val_loops = vec![1, 2, 4, 8];
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), TrainError> {
        if self.epochs == 0 {
            return Err(TrainError::new("epochs must be greater than 0"));
        }
        if self.batch.rows_per_step == 0 {
            return Err(TrainError::new("rows_per_step must be greater than 0"));
        }
        if self.pad_multiple == 0 {
            return Err(TrainError::new("pad_multiple must be at least 1"));
        }
        if !(self.optim.learning_rate.is_finite() && self.optim.learning_rate > 0.0) {
            return Err(TrainError::new("learning_rate must be greater than 0"));
        }
        if !(self.optim.min_learning_rate.is_finite()
            && self.optim.min_learning_rate >= 0.0
            && self.optim.min_learning_rate <= self.optim.learning_rate)
        {
            return Err(TrainError::new(
                "min_learning_rate must sit between 0 and learning_rate",
            ));
        }
        if self.optim.grad_clip < 0.0 {
            return Err(TrainError::new("grad_clip must be at least 0"));
        }
        if self.checkpoint.keep == 0 {
            return Err(TrainError::new("checkpoint.keep must be at least 1"));
        }
        Precision::parse(&self.precision).map_err(TrainError::new)?;
        if self.peak_tflops <= 0.0 {
            return Err(TrainError::new("peak_tflops must be greater than 0"));
        }
        if self.val_loops.contains(&0) {
            return Err(TrainError::new("val loop counts must be at least 1"));
        }
        Ok(())
    }
}

impl From<std::io::Error> for TrainError {
    fn from(error: std::io::Error) -> Self {
        Self::new(error.to_string())
    }
}

impl From<toml::de::Error> for TrainError {
    fn from(error: toml::de::Error) -> Self {
        Self::new(error.to_string())
    }
}

impl From<loopmind_model::ConfigError> for TrainError {
    fn from(error: loopmind_model::ConfigError) -> Self {
        Self::new(error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_in_pretrain_config_is_one_4070_epoch() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/pretrain.toml");
        let config = PretrainConfig::from_path(&path).unwrap();
        assert_eq!(config.epochs, 1);
        assert_eq!(config.max_steps, 0);
        assert_eq!(config.batch.micro_batch, 1);
        assert_eq!(config.batch.tokens_per_step, 8192);
        assert_eq!(config.optim.warmup_steps, 100);
        assert_eq!(config.val_loops, vec![1, 2, 4, 8]);
        assert!((config.optim.learning_rate - 3.0e-4).abs() < 1e-12);
        assert_eq!(config.checkpoint.keep, 2);
        assert_eq!(config.precision, "f32");
    }

    #[test]
    fn checked_in_refine_and_dpo_configs_parse() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        let refine = SftConfig::from_path(&root.join("sft-refine.toml")).unwrap();
        let sft = SftConfig::from_path(&root.join("sft.toml")).unwrap();
        assert!(refine.optim.learning_rate < sft.optim.learning_rate);
        assert_eq!(refine.epochs, 1);
        let dpo = DpoConfig::from_path(&root.join("dpo.toml")).unwrap();
        assert!(dpo.beta > 0.0 && dpo.val_pairs > 0);
    }

    #[test]
    fn checked_in_sft_config_parses() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/sft.toml");
        let config = SftConfig::from_path(&path).unwrap();
        assert_eq!(config.precision, "f32");
        assert_eq!(config.val_loops, vec![1, 2, 4, 8]);
        assert!(config.optim.learning_rate < 3.0e-4);
        assert_eq!(config.loss_weighting, LossWeighting::Token);
    }

    #[test]
    fn loss_weighting_defaults_to_token_and_the_quick_config_sets_row() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/whitepaper");
        let base = SftConfig::from_path(&root.join("sft-500m-loop.toml")).unwrap();
        let noloop = SftConfig::from_path(&root.join("sft-500m-noloop.toml")).unwrap();
        assert_eq!(base.loss_weighting, LossWeighting::Token);
        assert_eq!(noloop.loss_weighting, LossWeighting::Token);
        let quick = SftConfig::from_path(&root.join("sft-500m-loop-quick.toml")).unwrap();
        assert_eq!(quick.loss_weighting, LossWeighting::Row);
        assert_eq!(quick.data_dir, Path::new("data/prepared-wpq/sft"));
        assert_eq!(quick.run_dir, Path::new("runs/wp-sft-loop-quick"));
        // The rest is the whitepaper looped SFT recipe.
        let mut same = quick.clone();
        same.loss_weighting = base.loss_weighting;
        same.data_dir = base.data_dir.clone();
        same.run_dir = base.run_dir.clone();
        assert_eq!(same, base);
        let text = fs::read_to_string(root.join("sft-500m-loop.toml")).unwrap();
        let unknown = text.replacen("seed = 42", "seed = 42\nloss_weighting = \"answer\"", 1);
        assert!(toml::from_str::<SftConfig>(&unknown).is_err());
        let token = text.replacen("seed = 42", "seed = 42\nloss_weighting = \"token\"", 1);
        assert_eq!(toml::from_str::<SftConfig>(&token).unwrap(), base);
    }
}
