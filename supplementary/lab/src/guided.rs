//! Steering at decoding time, with no change to the weights.
//!
//! Classifier-free guidance for text (Sanchez et al., 2023): run the model on the prompt
//! three times, once as it is, once behind a "positive" prefix and once behind a "negative"
//! one, and add the difference of the last two to the first:
//!
//! ```text
//! logits = logits(prompt) + alpha * (logits(positive + prompt) - logits(negative + prompt))
//! ```
//!
//! Tokens the positive framing makes more likely than the negative framing are pushed up.
//! `alpha` 0 is ordinary sampling. It costs three forward passes per token and leaves the
//! model untouched, which makes it a baseline every weight edit should be compared with.
//!
//! Sampling uses shared Gumbel noise, so the guided and unguided texts differ only where
//! guidance changed the choice, not because of different random draws.

use loopmind_model::PretrainEngine;
use loopmind_tokenizer::LoopTokenizer;
use loopmind_train::study::{pick_with_noise, softmax};
use loopmind_train::TrainError;
use serde::Serialize;

#[derive(Debug, Clone)]
pub struct GuidedOptions {
    pub prompt: String,
    pub positive: String,
    pub negative: String,
    pub alpha: f32,
    pub loops: usize,
    pub new_tokens: usize,
    pub temperature: f32,
    pub seeds: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct GuidedSample {
    pub seed: u64,
    pub plain: String,
    pub guided: String,
    /// Positions where the two texts hold different tokens.
    pub tokens_changed: usize,
    /// Tokens before the two texts first differ.
    pub tokens_before_split: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct GuidedReport {
    pub prompt: String,
    pub positive: String,
    pub negative: String,
    pub alpha: f32,
    pub new_tokens: usize,
    /// Share of all sampled positions where guidance changed the token.
    pub changed: f64,
    pub samples: Vec<GuidedSample>,
}

/// Sample `options.seeds` continuations of the prompt with and without guidance.
pub fn guided(
    engine: &PretrainEngine,
    tokenizer: &LoopTokenizer,
    options: &GuidedOptions,
) -> Result<GuidedReport, TrainError> {
    let encode = |text: &str| -> Result<Vec<u32>, TrainError> {
        tokenizer
            .encode(text)
            .map_err(|error| TrainError::new(error.to_string()))
    };
    let decode = |ids: &[u32]| -> Result<String, TrainError> {
        tokenizer
            .decode(ids)
            .map_err(|error| TrainError::new(error.to_string()))
    };
    let prompt = encode(&options.prompt)?;
    let (positive, negative) = (encode(&options.positive)?, encode(&options.negative)?);
    if prompt.is_empty() {
        return Err(TrainError::new("the prompt is empty"));
    }
    let behind = |prefix: &[u32], text: &[u32]| -> Vec<u32> { [prefix, text].concat() };
    let mut samples = Vec::new();
    let mut changed = 0usize;
    for seed in 0..options.seeds as u64 {
        let sample = |alpha: f32| -> Result<Vec<u32>, TrainError> {
            let mut text = prompt.clone();
            for step in 0..options.new_tokens {
                let mut logits = engine.next_token_logits(&text, options.loops)?;
                if alpha != 0.0 {
                    let up = engine.next_token_logits(&behind(&positive, &text), options.loops)?;
                    let down =
                        engine.next_token_logits(&behind(&negative, &text), options.loops)?;
                    for ((logit, up), down) in logits.iter_mut().zip(&up).zip(&down) {
                        *logit += alpha * (up - down);
                    }
                }
                let probs = softmax(&logits, options.temperature);
                text.push(pick_with_noise(&probs, seed, step));
            }
            Ok(text[prompt.len()..].to_vec())
        };
        let (plain, steered) = (sample(0.0)?, sample(options.alpha)?);
        let differ = plain.iter().zip(&steered).filter(|(a, b)| a != b).count();
        let split = plain
            .iter()
            .zip(&steered)
            .position(|(a, b)| a != b)
            .unwrap_or(plain.len());
        changed += differ;
        samples.push(GuidedSample {
            seed,
            plain: decode(&plain)?,
            guided: decode(&steered)?,
            tokens_changed: differ,
            tokens_before_split: split,
        });
    }
    Ok(GuidedReport {
        prompt: options.prompt.clone(),
        positive: options.positive.clone(),
        negative: options.negative.clone(),
        alpha: options.alpha,
        new_tokens: options.new_tokens,
        changed: changed as f64 / (options.seeds * options.new_tokens).max(1) as f64,
        samples,
    })
}

pub fn guided_markdown(report: &GuidedReport) -> String {
    let mut out = format!(
        "# Guided sampling\n\nPrompt: `{}`\n\nPositive prefix: `{}`. Negative prefix: `{}`. Strength {}.\n\nGuidance changed {:.1}% of the {} sampled tokens per continuation. Both texts use the same random noise, so every difference is the guidance.\n\n",
        report.prompt,
        report.positive,
        report.negative,
        report.alpha,
        100.0 * report.changed,
        report.new_tokens
    );
    for sample in &report.samples {
        out.push_str(&format!(
            "## Seed {}\n\nSame for the first {} tokens, {} tokens differ.\n\nUnguided:\n\n```text\n{}\n```\n\nGuided:\n\n```text\n{}\n```\n\n",
            sample.seed, sample.tokens_before_split, sample.tokens_changed, sample.plain, sample.guided
        ));
    }
    out
}
