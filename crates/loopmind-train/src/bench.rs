//! Zero-shot benchmarks scored by log-likelihood, as lm-evaluation-harness does.
//!
//! `python/fetch_benchmarks.py` writes `data/bench/<task>.jsonl`. Every choice is scored
//! as a continuation of its context: the summed log-probability of the choice's tokens.
//! `acc` picks the choice with the highest sum, and `acc_norm` the highest sum per byte
//! of choice text. A task with one choice (LAMBADA) counts an item as right when greedy
//! decoding reproduces the choice; its `acc_norm` is the same number. Each item runs at
//! every requested loop count.
//!
//! Sequences start with `<|eos|>`, which is what precedes every document in the packed
//! pretrain shards. A context that would push a sequence past the model's context
//! is cut from the left.
//!
//! That is the plain format, which suits a pretrained model. A model finetuned on chat data
//! expects the chat template, so [`BenchFormat::Chat`] renders each context as one user turn
//! with a generation prompt and scores each choice as the assistant's text.
//!
//! A likelihood over four short choices does not show what the model would say when asked.
//! With `generate` above 0 the model also answers each item greedily, and the report says
//! how often the answer names the correct choice first ([`said_verdict`]), how often it
//! ended on a stop token, and how often it fell into repeating itself.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use loopmind_data::{SftBatch, SftRow};
use loopmind_model::{GenerateOptions, PretrainEngine};
use loopmind_tokenizer::{ChatTurn, LoopTokenizer, Role, EOS, IM_END, PAD};
use serde::{Deserialize, Serialize};

use crate::eval::Sampling;
use crate::run::{load_inference, resolve_checkpoint};
use crate::TrainError;

/// Sample answers kept per task and loop count in the report.
const SAMPLES: usize = 20;

/// Length of the token sequence whose repeat marks an answer as `repeated`.
const REPEAT_NGRAM: usize = 4;

/// How an item is laid out for the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BenchFormat {
    /// `<|eos|>`, the context, then the choice, as plain text. For pretrained models.
    #[default]
    Plain,
    /// The context as one user turn of the chat template, the choice as the assistant's
    /// text. For models finetuned on chat data.
    Chat,
}

impl BenchFormat {
    pub fn name(self) -> &'static str {
        match self {
            BenchFormat::Plain => "plain",
            BenchFormat::Chat => "chat",
        }
    }

    fn is_plain(&self) -> bool {
        *self == BenchFormat::Plain
    }
}

impl fmt::Display for BenchFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for BenchFormat {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "plain" => Ok(BenchFormat::Plain),
            "chat" => Ok(BenchFormat::Chat),
            other => Err(format!("unknown format {other}; use plain or chat")),
        }
    }
}

/// One benchmark question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchItem {
    pub id: String,
    pub task: String,
    pub context: String,
    pub choices: Vec<String>,
    pub label: usize,
}

#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub checkpoint: PathBuf,
    pub bench_dir: PathBuf,
    /// Task names (file stems). Empty runs every `*.jsonl` in `bench_dir`.
    pub tasks: Vec<String>,
    pub loops: Vec<usize>,
    /// Items per task, 0 for all. The first items in file order.
    pub limit: usize,
    pub device: String,
    pub tokenizer: PathBuf,
    /// Padded tokens per forward pass.
    pub token_budget: usize,
    pub format: BenchFormat,
    /// New tokens per generated answer. 0 scores by likelihood only.
    pub generate: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskScore {
    pub items: usize,
    /// Right by summed log-probability, or by greedy match for one-choice tasks.
    pub acc: f64,
    /// Right by log-probability per byte of choice text.
    pub acc_norm: f64,
    /// What the model said when asked, when answers were generated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated: Option<GeneratedScore>,
}

/// Greedy answers to a task's items at one loop count. Shares are of all items.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedScore {
    /// The cap on new tokens per answer.
    pub max_new: usize,
    /// Share of answers that name the correct choice before any other choice.
    pub said: f64,
    /// Share of answers that do that and also ended on a stop token. An answer that runs
    /// to the cap has more chances to name a choice in passing, so this is the stricter
    /// number. 0 in reports written before the field existed.
    #[serde(default)]
    pub said_and_stopped: f64,
    /// Share of answers that ended on a stop token before `max_new` tokens.
    pub stopped: f64,
    /// Share of answers in which some run of four tokens occurs twice.
    pub repeated: f64,
    /// Mean generated tokens per answer, not counting the stop token.
    pub mean_tokens: f64,
    /// Up to 20 answers spread evenly over the items, for checking the scoring by eye.
    pub samples: Vec<GeneratedSample>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedSample {
    pub id: String,
    pub question: String,
    /// The correct choice's text.
    pub correct: String,
    /// The generated text.
    pub answer: String,
    pub verdict: SaidVerdict,
    pub tokens: usize,
    pub stopped: bool,
}

/// Where a generated answer stands against an item's choices. See [`said_verdict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SaidVerdict {
    /// The correct choice's text comes first.
    Correct,
    /// Another choice's text comes first.
    Wrong,
    /// No choice's text appears.
    Neither,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    pub checkpoint: String,
    /// How items were laid out. Left out of the JSON when plain.
    #[serde(default, skip_serializing_if = "BenchFormat::is_plain")]
    pub format: BenchFormat,
    pub loops: Vec<usize>,
    /// Task, then `r{loops}`, then the score.
    pub tasks: BTreeMap<String, BTreeMap<String, TaskScore>>,
    /// Expected accuracy of a uniform guess, per task.
    pub chance: BTreeMap<String, f64>,
    /// The metric each task is summarized by: `acc` or `acc_norm`.
    pub headline: BTreeMap<String, String>,
    /// Mean of the headline metric over tasks, per `r{loops}`.
    pub mean: BTreeMap<String, f64>,
    pub seconds: f64,
}

/// BLiMP compares two whole sentences and LAMBADA has one choice, so plain `acc` is their
/// standard number. The other tasks' choices differ in length, so `acc_norm`.
pub fn headline_metric(task: &str) -> &'static str {
    match task {
        "blimp" | "lambada" => "acc",
        _ => "acc_norm",
    }
}

/// Every `*.jsonl` item for `task` in `dir`, the first `limit` when it is not 0.
pub fn read_task(dir: &Path, task: &str, limit: usize) -> Result<Vec<BenchItem>, TrainError> {
    let path = dir.join(format!("{task}.jsonl"));
    let text = fs::read_to_string(&path)
        .map_err(|error| TrainError::new(format!("{}: {error}", path.display())))?;
    let mut items = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        if limit > 0 && items.len() >= limit {
            break;
        }
        let item: BenchItem = serde_json::from_str(line)
            .map_err(|error| TrainError::new(format!("{}: {error}", path.display())))?;
        if item.choices.is_empty() || item.label >= item.choices.len() {
            return Err(TrainError::new(format!(
                "{}: item {} has label {} and {} choices",
                path.display(),
                item.id,
                item.label,
                item.choices.len()
            )));
        }
        items.push(item);
    }
    Ok(items)
}

/// One scored sequence: item `item`'s choice `choice`, with the choice's tokens masked in.
#[derive(Debug, Clone)]
pub struct ChoiceRow {
    pub item: usize,
    pub choice: usize,
    pub row: SftRow,
}

/// `<|eos|>`, the context, then the choice, with mask 1 on the choice tokens only.
pub fn choice_rows(
    tokenizer: &LoopTokenizer,
    items: &[BenchItem],
    context_length: usize,
) -> Result<Vec<ChoiceRow>, TrainError> {
    choice_rows_in(tokenizer, items, context_length, BenchFormat::Plain)
}

/// The user message chat format makes of a context: the context without a leading
/// `Question: ` and without a trailing `\nAnswer:`. A context that has neither is used whole.
pub fn chat_user_message(context: &str) -> &str {
    let context = context.strip_prefix("Question: ").unwrap_or(context);
    context.strip_suffix("\nAnswer:").unwrap_or(context)
}

/// The choice as the assistant says it in chat format: without the leading spaces that
/// join it to a plain context, since the assistant's turn starts on a new line.
pub fn chat_choice(choice: &str) -> &str {
    choice.trim_start_matches(' ')
}

/// The item as chat format scores it: the user message as the context, and the choices
/// without their leading spaces.
fn chat_item(item: &BenchItem) -> BenchItem {
    BenchItem {
        context: chat_user_message(&item.context).to_string(),
        choices: item
            .choices
            .iter()
            .map(|choice| chat_choice(choice).to_string())
            .collect(),
        ..item.clone()
    }
}

/// The ids before a choice or a generated answer. `lead` is always kept; `context` is cut
/// from the left when the sequence would pass the model's context.
struct Prompt {
    lead: Vec<u32>,
    context: Vec<u32>,
}

impl Prompt {
    /// Plain: `<|eos|>` leads and the context text follows. Chat: the tokenizer's rendering
    /// of one user turn with a generation prompt, which starts with `<|bos|>`.
    fn new(
        tokenizer: &LoopTokenizer,
        item: &BenchItem,
        format: BenchFormat,
        eos: u32,
    ) -> Result<Self, TrainError> {
        match format {
            BenchFormat::Plain => Ok(Self {
                lead: vec![eos],
                context: encode(tokenizer, &item.context)?,
            }),
            BenchFormat::Chat => {
                let turn = ChatTurn::new(Role::User, chat_user_message(&item.context));
                let rendered = tokenizer
                    .render_chat(&[turn], true)
                    .map_err(|error| TrainError::new(error.to_string()))?;
                Ok(Self {
                    lead: Vec::new(),
                    context: rendered.ids,
                })
            }
        }
    }

    /// The lead and as much of the end of the context as fits in `room` ids.
    fn fitted(&self, room: usize) -> Vec<u32> {
        let keep = room.saturating_sub(self.lead.len());
        let kept = &self.context[self.context.len().saturating_sub(keep)..];
        let mut ids = Vec::with_capacity(self.lead.len() + kept.len());
        ids.extend_from_slice(&self.lead);
        ids.extend_from_slice(kept);
        ids
    }
}

fn encode(tokenizer: &LoopTokenizer, text: &str) -> Result<Vec<u32>, TrainError> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    tokenizer
        .encode(text)
        .map_err(|error| TrainError::new(error.to_string()))
}

fn eos_id(tokenizer: &LoopTokenizer) -> Result<u32, TrainError> {
    tokenizer
        .token_id(EOS)
        .ok_or_else(|| TrainError::new("tokenizer has no <|eos|>"))
}

/// One row per choice, with mask 1 on the choice tokens only.
///
/// Plain rows are `<|eos|>`, the context, then the choice. Chat rows are the chat rendering
/// of the context as one user turn with a generation prompt, then the choice without its
/// leading spaces. A chat prompt too long for the model's context is cut from the left
/// like a plain one, which costs it the start of the template.
pub fn choice_rows_in(
    tokenizer: &LoopTokenizer,
    items: &[BenchItem],
    context_length: usize,
    format: BenchFormat,
) -> Result<Vec<ChoiceRow>, TrainError> {
    let eos = eos_id(tokenizer)?;
    let mut rows = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let prompt = Prompt::new(tokenizer, item, format, eos)?;
        for (choice_index, choice) in item.choices.iter().enumerate() {
            let choice = match format {
                BenchFormat::Plain => choice.as_str(),
                BenchFormat::Chat => chat_choice(choice),
            };
            let choice_ids = encode(tokenizer, choice)?;
            if choice_ids.is_empty() || choice_ids.len() + prompt.lead.len() > context_length {
                return Err(TrainError::new(format!(
                    "item {} choice {choice_index} has {} tokens",
                    item.id,
                    choice_ids.len()
                )));
            }
            let mut tokens = prompt.fitted(context_length - choice_ids.len());
            let mut mask = vec![0u8; tokens.len()];
            tokens.extend_from_slice(&choice_ids);
            mask.resize(tokens.len(), 1);
            let tokens = tokens
                .into_iter()
                .map(|id| u16::try_from(id).map_err(|_| TrainError::new("token id over u16")))
                .collect::<Result<Vec<_>, _>>()?;
            rows.push(ChoiceRow {
                item: index,
                choice: choice_index,
                row: SftRow { tokens, mask },
            });
        }
    }
    Ok(rows)
}

/// Whether `answer` names the correct choice before any other.
///
/// Each choice is looked for without its leading and trailing spaces, ignoring case, and
/// only where it stands as a whole word: `cat` is not found in `cats`. A choice that is all
/// digits must stand as a whole number: `15` is found in `= 15` and in `15.` at the end of a
/// sentence, and not in `150`, `1.15`, or `1,015`. Runs of whitespace count as one space.
///
/// The answer is correct when the correct choice is found and no other choice is found
/// earlier in the text. Where two choices are found at the same place, the longer one is
/// what the answer says.
pub fn said_verdict(answer: &str, choices: &[String], label: usize) -> SaidVerdict {
    let text = fold(answer);
    // Where each choice is first found, and how long it is. Earlier is better, then longer.
    let found: Vec<Option<(usize, usize)>> = choices
        .iter()
        .map(|choice| {
            let choice = fold(choice);
            first_mention(&text, &choice).map(|start| (start, choice.len()))
        })
        .collect();
    let first = found
        .iter()
        .flatten()
        .min_by_key(|(start, len)| (*start, std::cmp::Reverse(*len)));
    match (first, found.get(label)) {
        (None, _) => SaidVerdict::Neither,
        (Some(first), Some(Some(correct))) if first == correct => SaidVerdict::Correct,
        _ => SaidVerdict::Wrong,
    }
}

/// Lower case, without leading or trailing whitespace, each run of whitespace as one space.
fn fold(text: &str) -> Vec<char> {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
        .chars()
        .collect()
}

/// Index of the first place `choice` stands in `text` as a whole word or number.
fn first_mention(text: &[char], choice: &[char]) -> Option<usize> {
    let (first, last) = (*choice.first()?, *choice.last()?);
    let number = choice.iter().all(char::is_ascii_digit);
    let digit_at = |index: usize| text.get(index).is_some_and(char::is_ascii_digit);
    (0..(text.len() + 1).saturating_sub(choice.len())).find(|&start| {
        let end = start + choice.len();
        if text[start..end] != *choice {
            return false;
        }
        let before = start.checked_sub(1).map(|index| text[index]);
        let after = text.get(end).copied();
        // A letter or digit next to the choice's own letter or digit makes a longer word.
        if first.is_alphanumeric() && before.is_some_and(char::is_alphanumeric) {
            return false;
        }
        if last.is_alphanumeric() && after.is_some_and(char::is_alphanumeric) {
            return false;
        }
        if !number {
            return true;
        }
        // Digits across a decimal point, or across the comma of a thousands group, belong
        // to one longer number.
        let digit_before = start >= 2 && digit_at(start - 2);
        let group_after = (1..=3).all(|offset| digit_at(end + offset)) && !digit_at(end + 4);
        let joined_before = match before {
            Some('.') => digit_before,
            Some(',') => digit_before && choice.len() == 3,
            _ => false,
        };
        let joined_after = match after {
            Some('.') => digit_at(end + 1),
            Some(',') => group_after,
            _ => false,
        };
        !joined_before && !joined_after
    })
}

/// Whether some run of `n` ids occurs twice in `ids`.
pub fn has_repeated_ngram(ids: &[u32], n: usize) -> bool {
    if n == 0 {
        return false;
    }
    let mut seen = HashSet::new();
    ids.windows(n).any(|window| !seen.insert(window))
}

/// Scores of generated answers: `answers[i]` holds item `i`'s new ids and their text.
/// An answer shorter than `max_new` ended on a stop token.
pub fn summarize_generated(
    items: &[BenchItem],
    answers: &[(Vec<u32>, String)],
    max_new: usize,
) -> GeneratedScore {
    let count = items.len().min(SAMPLES);
    // `count` indexes spread evenly over the items, in order.
    let sampled: HashSet<usize> = (0..count).map(|slot| slot * items.len() / count).collect();
    let (mut said, mut stopped, mut repeated, mut tokens) = (0usize, 0usize, 0usize, 0usize);
    let mut said_and_stopped = 0usize;
    let mut samples = Vec::new();
    for (index, (item, (ids, text))) in items.iter().zip(answers).enumerate() {
        let verdict = said_verdict(text, &item.choices, item.label);
        let ended = ids.len() < max_new;
        said += usize::from(verdict == SaidVerdict::Correct);
        said_and_stopped += usize::from(verdict == SaidVerdict::Correct && ended);
        stopped += usize::from(ended);
        repeated += usize::from(has_repeated_ngram(ids, REPEAT_NGRAM));
        tokens += ids.len();
        if sampled.contains(&index) {
            samples.push(GeneratedSample {
                id: item.id.clone(),
                question: chat_user_message(&item.context).to_string(),
                correct: item.choices[item.label].trim().to_string(),
                answer: text.clone(),
                verdict,
                tokens: ids.len(),
                stopped: ended,
            });
        }
    }
    let total = items.len().max(1) as f64;
    GeneratedScore {
        max_new,
        said: said as f64 / total,
        said_and_stopped: said_and_stopped as f64 / total,
        stopped: stopped as f64 / total,
        repeated: repeated as f64 / total,
        mean_tokens: tokens as f64 / total,
        samples,
    }
}

/// Ids that end a generated answer. Chat: `<|im_end|>` and `<|eos|>`, as in `loopmind
/// chat`. Plain: `<|eos|>` and every token whose text has a newline, since the answer to
/// `Answer:` is the rest of that line.
fn stop_tokens(tokenizer: &LoopTokenizer, format: BenchFormat) -> Result<Vec<u32>, TrainError> {
    let eos = eos_id(tokenizer)?;
    match format {
        BenchFormat::Chat => {
            let im_end = tokenizer
                .token_id(IM_END)
                .ok_or_else(|| TrainError::new("tokenizer has no <|im_end|>"))?;
            Ok(vec![im_end, eos])
        }
        BenchFormat::Plain => {
            let mut stop = vec![eos];
            for id in 0..tokenizer.vocab_size() as u32 {
                let text = tokenizer
                    .decode(&[id])
                    .map_err(|error| TrainError::new(error.to_string()))?;
                if id != eos && text.contains('\n') {
                    stop.push(id);
                }
            }
            Ok(stop)
        }
    }
}

/// Each prompt's new ids, in prompt order. Prompts of one length share a batch, which is
/// what [`PretrainEngine::generate_batch`] needs.
fn generate_answers(
    engine: &PretrainEngine,
    prompts: &[Vec<u32>],
    options: &GenerateOptions,
    stop: &[u32],
    token_budget: usize,
) -> Vec<Vec<u32>> {
    let mut by_length: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, prompt) in prompts.iter().enumerate() {
        by_length.entry(prompt.len()).or_default().push(index);
    }
    let mut answers = vec![Vec::new(); prompts.len()];
    for (length, group) in by_length {
        let per_batch = (token_budget / (length + options.max_new).max(1)).clamp(1, 64);
        for chunk in group.chunks(per_batch) {
            let batch: Vec<Vec<u32>> = chunk.iter().map(|index| prompts[*index].clone()).collect();
            for (index, answer) in chunk
                .iter()
                .zip(engine.generate_batch(&batch, options, stop))
            {
                answers[*index] = answer;
            }
        }
    }
    answers
}

/// Accuracy from each choice's (log-probability sum, greedy match).
pub fn summarize(items: &[BenchItem], scores: &[Vec<(f32, bool)>]) -> TaskScore {
    let mut right = 0usize;
    let mut right_norm = 0usize;
    for (item, scores) in items.iter().zip(scores) {
        if item.choices.len() == 1 {
            let hit = scores.first().is_some_and(|(_, greedy)| *greedy);
            right += usize::from(hit);
            right_norm += usize::from(hit);
            continue;
        }
        let best = |key: &dyn Fn(usize, f32) -> f64| {
            (0..scores.len())
                .max_by(|left, right| {
                    key(*left, scores[*left].0).total_cmp(&key(*right, scores[*right].0))
                })
                .unwrap_or(0)
        };
        right += usize::from(best(&|_, logprob| f64::from(logprob)) == item.label);
        let per_byte = |choice: usize, logprob: f32| {
            f64::from(logprob) / item.choices[choice].len().max(1) as f64
        };
        right_norm += usize::from(best(&per_byte) == item.label);
    }
    let total = items.len().max(1) as f64;
    TaskScore {
        items: items.len(),
        acc: right as f64 / total,
        acc_norm: right_norm as f64 / total,
        generated: None,
    }
}

/// Expected accuracy of a uniform guess. 0 for one-choice tasks.
pub fn chance(items: &[BenchItem]) -> f64 {
    let total: f64 = items
        .iter()
        .map(|item| {
            if item.choices.len() == 1 {
                0.0
            } else {
                1.0 / item.choices.len() as f64
            }
        })
        .sum();
    total / items.len().max(1) as f64
}

/// Score every row at `loops`, batched by padded width. Each batch is filled to the same
/// row count with masked-out copies, so a width compiles one kernel shape.
pub(crate) fn score(
    engine: &PretrainEngine,
    rows: &[ChoiceRow],
    items: usize,
    loops: usize,
    pad: u16,
    token_budget: usize,
) -> Result<Vec<Vec<(f32, bool)>>, TrainError> {
    const MULTIPLE: usize = 32;
    let mut by_width: BTreeMap<usize, Vec<&ChoiceRow>> = BTreeMap::new();
    for row in rows {
        let width = row.row.tokens.len().div_ceil(MULTIPLE).max(1) * MULTIPLE;
        by_width.entry(width).or_default().push(row);
    }
    let mut scores: Vec<Vec<(f32, bool)>> = vec![Vec::new(); items];
    for row in rows {
        let slots = &mut scores[row.item];
        if slots.len() <= row.choice {
            slots.resize(row.choice + 1, (f32::NEG_INFINITY, false));
        }
    }
    for (width, group) in by_width {
        let per_batch = (token_budget / width).clamp(1, 512);
        for chunk in group.chunks(per_batch) {
            let mut packed: Vec<SftRow> = chunk.iter().map(|row| row.row.clone()).collect();
            while packed.len() < per_batch.min(group.len()) {
                let mut filler = packed[0].clone();
                filler.mask.iter_mut().for_each(|bit| *bit = 0);
                packed.push(filler);
            }
            let batch = SftBatch::from_rows(&packed, pad, MULTIPLE);
            let results = engine.score_rows(&batch, loops)?;
            for (row, result) in chunk.iter().zip(results) {
                scores[row.item][row.choice] = result;
            }
        }
    }
    Ok(scores)
}

/// Score `options.tasks` at every loop count in `options.loops`.
pub fn bench(options: &BenchOptions) -> Result<BenchReport, TrainError> {
    let started = Instant::now();
    let tokenizer = LoopTokenizer::from_file(&options.tokenizer)
        .map_err(|error| TrainError::new(error.to_string()))?;
    let pad = tokenizer
        .token_id(PAD)
        .and_then(|id| u16::try_from(id).ok())
        .ok_or_else(|| TrainError::new("tokenizer has no <|pad|> under u16"))?;
    let checkpoint = resolve_checkpoint(&options.checkpoint)?;
    let engine = load_inference(&checkpoint, &options.device)?;
    let context_length = engine.config().context_length;
    let eos = eos_id(&tokenizer)?;
    let stop = if options.generate > 0 {
        stop_tokens(&tokenizer, options.format)?
    } else {
        Vec::new()
    };
    let tasks = if options.tasks.is_empty() {
        let mut names: Vec<String> = fs::read_dir(&options.bench_dir)
            .map_err(|error| TrainError::new(format!("{}: {error}", options.bench_dir.display())))?
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let path = entry.path();
                (path.extension()? == "jsonl")
                    .then(|| path.file_stem()?.to_str().map(str::to_string))?
            })
            .collect();
        names.sort();
        names
    } else {
        options.tasks.clone()
    };
    let mut report = BenchReport {
        checkpoint: checkpoint.display().to_string(),
        format: options.format,
        loops: options.loops.clone(),
        tasks: BTreeMap::new(),
        chance: BTreeMap::new(),
        headline: BTreeMap::new(),
        mean: BTreeMap::new(),
        seconds: 0.0,
    };
    for task in &tasks {
        let items = read_task(&options.bench_dir, task, options.limit)?;
        let rows = choice_rows_in(&tokenizer, &items, context_length, options.format)?;
        // `acc_norm` divides by the bytes that were scored, and chat format scores the
        // choices without their leading spaces.
        let chat_items: Option<Vec<BenchItem>> =
            (options.format == BenchFormat::Chat).then(|| items.iter().map(chat_item).collect());
        let scored = chat_items.as_deref().unwrap_or(&items);
        let mut prompts = Vec::new();
        if options.generate > 0 {
            // Leave room for the answer, as the rows leave room for the choice.
            let room = context_length.saturating_sub(options.generate).max(1);
            for item in &items {
                prompts.push(Prompt::new(&tokenizer, item, options.format, eos)?.fitted(room));
            }
        }
        report.chance.insert(task.clone(), chance(&items));
        report
            .headline
            .insert(task.clone(), headline_metric(task).to_string());
        let mut by_loops = BTreeMap::new();
        for loops in &options.loops {
            let task_started = Instant::now();
            let scores = score(
                &engine,
                &rows,
                items.len(),
                *loops,
                pad,
                options.token_budget,
            )?;
            let mut result = summarize(scored, &scores);
            println!(
                "bench {task} r{loops}: acc {:.4} acc_norm {:.4} over {} items, {} rows, {:.0}s",
                result.acc,
                result.acc_norm,
                result.items,
                rows.len(),
                task_started.elapsed().as_secs_f64()
            );
            if options.generate > 0 {
                let generate_started = Instant::now();
                let generate = Sampling::greedy().options(*loops, options.generate, 0);
                let answers =
                    generate_answers(&engine, &prompts, &generate, &stop, options.token_budget)
                        .into_iter()
                        .map(|ids| {
                            let text = tokenizer
                                .decode(&ids)
                                .map_err(|error| TrainError::new(error.to_string()))?;
                            Ok((ids, text.trim().to_string()))
                        })
                        .collect::<Result<Vec<_>, TrainError>>()?;
                let generated = summarize_generated(&items, &answers, options.generate);
                println!(
                    "bench {task} r{loops} generated: said {:.4} said and stopped {:.4} stopped {:.4} repeated {:.4} mean tokens {:.1} over {} items, {:.0}s",
                    generated.said,
                    generated.said_and_stopped,
                    generated.stopped,
                    generated.repeated,
                    generated.mean_tokens,
                    result.items,
                    generate_started.elapsed().as_secs_f64()
                );
                result.generated = Some(generated);
            }
            by_loops.insert(format!("r{loops}"), result);
        }
        report.tasks.insert(task.clone(), by_loops);
    }
    for loops in &options.loops {
        let key = format!("r{loops}");
        let values: Vec<f64> = report
            .tasks
            .iter()
            .map(|(task, scores)| headline_value(&scores[&key], headline_metric(task)))
            .collect();
        let mean = values.iter().sum::<f64>() / values.len().max(1) as f64;
        report.mean.insert(key, mean);
    }
    report.seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

fn headline_value(score: &TaskScore, metric: &str) -> f64 {
    if metric == "acc" {
        score.acc
    } else {
        score.acc_norm
    }
}

/// Tasks as rows, loop counts as columns, headline metric in percent. When answers were
/// generated, a second table has a row per task and loop count.
pub fn bench_markdown(report: &BenchReport) -> String {
    let layout = match report.format {
        BenchFormat::Plain => "",
        BenchFormat::Chat => {
            " Each context is one user turn of the chat template, and each choice is scored as the assistant's text."
        }
    };
    let mut out = format!(
        "# Benchmarks of {}, {} format\n\nZero-shot, log-likelihood scoring. Percent correct by each task's headline metric.{layout}\n\n| Task | Metric | Items | Chance |",
        report.checkpoint, report.format
    );
    for loops in &report.loops {
        out.push_str(&format!(" r = {loops} |"));
    }
    out.push_str("\n| --- | --- | ---: | ---: |");
    out.push_str(&" ---: |".repeat(report.loops.len()));
    out.push('\n');
    for (task, scores) in &report.tasks {
        let metric = headline_metric(task);
        let items = scores.values().next().map_or(0, |score| score.items);
        out.push_str(&format!(
            "| {task} | {metric} | {items} | {:.1} |",
            100.0 * report.chance.get(task).copied().unwrap_or(0.0)
        ));
        for loops in &report.loops {
            let value = headline_value(&scores[&format!("r{loops}")], metric);
            out.push_str(&format!(" {:.1} |", 100.0 * value));
        }
        out.push('\n');
    }
    out.push_str("| **Mean** | | | |");
    for loops in &report.loops {
        out.push_str(&format!(
            " **{:.1}** |",
            100.0 * report.mean[&format!("r{loops}")]
        ));
    }
    out.push('\n');
    out.push_str(&generated_markdown(report));
    out
}

/// The table of generated answers, or nothing when none were generated.
fn generated_markdown(report: &BenchReport) -> String {
    let mut rows = String::new();
    let mut max_new = 0;
    for (task, scores) in &report.tasks {
        for loops in &report.loops {
            let Some(score) = scores.get(&format!("r{loops}")) else {
                continue;
            };
            let Some(generated) = &score.generated else {
                continue;
            };
            max_new = generated.max_new;
            rows.push_str(&format!(
                "| {task} | {loops} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |\n",
                score.items,
                100.0 * generated.said,
                100.0 * generated.said_and_stopped,
                100.0 * generated.stopped,
                100.0 * generated.repeated,
                generated.mean_tokens
            ));
        }
    }
    if rows.is_empty() {
        return String::new();
    }
    format!(
        "\n## Generated answers\n\nOne greedy answer per item, at most {max_new} new tokens, repetition penalty {}. The four shares are percent of items.\n\n| Task | r | Items | Said | Said and stopped | Stopped | Repeated | Mean tokens |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n{rows}\n- Said: the correct choice's text is in the answer, and no other choice's text comes before it.\n- Said and stopped: the same, counting only answers that ended on a stop token. Prefer it: an answer that runs to the limit can name a choice in passing.\n- Stopped: the answer ended on a stop token before {max_new} tokens.\n- Repeated: some run of {REPEAT_NGRAM} tokens occurs twice in the answer.\n\nThe JSON report holds up to {SAMPLES} sample answers per row of this table.\n",
        Sampling::greedy().repetition_penalty
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(choices: &[&str], label: usize) -> BenchItem {
        BenchItem {
            id: "x".into(),
            task: "t".into(),
            context: "Question: Is it?\nAnswer:".into(),
            choices: choices.iter().map(|choice| choice.to_string()).collect(),
            label,
        }
    }

    #[test]
    fn acc_takes_the_largest_sum_and_acc_norm_the_largest_per_byte() {
        let items = [
            item(&[" a", " bbbbbbbb"], 1),
            item(&[" yes"], 0),
            item(&[" no"], 0),
        ];
        // Choice 0 wins on the sum (-2 > -4) but loses per byte (-1 < -0.44).
        let scores = vec![
            vec![(-2.0, false), (-4.0, false)],
            vec![(-1.0, true)],
            vec![(-1.0, false)],
        ];
        let result = summarize(&items, &scores);
        assert_eq!(result.items, 3);
        assert!((result.acc - 1.0 / 3.0).abs() < 1e-9, "{result:?}");
        assert!((result.acc_norm - 2.0 / 3.0).abs() < 1e-9, "{result:?}");
        assert!((chance(&items) - 0.5 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn rows_mask_only_the_choice_and_cut_long_contexts_from_the_left() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tokenizer/tokenizer.json");
        let tokenizer = LoopTokenizer::from_file(&path).unwrap();
        let eos = tokenizer.token_id(EOS).unwrap() as u16;
        let items = [item(&[" yes", " no"], 0)];
        let rows = choice_rows(&tokenizer, &items, 1024).unwrap();
        assert_eq!(rows.len(), 2);
        let context = tokenizer.encode(&items[0].context).unwrap().len();
        let yes = tokenizer.encode(" yes").unwrap().len();
        assert_eq!(rows[0].row.tokens[0], eos);
        assert_eq!(rows[0].row.tokens.len(), 1 + context + yes);
        assert_eq!(
            rows[0].row.mask.iter().filter(|bit| **bit == 1).count(),
            yes
        );
        assert!(rows[0].row.mask[..1 + context].iter().all(|bit| *bit == 0));
        let short = choice_rows(&tokenizer, &items, 1 + yes + 2).unwrap();
        assert_eq!(short[0].row.tokens.len(), 1 + yes + 2);
        assert_eq!(short[0].row.tokens[0], eos);
        let blimp = BenchItem {
            context: String::new(),
            ..item(&["The cat sleeps.", "The cat sleep."], 0)
        };
        let rows = choice_rows(&tokenizer, &[blimp], 1024).unwrap();
        assert_eq!(rows[0].row.mask[0], 0);
        assert!(rows[0].row.mask[1..].iter().all(|bit| *bit == 1));
    }

    fn tokenizer() -> LoopTokenizer {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tokenizer/tokenizer.json");
        LoopTokenizer::from_file(&path).unwrap()
    }

    fn quick(question: &str, choices: &[&str], label: usize) -> BenchItem {
        BenchItem {
            context: format!("Question: {question}\nAnswer:"),
            ..item(choices, label)
        }
    }

    fn ids(row: &ChoiceRow) -> Vec<u32> {
        row.row.tokens.iter().map(|id| u32::from(*id)).collect()
    }

    #[test]
    fn plain_rows_are_eos_then_the_context_then_the_choice() {
        let tokenizer = tokenizer();
        let eos = tokenizer.token_id(EOS).unwrap();
        let items = [
            quick("What is the capital of France?", &[" Rome", " Paris"], 1),
            quick("What is 3 + 4?", &[" 7", " 12"], 0),
        ];
        let rows = choice_rows(&tokenizer, &items, 1024).unwrap();
        assert_eq!(rows.len(), 4);
        let mut row = rows.iter();
        for (index, item) in items.iter().enumerate() {
            let context = tokenizer.encode(&item.context).unwrap();
            for (choice_index, choice) in item.choices.iter().enumerate() {
                let choice = tokenizer.encode(choice).unwrap();
                let row = row.next().unwrap();
                assert_eq!((row.item, row.choice), (index, choice_index));
                assert_eq!(
                    ids(row),
                    [vec![eos], context.clone(), choice.clone()].concat()
                );
                let mut mask = vec![0u8; 1 + context.len()];
                mask.resize(1 + context.len() + choice.len(), 1);
                assert_eq!(row.row.mask, mask);
            }
        }
        // The plain format of `choice_rows_in` is `choice_rows`, cut contexts included.
        for context_length in [1024, 12, 6] {
            let named =
                choice_rows_in(&tokenizer, &items, context_length, BenchFormat::Plain).unwrap();
            let plain = choice_rows(&tokenizer, &items, context_length).unwrap();
            assert_eq!(named.len(), plain.len());
            for (left, right) in named.iter().zip(&plain) {
                assert_eq!((left.item, left.choice), (right.item, right.choice));
                assert_eq!(left.row.tokens, right.row.tokens);
                assert_eq!(left.row.mask, right.row.mask);
                assert!(left.row.tokens.len() <= context_length);
                assert_eq!(u32::from(left.row.tokens[0]), eos);
            }
        }
    }

    #[test]
    fn chat_rows_are_the_rendered_user_turn_then_the_choice_without_its_space() {
        let tokenizer = tokenizer();
        let items = [
            quick(
                "What is the capital of France?",
                &[" Rome", " Paris", " New Zealand"],
                1,
            ),
            // No scaffold: the context is the user message as it is.
            BenchItem {
                context: "The sky is".into(),
                ..item(&[" blue", " loud"], 0)
            },
        ];
        let rows = choice_rows_in(&tokenizer, &items, 1024, BenchFormat::Chat).unwrap();
        assert_eq!(rows.len(), 5);
        let questions = ["What is the capital of France?", "The sky is"];
        let choices = ["Rome", "Paris", "New Zealand", "blue", "loud"];
        for (row, choice) in rows.iter().zip(choices) {
            let prompt = tokenizer
                .render_chat(&[ChatTurn::new(Role::User, questions[row.item])], true)
                .unwrap()
                .ids;
            let choice = tokenizer.encode(choice).unwrap();
            let tokens = ids(row);
            assert_eq!(tokens[..prompt.len()], prompt[..]);
            assert_eq!(tokens[prompt.len()..], choice[..]);
            assert!(row.row.mask[..prompt.len()].iter().all(|bit| *bit == 0));
            assert!(row.row.mask[prompt.len()..].iter().all(|bit| *bit == 1));
            assert_eq!(row.row.mask.len(), tokens.len());
        }
        // The text is the template's: no `Question:`, no `Answer:`, no space before the choice.
        let text = tokenizer.decode(&ids(&rows[1])).unwrap();
        assert_eq!(
            text,
            "<|bos|><|im_start|><|user|>\nWhat is the capital of France?<|im_end|>\n<|im_start|><|assistant|>\nParis"
        );
        // A context too long for the model keeps its end, the generation prompt.
        let short = choice_rows_in(&tokenizer, &items[..1], 8, BenchFormat::Chat).unwrap();
        let full = ids(&rows[0]);
        assert_eq!(ids(&short[0]), full[full.len() - 8..]);
    }

    #[test]
    fn chat_user_message_drops_the_question_and_answer_scaffold() {
        assert_eq!(chat_user_message("Question: Why?\nAnswer:"), "Why?");
        assert_eq!(chat_user_message("Question: Why?"), "Why?");
        assert_eq!(chat_user_message("Why?\nAnswer:"), "Why?");
        assert_eq!(chat_user_message("The sky is"), "The sky is");
        assert_eq!(chat_user_message(""), "");
        assert_eq!(chat_choice(" New Zealand"), "New Zealand");
        assert_eq!(chat_choice("blue "), "blue ");
        let scored = chat_item(&quick("Why?", &[" a", " b"], 1));
        assert_eq!(scored.context, "Why?");
        assert_eq!(scored.choices, ["a", "b"]);
        assert_eq!(scored.label, 1);
    }

    fn said(answer: &str, choices: &[&str], label: usize) -> SaidVerdict {
        let choices: Vec<String> = choices.iter().map(|choice| choice.to_string()).collect();
        said_verdict(answer, &choices, label)
    }

    #[test]
    fn said_is_correct_only_when_the_correct_choice_comes_first() {
        use SaidVerdict::{Correct, Neither, Wrong};
        let capitals = [" Rome", " Madrid", " Paris", " London"];
        // The correct choice first, or alone.
        assert_eq!(said("Paris", &capitals, 2), Correct);
        assert_eq!(
            said("The capital of France is Paris.", &capitals, 2),
            Correct
        );
        // A wrong choice first, or alone.
        assert_eq!(said("The capital of France is Rome.", &capitals, 2), Wrong);
        // Both: whichever comes first decides.
        assert_eq!(said("Paris, not London or Rome.", &capitals, 2), Correct);
        assert_eq!(said("London. Or maybe Paris?", &capitals, 2), Wrong);
        // Neither.
        assert_eq!(
            said("France is a country in Europe.", &capitals, 2),
            Neither
        );
        assert_eq!(said("", &capitals, 2), Neither);
        // Case does not matter, in the answer or in the choice.
        assert_eq!(said("PARIS!", &capitals, 2), Correct);
        assert_eq!(said("it is paris", &capitals, 2), Correct);
        assert_eq!(said("a puppy", &[" Puppy", " Kitten"], 0), Correct);
    }

    #[test]
    fn said_matches_whole_words() {
        use SaidVerdict::{Correct, Neither, Wrong};
        let animals = [" cat", " dog"];
        assert_eq!(said("A cat.", &animals, 0), Correct);
        assert_eq!(said("\"cat\"", &animals, 0), Correct);
        assert_eq!(said("Cats and catalogs", &animals, 0), Neither);
        assert_eq!(said("A bobcat", &animals, 0), Neither);
        assert_eq!(said("Hotdogs, then a cat", &animals, 0), Correct);
        // `men` is not said by `mens`, and `children` not by `childrens`.
        let plurals = [" mans", " mens", " men"];
        assert_eq!(said("The plural is men.", &plurals, 2), Correct);
        assert_eq!(said("The plural is mens.", &plurals, 2), Wrong);
        // Multi-word choices, over any whitespace.
        let places = [" New Zealand", " New York", " Zealand"];
        assert_eq!(said("It is in New Zealand.", &places, 0), Correct);
        assert_eq!(said("It is in new\nzealand", &places, 0), Correct);
        assert_eq!(
            said("It is in New York, not New Zealand.", &places, 0),
            Wrong
        );
        assert_eq!(said("It is new. Zealand is far.", &places, 0), Wrong);
        assert_eq!(said("Newer Zealand", &places[..2], 0), Neither);
        // At one place, the longer choice is what was said.
        assert_eq!(said("New Zealand", &[" New", " New Zealand"], 0), Wrong);
        assert_eq!(said("New Zealand", &[" New", " New Zealand"], 1), Correct);
        assert_eq!(said("New shoes", &[" New", " New Zealand"], 0), Correct);
    }

    #[test]
    fn said_matches_digits_as_whole_numbers() {
        use SaidVerdict::{Correct, Neither, Wrong};
        let sums = [" 15", " 150", " 5", " 51"];
        assert_eq!(said("15", &sums, 0), Correct);
        assert_eq!(said("The answer is 15.", &sums, 0), Correct);
        assert_eq!(said("7 + 8 = 15", &sums, 0), Correct);
        assert_eq!(said("=15", &sums, 0), Correct);
        assert_eq!(said("15, I think", &sums, 0), Correct);
        assert_eq!(said("(15)", &sums, 0), Correct);
        // Part of a longer number, a decimal, or a thousands group is another number.
        assert_eq!(said("150", &sums, 0), Wrong);
        assert_eq!(said("It is 150.", &sums[..1], 0), Neither);
        assert_eq!(said("1.15", &sums[..1], 0), Neither);
        assert_eq!(said("15.5", &sums[..1], 0), Neither);
        assert_eq!(said("15,000", &sums[..1], 0), Neither);
        assert_eq!(said("2,150", &[" 150"], 0), Neither);
        assert_eq!(said("x15 and 15th", &sums[..1], 0), Neither);
        // A list is not a thousands group.
        assert_eq!(said("14,15,16", &sums[..1], 0), Correct);
        assert_eq!(said("14, 15, 16", &sums[..1], 0), Correct);
        // The first whole number that is a choice decides.
        assert_eq!(said("5 + 10 = 15", &sums, 0), Wrong);
        assert_eq!(said("10 + 5 = 15", &sums, 2), Correct);
    }

    #[test]
    fn repeated_ngrams_are_found() {
        assert!(!has_repeated_ngram(&[], 4));
        assert!(!has_repeated_ngram(&[1, 2, 3, 4], 4));
        assert!(!has_repeated_ngram(&[1, 2, 3, 4, 1, 2, 3, 5], 4));
        assert!(has_repeated_ngram(&[1, 2, 3, 4, 9, 1, 2, 3, 4], 4));
        assert!(has_repeated_ngram(&[7, 7, 7, 7, 7], 4));
        assert!(!has_repeated_ngram(&[7, 7, 7, 7], 4));
    }

    #[test]
    fn generated_answers_are_counted_and_sampled() {
        let items: Vec<BenchItem> = (0..50)
            .map(|index| BenchItem {
                id: format!("q{index}"),
                ..quick("What is the capital of France?", &[" Rome", " Paris"], 1)
            })
            .collect();
        // Item 0 says it and stops; item 1 says the wrong one and runs to the cap, looping;
        // the rest say nothing and stop at once.
        let mut answers = vec![(Vec::new(), String::new()); 50];
        answers[0] = (vec![5, 6, 7], "It is Paris.".to_string());
        answers[1] = (vec![1, 2, 3, 4, 1, 2, 3, 4], "Rome Rome".to_string());
        let score = summarize_generated(&items, &answers, 8);
        assert_eq!(score.max_new, 8);
        assert!((score.said - 1.0 / 50.0).abs() < 1e-9, "{score:?}");
        assert!(
            (score.said_and_stopped - 1.0 / 50.0).abs() < 1e-9,
            "{score:?}"
        );
        // The right answer inside one that runs to the cap is said, and not said and stopped.
        let mut rambling = answers.clone();
        rambling[2] = (vec![9; 8], "Paris Paris Paris".to_string());
        let loose = summarize_generated(&items, &rambling, 8);
        assert!((loose.said - 2.0 / 50.0).abs() < 1e-9, "{loose:?}");
        assert!(
            (loose.said_and_stopped - 1.0 / 50.0).abs() < 1e-9,
            "{loose:?}"
        );
        assert!((score.stopped - 49.0 / 50.0).abs() < 1e-9, "{score:?}");
        assert!((score.repeated - 1.0 / 50.0).abs() < 1e-9, "{score:?}");
        assert!((score.mean_tokens - 11.0 / 50.0).abs() < 1e-9, "{score:?}");
        assert_eq!(score.samples.len(), 20);
        assert_eq!(score.samples[0].id, "q0");
        assert_eq!(score.samples[0].question, "What is the capital of France?");
        assert_eq!(score.samples[0].correct, "Paris");
        assert_eq!(score.samples[0].answer, "It is Paris.");
        assert_eq!(score.samples[0].verdict, SaidVerdict::Correct);
        assert!(score.samples[0].stopped);
        assert_eq!(score.samples[19].id, "q47");
        // Fewer items than samples: every item is a sample.
        let few = summarize_generated(&items[..3], &answers[..3], 8);
        assert_eq!(few.samples.len(), 3);
        assert_eq!(few.samples[1].verdict, SaidVerdict::Wrong);
        assert!(!few.samples[1].stopped);
        assert_eq!(few.samples[2].verdict, SaidVerdict::Neither);
    }

    fn report(format: BenchFormat, generated: Option<GeneratedScore>) -> BenchReport {
        let score = TaskScore {
            items: 80,
            acc: 0.3375,
            acc_norm: 0.3,
            generated,
        };
        BenchReport {
            checkpoint: "runs/x".into(),
            format,
            loops: vec![1],
            tasks: BTreeMap::from([("quick".into(), BTreeMap::from([("r1".into(), score)]))]),
            chance: BTreeMap::from([("quick".into(), 0.25)]),
            headline: BTreeMap::from([("quick".into(), "acc_norm".into())]),
            mean: BTreeMap::from([("r1".into(), 0.3)]),
            seconds: 5.0,
        }
    }

    #[test]
    fn a_plain_report_without_answers_has_the_fields_it_always_had() {
        // The report `loopmind bench` wrote before formats and generated answers.
        let old = r#"{
  "checkpoint": "runs/x",
  "loops": [
    1
  ],
  "tasks": {
    "quick": {
      "r1": {
        "items": 80,
        "acc": 0.3375,
        "acc_norm": 0.3
      }
    }
  },
  "chance": {
    "quick": 0.25
  },
  "headline": {
    "quick": "acc_norm"
  },
  "mean": {
    "r1": 0.3
  },
  "seconds": 5.0
}"#;
        let plain = report(BenchFormat::Plain, None);
        assert_eq!(serde_json::from_str::<BenchReport>(old).unwrap(), plain);
        assert_eq!(serde_json::to_string_pretty(&plain).unwrap(), old);
        let markdown = bench_markdown(&plain);
        assert!(markdown.starts_with("# Benchmarks of runs/x, plain format\n"));
        assert!(markdown.contains("| quick | acc_norm | 80 | 25.0 | 30.0 |"));
        assert!(!markdown.contains("Generated answers"));
    }

    #[test]
    fn a_chat_report_with_answers_round_trips_and_gets_a_second_table() {
        let items = [quick("What is 3 + 4?", &[" 7", " 12"], 0)];
        let generated = summarize_generated(&items, &[(vec![1, 2], "7".to_string())], 32);
        let chat = report(BenchFormat::Chat, Some(generated));
        let json = serde_json::to_string_pretty(&chat).unwrap();
        assert!(json.contains("\"format\": \"chat\""));
        assert!(json.contains("\"verdict\": \"correct\""));
        assert_eq!(serde_json::from_str::<BenchReport>(&json).unwrap(), chat);
        let markdown = bench_markdown(&chat);
        assert!(markdown.starts_with("# Benchmarks of runs/x, chat format\n"));
        assert!(markdown.contains("| quick | acc_norm | 80 | 25.0 | 30.0 |"));
        assert!(markdown.contains("## Generated answers"));
        assert!(markdown.contains("at most 32 new tokens, repetition penalty 1.1"));
        assert!(markdown.contains("| quick | 1 | 80 | 100.0 | 100.0 | 100.0 | 0.0 | 2.0 |"));
        // A report written before `said_and_stopped` existed still loads, with it at 0.
        let older = json.replace("\"said_and_stopped\": 1.0,", "");
        assert_ne!(older, json);
        let loaded = serde_json::from_str::<BenchReport>(&older).unwrap();
        let score = loaded.tasks["quick"]["r1"].generated.as_ref().unwrap();
        assert_eq!((score.said, score.said_and_stopped), (1.0, 0.0));
    }

    #[test]
    fn formats_parse_by_name() {
        assert_eq!("plain".parse(), Ok(BenchFormat::Plain));
        assert_eq!("chat".parse(), Ok(BenchFormat::Chat));
        assert!("Chat".parse::<BenchFormat>().is_err());
        assert_eq!(BenchFormat::default(), BenchFormat::Plain);
        assert_eq!(BenchFormat::Chat.to_string(), "chat");
    }

    #[test]
    fn plain_answers_stop_at_a_newline_and_chat_answers_at_the_end_of_the_turn() {
        let tokenizer = tokenizer();
        let id = |name: &str| tokenizer.token_id(name).unwrap();
        assert_eq!(
            stop_tokens(&tokenizer, BenchFormat::Chat).unwrap(),
            [id(IM_END), id(EOS)]
        );
        let plain = stop_tokens(&tokenizer, BenchFormat::Plain).unwrap();
        assert_eq!(plain[0], id(EOS));
        assert!(plain.contains(&tokenizer.encode("\n").unwrap()[0]));
        assert!(!plain.contains(&id(IM_END)));
        for stop in &plain[1..] {
            assert!(tokenizer.decode(&[*stop]).unwrap().contains('\n'));
        }
        assert!(!plain.contains(&tokenizer.encode(" Paris").unwrap()[0]));
    }
}
