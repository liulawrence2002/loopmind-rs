//! Weight studies: which weights carry right and wrong answers, and how changing their
//! values changes what the model says and samples. See `docs/weight-study.md`.
//!
//! The answers are benchmark items from `data/bench` (see [`crate::bench`]). Each item
//! becomes a *contrast*: the correct choice against the wrong choice the unedited model
//! scores highest. Its *margin* is `logprob(correct) - logprob(wrong)`, so the model is
//! right on the item when the margin is positive.
//!
//! - [`attribute`] takes the gradient of every item's margin with respect to every weight.
//!   `gradient * weight` is the first-order estimate of how much that weight contributes to
//!   the margin: positive pushes toward the correct answer.
//! - [`perturb`] edits the weight values (pruning small weights, dropping mantissa bits,
//!   quantizing, keeping only signs, flipping bits) and measures the answers, the held-out
//!   loss, and sampled generation under the same random draws.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use loopmind_data::{EpochCursor, PretrainBatch, PretrainLoader, SftBatch, SftRow};
use loopmind_model::{NamedTensor, PretrainEngine, TrainRng};
use loopmind_tokenizer::{LoopTokenizer, PAD};
use serde::{Deserialize, Serialize};

use crate::bench::{choice_rows, read_task, score, BenchItem};
use crate::run::{load_inference, resolve_checkpoint};
use crate::TrainError;

/// Rows are padded to a multiple of this many tokens.
pub const PAD_MULTIPLE: usize = 8;

#[derive(Debug, Clone)]
pub struct StudyOptions {
    pub checkpoint: PathBuf,
    pub bench_dir: PathBuf,
    pub tasks: Vec<String>,
    /// Items per task, 0 for all. Taken evenly across the task's groups.
    pub limit: usize,
    pub loops: usize,
    pub device: String,
    pub tokenizer: PathBuf,
    /// A prepared pretrain directory; its `val/` shards give held-out loss and prompts.
    pub data_dir: PathBuf,
    pub seed: u64,
}

/// One answer the model can get right or wrong.
#[derive(Debug, Clone)]
pub struct Contrast {
    pub id: String,
    /// Task, or BLiMP paradigm.
    pub group: String,
    pub good: SftRow,
    pub bad: SftRow,
}

/// A checkpoint loaded for a study, with one contrast per benchmark item.
pub struct Loaded {
    pub engine: PretrainEngine,
    pub pad: u16,
    pub contrasts: Vec<Contrast>,
    pub checkpoint: PathBuf,
}

/// `blimp-<paradigm>-<index>` groups by paradigm; other items group by task.
fn group_of(item: &BenchItem) -> String {
    if item.task == "blimp" {
        let rest = item.id.strip_prefix("blimp-").unwrap_or(&item.id);
        if let Some((paradigm, _)) = rest.rsplit_once('-') {
            return format!("blimp/{paradigm}");
        }
    }
    item.task.clone()
}

/// The first `limit` items of a task, taken round-robin across its groups.
fn spread(items: Vec<BenchItem>, limit: usize) -> Vec<BenchItem> {
    if limit == 0 || items.len() <= limit {
        return items;
    }
    let mut groups: Vec<(String, std::collections::VecDeque<BenchItem>)> = Vec::new();
    for item in items {
        let group = group_of(&item);
        match groups.iter_mut().find(|(name, _)| *name == group) {
            Some((_, queue)) => queue.push_back(item),
            None => groups.push((group, std::collections::VecDeque::from([item]))),
        }
    }
    let mut picked = Vec::with_capacity(limit);
    while picked.len() < limit {
        for (_, queue) in &mut groups {
            if picked.len() < limit {
                picked.extend(queue.pop_front());
            }
        }
    }
    picked
}

/// Load the checkpoint and build one contrast per item: the correct choice against the
/// wrong choice this model scores highest.
pub fn load(options: &StudyOptions) -> Result<Loaded, TrainError> {
    let tokenizer = LoopTokenizer::from_file(&options.tokenizer)
        .map_err(|error| TrainError::new(error.to_string()))?;
    let pad = tokenizer
        .token_id(PAD)
        .and_then(|id| u16::try_from(id).ok())
        .ok_or_else(|| TrainError::new("tokenizer has no <|pad|> under u16"))?;
    let checkpoint = resolve_checkpoint(&options.checkpoint)?;
    let engine = load_inference(&checkpoint, &options.device)?;
    let context = engine.config().context_length;
    let mut contrasts = Vec::new();
    for task in &options.tasks {
        let items = spread(read_task(&options.bench_dir, task, 0)?, options.limit);
        let items: Vec<BenchItem> = items
            .into_iter()
            .filter(|item| item.choices.len() >= 2)
            .collect();
        let rows = choice_rows(&tokenizer, &items, context)?;
        let scores = score(&engine, &rows, items.len(), options.loops, pad, 8192)?;
        for (index, item) in items.iter().enumerate() {
            let wrong = (0..item.choices.len())
                .filter(|choice| *choice != item.label)
                .max_by(|left, right| scores[index][*left].0.total_cmp(&scores[index][*right].0))
                .expect("an item has at least two choices");
            let row = |choice: usize| {
                rows.iter()
                    .find(|row| row.item == index && row.choice == choice)
                    .map(|row| row.row.clone())
                    .expect("every choice has a row")
            };
            contrasts.push(Contrast {
                id: item.id.clone(),
                group: group_of(item),
                good: row(item.label),
                bad: row(wrong),
            });
        }
    }
    if contrasts.is_empty() {
        return Err(TrainError::new("no items to study"));
    }
    Ok(Loaded {
        engine,
        pad,
        contrasts,
        checkpoint,
    })
}

/// `logprob(correct) - logprob(wrong)` for every contrast, without gradients.
pub fn margins(
    engine: &PretrainEngine,
    contrasts: &[Contrast],
    loops: usize,
    pad: u16,
) -> Result<Vec<f32>, TrainError> {
    Ok(answer_scores(engine, contrasts, loops, pad)?.0)
}

/// Every contrast's margin, and the log-probability of its correct answer alone.
///
/// A margin can widen while the correct answer becomes less likely, if the wrong answer
/// falls faster. Reporting both shows which happened.
pub fn answer_scores(
    engine: &PretrainEngine,
    contrasts: &[Contrast],
    loops: usize,
    pad: u16,
) -> Result<(Vec<f32>, Vec<f32>), TrainError> {
    let mut margins = Vec::with_capacity(contrasts.len());
    let mut correct = Vec::with_capacity(contrasts.len());
    for chunk in contrasts.chunks(64) {
        let rows: Vec<SftRow> = chunk
            .iter()
            .flat_map(|contrast| [contrast.good.clone(), contrast.bad.clone()])
            .collect();
        let batch = SftBatch::from_rows(&rows, pad, PAD_MULTIPLE);
        let scored = engine.score_rows(&batch, loops)?;
        for pair in scored.chunks(2) {
            margins.push(pair[0].0 - pair[1].0);
            correct.push(pair[0].0);
        }
    }
    Ok((margins, correct))
}

/// Each contrast's routing fingerprint: per core layer, the share of routing slots each
/// expert received over both of its rows. It changes when any token changes experts.
pub fn routes(
    engine: &PretrainEngine,
    contrasts: &[Contrast],
    loops: usize,
    pad: u16,
) -> Vec<Vec<f32>> {
    contrasts
        .iter()
        .map(|contrast| {
            let batch = SftBatch::from_rows(
                &[contrast.good.clone(), contrast.bad.clone()],
                pad,
                PAD_MULTIPLE,
            );
            engine
                .expert_slots(&batch, loops)
                .into_iter()
                .flatten()
                .collect()
        })
        .collect()
}

/// (share of items with any routing change, mean share of routing slots that moved)
/// between two sets of routing fingerprints. The second is a lower bound: two moves that
/// cancel within one item are not seen.
pub fn routing_change(before: &[Vec<f32>], after: &[Vec<f32>], layers: usize) -> (f64, f64) {
    let (mut items, mut slots) = (0usize, 0.0f64);
    for (old, new) in before.iter().zip(after) {
        let moved: f64 = old
            .iter()
            .zip(new)
            .map(|(x, y)| f64::from((x - y).abs()))
            .sum::<f64>()
            / 2.0
            / layers.max(1) as f64;
        items += usize::from(old != new);
        slots += moved;
    }
    let count = before.len().max(1) as f64;
    (items as f64 / count, slots / count)
}

/// `0.0123`, or scientific notation for a value too large to read otherwise.
fn readable(value: f64) -> String {
    if !value.is_finite() {
        "not finite".into()
    } else if value.abs() >= 1000.0 {
        format!("{value:.1e}")
    } else {
        format!("{value:.4}")
    }
}

/// The share of margins above zero.
pub fn accuracy(margins: &[f32]) -> f64 {
    margins.iter().filter(|margin| **margin > 0.0).count() as f64 / margins.len().max(1) as f64
}

/// The mean of `values`, 0 for none.
pub fn mean(values: &[f32]) -> f64 {
    values.iter().map(|value| f64::from(*value)).sum::<f64>() / values.len().max(1) as f64
}

/// The part of the model a tensor belongs to: `embed`, `norms`, `<stage>.<layer>.attn`,
/// `<stage>.<layer>.ffn`, `core.<layer>.router`, or `core.<layer>.experts`.
pub fn component(name: &str) -> String {
    if name.ends_with(".gamma") {
        return "norms".into();
    }
    let parts: Vec<&str> = name.split('.').collect();
    match parts.as_slice() {
        ["embed", ..] => "embed".into(),
        [stage, layer, "attn", ..] => format!("{stage}.{layer}.attn"),
        [stage, layer, "ffn", ..] => format!("{stage}.{layer}.ffn"),
        [stage, layer, "moe", "router", ..] => format!("{stage}.{layer}.router"),
        [stage, layer, "moe", "experts", ..] => format!("{stage}.{layer}.experts"),
        _ => parts[0].to_string(),
    }
}

/// `core.<layer>.experts.<index>` for an expert's tensors.
fn expert(name: &str) -> Option<String> {
    let parts: Vec<&str> = name.split('.').collect();
    match parts.as_slice() {
        [stage, layer, "moe", "experts", index, ..] => {
            Some(format!("{stage}.{layer}.expert.{index:0>2}"))
        }
        _ => None,
    }
}

/// Weight matrices: everything except the normalization gains.
pub fn is_matrix(tensor: &NamedTensor) -> bool {
    tensor.shape.len() >= 2
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartScore {
    pub name: String,
    pub weights: u64,
    /// Mean over items of `sum |gradient * weight|`: how much the margin leans on this part.
    pub importance: f64,
    /// This part's share of the whole model's importance.
    pub share: f64,
    /// Mean of `sum gradient * weight` over items the model gets right. Positive supports
    /// the correct answer.
    pub support_when_right: f64,
    /// The same over items the model gets wrong. Negative pushes toward the wrong answer.
    pub support_when_wrong: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MagnitudeBucket {
    /// Weights from this fraction of the magnitude ranking, smallest first.
    pub from: f64,
    pub to: f64,
    pub largest_weight: f32,
    /// Share of the model's importance held by these weights.
    pub importance_share: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AblationCheck {
    pub name: String,
    /// Change in the mean margin the gradients predict for shrinking this part's weights
    /// by 10%: `-0.1 * sum gradient * weight`.
    pub predicted_shrink: f64,
    /// The measured change for that 10% shrink.
    pub measured_shrink: f64,
    /// Ten times the measured change for a 1% shrink: the same scale, closer to the
    /// small-change limit the gradients describe.
    pub measured_small: f64,
    /// Share of items where the 1% shrink changed which experts some token was routed to.
    pub rerouted: f64,
    /// Over items whose routing did not change under the 1% shrink: correlation between
    /// each item's predicted and measured margin change.
    pub fit_same_route: f64,
    /// Mean absolute gap between measured and predicted margin change at 1%, for items
    /// whose routing stayed the same and for items whose routing changed.
    pub gap_same_route: f64,
    pub gap_rerouted: f64,
    /// The measured change for zeroing the part. Gradients describe small changes, so
    /// this is not predicted.
    pub measured_zero: f64,
    pub accuracy_zeroed: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttributionReport {
    pub checkpoint: String,
    pub loops: usize,
    pub items: usize,
    pub accuracy: f64,
    pub mean_margin_right: f64,
    pub mean_margin_wrong: f64,
    pub groups: BTreeMap<String, GroupScore>,
    pub components: Vec<PartScore>,
    pub experts: Vec<PartScore>,
    pub magnitude: Vec<MagnitudeBucket>,
    /// Fraction of weights that hold 50%, 90%, and 99% of the importance.
    pub concentration: BTreeMap<String, f64>,
    pub ablations: Vec<AblationCheck>,
    /// Correlation between the predicted and measured effects of the 10% shrink.
    pub ablation_correlation: f64,
    /// The same for the 1% shrink.
    pub small_correlation: f64,
    pub seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupScore {
    pub items: usize,
    pub accuracy: f64,
    pub mean_margin: f64,
}

fn zeros_like(weights: &[NamedTensor]) -> Vec<Vec<f32>> {
    weights
        .iter()
        .map(|tensor| vec![0.0; tensor.values.len()])
        .collect()
}

fn by_group(contrasts: &[Contrast], margins: &[f32]) -> BTreeMap<String, GroupScore> {
    let mut groups: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (contrast, margin) in contrasts.iter().zip(margins) {
        groups
            .entry(contrast.group.clone())
            .or_default()
            .push(*margin);
    }
    groups
        .into_iter()
        .map(|(name, values)| {
            let score = GroupScore {
                items: values.len(),
                accuracy: accuracy(&values),
                mean_margin: mean(&values),
            };
            (name, score)
        })
        .collect()
}

fn correlation(left: &[f64], right: &[f64]) -> f64 {
    let n = left.len().min(right.len()) as f64;
    if n < 2.0 {
        return 0.0;
    }
    let (mean_left, mean_right) = (left.iter().sum::<f64>() / n, right.iter().sum::<f64>() / n);
    let mut cov = 0.0;
    let (mut var_left, mut var_right) = (0.0, 0.0);
    for (x, y) in left.iter().zip(right) {
        cov += (x - mean_left) * (y - mean_right);
        var_left += (x - mean_left).powi(2);
        var_right += (y - mean_right).powi(2);
    }
    if var_left <= 0.0 || var_right <= 0.0 {
        return 0.0;
    }
    cov / (var_left.sqrt() * var_right.sqrt())
}

/// Attribute every item's margin to every weight.
pub fn attribute(options: &StudyOptions) -> Result<AttributionReport, TrainError> {
    let started = Instant::now();
    let Loaded {
        mut engine,
        pad,
        contrasts,
        checkpoint,
    } = load(options)?;
    let loops = options.loops;
    let base_margins = margins(&engine, &contrasts, loops, pad)?;
    let weights = engine.export_weights()?;
    let (mut right, mut wrong, mut importance) = (
        zeros_like(&weights),
        zeros_like(&weights),
        zeros_like(&weights),
    );
    let (mut n_right, mut n_wrong) = (0usize, 0usize);
    // Each item's `sum gradient * weight` per tensor, for per-item predictions later.
    let mut item_sums: Vec<Vec<f32>> = Vec::with_capacity(contrasts.len());
    for (index, contrast) in contrasts.iter().enumerate() {
        let batch = SftBatch::from_rows(
            &[contrast.good.clone(), contrast.bad.clone()],
            pad,
            PAD_MULTIPLE,
        );
        let (rows, grads) = engine.logprob_gradients(&batch, &[1.0, -1.0], loops)?;
        let is_right = rows[0] - rows[1] > 0.0;
        if is_right {
            n_right += 1;
        } else {
            n_wrong += 1;
        }
        let signed = if is_right { &mut right } else { &mut wrong };
        let mut sums = Vec::with_capacity(grads.len());
        for (tensor, grad) in grads.iter().enumerate() {
            let values = &weights[tensor].values;
            let (signed, absolute) = (&mut signed[tensor], &mut importance[tensor]);
            let mut sum = 0.0f64;
            for (slot, (gradient, weight)) in grad.values.iter().zip(values).enumerate() {
                let product = gradient * weight;
                signed[slot] += product;
                absolute[slot] += product.abs();
                sum += f64::from(product);
            }
            sums.push(sum as f32);
        }
        item_sums.push(sums);
        if (index + 1) % 100 == 0 {
            println!(
                "attribute {}/{} items, {:.0}s",
                index + 1,
                contrasts.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    let items = contrasts.len() as f64;
    let total: f64 = importance
        .iter()
        .flat_map(|tensor| tensor.iter())
        .map(|value| f64::from(*value))
        .sum::<f64>()
        / items;
    let part_scores = |key: &dyn Fn(&str) -> Option<String>| -> Vec<PartScore> {
        let mut parts: BTreeMap<String, (u64, f64, f64, f64)> = BTreeMap::new();
        for (index, tensor) in weights.iter().enumerate() {
            let Some(name) = key(&tensor.name) else {
                continue;
            };
            let entry = parts.entry(name).or_default();
            let sum = |values: &[f32]| values.iter().map(|value| f64::from(*value)).sum::<f64>();
            entry.0 += tensor.values.len() as u64;
            entry.1 += sum(&importance[index]);
            entry.2 += sum(&right[index]);
            entry.3 += sum(&wrong[index]);
        }
        let mut scores: Vec<PartScore> = parts
            .into_iter()
            .map(|(name, (count, abs, when_right, when_wrong))| PartScore {
                name,
                weights: count,
                importance: abs / items,
                share: abs / items / total.max(f64::MIN_POSITIVE),
                support_when_right: when_right / n_right.max(1) as f64,
                support_when_wrong: when_wrong / n_wrong.max(1) as f64,
            })
            .collect();
        scores.sort_by(|left, right| right.importance.total_cmp(&left.importance));
        scores
    };
    let components = part_scores(&|name| Some(component(name)));
    let experts = part_scores(&expert);

    // Importance against weight magnitude, and how concentrated the importance is.
    let mut ranked: Vec<(f32, f32)> = weights
        .iter()
        .zip(&importance)
        .filter(|(tensor, _)| is_matrix(tensor))
        .flat_map(|(tensor, scores)| {
            tensor
                .values
                .iter()
                .zip(scores)
                .map(|(weight, score)| (weight.abs(), *score))
        })
        .collect();
    let matrix_total: f64 = ranked.iter().map(|(_, score)| f64::from(*score)).sum();
    ranked.sort_by(|left, right| left.0.total_cmp(&right.0));
    let edges = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0];
    let magnitude = edges
        .windows(2)
        .map(|edge| {
            let (from, to) = (
                (edge[0] * ranked.len() as f64) as usize,
                ((edge[1] * ranked.len() as f64) as usize).min(ranked.len()),
            );
            let slice = &ranked[from..to];
            MagnitudeBucket {
                from: edge[0],
                to: edge[1],
                largest_weight: slice.last().map_or(0.0, |entry| entry.0),
                importance_share: slice
                    .iter()
                    .map(|(_, score)| f64::from(*score))
                    .sum::<f64>()
                    / matrix_total.max(f64::MIN_POSITIVE),
            }
        })
        .collect();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
    let mut concentration = BTreeMap::new();
    let mut running = 0.0;
    let mut targets = [0.5, 0.9, 0.99].into_iter().peekable();
    for (index, (_, score)) in ranked.iter().enumerate() {
        running += f64::from(*score);
        while let Some(target) = targets.peek() {
            if running >= target * matrix_total {
                concentration.insert(
                    format!("{:.0}%", target * 100.0),
                    (index + 1) as f64 / ranked.len() as f64,
                );
                targets.next();
            } else {
                break;
            }
        }
    }
    drop(ranked);

    // Check the first-order estimate where it should hold: shrink a part by 10% and compare
    // the measured change in the mean margin with -0.1 * sum of gradient * weight. Zeroing
    // the part is measured too, as the large change the gradients do not describe.
    let mut targets: Vec<String> = components
        .iter()
        .filter(|part| part.name != "embed" && part.name != "norms")
        .map(|part| part.name.clone())
        .collect();
    targets.extend(experts.iter().take(6).map(|part| part.name.clone()));
    targets.extend(experts.iter().rev().take(3).map(|part| part.name.clone()));
    let base_mean = mean(&base_margins);
    let base_routes = routes(&engine, &contrasts, loops, pad);
    let mut ablations = Vec::new();
    for target in targets {
        let belongs =
            |name: &str| component(name) == target || expert(name).as_deref() == Some(&target);
        let mut predicted_shrink = 0.0f64;
        let (mut shrunk, mut zeroed, mut nudged) =
            (weights.clone(), weights.clone(), weights.clone());
        for index in 0..weights.len() {
            if !belongs(&weights[index].name) {
                continue;
            }
            let sum = |values: &[f32]| values.iter().map(|value| f64::from(*value)).sum::<f64>();
            predicted_shrink -= 0.1 * (sum(&right[index]) + sum(&wrong[index])) / items;
            shrunk[index]
                .values
                .iter_mut()
                .for_each(|value| *value *= 0.9);
            zeroed[index]
                .values
                .iter_mut()
                .for_each(|value| *value = 0.0);
            nudged[index]
                .values
                .iter_mut()
                .for_each(|value| *value *= 0.99);
        }
        engine.import_weights(&shrunk)?;
        let after_shrink = margins(&engine, &contrasts, loops, pad)?;
        engine.import_weights(&nudged)?;
        let after_nudge = margins(&engine, &contrasts, loops, pad)?;
        let nudged_routes = routes(&engine, &contrasts, loops, pad);
        // Per item: the gradient's prediction for the 1% shrink against what happened,
        // split by whether any token was sent to different experts.
        let mut same: Vec<(f64, f64)> = Vec::new();
        let mut moved: Vec<(f64, f64)> = Vec::new();
        for item in 0..contrasts.len() {
            let predicted: f64 = (0..weights.len())
                .filter(|index| belongs(&weights[*index].name))
                .map(|index| -0.01 * f64::from(item_sums[item][index]))
                .sum();
            let measured = f64::from(after_nudge[item]) - f64::from(base_margins[item]);
            if base_routes[item] == nudged_routes[item] {
                same.push((predicted, measured));
            } else {
                moved.push((predicted, measured));
            }
        }
        let gap = |pairs: &[(f64, f64)]| {
            pairs.iter().map(|(p, m)| (m - p).abs()).sum::<f64>() / pairs.len().max(1) as f64
        };
        let (same_predicted, same_measured): (Vec<f64>, Vec<f64>) = same.iter().copied().unzip();
        engine.import_weights(&zeroed)?;
        let after_zero = margins(&engine, &contrasts, loops, pad)?;
        ablations.push(AblationCheck {
            name: target,
            predicted_shrink,
            measured_shrink: mean(&after_shrink) - base_mean,
            measured_small: 10.0 * (mean(&after_nudge) - base_mean),
            rerouted: moved.len() as f64 / contrasts.len() as f64,
            fit_same_route: correlation(&same_predicted, &same_measured),
            gap_same_route: gap(&same),
            gap_rerouted: gap(&moved),
            measured_zero: mean(&after_zero) - base_mean,
            accuracy_zeroed: accuracy(&after_zero),
        });
    }
    engine.import_weights(&weights)?;
    let ablation_correlation = correlation(
        &ablations
            .iter()
            .map(|check| check.predicted_shrink)
            .collect::<Vec<_>>(),
        &ablations
            .iter()
            .map(|check| check.measured_shrink)
            .collect::<Vec<_>>(),
    );
    let small_correlation = correlation(
        &ablations
            .iter()
            .map(|check| check.predicted_shrink)
            .collect::<Vec<_>>(),
        &ablations
            .iter()
            .map(|check| check.measured_small)
            .collect::<Vec<_>>(),
    );
    let pick = |want_right: bool| -> Vec<f32> {
        base_margins
            .iter()
            .copied()
            .filter(|margin| (*margin > 0.0) == want_right)
            .collect()
    };
    Ok(AttributionReport {
        checkpoint: checkpoint.display().to_string(),
        loops,
        items: contrasts.len(),
        accuracy: accuracy(&base_margins),
        mean_margin_right: mean(&pick(true)),
        mean_margin_wrong: mean(&pick(false)),
        groups: by_group(&contrasts, &base_margins),
        components,
        experts,
        magnitude,
        concentration,
        ablations,
        ablation_correlation,
        small_correlation,
        seconds: started.elapsed().as_secs_f64(),
    })
}

pub fn attribution_markdown(report: &AttributionReport) -> String {
    let mut out = format!(
        "# Weight attribution of {}\n\n{} items at r = {}. The model is right on {:.1}% (mean margin {:+.2} when right, {:+.2} when wrong).\n\n",
        report.checkpoint,
        report.items,
        report.loops,
        100.0 * report.accuracy,
        report.mean_margin_right,
        report.mean_margin_wrong
    );
    out.push_str("## By part of the model\n\nImportance is the mean over items of the summed |gradient × weight|. Support is the signed sum: positive pushes toward the correct answer.\n\n| Part | Weights | Importance share | Support when right | Support when wrong |\n| --- | ---: | ---: | ---: | ---: |\n");
    for part in &report.components {
        out.push_str(&format!(
            "| {} | {} | {:.1}% | {:+.3} | {:+.3} |\n",
            part.name,
            part.weights,
            100.0 * part.share,
            part.support_when_right,
            part.support_when_wrong
        ));
    }
    out.push_str("\n## Importance by weight size\n\nWeight matrices only, ranked by absolute value.\n\n| Weights (by size) | Largest weight in range | Share of importance |\n| --- | ---: | ---: |\n");
    for bucket in &report.magnitude {
        out.push_str(&format!(
            "| {:.0}%–{:.0}% | {:.4} | {:.1}% |\n",
            100.0 * bucket.from,
            100.0 * bucket.to,
            bucket.largest_weight,
            100.0 * bucket.importance_share
        ));
    }
    out.push_str("\nShare of weights that hold a given share of the importance: ");
    let parts: Vec<String> = report
        .concentration
        .iter()
        .map(|(share, fraction)| {
            format!(
                "{share} of importance in {:.2}% of weights",
                100.0 * fraction
            )
        })
        .collect();
    out.push_str(&parts.join("; "));
    out.push_str(".\n\n## Experts\n\nThe ten most and five least important experts.\n\n| Expert | Importance share | Support when right | Support when wrong |\n| --- | ---: | ---: | ---: |\n");
    let shown: Vec<&PartScore> = report
        .experts
        .iter()
        .take(10)
        .chain(report.experts.iter().rev().take(5).rev())
        .collect();
    for part in shown {
        out.push_str(&format!(
            "| {} | {:.2}% | {:+.3} | {:+.3} |\n",
            part.name,
            100.0 * part.share,
            part.support_when_right,
            part.support_when_wrong
        ));
    }
    out.push_str(&format!(
        "\n## Does the estimate hold up?\n\nGradients describe small, smooth changes. Each part's weights are shrunk by 1% and by 10%, and the change in the mean margin is compared with the prediction (the 1% result is multiplied by 10 to share a scale). Correlation with the prediction across parts: {:.2} at 1%, {:.2} at 10%.\n\n| Part | Predicted | Measured, 1% ×10 | Measured, 10% | Measured, zeroed | Accuracy zeroed |\n| --- | ---: | ---: | ---: | ---: | ---: |\n",
        report.small_correlation, report.ablation_correlation
    ));
    for check in &report.ablations {
        out.push_str(&format!(
            "| {} | {:+.4} | {:+.4} | {:+.4} | {:+.3} | {:.1}% |\n",
            check.name,
            check.predicted_shrink,
            check.measured_small,
            check.measured_shrink,
            check.measured_zero,
            100.0 * check.accuracy_zeroed
        ));
    }
    out.push_str("\n## Routing changes\n\nThe router picks each token's experts by a hard top-k choice, which a gradient cannot see. For the 1% shrink of each part: the share of items where some token was sent to different experts, and how well the gradient predicts each item's margin change with and without such a change.\n\n| Part shrunk by 1% | Items rerouted | Per-item fit, same routing | Mean gap, same routing | Mean gap, rerouted |\n| --- | ---: | ---: | ---: | ---: |\n");
    for check in &report.ablations {
        let cell = |present: bool, text: String| if present { text } else { "–".into() };
        let (any_same, any_moved) = (check.rerouted < 1.0, check.rerouted > 0.0);
        out.push_str(&format!(
            "| {} | {:.1}% | {} | {} | {} |\n",
            check.name,
            100.0 * check.rerouted,
            cell(any_same, format!("{:.2}", check.fit_same_route)),
            cell(any_same, format!("{:.4}", check.gap_same_route)),
            cell(any_moved, format!("{:.4}", check.gap_rerouted))
        ));
    }
    out.push_str("\n## By group\n\n| Group | Items | Accuracy | Mean margin |\n| --- | ---: | ---: | ---: |\n");
    for (name, group) in &report.groups {
        out.push_str(&format!(
            "| {name} | {} | {:.1}% | {:+.2} |\n",
            group.items,
            100.0 * group.accuracy,
            group.mean_margin
        ));
    }
    out
}

/// A change to the weight values. Each applies to the weight matrices only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Perturbation {
    /// Zero this fraction of weights, smallest absolute value first, across the whole model.
    PruneSmallest(f64),
    /// Zero this fraction of weights chosen at random.
    PruneRandom(f64),
    /// Keep this many of the 23 mantissa bits and zero the rest.
    MantissaBits(u32),
    /// Round each tensor to this many bits, on a uniform grid up to its largest weight.
    Quantize(u32),
    /// Keep only each weight's sign, scaled by its tensor's mean absolute value.
    SignOnly,
    /// Flip one bit (0 is the lowest mantissa bit, 31 the sign) in this fraction of weights.
    BitFlip { bit: u32, rate: f64 },
}

impl Perturbation {
    pub fn label(&self) -> String {
        match self {
            Self::PruneSmallest(fraction) => {
                format!("zero the smallest {:.0}%", 100.0 * fraction)
            }
            Self::PruneRandom(fraction) => format!("zero a random {:.0}%", 100.0 * fraction),
            Self::MantissaBits(bits) => format!("keep {bits} of 23 mantissa bits"),
            Self::Quantize(bits) => format!("{bits}-bit weights"),
            Self::SignOnly => "signs only (1-bit weights)".into(),
            Self::BitFlip { bit, rate } => {
                let which = match bit {
                    31 => "sign bit".to_string(),
                    23..=30 => format!("exponent bit {}", bit - 23),
                    _ => format!("mantissa bit {bit}"),
                };
                format!("flip the {which} in {:.4}% of weights", 100.0 * rate)
            }
        }
    }

    /// The sweep [`perturb`] runs.
    pub fn sweep() -> Vec<Self> {
        let mut list = Vec::new();
        for fraction in [0.1, 0.3, 0.5, 0.7, 0.9] {
            list.push(Self::PruneSmallest(fraction));
        }
        for fraction in [0.1, 0.3, 0.5] {
            list.push(Self::PruneRandom(fraction));
        }
        for bits in [12, 8, 6, 4, 2, 0] {
            list.push(Self::MantissaBits(bits));
        }
        for bits in [8, 6, 4, 3, 2] {
            list.push(Self::Quantize(bits));
        }
        list.push(Self::SignOnly);
        for (bit, rate) in [
            (31, 0.001),
            (31, 0.01),
            (31, 0.1),
            (22, 0.01),
            (22, 1.0),
            (27, 0.001),
            (30, 0.000_001),
        ] {
            list.push(Self::BitFlip { bit, rate });
        }
        list
    }

    /// The edited weights. `seed` drives the random choices.
    pub fn apply(&self, weights: &[NamedTensor], seed: u64) -> Vec<NamedTensor> {
        let mut edited = weights.to_vec();
        let mut rng = TrainRng::new(mix(seed ^ 0x51ED_BA5E));
        match self {
            Self::PruneSmallest(fraction) => {
                let mut sizes: Vec<f32> = edited
                    .iter()
                    .filter(|tensor| is_matrix(tensor))
                    .flat_map(|tensor| tensor.values.iter().map(|value| value.abs()))
                    .collect();
                let cut = ((fraction * sizes.len() as f64) as usize).min(sizes.len());
                if cut > 0 {
                    let (_, threshold, _) =
                        sizes.select_nth_unstable_by(cut - 1, |left, right| left.total_cmp(right));
                    let threshold = *threshold;
                    for tensor in edited.iter_mut().filter(|tensor| is_matrix(tensor)) {
                        for value in &mut tensor.values {
                            if value.abs() <= threshold {
                                *value = 0.0;
                            }
                        }
                    }
                }
            }
            Self::PruneRandom(fraction) => {
                for tensor in edited.iter_mut().filter(|tensor| is_matrix(tensor)) {
                    for value in &mut tensor.values {
                        if rng.uniform() < *fraction {
                            *value = 0.0;
                        }
                    }
                }
            }
            Self::MantissaBits(bits) => {
                let dropped = 23u32.saturating_sub(*bits);
                let mask = !((1u32 << dropped) - 1);
                for tensor in edited.iter_mut().filter(|tensor| is_matrix(tensor)) {
                    for value in &mut tensor.values {
                        *value = f32::from_bits(value.to_bits() & mask);
                    }
                }
            }
            Self::Quantize(bits) => {
                let levels = ((1u32 << bits.saturating_sub(1)) - 1).max(1) as f32;
                for tensor in edited.iter_mut().filter(|tensor| is_matrix(tensor)) {
                    let scale = tensor
                        .values
                        .iter()
                        .fold(0.0f32, |largest, value| largest.max(value.abs()));
                    if scale > 0.0 {
                        for value in &mut tensor.values {
                            *value = (*value / scale * levels).round() / levels * scale;
                        }
                    }
                }
            }
            Self::SignOnly => {
                for tensor in edited.iter_mut().filter(|tensor| is_matrix(tensor)) {
                    let scale = tensor.values.iter().map(|value| value.abs()).sum::<f32>()
                        / tensor.values.len().max(1) as f32;
                    for value in &mut tensor.values {
                        *value = if *value >= 0.0 { scale } else { -scale };
                    }
                }
            }
            Self::BitFlip { bit, rate } => {
                for tensor in edited.iter_mut().filter(|tensor| is_matrix(tensor)) {
                    for value in &mut tensor.values {
                        if rng.uniform() < *rate {
                            *value = f32::from_bits(value.to_bits() ^ (1u32 << bit));
                        }
                    }
                }
            }
        }
        edited
    }
}

/// One sampled continuation from the unedited model, with what is needed to replay it.
struct BasePath {
    prompt: Vec<u32>,
    /// The uniform draw behind each sampled token.
    draws: Vec<f64>,
    tokens: Vec<u32>,
    /// The unedited model's distribution at each step.
    probs: Vec<Vec<f32>>,
    /// Seed of this path's Gumbel noise, and the unedited model's free-running text under it.
    noise_seed: u64,
    noise_tokens: Vec<u32>,
}

/// Probabilities from logits at a temperature.
pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits
        .iter()
        .map(|logit| ((logit - top) / temperature).exp())
        .collect();
    let total: f32 = probs.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        // A broken model: fall back to uniform so the comparison still runs.
        let uniform = 1.0 / probs.len() as f32;
        probs.iter_mut().for_each(|value| *value = uniform);
        return probs;
    }
    probs.iter_mut().for_each(|value| *value /= total);
    probs
}

/// The token whose slice of the cumulative distribution holds `draw`. The same draw on a
/// nearby distribution gives the same token unless the draw falls where they differ.
pub fn pick(probs: &[f32], draw: f64) -> u32 {
    let mut running = 0.0f64;
    for (index, prob) in probs.iter().enumerate() {
        running += f64::from(*prob);
        if draw < running {
            return index as u32;
        }
    }
    (probs.len() - 1) as u32
}

/// Sample by adding fixed Gumbel noise to each token's log-probability and taking the
/// largest. The noise for a step depends only on `seed` and `step`, so two models share it.
/// A token keeps winning unless its own score, or a rival's, moves by more than their gap.
pub fn pick_with_noise(probs: &[f32], seed: u64, step: usize) -> u32 {
    let stream = mix(seed ^ mix(step as u64 + 1));
    let mut best = (f64::NEG_INFINITY, 0u32);
    for (index, prob) in probs.iter().enumerate() {
        // 53 random bits as a uniform in (0, 1).
        let bits = mix(stream.wrapping_add((index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let draw = ((bits >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let score = f64::from(prob.max(1e-30)).ln() - (-draw.ln()).ln();
        if score > best.0 {
            best = (score, index as u32);
        }
    }
    best.1
}

/// The SplitMix64 finalizer: nearby inputs give unrelated outputs.
pub fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingDrift {
    /// Mean total-variation distance between the two next-token distributions, on the
    /// unedited model's own sampled text. It is the least possible chance that the two
    /// models sample different tokens at a step.
    pub total_variation: f64,
    /// Mean KL divergence from the unedited distribution, in nats.
    pub kl: f64,
    /// Steps where the same random draw gives the same token, on the same text, with the
    /// usual sampler: one uniform draw looked up in the cumulative distribution.
    pub same_token: f64,
    /// The same with Gumbel-noise sampling, where each token has its own fixed noise.
    pub same_token_noise: f64,
    /// Steps where the most likely token is unchanged.
    pub same_top: f64,
    /// Free-running with the same draws: mean number of tokens before the texts differ.
    pub tokens_before_split: f64,
    /// Free-running: share of continuations identical to the end.
    pub identical: f64,
    /// The free-running numbers with Gumbel-noise sampling.
    pub tokens_before_split_noise: f64,
    pub identical_noise: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturbResult {
    pub label: String,
    pub perturbation: Perturbation,
    /// Share of the weight matrices' values that changed.
    pub changed: f64,
    /// Size of the change relative to the weights: `|new - old| / |old|`.
    pub relative_change: f64,
    pub accuracy: f64,
    pub mean_margin: f64,
    /// Items that were right and are now wrong, and the reverse, as shares of all items.
    pub right_to_wrong: f64,
    pub wrong_to_right: f64,
    /// Share of items where some token is routed to different experts than before.
    pub rerouted: f64,
    /// Mean share of routing decisions that changed (a lower bound).
    #[serde(default)]
    pub rerouted_slots: f64,
    pub val_loss: f64,
    pub drift: SamplingDrift,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturbReport {
    pub checkpoint: String,
    pub loops: usize,
    pub items: usize,
    pub temperature: f32,
    pub continuations: usize,
    pub new_tokens: usize,
    pub base_accuracy: f64,
    pub base_mean_margin: f64,
    pub base_val_loss: f64,
    pub results: Vec<PerturbResult>,
    pub seconds: f64,
}

#[derive(Debug, Clone)]
pub struct PerturbOptions {
    pub study: StudyOptions,
    pub prompts: usize,
    pub seeds_per_prompt: usize,
    pub prompt_tokens: usize,
    pub new_tokens: usize,
    pub temperature: f32,
    pub val_sequences: usize,
}

/// Held-out text and sampled continuations of the unedited model, for measuring what an
/// edit did to loss and to sampling.
pub struct Probe {
    val: Vec<PretrainBatch>,
    paths: Vec<BasePath>,
    temperature: f32,
    loops: usize,
}

impl Probe {
    /// Held-out batches, and continuations sampled from `engine` as it is now.
    pub fn new(engine: &PretrainEngine, options: &PerturbOptions) -> Result<Self, TrainError> {
        let loops = options.study.loops;
        let mut loader = PretrainLoader::from_dir(&options.study.data_dir.join("val"), 42)?;
        let mut cursor = EpochCursor::new(42 ^ 0x5A17);
        let mut val = Vec::new();
        for _ in 0..options.val_sequences.div_ceil(4).max(1) {
            val.push(loader.next_batch(4, &mut cursor)?);
        }
        let mut rng = TrainRng::new(mix(options.study.seed ^ 0xD1CE));
        let mut paths = Vec::new();
        for _ in 0..options.prompts {
            let batch = loader.next_batch(1, &mut cursor)?;
            let prompt: Vec<u32> = batch.tokens[..options.prompt_tokens.min(batch.seq_len)]
                .iter()
                .map(|id| u32::from(*id))
                .collect();
            for _ in 0..options.seeds_per_prompt {
                let draws: Vec<f64> = (0..options.new_tokens).map(|_| rng.uniform()).collect();
                let mut ids = prompt.clone();
                let (mut tokens, mut probs) = (Vec::new(), Vec::new());
                for draw in &draws {
                    let step =
                        softmax(&engine.next_token_logits(&ids, loops)?, options.temperature);
                    let token = pick(&step, *draw);
                    ids.push(token);
                    tokens.push(token);
                    probs.push(step);
                }
                let noise_seed = (rng.uniform() * 9.0e15) as u64;
                let mut ids = prompt.clone();
                let mut noise_tokens = Vec::new();
                for step in 0..options.new_tokens {
                    let probs =
                        softmax(&engine.next_token_logits(&ids, loops)?, options.temperature);
                    let token = pick_with_noise(&probs, noise_seed, step);
                    ids.push(token);
                    noise_tokens.push(token);
                }
                paths.push(BasePath {
                    prompt: prompt.clone(),
                    draws,
                    tokens,
                    probs,
                    noise_seed,
                    noise_tokens,
                });
            }
        }
        Ok(Self {
            val,
            paths,
            temperature: options.temperature,
            loops,
        })
    }

    /// The held-out batches the loss is measured on.
    pub fn val_batches(&self) -> &[PretrainBatch] {
        &self.val
    }

    /// Mean next-token loss of `engine` on the held-out batches.
    pub fn val_loss(&self, engine: &PretrainEngine) -> Result<f64, TrainError> {
        let mut total = 0.0;
        for batch in &self.val {
            total += f64::from(engine.validate(batch, self.loops)?);
        }
        Ok(total / self.val.len().max(1) as f64)
    }

    /// How far `engine`'s sampling has moved from the model the paths were drawn from.
    pub fn drift(&self, engine: &PretrainEngine) -> Result<SamplingDrift, TrainError> {
        let (mut tv, mut kl, mut same_token, mut same_top) = (0.0f64, 0.0f64, 0usize, 0usize);
        let (mut steps, mut split_sum, mut identical) = (0usize, 0usize, 0usize);
        let (mut same_noise, mut noise_split_sum, mut noise_identical) = (0usize, 0usize, 0usize);
        for path in &self.paths {
            // On the unedited model's text: compare the two distributions step by step.
            let mut ids = path.prompt.clone();
            for (step, token) in path.tokens.iter().enumerate() {
                let probs = softmax(
                    &engine.next_token_logits(&ids, self.loops)?,
                    self.temperature,
                );
                let base = &path.probs[step];
                tv += 0.5
                    * base
                        .iter()
                        .zip(&probs)
                        .map(|(p, q)| f64::from((p - q).abs()))
                        .sum::<f64>();
                kl += base
                    .iter()
                    .zip(&probs)
                    .filter(|(p, _)| **p > 0.0)
                    .map(|(p, q)| f64::from(*p) * (f64::from(*p) / f64::from(q.max(1e-30))).ln())
                    .sum::<f64>();
                same_token += usize::from(pick(&probs, path.draws[step]) == *token);
                same_noise += usize::from(
                    pick_with_noise(&probs, path.noise_seed, step)
                        == pick_with_noise(base, path.noise_seed, step),
                );
                let top = |values: &[f32]| {
                    values
                        .iter()
                        .enumerate()
                        .max_by(|left, right| left.1.total_cmp(right.1))
                        .map(|(index, _)| index)
                };
                same_top += usize::from(top(base) == top(&probs));
                steps += 1;
                ids.push(*token);
            }
            // Free-running with the same draws: how long the two texts stay the same.
            let mut ids = path.prompt.clone();
            let mut split = path.tokens.len();
            for (step, draw) in path.draws.iter().enumerate() {
                let probs = softmax(
                    &engine.next_token_logits(&ids, self.loops)?,
                    self.temperature,
                );
                let token = pick(&probs, *draw);
                if token != path.tokens[step] {
                    split = step;
                    break;
                }
                ids.push(token);
            }
            split_sum += split;
            identical += usize::from(split == path.tokens.len());
            let mut ids = path.prompt.clone();
            let mut split = path.noise_tokens.len();
            for (step, expected) in path.noise_tokens.iter().enumerate() {
                let probs = softmax(
                    &engine.next_token_logits(&ids, self.loops)?,
                    self.temperature,
                );
                let token = pick_with_noise(&probs, path.noise_seed, step);
                if token != *expected {
                    split = step;
                    break;
                }
                ids.push(token);
            }
            noise_split_sum += split;
            noise_identical += usize::from(split == path.noise_tokens.len());
        }
        let steps = steps.max(1) as f64;
        let count = self.paths.len().max(1) as f64;
        Ok(SamplingDrift {
            total_variation: tv / steps,
            kl: kl / steps,
            same_token: same_token as f64 / steps,
            same_top: same_top as f64 / steps,
            tokens_before_split: split_sum as f64 / count,
            identical: identical as f64 / count,
            same_token_noise: same_noise as f64 / steps,
            tokens_before_split_noise: noise_split_sum as f64 / count,
            identical_noise: noise_identical as f64 / count,
        })
    }
}

/// Size and extent of a weight edit over the matrices: (share changed, relative change).
pub fn edit_size(before: &[NamedTensor], after: &[NamedTensor]) -> (f64, f64) {
    let (mut changed, mut count) = (0u64, 0u64);
    let (mut delta, mut norm) = (0.0f64, 0.0f64);
    for (old, new) in before.iter().zip(after).filter(|(old, _)| is_matrix(old)) {
        for (x, y) in old.values.iter().zip(&new.values) {
            count += 1;
            changed += u64::from(x.to_bits() != y.to_bits());
            let difference = f64::from(*y) - f64::from(*x);
            if difference.is_finite() {
                delta += difference * difference;
            } else {
                delta = f64::INFINITY;
            }
            norm += f64::from(*x) * f64::from(*x);
        }
    }
    (
        changed as f64 / count.max(1) as f64,
        (delta / norm.max(f64::MIN_POSITIVE)).sqrt(),
    )
}

/// Run every perturbation in [`Perturbation::sweep`] against the answers, the held-out loss,
/// and sampled generation.
pub fn perturb(options: &PerturbOptions) -> Result<PerturbReport, TrainError> {
    let started = Instant::now();
    let Loaded {
        mut engine,
        pad,
        contrasts,
        checkpoint,
    } = load(&options.study)?;
    let loops = options.study.loops;
    let weights = engine.export_weights()?;
    let base_margins = margins(&engine, &contrasts, loops, pad)?;
    let base_routes = routes(&engine, &contrasts, loops, pad);
    let probe = Probe::new(&engine, options)?;
    let base_val_loss = probe.val_loss(&engine)?;
    println!(
        "perturb base: accuracy {:.4}, val loss {base_val_loss:.4}, {} continuations, {:.0}s",
        accuracy(&base_margins),
        probe.paths.len(),
        started.elapsed().as_secs_f64()
    );
    let mut results = Vec::new();
    for perturbation in Perturbation::sweep() {
        let edited = perturbation.apply(&weights, options.study.seed);
        let (changed, relative_change) = edit_size(&weights, &edited);
        engine.import_weights(&edited)?;
        let after = margins(&engine, &contrasts, loops, pad)?;
        let flips = |from_right: bool| {
            base_margins
                .iter()
                .zip(&after)
                .filter(|(before, after)| {
                    (**before > 0.0) == from_right && (**after > 0.0) != from_right
                })
                .count() as f64
                / contrasts.len() as f64
        };
        let moved = routing_change(
            &base_routes,
            &routes(&engine, &contrasts, loops, pad),
            engine.config().n_core_layers,
        );
        let result = PerturbResult {
            label: perturbation.label(),
            perturbation,
            changed,
            relative_change,
            accuracy: accuracy(&after),
            mean_margin: mean(&after),
            right_to_wrong: flips(true),
            wrong_to_right: flips(false),
            rerouted: moved.0,
            rerouted_slots: moved.1,
            val_loss: probe.val_loss(&engine)?,
            drift: probe.drift(&engine)?,
        };
        println!(
            "perturb {}: accuracy {:.4}, val loss {:.4}, TV {:.4}, same token {:.4}, {:.0}s",
            result.label,
            result.accuracy,
            result.val_loss,
            result.drift.total_variation,
            result.drift.same_token,
            started.elapsed().as_secs_f64()
        );
        results.push(result);
    }
    engine.import_weights(&weights)?;
    Ok(PerturbReport {
        checkpoint: checkpoint.display().to_string(),
        loops,
        items: contrasts.len(),
        temperature: options.temperature,
        continuations: probe.paths.len(),
        new_tokens: options.new_tokens,
        base_accuracy: accuracy(&base_margins),
        base_mean_margin: mean(&base_margins),
        base_val_loss,
        results,
        seconds: started.elapsed().as_secs_f64(),
    })
}

pub fn perturb_markdown(report: &PerturbReport) -> String {
    let mut out = format!(
        "# Weight perturbations of {}\n\n{} answers at r = {}, and {} sampled continuations of {} tokens at temperature {}. Unedited: {:.1}% of answers right, held-out loss {:.3}.\n\n",
        report.checkpoint,
        report.items,
        report.loops,
        report.continuations,
        report.new_tokens,
        report.temperature,
        100.0 * report.base_accuracy,
        report.base_val_loss
    );
    out.push_str("Sampling columns compare with the unedited model under the same random draws. *Distribution shift* is the total-variation distance between the two next-token distributions: no sampler can agree more often than 1 minus it. *Same token* is how often two samplers do agree on the unedited model's own text: the usual one (a uniform draw looked up in the cumulative distribution, **CDF**) and Gumbel-noise sampling (**noise**). *Tokens before split* is free-running, out of the continuation length.\n\n| Change to the weights | Size of change | Answers right | Right→wrong | Wrong→right | Items rerouted | Routing decisions changed | Held-out loss | Distribution shift | Same token, CDF | Same token, noise | Tokens before split, CDF | Tokens before split, noise |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for result in &report.results {
        let loss = if result.val_loss.is_finite() {
            format!("{:.3}", result.val_loss)
        } else {
            "not finite".to_string()
        };
        let size = readable(result.relative_change);
        out.push_str(&format!(
            "| {} | {size} | {:.1}% | {:.1}% | {:.1}% | {:.0}% | {:.1}% | {loss} | {:.3} | {:.1}% | {:.1}% | {:.1} | {:.1} |\n",
            result.label,
            100.0 * result.accuracy,
            100.0 * result.right_to_wrong,
            100.0 * result.wrong_to_right,
            100.0 * result.rerouted,
            100.0 * result.rerouted_slots,
            result.drift.total_variation,
            100.0 * result.drift.same_token,
            100.0 * result.drift.same_token_noise,
            result.drift.tokens_before_split,
            result.drift.tokens_before_split_noise
        ));
    }
    out
}

/// Which weights an edit may change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EditScope {
    /// Every weight matrix.
    Dense,
    /// The 1% of matrix weights with the largest gradient.
    TopGradient,
    /// A random 1% of matrix weights.
    Random,
    /// Only weights after the last routing decision: the coda, and the last core layer's
    /// experts when the model runs one pass. No edit here can change the routing.
    AfterRouting,
    /// Only the routers' weights, which decide each token's experts.
    Routers,
}

impl EditScope {
    pub fn all() -> [Self; 5] {
        [
            Self::Dense,
            Self::TopGradient,
            Self::Random,
            Self::AfterRouting,
            Self::Routers,
        ]
    }

    /// The scopes an evolution-strategies run covers. The two that pick weights by
    /// gradient size or at random are specific to gradient edits.
    pub fn evolved() -> [Self; 3] {
        [Self::Dense, Self::AfterRouting, Self::Routers]
    }

    /// Whether this scope may change `tensor`. `TopGradient` and `Random` choose single
    /// weights, so they answer for the matrices as a whole.
    pub fn covers(self, tensor: &NamedTensor, last_core: usize, loops: usize) -> bool {
        if !is_matrix(tensor) {
            return false;
        }
        match self {
            Self::Dense | Self::TopGradient | Self::Random => true,
            Self::AfterRouting => {
                tensor.name.starts_with("coda.")
                    || (loops == 1
                        && tensor
                            .name
                            .starts_with(&format!("core.{last_core}.moe.experts.")))
            }
            Self::Routers => tensor.name.contains(".moe.router."),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dense => "all weights",
            Self::TopGradient => "top 1% by gradient",
            Self::Random => "random 1%",
            Self::AfterRouting => "after the last router only",
            Self::Routers => "routers only",
        }
    }

    /// Zero the gradient entries this scope may not change.
    pub fn mask(self, grads: &mut [NamedTensor], last_core: usize, loops: usize, seed: u64) {
        let fraction = 0.01;
        match self {
            Self::Dense => {
                for grad in grads.iter_mut().filter(|grad| !is_matrix(grad)) {
                    grad.values.iter_mut().for_each(|value| *value = 0.0);
                }
            }
            Self::TopGradient => {
                let mut sizes: Vec<f32> = grads
                    .iter()
                    .filter(|grad| is_matrix(grad))
                    .flat_map(|grad| grad.values.iter().map(|value| value.abs()))
                    .collect();
                let keep = ((fraction * sizes.len() as f64) as usize).clamp(1, sizes.len());
                let cut = sizes.len() - keep;
                let (_, threshold, _) =
                    sizes.select_nth_unstable_by(cut, |left, right| left.total_cmp(right));
                let threshold = *threshold;
                for grad in grads.iter_mut() {
                    let matrix = is_matrix(grad);
                    for value in &mut grad.values {
                        if !matrix || value.abs() < threshold {
                            *value = 0.0;
                        }
                    }
                }
            }
            Self::Random => {
                let mut rng = TrainRng::new(mix(seed ^ 0xA11C_E5ED));
                for grad in grads.iter_mut() {
                    let matrix = is_matrix(grad);
                    for value in &mut grad.values {
                        if !matrix || rng.uniform() >= fraction {
                            *value = 0.0;
                        }
                    }
                }
            }
            Self::AfterRouting | Self::Routers => {
                for grad in grads.iter_mut() {
                    if !self.covers(grad, last_core, loops) {
                        grad.values.iter_mut().for_each(|value| *value = 0.0);
                    }
                }
            }
        }
    }
}

/// Evolution strategies with low-rank perturbations, after EGGROLL (Sarkar et al., 2025).
///
/// Each member perturbs every weight matrix in scope by `sigma * rms(W) * A Bᵀ / sqrt(rank)`,
/// with `A` and `B` standard normal, and is scored together with its mirror image
/// (the same perturbation subtracted). The update is the sum of the perturbations weighted
/// by their score differences. Nothing is differentiated, so routing decisions count.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EsOptions {
    /// Mirrored pairs per round. The population is twice this.
    pub pairs: usize,
    /// Perturbation size, as a fraction of each matrix's root-mean-square weight.
    pub sigma: f64,
    pub rank: usize,
}

/// Standard normal draws from a seed, by Box-Muller on a SplitMix64 stream.
pub struct Normals {
    state: u64,
    spare: Option<f32>,
}

impl Normals {
    pub fn new(seed: u64) -> Self {
        Self {
            state: mix(seed),
            spare: None,
        }
    }

    fn unit(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        ((mix(self.state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// The next standard normal draw.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> f32 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let radius = (-2.0 * self.unit().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.unit();
        self.spare = Some((radius * angle.sin()) as f32);
        (radius * angle.cos()) as f32
    }
}

/// `A Bᵀ / sqrt(rank)` for a `[rows, cols]` matrix, row-major. Every entry has variance 1.
pub fn low_rank_noise(seed: u64, rows: usize, cols: usize, rank: usize) -> Vec<f32> {
    let rank = rank.max(1);
    let mut normals = Normals::new(seed);
    let a: Vec<f32> = (0..rows * rank).map(|_| normals.next()).collect();
    let b: Vec<f32> = (0..cols * rank).map(|_| normals.next()).collect();
    let scale = 1.0 / (rank as f32).sqrt();
    let mut out = vec![0.0f32; rows * cols];
    for row in 0..rows {
        let left = &a[row * rank..(row + 1) * rank];
        for col in 0..cols {
            let right = &b[col * rank..(col + 1) * rank];
            let sum: f32 = left.iter().zip(right).map(|(x, y)| x * y).sum();
            out[row * cols + col] = sum * scale;
        }
    }
    out
}

/// Root-mean-square of `values`.
pub fn rms(values: &[f32]) -> f32 {
    (values.iter().map(|value| value * value).sum::<f32>() / values.len().max(1) as f32).sqrt()
}

/// The evolution-strategies update direction for `scope` at the engine's current weights.
///
/// Fitness is the mean of `-softplus(-margin)` over `tuned`, the same objective the
/// gradient edits climb. Returns the direction, zero outside the scope, and the tuned
/// items' margins before the round. The engine is left at `current`.
#[allow(clippy::too_many_arguments)]
pub fn evolved_direction(
    engine: &mut PretrainEngine,
    current: &[NamedTensor],
    tuned: &[Contrast],
    scope: EditScope,
    es: &EsOptions,
    seed: u64,
    last_core: usize,
    loops: usize,
    pad: u16,
) -> Result<(Vec<NamedTensor>, Vec<f32>), TrainError> {
    let before = margins(engine, tuned, loops, pad)?;
    let in_scope: Vec<usize> = (0..current.len())
        .filter(|index| scope.covers(&current[*index], last_core, loops))
        .collect();
    let sizes: Vec<f32> = in_scope
        .iter()
        .map(|index| es.sigma as f32 * rms(&current[*index].values))
        .collect();
    let noise = |pair: usize, slot: usize| -> Vec<f32> {
        let tensor = &current[in_scope[slot]];
        let rows = tensor.shape[0];
        let cols = tensor.values.len() / rows.max(1);
        low_rank_noise(
            mix(seed ^ mix(pair as u64 + 1)).wrapping_add(slot as u64),
            rows,
            cols,
            es.rank,
        )
    };
    let fitness = logistic_fitness;
    let mut differences = Vec::with_capacity(es.pairs);
    for pair in 0..es.pairs {
        let (mut plus, mut minus) = (current.to_vec(), current.to_vec());
        for (slot, index) in in_scope.iter().enumerate() {
            let perturbation = noise(pair, slot);
            let size = sizes[slot];
            for (position, delta) in perturbation.iter().enumerate() {
                plus[*index].values[position] += size * delta;
                minus[*index].values[position] -= size * delta;
            }
        }
        engine.import_weights(&plus)?;
        let up = fitness(&margins(engine, tuned, loops, pad)?);
        engine.import_weights(&minus)?;
        let down = fitness(&margins(engine, tuned, loops, pad)?);
        differences.push(up - down);
    }
    engine.import_weights(current)?;
    let spread = (differences.iter().map(|d| d * d).sum::<f64>() / differences.len().max(1) as f64)
        .sqrt()
        .max(f64::MIN_POSITIVE);
    let mut direction: Vec<NamedTensor> = current
        .iter()
        .map(|tensor| NamedTensor {
            name: tensor.name.clone(),
            shape: tensor.shape.clone(),
            values: vec![0.0; tensor.values.len()],
        })
        .collect();
    for (pair, difference) in differences.iter().enumerate() {
        let weight = (difference / spread) as f32;
        for (slot, index) in in_scope.iter().enumerate() {
            let perturbation = noise(pair, slot);
            let size = sizes[slot] * weight;
            for (into, delta) in direction[*index].values.iter_mut().zip(&perturbation) {
                *into += size * delta;
            }
        }
    }
    Ok((direction, before))
}

#[derive(Debug, Clone)]
pub struct TuneOptions {
    pub perturb: PerturbOptions,
    /// Groups whose name contains one of these are tuned. Half of their items are used
    /// for the edits, the other half held out.
    pub targets: Vec<String>,
    pub rounds: usize,
    /// Each round changes the weights by this fraction of the weight matrices' norm.
    pub step: f64,
    /// When above 0, each round instead takes the step the gradient predicts will raise
    /// the tuned items' mean margin by this much, so every scope pushes equally hard.
    /// `step` then caps the change per round.
    pub target_gain: f64,
    /// Find each round's direction by evolution strategies instead of the gradient.
    pub es: Option<EsOptions>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuneRound {
    pub round: usize,
    /// Accuracy on the items the edits were computed from.
    pub tuned: f64,
    /// Accuracy on unseen items of the same groups.
    pub held_out: f64,
    /// Accuracy on the groups that were not tuned.
    pub other: f64,
    pub val_loss: f64,
    /// Size of the total change relative to the weight matrices.
    pub relative_change: f64,
    /// Share of weights changed so far.
    pub changed: f64,
    /// Share of all items routed differently from the unedited model.
    pub rerouted: f64,
    /// Mean share of routing decisions that changed (a lower bound).
    #[serde(default)]
    pub rerouted_slots: f64,
    /// Gain in the tuned items' mean margin this round: predicted by the gradient, and measured.
    pub predicted_gain: f64,
    pub measured_gain: f64,
    /// For an evolution-strategies round: the cosine between its direction and the
    /// gradient direction for the same scope.
    #[serde(default)]
    pub gradient_cosine: Option<f64>,
    /// Mean log-probability of the correct answer alone, on the tuned and on the held-out
    /// items. If accuracy rises while these fall, the edit is suppressing the wrong
    /// answer, not strengthening the right one.
    #[serde(default)]
    pub tuned_logprob: f64,
    #[serde(default)]
    pub held_out_logprob: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuneRun {
    pub scope: EditScope,
    /// `gradient` or `evolution`.
    #[serde(default)]
    pub method: String,
    pub label: String,
    pub rounds: Vec<TuneRound>,
    /// Sampling drift of the final weights from the unedited model.
    pub drift: SamplingDrift,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TuneReport {
    pub checkpoint: String,
    pub loops: usize,
    pub targets: Vec<String>,
    pub tuned_items: usize,
    pub held_out_items: usize,
    pub other_items: usize,
    pub step: f64,
    #[serde(default)]
    pub target_gain: f64,
    #[serde(default)]
    pub es: Option<EsOptions>,
    pub base: TuneRound,
    pub runs: Vec<TuneRun>,
    pub seconds: f64,
}

/// The gradient of `mean_i coeff_i * margin_i` over `items`, and the items' margins.
pub fn margin_gradient(
    engine: &PretrainEngine,
    items: &[&Contrast],
    coeff: &dyn Fn(f32) -> f32,
    loops: usize,
    pad: u16,
) -> Result<(Vec<NamedTensor>, Vec<f32>), TrainError> {
    let mut total: Option<Vec<NamedTensor>> = None;
    let mut all_margins = Vec::with_capacity(items.len());
    for chunk in items.chunks(32) {
        let rows: Vec<SftRow> = chunk
            .iter()
            .flat_map(|contrast| [contrast.good.clone(), contrast.bad.clone()])
            .collect();
        let batch = SftBatch::from_rows(&rows, pad, PAD_MULTIPLE);
        // The coefficients depend on the current margins, so score first.
        let scored = engine.score_rows(&batch, loops)?;
        let chunk_margins: Vec<f32> = scored.chunks(2).map(|pair| pair[0].0 - pair[1].0).collect();
        let coeffs: Vec<f32> = chunk_margins
            .iter()
            .flat_map(|margin| {
                let weight = coeff(*margin) / items.len() as f32;
                [weight, -weight]
            })
            .collect();
        let (_, grads) = engine.logprob_gradients(&batch, &coeffs, loops)?;
        all_margins.extend(chunk_margins);
        total = Some(match total {
            None => grads,
            Some(mut sum) => {
                for (into, from) in sum.iter_mut().zip(&grads) {
                    for (x, y) in into.values.iter_mut().zip(&from.values) {
                        *x += y;
                    }
                }
                sum
            }
        });
    }
    Ok((total.unwrap_or_default(), all_margins))
}

/// The dot product of two weight lists of the same layout.
pub fn dot(left: &[NamedTensor], right: &[NamedTensor]) -> f64 {
    left.iter()
        .zip(right)
        .flat_map(|(x, y)| x.values.iter().zip(&y.values))
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

/// Indices of the contrasts to tune, to hold out, and of every other group.
///
/// A contrast is a target when its group's name contains one of `targets`. Each target
/// group's items are split between the tuned and held-out halves by a hash of the item
/// id, so the split does not follow any pattern in the file order.
pub fn split_targets(
    contrasts: &[Contrast],
    targets: &[String],
    seed: u64,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let (mut tuned, mut held_out, mut other) = (Vec::new(), Vec::new(), Vec::new());
    for (index, contrast) in contrasts.iter().enumerate() {
        if !targets
            .iter()
            .any(|target| contrast.group.contains(target.as_str()))
        {
            other.push(index);
            continue;
        }
        let hash = contrast
            .id
            .bytes()
            .fold(0xCBF2_9CE4_8422_2325u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
            });
        if mix(hash ^ seed).is_multiple_of(2) {
            tuned.push(index);
        } else {
            held_out.push(index);
        }
    }
    (tuned, held_out, other)
}

/// The objective the edits climb: the mean of `-softplus(-margin)`, the logistic loss on
/// the margins with its sign flipped. It weights wrong answers most.
pub fn logistic_fitness(margins: &[f32]) -> f64 {
    margins
        .iter()
        .map(|margin| -f64::from((-margin).exp().ln_1p()))
        .sum::<f64>()
        / margins.len().max(1) as f64
}

/// Edit the weights to fix wrong answers, one scope at a time, and measure what else moves.
///
/// Each round takes the gradient of the logistic loss on the tuned items' margins, which
/// weights wrong answers most, masks it to the scope, and steps by a fixed fraction of the
/// weights' norm. Every scope starts from the unedited weights and takes the same-sized steps.
pub fn tune(options: &TuneOptions) -> Result<TuneReport, TrainError> {
    let started = Instant::now();
    let study = &options.perturb.study;
    let Loaded {
        mut engine,
        pad,
        contrasts,
        checkpoint,
    } = load(study)?;
    let loops = study.loops;
    let (tuned, held_out, other) = split_targets(&contrasts, &options.targets, study.seed);
    if tuned.is_empty() || held_out.is_empty() {
        return Err(TrainError::new(format!(
            "no group matches the targets {:?}; item ids look like {}",
            options.targets, contrasts[0].id
        )));
    }
    let weights = engine.export_weights()?;
    let matrix_norm = weights
        .iter()
        .filter(|tensor| is_matrix(tensor))
        .flat_map(|tensor| tensor.values.iter())
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    let layers = engine.config().n_core_layers;
    let last_core = layers.saturating_sub(1);
    let probe = Probe::new(&engine, &options.perturb)?;
    let base_routes = routes(&engine, &contrasts, loops, pad);
    let tuned_items: Vec<&Contrast> = tuned.iter().map(|index| &contrasts[*index]).collect();
    let subset = |all: &[f32], indices: &[usize]| -> Vec<f32> {
        indices.iter().map(|index| all[*index]).collect()
    };
    let measure = |engine: &PretrainEngine,
                   round: usize,
                   current: &[NamedTensor],
                   gains: (f64, f64),
                   gradient_cosine: Option<f64>|
     -> Result<TuneRound, TrainError> {
        let (all, correct) = answer_scores(engine, &contrasts, loops, pad)?;
        let (changed, relative_change) = edit_size(&weights, current);
        let moved = routing_change(
            &base_routes,
            &routes(engine, &contrasts, loops, pad),
            layers,
        );
        Ok(TuneRound {
            round,
            tuned: accuracy(&subset(&all, &tuned)),
            held_out: accuracy(&subset(&all, &held_out)),
            other: accuracy(&subset(&all, &other)),
            val_loss: probe.val_loss(engine)?,
            relative_change,
            changed,
            rerouted: moved.0,
            rerouted_slots: moved.1,
            predicted_gain: gains.0,
            measured_gain: gains.1,
            gradient_cosine,
            tuned_logprob: mean(&subset(&correct, &tuned)),
            held_out_logprob: mean(&subset(&correct, &held_out)),
        })
    };
    let base = measure(&engine, 0, &weights, (0.0, 0.0), None)?;
    println!(
        "tune base: tuned {:.3}, held-out {:.3}, other {:.3}, val loss {:.4}",
        base.tuned, base.held_out, base.other, base.val_loss
    );
    let mut runs = Vec::new();
    let tuned_set: Vec<Contrast> = tuned
        .iter()
        .map(|index| contrasts[*index].clone())
        .collect();
    let scopes: Vec<EditScope> = match options.es {
        Some(_) => EditScope::evolved().to_vec(),
        None => EditScope::all().to_vec(),
    };
    let method = if options.es.is_some() {
        "evolution"
    } else {
        "gradient"
    };
    for scope in scopes {
        let mut current = weights.clone();
        engine.import_weights(&current)?;
        let mut rounds = Vec::new();
        for round in 1..=options.rounds {
            // Logistic loss on the margin: an item's pull is sigmoid(-margin).
            let pull = |margin: f32| 1.0 / (1.0 + margin.exp());
            let (mut gradient, before) = margin_gradient(&engine, &tuned_items, &pull, loops, pad)?;
            scope.mask(&mut gradient, last_core, loops, study.seed);
            let (direction, cosine) = match &options.es {
                None => (gradient, None),
                Some(es) => {
                    let (evolved, _) = evolved_direction(
                        &mut engine,
                        &current,
                        &tuned_set,
                        scope,
                        es,
                        mix(study.seed ^ mix(round as u64)),
                        last_core,
                        loops,
                        pad,
                    )?;
                    let sizes = (dot(&evolved, &evolved) * dot(&gradient, &gradient)).sqrt();
                    let cosine = dot(&evolved, &gradient) / sizes.max(f64::MIN_POSITIVE);
                    (evolved, Some(cosine))
                }
            };
            let norm = dot(&direction, &direction).sqrt();
            if norm <= 0.0 || !norm.is_finite() {
                break;
            }
            // What the gradient of the plain mean margin says a step along `direction` gains.
            let (plain, _) = margin_gradient(&engine, &tuned_items, &|_| 1.0, loops, pad)?;
            let slope = dot(&plain, &direction);
            let largest = options.step * matrix_norm / norm;
            let scale = if options.target_gain > 0.0 && slope > 0.0 {
                (options.target_gain / slope).min(largest)
            } else {
                largest
            } as f32;
            let predicted = slope * f64::from(scale);
            for (tensor, step) in current.iter_mut().zip(&direction) {
                for (value, delta) in tensor.values.iter_mut().zip(&step.values) {
                    *value += scale * delta;
                }
            }
            engine.import_weights(&current)?;
            let after = margins(&engine, &contrasts, loops, pad)?;
            let measured = mean(&subset(&after, &tuned)) - mean(&before);
            let result = measure(&engine, round, &current, (predicted, measured), cosine)?;
            println!(
                "tune {method} {} round {round}: tuned {:.3}, held-out {:.3}, other {:.3}, val loss {:.4}, rerouted {:.2}, gain {:+.3} predicted {:+.3}, {:.0}s",
                scope.label(),
                result.tuned,
                result.held_out,
                result.other,
                result.val_loss,
                result.rerouted,
                measured,
                predicted,
                started.elapsed().as_secs_f64()
            );
            rounds.push(result);
        }
        let drift = probe.drift(&engine)?;
        runs.push(TuneRun {
            scope,
            method: method.to_string(),
            label: match options.es {
                Some(_) => format!("evolution: {}", scope.label()),
                None => scope.label().to_string(),
            },
            rounds,
            drift,
        });
    }
    engine.import_weights(&weights)?;
    Ok(TuneReport {
        checkpoint: checkpoint.display().to_string(),
        loops,
        targets: options.targets.clone(),
        tuned_items: tuned.len(),
        held_out_items: held_out.len(),
        other_items: other.len(),
        step: options.step,
        target_gain: options.target_gain,
        es: options.es,
        base,
        runs,
        seconds: started.elapsed().as_secs_f64(),
    })
}

pub fn tune_markdown(report: &TuneReport) -> String {
    let mut out = format!(
        "# Targeted weight edits of {}\n\nGoal: fix wrong answers in the groups matching {:?}, at r = {}. {} items drive the edits, {} unseen items of the same groups are held out, and {} items of other groups show side effects. {}\n\nUnedited: tuned {:.1}%, held-out {:.1}%, other groups {:.1}%, held-out loss {:.3}.\n\n## After the last round\n\n| Weights edited | Tuned | Held-out | Other groups | Held-out loss | Weights changed | Size of change | Routing decisions changed | Distribution shift | Same token, CDF | Same token, noise |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        report.checkpoint,
        report.targets,
        report.loops,
        report.tuned_items,
        report.held_out_items,
        report.other_items,
        if let Some(es) = &report.es {
            format!(
                "Each round's direction comes from evolution strategies: {} mirrored pairs of rank-{} perturbations sized {:.1}% of each matrix's typical weight, scored on the edited items with no gradient. The step is {:.2}% of the weights' norm.",
                es.pairs,
                es.rank,
                100.0 * es.sigma,
                100.0 * report.step
            )
        } else if report.target_gain > 0.0 {
            format!(
                "Each round takes the step predicted to raise the edited items' mean margin by {:.2}, at most {:.2}% of the weights' norm.",
                report.target_gain,
                100.0 * report.step
            )
        } else {
            format!(
                "Each round changes the weights by {:.2}% of their norm.",
                100.0 * report.step
            )
        },
        100.0 * report.base.tuned,
        100.0 * report.base.held_out,
        100.0 * report.base.other,
        report.base.val_loss
    );
    for run in &report.runs {
        let Some(last) = run.rounds.last() else {
            continue;
        };
        out.push_str(&format!(
            "| {} | {:.1}% | {:.1}% | {:.1}% | {:.3} | {:.1}% | {:.4} | {:.1}% | {:.3} | {:.1}% | {:.1}% |\n",
            run.label,
            100.0 * last.tuned,
            100.0 * last.held_out,
            100.0 * last.other,
            last.val_loss,
            100.0 * last.changed,
            last.relative_change,
            100.0 * last.rerouted_slots,
            run.drift.total_variation,
            100.0 * run.drift.same_token,
            100.0 * run.drift.same_token_noise
        ));
    }
    out.push_str(&format!(
        "\nThe last three columns compare sampled generation with the unedited model under the same random draws: the shift in the next-token distribution, and how often the usual sampler (CDF) and Gumbel-noise sampling pick the same token.\n\n## Round by round\n\nGain is the change in the tuned items' mean margin in that round: what the gradient predicted, then what happened. The last two columns are the mean log-probability of the correct answer alone; before any edit they were {:.2} (tuned) and {:.2} (held-out).\n\n| Weights edited | Round | Tuned | Held-out | Other groups | Held-out loss | Routing decisions changed | Predicted gain | Measured gain | Cosine with gradient | Correct answer's log-prob, tuned | held-out |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        report.base.tuned_logprob, report.base.held_out_logprob
    ));
    for run in &report.runs {
        for round in &run.rounds {
            out.push_str(&format!(
                "| {} | {} | {:.1}% | {:.1}% | {:.1}% | {:.3} | {:.1}% | {:+.3} | {:+.3} | {} | {:.2} | {:.2} |\n",
                run.label,
                round.round,
                100.0 * round.tuned,
                100.0 * round.held_out,
                100.0 * round.other,
                round.val_loss,
                100.0 * round.rerouted_slots,
                round.predicted_gain,
                round.measured_gain,
                round
                    .gradient_cosine
                    .map_or("–".to_string(), |cosine| format!("{cosine:+.3}")),
                round.tuned_logprob,
                round.held_out_logprob
            ));
        }
    }
    out
}

/// Write a JSON report and its Markdown rendering next to it.
pub fn write_study<T: Serialize>(report: &T, markdown: &str, out: &Path) -> Result<(), TrainError> {
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    let json =
        serde_json::to_string_pretty(report).map_err(|error| TrainError::new(error.to_string()))?;
    fs::write(out, json + "\n")?;
    fs::write(out.with_extension("md"), markdown)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(values: &[f32]) -> Vec<NamedTensor> {
        vec![
            NamedTensor {
                name: "core.0.attn.q.weight".into(),
                shape: vec![2, values.len() / 2],
                values: values.to_vec(),
            },
            NamedTensor {
                name: "final_norm.gamma".into(),
                shape: vec![2],
                values: vec![1.0, 1.0],
            },
        ]
    }

    #[test]
    fn perturbations_edit_matrices_and_leave_norm_gains() {
        let weights = tensor(&[0.01, -0.02, 0.3, -0.4, 0.5, -0.6]);
        let pruned = Perturbation::PruneSmallest(0.5).apply(&weights, 1);
        assert_eq!(pruned[0].values, [0.0, 0.0, 0.0, -0.4, 0.5, -0.6]);
        assert_eq!(pruned[1].values, [1.0, 1.0]);
        let signs = Perturbation::SignOnly.apply(&weights, 1);
        let scale = (0.01 + 0.02 + 0.3 + 0.4 + 0.5 + 0.6) / 6.0;
        assert!(signs[0]
            .values
            .iter()
            .zip([1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0])
            .all(|(value, sign)| (value - sign * scale).abs() < 1e-6));
        // No mantissa bits leaves the sign and a power of two.
        let coarse = Perturbation::MantissaBits(0).apply(&weights, 1);
        assert_eq!(coarse[0].values[2], 0.25);
        assert_eq!(coarse[0].values[5], -0.5);
        assert_eq!(Perturbation::MantissaBits(23).apply(&weights, 1), weights);
        let flipped = Perturbation::BitFlip { bit: 31, rate: 1.0 }.apply(&weights, 1);
        assert_eq!(flipped[0].values, [-0.01, 0.02, -0.3, 0.4, -0.5, 0.6]);
        let two_bit = Perturbation::Quantize(2).apply(&weights, 1);
        assert_eq!(two_bit[0].values, [0.0, 0.0, 0.6, -0.6, 0.6, -0.6]);
        let (changed, relative) = edit_size(&weights, &flipped);
        assert_eq!(changed, 1.0);
        assert!((relative - 2.0).abs() < 1e-6);
    }

    #[test]
    fn low_rank_noise_has_unit_variance_and_the_rank_asked_for() {
        // One rank-1 sample's overall scale varies, so average the variance over seeds.
        let mean_square = |rank: usize| -> f64 {
            (0..40u64)
                .map(|seed| {
                    let noise = low_rank_noise(seed, 200, 150, rank);
                    noise.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / noise.len() as f64
                })
                .sum::<f64>()
                / 40.0
        };
        assert!(
            (mean_square(1) - 1.0).abs() < 0.08,
            "rank 1: {}",
            mean_square(1)
        );
        assert!(
            (mean_square(4) - 1.0).abs() < 0.08,
            "rank 4: {}",
            mean_square(4)
        );
        let noise = low_rank_noise(3, 200, 150, 1);
        // Rank 1: every row is a multiple of the first.
        let ratio = noise[150] / noise[0];
        assert!((0..150).all(|col| (noise[150 + col] - ratio * noise[col]).abs() < 1e-3));
        assert_eq!(low_rank_noise(3, 200, 150, 1), noise);
        assert_ne!(low_rank_noise(4, 200, 150, 1), noise);
        let mut normals = Normals::new(9);
        let draws: Vec<f64> = (0..20_000).map(|_| f64::from(normals.next())).collect();
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        let spread = draws.iter().map(|d| d * d).sum::<f64>() / draws.len() as f64;
        assert!(
            mean.abs() < 0.03 && (spread - 1.0).abs() < 0.05,
            "{mean} {spread}"
        );
    }

    #[test]
    fn edit_scopes_keep_only_their_weights() {
        let grads = || {
            let named = |name: &str, values: Vec<f32>| NamedTensor {
                name: name.into(),
                shape: vec![1, values.len()],
                values,
            };
            let mut list = vec![
                named(
                    "prelude.0.attn.q.weight",
                    (1..=100).map(|v| v as f32).collect(),
                ),
                named("core.1.moe.experts.3.up.weight", vec![500.0, 1.0]),
                named("coda.0.ffn.up.weight", vec![2.0, 3.0]),
            ];
            list.push(NamedTensor {
                name: "final_norm.gamma".into(),
                shape: vec![2],
                values: vec![9.0, 9.0],
            });
            list
        };
        let kept = |scope: EditScope, loops: usize| -> Vec<usize> {
            let mut list = grads();
            scope.mask(&mut list, 1, loops, 7);
            list.iter()
                .map(|tensor| tensor.values.iter().filter(|value| **value != 0.0).count())
                .collect()
        };
        assert_eq!(kept(EditScope::Dense, 1), [100, 2, 2, 0]);
        // 1% of 104 matrix weights is the single largest gradient.
        assert_eq!(kept(EditScope::TopGradient, 1), [0, 1, 0, 0]);
        assert_eq!(kept(EditScope::AfterRouting, 1), [0, 2, 2, 0]);
        // With more than one pass the last core layer feeds later routers, so only the coda.
        assert_eq!(kept(EditScope::AfterRouting, 4), [0, 0, 2, 0]);
        assert_eq!(kept(EditScope::Random, 1)[3], 0);
        let router = NamedTensor {
            name: "core.0.moe.router.weight".into(),
            shape: vec![2, 2],
            values: vec![1.0; 4],
        };
        assert!(EditScope::Routers.covers(&router, 1, 1));
        assert!(!EditScope::AfterRouting.covers(&router, 1, 1));
        assert!(!EditScope::Routers.covers(&grads()[0], 1, 1));
    }

    #[test]
    fn noise_sampling_follows_the_distribution_and_survives_small_shifts() {
        let probs = [0.5f32, 0.3, 0.2];
        let mut counts = [0usize; 3];
        for seed in 0..4000u64 {
            counts[pick_with_noise(&probs, seed, 0) as usize] += 1;
        }
        assert!((counts[0] as f64 / 4000.0 - 0.5).abs() < 0.03, "{counts:?}");
        assert!((counts[2] as f64 / 4000.0 - 0.2).abs() < 0.03, "{counts:?}");
        // Many small tokens ahead of a large one: a small shift among them moves the usual
        // sampler's choice often, and the noise sampler's rarely.
        let mut base = vec![0.004f32; 100];
        base.push(0.6);
        let mut shifted = base.clone();
        for value in shifted.iter_mut().take(50) {
            *value = 0.0044;
        }
        for value in shifted.iter_mut().skip(50).take(50) {
            *value = 0.0036;
        }
        let (mut cdf_same, mut noise_same) = (0usize, 0usize);
        let mut rng = TrainRng::new(mix(11));
        for seed in 0..2000u64 {
            let draw = rng.uniform();
            cdf_same += usize::from(pick(&base, draw) == pick(&shifted, draw));
            noise_same +=
                usize::from(pick_with_noise(&base, seed, 3) == pick_with_noise(&shifted, seed, 3));
        }
        assert!(noise_same > cdf_same, "noise {noise_same}, cdf {cdf_same}");
        assert!(noise_same as f64 / 2000.0 > 0.95, "noise {noise_same}");
    }

    #[test]
    fn the_same_draw_picks_the_same_token_until_the_distributions_differ_there() {
        let probs = softmax(&[0.0, 0.0, 0.0, 0.0], 1.0);
        assert_eq!(pick(&probs, 0.1), 0);
        assert_eq!(pick(&probs, 0.6), 2);
        assert_eq!(pick(&probs, 0.999_999), 3);
        let sharper = softmax(&[4.0, 0.0, 0.0, 0.0], 1.0);
        assert_eq!(pick(&sharper, 0.6), 0);
        assert_eq!(
            component("core.1.moe.experts.7.gate.weight"),
            "core.1.experts"
        );
        assert_eq!(component("prelude.0.attn_norm.gamma"), "norms");
        assert_eq!(component("coda.0.ffn.up.weight"), "coda.0.ffn");
        assert_eq!(
            expert("core.1.moe.experts.7.gate.weight").as_deref(),
            Some("core.1.expert.07")
        );
        assert_eq!(expert("core.1.moe.router.weight"), None);
    }
}
