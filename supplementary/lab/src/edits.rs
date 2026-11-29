//! Editing algorithms that use the gradient.
//!
//! All of them start from the same thing: the gradient that fixes the edited items' wrong
//! answers (`Workbench::fix_gradient`). They differ in what they do to it before stepping.

use loopmind_model::NamedTensor;
use loopmind_train::study::{is_matrix, mix, EditScope};
use loopmind_train::TrainError;

use crate::algorithm::{Algorithm, Knobs};
use crate::tensors::{add_scaled, difference, low_rank_approx, norm, project_out, Grid, Weights};
use crate::workbench::Workbench;

/// The baseline, and the same math as `loopmind study-tune`: step along the fixing
/// gradient, confined to a scope.
pub struct Gradient {
    pub scope: EditScope,
}

impl Algorithm for Gradient {
    fn name(&self) -> String {
        "gradient".into()
    }

    fn label(&self) -> String {
        format!("gradient: {}", self.scope.label())
    }

    fn scope(&self) -> EditScope {
        self.scope
    }

    fn step(
        &mut self,
        bench: &mut Workbench,
        _round: usize,
    ) -> Result<Vec<NamedTensor>, TrainError> {
        let (mut gradient, _) = bench.fix_gradient()?;
        bench.mask(self.scope, &mut gradient);
        bench.stepped(&gradient)
    }
}

/// Elastic weight consolidation, adapted to editing (Kirkpatrick et al., 2017).
///
/// The step is the fixing gradient minus a pull back toward the unedited weights. The pull
/// on each weight is proportional to how far it has moved and to a diagonal Fisher
/// estimate: how sensitive a "keep" set (other answers and held-out text) is to it. Weights
/// the keep set does not care about move freely; weights it leans on are held in place.
///
/// The scaling is this project's choice, not the paper's. EWC's penalty weight is a free
/// constant; here the pull is sized against the gradient instead, so `strength` means the
/// same thing on any model: one step away from the unedited weights the pull is
/// `strength` times as large as the gradient, two steps away twice that. With `strength`
/// 0.5 the two balance about two steps out, along the directions the keep set cares about.
/// `strength` 0 is the plain gradient step.
pub struct Anchored {
    scope: EditScope,
    strength: f64,
    keep_items: usize,
    keep_texts: usize,
    fisher: Option<Weights>,
}

impl Anchored {
    pub fn new(knobs: &Knobs) -> Self {
        Self {
            scope: knobs.scope,
            strength: knobs.anchor_strength,
            keep_items: knobs.keep_items,
            keep_texts: knobs.keep_texts,
            fisher: None,
        }
    }
}

impl Algorithm for Anchored {
    fn name(&self) -> String {
        "anchored".into()
    }

    fn label(&self) -> String {
        format!(
            "anchored (strength {}): {}",
            self.strength,
            self.scope.label()
        )
    }

    fn scope(&self) -> EditScope {
        self.scope
    }

    fn step(
        &mut self,
        bench: &mut Workbench,
        _round: usize,
    ) -> Result<Vec<NamedTensor>, TrainError> {
        if self.fisher.is_none() {
            // Once, at the unedited weights, which is where the first step starts.
            let mut fisher = bench.keep_fisher(self.keep_items, self.keep_texts, 128)?;
            bench.mask(self.scope, &mut fisher);
            self.fisher = Some(fisher);
        }
        let fisher = self.fisher.as_ref().expect("set above");
        let (mut gradient, _) = bench.fix_gradient()?;
        bench.mask(self.scope, &mut gradient);
        // pull = fisher * (current - base), zero until the weights have moved.
        let mut pull = fisher.clone();
        for ((tensor, now), base) in pull.iter_mut().zip(bench.current()).zip(bench.base()) {
            for ((value, now), base) in tensor.values.iter_mut().zip(&now.values).zip(&base.values)
            {
                *value *= now - base;
            }
        }
        // Size the pull against the gradient: `strength` times as large per step moved.
        let size = norm(&pull);
        if size > 0.0 && size.is_finite() {
            let moved = norm(&difference(bench.current(), bench.base()));
            let steps_away = moved / (bench.step * bench.matrix_norm).max(f64::MIN_POSITIVE);
            let scale = self.strength * steps_away * norm(&gradient) / size;
            add_scaled(&mut gradient, &pull, -scale as f32);
        }
        bench.stepped(&gradient)
    }
}

/// Gradient surgery (PCGrad, Yu et al., 2020), with the edit as one task and "stay the
/// same" as the others.
///
/// Each round also takes the gradients that would help held-out text and a sample of the
/// other groups' items. Where the fixing gradient points against one of them, the
/// conflicting component is removed, so the step no longer hurts that keep set to first
/// order. Gradients that already agree are left alone.
pub struct Projected {
    scope: EditScope,
    per_tensor: bool,
    keep_items: usize,
    keep_texts: usize,
}

impl Projected {
    pub fn new(knobs: &Knobs) -> Self {
        Self {
            scope: knobs.scope,
            per_tensor: knobs.per_tensor,
            keep_items: knobs.keep_items,
            keep_texts: knobs.keep_texts,
        }
    }
}

impl Algorithm for Projected {
    fn name(&self) -> String {
        "projected".into()
    }

    fn label(&self) -> String {
        let how = if self.per_tensor {
            "per tensor"
        } else {
            "whole model"
        };
        format!("projected ({how}): {}", self.scope.label())
    }

    fn scope(&self) -> EditScope {
        self.scope
    }

    fn step(
        &mut self,
        bench: &mut Workbench,
        round: usize,
    ) -> Result<Vec<NamedTensor>, TrainError> {
        let (mut gradient, _) = bench.fix_gradient()?;
        bench.mask(self.scope, &mut gradient);
        let mut text = bench.text_gradient(self.keep_texts, 128)?;
        bench.mask(self.scope, &mut text);
        let against_text = project_out(&mut gradient, &text, self.per_tensor);
        let mut other = bench.other_gradient(self.keep_items)?;
        bench.mask(self.scope, &mut other);
        let against_other = project_out(&mut gradient, &other, self.per_tensor);
        println!(
            "projected round {round}: {against_text} projection(s) against held-out text, {against_other} against other answers"
        );
        bench.stepped(&gradient)
    }
}

/// A low-rank edit: each matrix's update is cut to its `rank` strongest directions.
///
/// This is the shape of a LoRA update (Hu et al., 2022), found here by truncating the
/// gradient instead of training two small matrices. It asks how much of an edit fits in a
/// few directions per matrix, which is also what makes an edit cheap to store.
pub struct LowRank {
    pub scope: EditScope,
    pub rank: usize,
    /// Power-iteration rounds per direction.
    pub iterations: usize,
}

impl Algorithm for LowRank {
    fn name(&self) -> String {
        "low-rank".into()
    }

    fn label(&self) -> String {
        format!("low-rank (rank {}): {}", self.rank, self.scope.label())
    }

    fn scope(&self) -> EditScope {
        self.scope
    }

    fn step(
        &mut self,
        bench: &mut Workbench,
        round: usize,
    ) -> Result<Vec<NamedTensor>, TrainError> {
        let (mut gradient, _) = bench.fix_gradient()?;
        bench.mask(self.scope, &mut gradient);
        for (index, tensor) in gradient.iter_mut().enumerate() {
            if !is_matrix(tensor) || tensor.values.iter().all(|value| *value == 0.0) {
                continue;
            }
            let rows = tensor.shape[0];
            let cols = tensor.values.len() / rows.max(1);
            tensor.values = low_rank_approx(
                &tensor.values,
                rows,
                cols,
                self.rank,
                self.iterations,
                mix(bench.seed ^ mix((round * 4099 + index) as u64)),
            );
        }
        bench.stepped(&gradient)
    }
}

/// Editing a model whose weights live on an n-bit grid.
///
/// The first round moves the weights onto the grid. Every round then lets another
/// algorithm propose a step and snaps the result back. A step much smaller than the grid
/// spacing would round away to nothing, so rounding is random with the right average
/// (see [`Grid::snap`]): most weights stay put and a few jump a whole grid step.
///
/// The grid is fixed from the unedited weights, the same grid as the weight study's
/// "n-bit weights" perturbation. The measured change from the unedited model includes the
/// first snap.
pub struct Quantized {
    inner: Box<dyn Algorithm>,
    bits: u32,
    stochastic: bool,
    grid: Option<Grid>,
}

impl Quantized {
    pub fn new(inner: Box<dyn Algorithm>, bits: u32, stochastic: bool) -> Self {
        Self {
            inner,
            bits,
            stochastic,
            grid: None,
        }
    }
}

impl Algorithm for Quantized {
    fn name(&self) -> String {
        "quantized".into()
    }

    fn label(&self) -> String {
        format!("{}-bit grid over {}", self.bits, self.inner.label())
    }

    fn scope(&self) -> EditScope {
        self.inner.scope()
    }

    fn step(
        &mut self,
        bench: &mut Workbench,
        round: usize,
    ) -> Result<Vec<NamedTensor>, TrainError> {
        if self.grid.is_none() {
            let grid = Grid::of(bench.base(), self.bits);
            let mut on_grid = bench.current().to_vec();
            grid.snap(&mut on_grid, None);
            bench.set_weights(on_grid)?;
            self.grid = Some(grid);
        }
        let mut next = self.inner.step(bench, round)?;
        let seed = self
            .stochastic
            .then(|| mix(bench.seed ^ mix(round as u64 + 77)));
        self.grid.as_ref().expect("set above").snap(&mut next, seed);
        Ok(next)
    }
}
