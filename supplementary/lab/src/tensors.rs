//! Arithmetic on weight lists, with no model involved.
//!
//! A weight list is the engine's `Vec<NamedTensor>`: every float tensor of the model with
//! its path and shape. Gradients, update directions, and differences between two models
//! use the same layout, so they can be added, scaled, and projected like vectors.

use loopmind_model::NamedTensor;
use loopmind_train::study::{dot, is_matrix, mix, Normals};

/// A weight list, a gradient, or an update direction.
pub type Weights = Vec<NamedTensor>;

/// A list of the same layout as `like`, all zeros.
pub fn zeros_like(like: &[NamedTensor]) -> Weights {
    like.iter()
        .map(|tensor| NamedTensor {
            name: tensor.name.clone(),
            shape: tensor.shape.clone(),
            values: vec![0.0; tensor.values.len()],
        })
        .collect()
}

/// The Euclidean length of a list.
pub fn norm(list: &[NamedTensor]) -> f64 {
    dot(list, list).sqrt()
}

/// `into += scale * from`.
pub fn add_scaled(into: &mut [NamedTensor], from: &[NamedTensor], scale: f32) {
    for (target, source) in into.iter_mut().zip(from) {
        for (value, delta) in target.values.iter_mut().zip(&source.values) {
            *value += scale * delta;
        }
    }
}

/// `base + scale * direction`.
pub fn stepped(base: &[NamedTensor], direction: &[NamedTensor], scale: f32) -> Weights {
    let mut out = base.to_vec();
    add_scaled(&mut out, direction, scale);
    out
}

/// `left - right`.
pub fn difference(left: &[NamedTensor], right: &[NamedTensor]) -> Weights {
    let mut out = left.to_vec();
    add_scaled(&mut out, right, -1.0);
    out
}

/// Zero every tensor that `keep` rejects.
pub fn keep_where(list: &mut [NamedTensor], keep: impl Fn(&NamedTensor) -> bool) {
    for tensor in list.iter_mut().filter(|tensor| !keep(tensor)) {
        tensor.values.iter_mut().for_each(|value| *value = 0.0);
    }
}

/// Remove from `fix` its component along `keep` where the two conflict, as in gradient
/// surgery (PCGrad, Yu et al., 2020).
///
/// Two gradients conflict when their dot product is negative: a step along `fix` would
/// undo `keep` to first order. With `per_tensor`, the test and the projection are done
/// separately for each tensor; otherwise once for the whole list. Returns how many
/// projections were made.
pub fn project_out(fix: &mut [NamedTensor], keep: &[NamedTensor], per_tensor: bool) -> usize {
    let project = |fix: &mut [f32], keep: &[f32]| -> bool {
        let along: f64 = fix
            .iter()
            .zip(keep)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        let size: f64 = keep.iter().map(|y| f64::from(*y) * f64::from(*y)).sum();
        if along >= 0.0 || size <= 0.0 {
            return false;
        }
        let scale = (along / size) as f32;
        for (x, y) in fix.iter_mut().zip(keep) {
            *x -= scale * y;
        }
        true
    };
    if per_tensor {
        return fix
            .iter_mut()
            .zip(keep)
            .map(|(x, y)| usize::from(project(&mut x.values, &y.values)))
            .sum();
    }
    let along = dot(fix, keep);
    let size = dot(keep, keep);
    if along >= 0.0 || size <= 0.0 {
        return 0;
    }
    add_scaled(fix, keep, -(along / size) as f32);
    1
}

/// The best rank-`rank` approximation of a `[rows, cols]` matrix, row-major, by power
/// iteration: find the top singular direction, subtract it, and repeat.
///
/// `iterations` rounds of `v <- Mᵀ M v` per direction. A handful is enough for an update
/// direction, where the exact singular vectors do not matter.
pub fn low_rank_approx(
    values: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    iterations: usize,
    seed: u64,
) -> Vec<f32> {
    let mut residual = values.to_vec();
    let mut out = vec![0.0f32; values.len()];
    let length = |vector: &[f32]| {
        vector
            .iter()
            .map(|x| f64::from(*x).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    for direction in 0..rank.min(rows).min(cols) {
        let mut normals = Normals::new(mix(seed ^ mix(direction as u64 + 1)));
        let mut right: Vec<f32> = (0..cols).map(|_| normals.next()).collect();
        let mut left = vec![0.0f32; rows];
        let mut sigma = 0.0f64;
        for _ in 0..iterations.max(1) {
            // left = M right, right = Mᵀ left, each normalized.
            for (row, slot) in left.iter_mut().enumerate() {
                let line = &residual[row * cols..(row + 1) * cols];
                *slot = line.iter().zip(&right).map(|(m, v)| m * v).sum();
            }
            let size = length(&left);
            if size <= 0.0 {
                break;
            }
            left.iter_mut().for_each(|x| *x /= size as f32);
            right.iter_mut().for_each(|x| *x = 0.0);
            for (row, weight) in left.iter().enumerate() {
                let line = &residual[row * cols..(row + 1) * cols];
                for (slot, m) in right.iter_mut().zip(line) {
                    *slot += weight * m;
                }
            }
            sigma = length(&right);
            if sigma <= 0.0 {
                break;
            }
            right.iter_mut().for_each(|x| *x /= sigma as f32);
        }
        if sigma <= 0.0 {
            break;
        }
        for (row, weight) in left.iter().enumerate() {
            let scale = sigma as f32 * weight;
            for (col, v) in right.iter().enumerate() {
                out[row * cols + col] += scale * v;
                residual[row * cols + col] -= scale * v;
            }
        }
    }
    out
}

/// An n-bit grid for every weight matrix: `levels` steps on each side of zero, up to the
/// matrix's largest weight when the grid was made. This is the grid of the weight study's
/// `Perturbation::Quantize`.
#[derive(Debug, Clone)]
pub struct Grid {
    /// The largest absolute weight per tensor, `None` for tensors that are not matrices.
    scales: Vec<Option<f32>>,
    levels: f32,
}

impl Grid {
    pub fn of(weights: &[NamedTensor], bits: u32) -> Self {
        let scales = weights
            .iter()
            .map(|tensor| {
                is_matrix(tensor).then(|| {
                    tensor
                        .values
                        .iter()
                        .fold(0.0f32, |largest, value| largest.max(value.abs()))
                })
            })
            .collect();
        Self {
            scales,
            levels: ((1u32 << bits.saturating_sub(1)) - 1).max(1) as f32,
        }
    }

    /// Move every matrix weight onto the grid. With a seed, rounding is random with the
    /// right average (a weight 30% of the way to the next grid point rounds up 30% of the
    /// time), so an update smaller than one grid step still has an effect. Without one,
    /// each weight goes to its nearest grid point.
    pub fn snap(&self, weights: &mut [NamedTensor], stochastic: Option<u64>) {
        for (index, (tensor, scale)) in weights.iter_mut().zip(&self.scales).enumerate() {
            let Some(scale) = scale.filter(|scale| *scale > 0.0) else {
                continue;
            };
            let mut state = stochastic.map(|seed| mix(seed ^ mix(index as u64 + 1)));
            for value in &mut tensor.values {
                let position = (*value / scale * self.levels).clamp(-self.levels, self.levels);
                let point = match &mut state {
                    None => position.round(),
                    Some(state) => {
                        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        let draw = (mix(*state) >> 11) as f64 / (1u64 << 53) as f64;
                        let floor = position.floor();
                        floor + f32::from(draw < f64::from(position - floor))
                    }
                };
                *value = point / self.levels * scale;
            }
        }
    }

    /// Whether every matrix weight sits on a grid point.
    pub fn holds(&self, weights: &[NamedTensor]) -> bool {
        weights.iter().zip(&self.scales).all(|(tensor, scale)| {
            let Some(scale) = scale.filter(|scale| *scale > 0.0) else {
                return true;
            };
            tensor.values.iter().all(|value| {
                let position = value / scale * self.levels;
                (position - position.round()).abs() < 1e-3
            })
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn matrix(name: &str, rows: usize, values: &[f32]) -> NamedTensor {
        NamedTensor {
            name: name.into(),
            shape: vec![rows, values.len() / rows],
            values: values.to_vec(),
        }
    }

    #[test]
    fn projection_removes_a_conflicting_component_and_leaves_agreement_alone() {
        let keep = vec![
            matrix("a.weight", 1, &[1.0, 0.0]),
            matrix("b.weight", 1, &[0.0, 2.0]),
        ];
        // Conflicts overall: dot = -3 + 2 = -1.
        let mut fix = vec![
            matrix("a.weight", 1, &[-3.0, 1.0]),
            matrix("b.weight", 1, &[5.0, 1.0]),
        ];
        assert_eq!(project_out(&mut fix, &keep, false), 1);
        assert!(dot(&fix, &keep).abs() < 1e-5);
        // Tensor by tensor, only the first conflicts.
        let mut fix = vec![
            matrix("a.weight", 1, &[-3.0, 1.0]),
            matrix("b.weight", 1, &[5.0, 1.0]),
        ];
        assert_eq!(project_out(&mut fix, &keep, true), 1);
        assert_eq!(fix[0].values, [0.0, 1.0]);
        assert_eq!(fix[1].values, [5.0, 1.0]);
        let mut agrees = vec![
            matrix("a.weight", 1, &[3.0, 1.0]),
            matrix("b.weight", 1, &[5.0, 1.0]),
        ];
        let before = agrees.clone();
        assert_eq!(project_out(&mut agrees, &keep, false), 0);
        assert_eq!(agrees, before);
    }

    #[test]
    fn a_low_rank_update_has_the_rank_asked_for() {
        // Rank 2: an outer product plus a second, weaker one.
        let (rows, cols) = (6, 5);
        let mut values = vec![0.0f32; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                values[row * cols + col] = 3.0 * (row as f32 + 1.0) * (col as f32 - 2.0)
                    + 0.5 * ((row % 2) as f32 - 0.5) * (col as f32 * col as f32);
            }
        }
        let one = low_rank_approx(&values, rows, cols, 1, 30, 7);
        // Rank 1: every row is a multiple of the first.
        let pivot = (0..cols)
            .max_by(|a, b| one[*a].abs().total_cmp(&one[*b].abs()))
            .unwrap();
        for row in 1..rows {
            let ratio = one[row * cols + pivot] / one[pivot];
            for col in 0..cols {
                assert!(
                    (one[row * cols + col] - ratio * one[col]).abs() < 1e-3,
                    "row {row} col {col}"
                );
            }
        }
        let gap = |approx: &[f32]| -> f32 {
            values
                .iter()
                .zip(approx)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f32>()
                .sqrt()
        };
        let two = low_rank_approx(&values, rows, cols, 2, 30, 7);
        let full = values.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            gap(&one) < full && gap(&one) > 1e-2,
            "rank 1 gap {}",
            gap(&one)
        );
        assert!(gap(&two) < 1e-2 * full, "rank 2 gap {}", gap(&two));
    }

    #[test]
    fn snapping_lands_on_the_grid_and_random_rounding_keeps_the_average() {
        let weights = vec![
            matrix("a.weight", 1, &[0.7, -0.31, 0.02, 0.5]),
            NamedTensor {
                name: "norm.gamma".into(),
                shape: vec![2],
                values: vec![0.123, 0.456],
            },
        ];
        let grid = Grid::of(&weights, 3);
        assert!(!grid.holds(&weights));
        let mut nearest = weights.clone();
        grid.snap(&mut nearest, None);
        assert!(grid.holds(&nearest));
        // 3 bits: 3 levels each side of zero, so steps of 0.7 / 3.
        assert!((nearest[0].values[1] + 0.7 / 3.0).abs() < 1e-6);
        assert_eq!(nearest[1].values, [0.123, 0.456]);
        let mut total = 0.0f64;
        for seed in 0..2000u64 {
            let mut random = weights.clone();
            grid.snap(&mut random, Some(seed));
            assert!(grid.holds(&random));
            total += f64::from(random[0].values[2]);
        }
        // 0.02 is 8.6% of the way from 0 to the first grid point; its average survives.
        assert!(
            (total / 2000.0 - 0.02).abs() < 0.008,
            "average {}",
            total / 2000.0
        );
    }

    #[test]
    fn weight_arithmetic_adds_and_subtracts_in_place() {
        let base = vec![matrix("a.weight", 1, &[1.0, 2.0])];
        let direction = vec![matrix("a.weight", 1, &[0.5, -1.0])];
        let moved = stepped(&base, &direction, 2.0);
        assert_eq!(moved[0].values, [2.0, 0.0]);
        assert_eq!(difference(&moved, &base)[0].values, [1.0, -2.0]);
        assert!((norm(&direction) - 1.25f64.sqrt()).abs() < 1e-9);
        let mut kept = moved.clone();
        keep_where(&mut kept, |tensor| tensor.name.starts_with("b."));
        assert_eq!(kept[0].values, [0.0, 0.0]);
        assert_eq!(zeros_like(&base)[0].values, [0.0, 0.0]);
    }
}
