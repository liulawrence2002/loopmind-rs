//! Training modes that never take a gradient.
//!
//! Both score the model forward-only under random changes to its weights and move toward
//! the changes that scored better. Because nothing is differentiated, hard decisions
//! inside the model (which experts a token is routed to) count, and the score could be
//! anything computable. The price is that each scored copy yields one number, so many
//! copies are needed to learn what one gradient shows.
//!
//! `evolution` and `zeroth-order` share one estimator and differ only in the shape of the
//! random change: low-rank per matrix (EGGROLL, Sarkar et al., 2025) or a full matrix of
//! independent draws (SPSA, Spall 1992; MeZO, Malladi et al., 2023).

use loopmind_model::NamedTensor;
use loopmind_train::study::{low_rank_noise, mix, rms, EditScope, Normals};
use loopmind_train::TrainError;

use crate::algorithm::Algorithm;
use crate::tensors::{add_scaled, keep_where, norm, zeros_like, Weights};
use crate::workbench::Workbench;

/// The shape of one random change to a matrix. Every entry has variance 1 either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Noise {
    /// `A Bᵀ / sqrt(rank)` with `A` and `B` standard normal.
    LowRank(usize),
    /// Independent standard normal entries.
    Full,
}

impl Noise {
    fn draw(self, seed: u64, rows: usize, cols: usize) -> Vec<f32> {
        match self {
            Self::LowRank(rank) => low_rank_noise(seed, rows, cols, rank),
            Self::Full => {
                let mut normals = Normals::new(seed);
                (0..rows * cols).map(|_| normals.next()).collect()
            }
        }
    }
}

/// An update direction from mirrored pairs of random changes.
///
/// For each pair, every tensor in `in_scope` gets a random change of size
/// `sigma * rms(tensor)`. The weights are scored with the change added and with it
/// subtracted, and the change is added to the direction weighted by the difference of the
/// two scores. Pairs whose two scores are equal contribute nothing.
///
/// `score` returns the fitness of each weight list it is given, higher is better. It is
/// called with up to `wave` pairs' lists at a time, which bounds memory and lets a pool
/// score them in parallel. The random changes are regenerated from `seed`, never stored.
///
/// The direction's overall size carries no meaning; callers rescale it to their step.
#[allow(clippy::too_many_arguments)]
pub fn mirrored_direction(
    current: &[NamedTensor],
    in_scope: &[usize],
    noise: Noise,
    sigma: f64,
    pairs: usize,
    seed: u64,
    wave: usize,
    score: &mut dyn FnMut(Vec<Weights>) -> Result<Vec<f64>, TrainError>,
) -> Result<Weights, TrainError> {
    let sizes: Vec<f32> = in_scope
        .iter()
        .map(|index| sigma as f32 * rms(&current[*index].values))
        .collect();
    let change = |pair: usize, slot: usize| -> Vec<f32> {
        let tensor = &current[in_scope[slot]];
        let rows = tensor.shape.first().copied().unwrap_or(1).max(1);
        noise.draw(
            mix(seed ^ mix(pair as u64 + 1)).wrapping_add(slot as u64),
            rows,
            tensor.values.len() / rows,
        )
    };
    let mut differences = Vec::with_capacity(pairs);
    let all: Vec<usize> = (0..pairs).collect();
    for group in all.chunks(wave.max(1)) {
        let mut lists = Vec::with_capacity(2 * group.len());
        for pair in group {
            let (mut plus, mut minus) = (current.to_vec(), current.to_vec());
            for (slot, index) in in_scope.iter().enumerate() {
                let size = sizes[slot];
                for (position, delta) in change(*pair, slot).iter().enumerate() {
                    plus[*index].values[position] += size * delta;
                    minus[*index].values[position] -= size * delta;
                }
            }
            lists.push(plus);
            lists.push(minus);
        }
        let scores = score(lists)?;
        differences.extend(scores.chunks(2).map(|both| both[0] - both[1]));
    }
    let spread = (differences.iter().map(|d| d * d).sum::<f64>() / differences.len().max(1) as f64)
        .sqrt()
        .max(f64::MIN_POSITIVE);
    let mut direction = zeros_like(current);
    for (pair, difference) in differences.iter().enumerate() {
        let weight = (difference / spread) as f32;
        if weight == 0.0 {
            continue;
        }
        for (slot, index) in in_scope.iter().enumerate() {
            let size = sizes[slot] * weight;
            for (into, delta) in direction[*index].values.iter_mut().zip(&change(pair, slot)) {
                *into += size * delta;
            }
        }
    }
    Ok(direction)
}

/// `mirrored_direction` on a workbench: the fitness is the edit objective on the edited
/// items, scored on the workbench's pool when it has one.
fn direction_on(
    bench: &mut Workbench,
    scope: EditScope,
    noise: Noise,
    sigma: f64,
    pairs: usize,
    round: usize,
) -> Result<Weights, TrainError> {
    let current = bench.current().to_vec();
    let in_scope = bench.in_scope(scope);
    let seed = mix(bench.seed ^ mix(round as u64));
    mirrored_direction(
        &current,
        &in_scope,
        noise,
        sigma,
        pairs,
        seed,
        4,
        &mut |lists| bench.fitness_of(lists),
    )
}

/// `evolution` (low-rank noise) and `zeroth-order` (full noise).
///
/// Knobs: `pairs` mirrored pairs per round (the population is twice that), and `sigma`,
/// the size of each random change as a fraction of the matrix's typical weight. Sizing the
/// noise per matrix, mirroring, and dividing score differences by their spread are this
/// project's choices. The step size is the workbench's, as for every other algorithm.
pub struct Mirrored {
    pub scope: EditScope,
    pub noise: Noise,
    pub pairs: usize,
    pub sigma: f64,
}

impl Algorithm for Mirrored {
    fn name(&self) -> String {
        match self.noise {
            Noise::LowRank(_) => "evolution".into(),
            Noise::Full => "zeroth-order".into(),
        }
    }

    fn label(&self) -> String {
        let shape = match self.noise {
            Noise::LowRank(rank) => format!("rank-{rank} noise"),
            Noise::Full => "full noise".into(),
        };
        format!(
            "{} ({} pairs, {shape}): {}",
            self.name(),
            self.pairs,
            self.scope.label()
        )
    }

    fn scope(&self) -> EditScope {
        self.scope
    }

    fn step(
        &mut self,
        bench: &mut Workbench,
        round: usize,
    ) -> Result<Vec<NamedTensor>, TrainError> {
        let direction = direction_on(bench, self.scope, self.noise, self.sigma, self.pairs, round)?;
        bench.stepped(&direction)
    }
}

/// Gradient where it can be trusted, evolution where it cannot.
///
/// The weight study found that a gradient predicts an edit exactly when the edit sits
/// after the last routing decision, and badly anywhere else, because the choice of experts
/// is a hard step a gradient cannot see. So each round takes:
///
/// - a gradient step on the weights after the last router, at the workbench's step size;
/// - an evolution step on the routers alone, `router_step` of the routers' own norm.
///
/// The routers are a small space (the core layers' `d_model x n_experts` matrices), which
/// suits a small population.
pub struct Hybrid {
    pub pairs: usize,
    pub sigma: f64,
    pub noise_rank: usize,
    pub router_step: f64,
}

impl Algorithm for Hybrid {
    fn name(&self) -> String {
        "hybrid".into()
    }

    fn label(&self) -> String {
        format!(
            "hybrid (gradient after routing, {} evolution pairs on routers)",
            self.pairs
        )
    }

    fn scope(&self) -> EditScope {
        EditScope::Dense
    }

    fn step(
        &mut self,
        bench: &mut Workbench,
        round: usize,
    ) -> Result<Vec<NamedTensor>, TrainError> {
        let (mut gradient, _) = bench.fix_gradient()?;
        bench.mask(EditScope::AfterRouting, &mut gradient);
        let mut next = bench.stepped(&gradient)?;
        let routers = direction_on(
            bench,
            EditScope::Routers,
            Noise::LowRank(self.noise_rank),
            self.sigma,
            self.pairs,
            round,
        )?;
        let size = norm(&routers);
        if size > 0.0 && size.is_finite() {
            let mut router_weights = bench.current().to_vec();
            keep_where(&mut router_weights, |tensor| {
                tensor.name.contains(".moe.router.")
            });
            let scale = self.router_step * norm(&router_weights) / size;
            add_scaled(&mut next, &routers, scale as f32);
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::tests::matrix;
    use loopmind_train::study::dot;

    #[test]
    fn mirrored_estimates_point_uphill_on_a_quadratic() {
        // Fitness -|w - target|^2 over 60 weights: the true gradient is 2 (target - w).
        let target: Vec<f32> = (0..60)
            .map(|index| ((index * 7 % 11) as f32 - 5.0) * 0.1)
            .collect();
        let current = vec![matrix("a.weight", 6, &[0.2; 60])];
        let gradient = vec![matrix(
            "a.weight",
            6,
            &target.iter().map(|t| 2.0 * (t - 0.2)).collect::<Vec<_>>(),
        )];
        let mut score = |lists: Vec<Weights>| -> Result<Vec<f64>, TrainError> {
            Ok(lists
                .iter()
                .map(|list| {
                    -list[0]
                        .values
                        .iter()
                        .zip(&target)
                        .map(|(w, t)| f64::from(w - t).powi(2))
                        .sum::<f64>()
                })
                .collect())
        };
        for noise in [Noise::Full, Noise::LowRank(1)] {
            let mut total = 0.0;
            for seed in 0..20u64 {
                let direction =
                    mirrored_direction(&current, &[0], noise, 0.05, 16, seed, 4, &mut score)
                        .unwrap();
                total += dot(&direction, &gradient) / (norm(&direction) * norm(&gradient));
            }
            // 16 pairs in 60 dimensions: a clear positive cosine on average.
            assert!(
                total / 20.0 > 0.2,
                "{noise:?}: mean cosine {}",
                total / 20.0
            );
        }
        // Outside the scope nothing moves.
        let none =
            mirrored_direction(&current, &[], Noise::Full, 0.05, 4, 1, 4, &mut score).unwrap();
        assert_eq!(norm(&none), 0.0);
    }
}
