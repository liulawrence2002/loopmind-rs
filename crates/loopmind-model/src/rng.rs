//! Training's random draws: one loop count per sequence, and the routing noise and
//! earlier-pass choice of the optional training variants.

/// Tiny xorshift generator so training does not take a random-number dependency.
#[derive(Debug, Clone)]
pub struct TrainRng {
    state: u64,
}

impl TrainRng {
    /// Seed the generator. A zero seed is replaced so the state does not stick at zero.
    pub fn new(seed: u64) -> Self {
        Self {
            state: nonzero(seed),
        }
    }

    /// Restore a checkpointed generator.
    pub fn from_state(state: u64) -> Self {
        Self {
            state: nonzero(state),
        }
    }

    /// State to store in a checkpoint.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// The training loop count for one sequence under `config`: a clamped Poisson draw, or
    /// `round(loop_count_mean)` when `fixed_loops` is set. A fixed count draws nothing.
    pub fn training_loops(&mut self, config: &crate::config::LoopMindConfig) -> usize {
        if config.fixed_loops {
            return (config.loop_count_mean.round() as usize).clamp(1, config.loop_count_max);
        }
        self.sample_loops(config.loop_count_mean, config.loop_count_max)
    }

    /// Poisson(`mean`) clamped to `1..=max`.
    ///
    /// Clamping 0 up to 1 lifts the mean by about `exp(-mean)`. For mean 4 that is ~0.018.
    pub fn sample_loops(&mut self, mean: f64, max: usize) -> usize {
        assert!(mean.is_finite() && mean > 0.0, "loop mean must be positive");
        assert!(max >= 1, "loop max must be at least 1");
        let limit = (-mean).exp();
        let mut p = 1.0;
        let mut k = 0usize;
        while p > limit {
            k += 1;
            p *= self.next_unit();
            if k > max.saturating_add(32) {
                break;
            }
        }
        k.saturating_sub(1).clamp(1, max)
    }

    /// Uniform draw in `(0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        self.next_unit()
    }

    /// Standard Gumbel draw, `-ln(-ln(u))`. Adding one to each log-probability and taking
    /// the k largest samples k items without replacement in proportion to the
    /// probabilities, which is how `"sampled-top-k"` routing picks experts.
    pub fn gumbel(&mut self) -> f64 {
        -(-self.next_unit().ln()).ln()
    }

    /// Uniform index in `0..count`.
    pub fn below(&mut self, count: usize) -> usize {
        assert!(count >= 1, "below needs a non-empty range");
        ((self.next_unit() * count as f64) as usize).min(count - 1)
    }

    fn next_unit(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        let bits = x >> 11;
        (bits as f64 + 0.5) / ((1u64 << 53) as f64)
    }
}

fn nonzero(state: u64) -> u64 {
    if state == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        state
    }
}
