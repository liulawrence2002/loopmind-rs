//! Architecture config. The checked-in file is `configs/default.toml`.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Recoverable config failure: I/O, TOML, or a broken architecture invariant.
#[derive(Debug)]
pub enum ConfigError {
    /// The config file could not be read.
    Io(std::io::Error),
    /// The file was not the expected TOML object.
    Parse(toml::de::Error),
    /// A field broke an architecture invariant.
    Invalid(String),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Io(err) => write!(f, "failed to read config: {err}"),
            ConfigError::Parse(err) => write!(f, "invalid config toml: {err}"),
            ConfigError::Invalid(msg) => write!(f, "invalid config: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ConfigError::Io(err) => Some(err),
            ConfigError::Parse(err) => Some(err),
            ConfigError::Invalid(_) => None,
        }
    }
}

impl From<std::io::Error> for ConfigError {
    fn from(err: std::io::Error) -> Self {
        ConfigError::Io(err)
    }
}

impl From<toml::de::Error> for ConfigError {
    fn from(err: toml::de::Error) -> Self {
        ConfigError::Parse(err)
    }
}

/// Huginn-style recurrent depth with a fine-grained MoE core.
///
/// Layout: one dense prelude layer, a core of [`Self::n_core_layers`] MoE
/// layers applied `r` times with shared weights, then one dense coda layer.
/// Each block is pre-norm RMSNorm, bias-free grouped-query attention with
/// RoPE, and SwiGLU. Prelude and coda use a dense SwiGLU. Each core layer
/// routes top-[`Self::experts_per_token`] of [`Self::n_experts`] SwiGLU
/// experts and is re-routed on every loop pass.
///
/// Embeddings are tied with the output head when [`Self::tie_embeddings`] is
/// set. Loop count scales compute, not the stored parameter count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoopMindConfig {
    /// Residual width.
    pub d_model: usize,
    /// Query heads. Head dim is `d_model / n_q_heads`.
    pub n_q_heads: usize,
    /// Key and value heads (grouped-query attention).
    pub n_kv_heads: usize,
    /// RoPE base frequency. Not a parameter.
    pub rope_theta: f64,
    /// RMSNorm epsilon. Not a parameter.
    pub rms_norm_eps: f64,
    /// BPE vocabulary size. The M2 tokenizer target matches this.
    pub vocab_size: usize,
    /// Share the token embedding with the output projection.
    pub tie_embeddings: bool,
    /// Maximum sequence length. RoPE has no learned position table.
    pub context_length: usize,
    /// Dense transformer layers before the loop.
    pub n_prelude_layers: usize,
    /// MoE transformer layers inside the shared loop.
    pub n_core_layers: usize,
    /// Dense transformer layers after the loop.
    pub n_coda_layers: usize,
    /// SwiGLU intermediate width of each dense (prelude and coda) layer.
    pub dense_intermediate_size: usize,
    /// Experts in each core layer.
    pub n_experts: usize,
    /// SwiGLU intermediate width of one expert.
    pub expert_intermediate_size: usize,
    /// Experts selected per token per core layer (top-k).
    pub experts_per_token: usize,
    /// Routers run again on every loop pass. This adds no parameters. The forward pass
    /// always re-routes; this flag records the design and is not read, so setting it to
    /// false changes nothing.
    pub reroute_every_pass: bool,
    /// Mean of the per-sequence training loop count.
    pub loop_count_mean: f64,
    /// Maximum training or inference loop count.
    pub loop_count_max: usize,
    /// Truncated backprop depth, in loop passes.
    pub bptt_passes: usize,
    /// Multiplier on the summed load-balancing loss. Not a parameter.
    pub aux_loss_coef: f64,
    /// Normalize the state after the input is added back on each pass:
    /// `s = RMSNorm(Core(s) + e)`, one shared gain of `d_model`. Off, the state is
    /// `Core(s) + e`, which grows with the loop count because the core's residual path
    /// already carries `s`.
    #[serde(default)]
    pub state_norm: bool,
    /// Train every sequence with exactly `round(loop_count_mean)` loops instead of a
    /// Poisson draw.
    #[serde(default)]
    pub fixed_loops: bool,
    /// How the prelude state `e` re-enters the loop. `"add"` is `s = Core(s) + e` on every
    /// pass. `"none"` is `s = Core(s)`: the loop still starts at `s = e`, but later passes
    /// see the input only through the state. The plain looped transformers in the
    /// literature train this way.
    ///
    /// With `"none"` the prelude is trained only through the first pass. A sequence
    /// that runs more passes than [`Self::bptt_passes`] has its first pass outside the
    /// backprop window, so it gives the prelude no gradient at all. Keep the window at
    /// least as long as the loop counts being trained.
    #[serde(default = "default_inject", skip_serializing_if = "is_default_inject")]
    pub inject: String,
    /// Multiplier on both residual branches of every core layer:
    /// `x + residual_scale * f(norm(x))` for attention and for the feed-forward. The prelude
    /// and coda are not scaled. Below 1 the state grows more slowly over the loop passes.
    #[serde(default = "default_one", skip_serializing_if = "is_one")]
    pub residual_scale: f64,
    /// How a core layer turns router probabilities into expert weights.
    ///
    /// - `"top-k"`: the [`Self::experts_per_token`] most probable experts, with their
    ///   probabilities renormalized to sum to 1.
    /// - `"soft"`: every expert, weighted by its router probability, in training and
    ///   inference alike. Nothing is cut, so the output is a smooth function of the router.
    /// - `"sampled-top-k"`: training picks the k experts from router logits with Gumbel
    ///   noise added, which samples experts in proportion to their probabilities instead
    ///   of always taking the largest. Weights are the noise-free renormalized
    ///   probabilities. Inference is exactly `"top-k"`.
    #[serde(
        default = "default_routing",
        skip_serializing_if = "is_default_routing"
    )]
    pub routing: String,
    /// Scale of the Gumbel noise that `"sampled-top-k"` adds to the router logits. At 1
    /// the draw follows the router's probabilities; smaller values stay closer to top-k
    /// and 0 is top-k. Other routing modes ignore it.
    #[serde(default = "default_one", skip_serializing_if = "is_one")]
    pub router_noise: f64,
    /// Weight of a second training loss read from an earlier loop pass. When above 0, a
    /// training forward also sends the state after one randomly chosen earlier pass of
    /// the backprop window through the coda and the head, and the loss is
    /// `main + deep_supervision * earlier`. This asks every loop count to give a usable
    /// state, not only the sampled last one. 0 turns it off.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub deep_supervision: f64,
    /// How the load-balancing loss of the loop passes is combined. `"sum"` adds the
    /// loss of every pass and core layer, so a forward of 4 passes carries 4 times the
    /// penalty of a forward of 1. `"mean"` divides that sum by the number of passes run,
    /// so the penalty does not grow with the loop count. Core layers are summed in
    /// both.
    #[serde(
        default = "default_balance_over_passes",
        skip_serializing_if = "is_default_balance_over_passes"
    )]
    pub balance_over_passes: String,
}

/// Parsed [`LoopMindConfig::inject`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Inject {
    Add,
    None,
}

/// Parsed [`LoopMindConfig::routing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Routing {
    TopK,
    Soft,
    SampledTopK,
}

// The options above are left out of the serialized config while they hold their
// defaults, so a checkpoint of the default architecture stores the same `model_toml` as
// before they existed, and a binary built before them refuses a variant's checkpoint
// (unknown field) instead of scoring it as the default model.

fn default_inject() -> String {
    "add".to_owned()
}

fn default_routing() -> String {
    "top-k".to_owned()
}

fn default_balance_over_passes() -> String {
    "sum".to_owned()
}

fn default_one() -> f64 {
    1.0
}

fn is_default_inject(value: &str) -> bool {
    value == "add"
}

fn is_default_routing(value: &str) -> bool {
    value == "top-k"
}

fn is_default_balance_over_passes(value: &str) -> bool {
    value == "sum"
}

fn is_one(value: &f64) -> bool {
    *value == 1.0
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

impl Default for LoopMindConfig {
    fn default() -> Self {
        Self {
            d_model: 256,
            n_q_heads: 4,
            n_kv_heads: 2,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            vocab_size: 6_400,
            tie_embeddings: true,
            context_length: 1_024,
            n_prelude_layers: 1,
            n_core_layers: 2,
            n_coda_layers: 1,
            // Two-thirds of 4 * d_model (682), rounded up to a multiple of 256.
            dense_intermediate_size: 768,
            n_experts: 32,
            expert_intermediate_size: 128,
            experts_per_token: 2,
            reroute_every_pass: true,
            loop_count_mean: 4.0,
            loop_count_max: 16,
            bptt_passes: 4,
            aux_loss_coef: 1e-2,
            state_norm: false,
            fixed_loops: false,
            inject: default_inject(),
            residual_scale: 1.0,
            routing: default_routing(),
            router_noise: 1.0,
            deep_supervision: 0.0,
            balance_over_passes: default_balance_over_passes(),
        }
    }
}

impl LoopMindConfig {
    /// Small config for parity and gradient tests. Same block layout as [`Self::default`].
    pub fn tiny() -> Self {
        Self {
            d_model: 64,
            n_q_heads: 4,
            n_kv_heads: 2,
            vocab_size: 128,
            context_length: 32,
            dense_intermediate_size: 128,
            n_experts: 4,
            expert_intermediate_size: 32,
            ..Self::default()
        }
    }

    /// Query/key/value head dimension. Valid after [`Self::validate`].
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_q_heads
    }

    /// [`Self::inject`] as an enum, or an error for an unknown name.
    pub(crate) fn inject_mode(&self) -> Result<Inject, ConfigError> {
        match self.inject.as_str() {
            "add" => Ok(Inject::Add),
            "none" => Ok(Inject::None),
            other => Err(ConfigError::Invalid(format!(
                "inject must be \"add\" or \"none\", got \"{other}\""
            ))),
        }
    }

    /// [`Self::routing`] as an enum, or an error for an unknown name.
    pub(crate) fn routing_mode(&self) -> Result<Routing, ConfigError> {
        match self.routing.as_str() {
            "top-k" => Ok(Routing::TopK),
            "soft" => Ok(Routing::Soft),
            "sampled-top-k" => Ok(Routing::SampledTopK),
            other => Err(ConfigError::Invalid(format!(
                "routing must be \"top-k\", \"soft\", or \"sampled-top-k\", got \"{other}\""
            ))),
        }
    }

    /// Whether [`Self::balance_over_passes`] is `"mean"`, or an error for an unknown name.
    pub(crate) fn balance_mean_over_passes(&self) -> Result<bool, ConfigError> {
        match self.balance_over_passes.as_str() {
            "sum" => Ok(false),
            "mean" => Ok(true),
            other => Err(ConfigError::Invalid(format!(
                "balance_over_passes must be \"sum\" or \"mean\", got \"{other}\""
            ))),
        }
    }

    /// Experts that contribute to one token in one core layer: all of them under
    /// `"soft"` routing, [`Self::experts_per_token`] otherwise.
    pub fn active_experts_per_token(&self) -> usize {
        if self.routing == "soft" {
            self.n_experts
        } else {
            self.experts_per_token
        }
    }

    /// Check architecture invariants used by the census and the future forward pass.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.d_model == 0 {
            return Err(invalid("d_model must be greater than 0"));
        }
        if self.n_q_heads == 0 {
            return Err(invalid("n_q_heads must be greater than 0"));
        }
        if self.n_kv_heads == 0 {
            return Err(invalid("n_kv_heads must be greater than 0"));
        }
        if !self.d_model.is_multiple_of(self.n_q_heads) {
            return Err(invalid("d_model must be divisible by n_q_heads"));
        }
        if !self.n_q_heads.is_multiple_of(self.n_kv_heads) {
            return Err(invalid("n_q_heads must be divisible by n_kv_heads"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(invalid("rope_theta must be finite and greater than 0"));
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            return Err(invalid("rms_norm_eps must be finite and greater than 0"));
        }
        if self.vocab_size == 0 {
            return Err(invalid("vocab_size must be greater than 0"));
        }
        if self.context_length == 0 {
            return Err(invalid("context_length must be greater than 0"));
        }
        if self.dense_intermediate_size == 0 {
            return Err(invalid("dense_intermediate_size must be greater than 0"));
        }
        if self.n_experts == 0 {
            return Err(invalid("n_experts must be greater than 0"));
        }
        if self.expert_intermediate_size == 0 {
            return Err(invalid("expert_intermediate_size must be greater than 0"));
        }
        if self.experts_per_token == 0 || self.experts_per_token > self.n_experts {
            return Err(invalid("experts_per_token must be between 1 and n_experts"));
        }
        if self.loop_count_max == 0 {
            return Err(invalid("loop_count_max must be greater than 0"));
        }
        if !(self.loop_count_mean.is_finite()
            && self.loop_count_mean > 0.0
            && self.loop_count_mean <= self.loop_count_max as f64)
        {
            return Err(invalid(
                "loop_count_mean must be greater than 0 and at most loop_count_max",
            ));
        }
        if self.bptt_passes == 0 || self.bptt_passes > self.loop_count_max {
            return Err(invalid("bptt_passes must be between 1 and loop_count_max"));
        }
        if !(self.aux_loss_coef.is_finite() && self.aux_loss_coef >= 0.0) {
            return Err(invalid(
                "aux_loss_coef must be finite and greater than or equal to 0",
            ));
        }
        self.inject_mode()?;
        self.routing_mode()?;
        self.balance_mean_over_passes()?;
        if !(self.residual_scale.is_finite() && self.residual_scale > 0.0) {
            return Err(invalid("residual_scale must be finite and greater than 0"));
        }
        if !(self.router_noise.is_finite() && self.router_noise >= 0.0) {
            return Err(invalid(
                "router_noise must be finite and greater than or equal to 0",
            ));
        }
        if !(self.deep_supervision.is_finite() && self.deep_supervision >= 0.0) {
            return Err(invalid(
                "deep_supervision must be finite and greater than or equal to 0",
            ));
        }
        Ok(())
    }

    /// Parse a complete config document and validate it.
    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        let config: Self = toml::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// Read a TOML config from `path` and validate it.
    pub fn from_path(path: &Path) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path)?;
        Self::from_toml_str(&text)
    }
}

fn invalid(msg: &str) -> ConfigError {
    ConfigError::Invalid(msg.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_checked_in_toml() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/default.toml");
        let loaded = LoopMindConfig::from_path(&path).unwrap();
        assert_eq!(loaded, LoopMindConfig::default());
        assert_eq!(loaded.head_dim(), 64);
    }

    #[test]
    fn tiny_config_matches_checked_in_toml() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/tiny.toml");
        let loaded = LoopMindConfig::from_path(&path).unwrap();
        assert_eq!(loaded, LoopMindConfig::tiny());
        assert_eq!(loaded.head_dim(), 16);
    }

    #[test]
    fn default_config_roundtrips_through_toml() {
        let text = toml::to_string(&LoopMindConfig::default()).unwrap();
        let loaded = LoopMindConfig::from_toml_str(&text).unwrap();
        assert_eq!(loaded, LoopMindConfig::default());
    }

    #[test]
    fn unknown_field_is_rejected() {
        let mut text = toml::to_string(&LoopMindConfig::default()).unwrap();
        text.push_str("\nextra = 1\n");
        assert!(LoopMindConfig::from_toml_str(&text).is_err());
    }

    /// A checkpoint written before these options existed has none of their keys.
    #[test]
    fn a_config_without_the_variant_keys_is_the_default_and_serializes_without_them() {
        let text = toml::to_string(&LoopMindConfig::default()).unwrap();
        for key in [
            "inject",
            "residual_scale",
            "routing",
            "router_noise",
            "deep_supervision",
            "balance_over_passes",
        ] {
            assert!(!text.contains(key), "default config wrote {key}:\n{text}");
        }
        let loaded = LoopMindConfig::from_toml_str(&text).unwrap();
        assert_eq!(loaded, LoopMindConfig::default());
        assert_eq!(loaded.inject, "add");
        assert_eq!(loaded.residual_scale, 1.0);
        assert_eq!(loaded.routing, "top-k");
        assert_eq!(loaded.router_noise, 1.0);
        assert_eq!(loaded.deep_supervision, 0.0);
        assert_eq!(loaded.balance_over_passes, "sum");
        assert!(!loaded.balance_mean_over_passes().unwrap());
        assert_eq!(loaded.inject_mode().unwrap(), Inject::Add);
        assert_eq!(loaded.routing_mode().unwrap(), Routing::TopK);
    }

    #[test]
    fn variant_keys_parse_and_roundtrip() {
        let mut text = toml::to_string(&LoopMindConfig::default()).unwrap();
        text.push_str(
            "inject = \"none\"\nresidual_scale = 0.5\nrouting = \"sampled-top-k\"\n\
             router_noise = 0.25\ndeep_supervision = 0.5\nbalance_over_passes = \"mean\"\n",
        );
        let loaded = LoopMindConfig::from_toml_str(&text).unwrap();
        assert_eq!(loaded.inject_mode().unwrap(), Inject::None);
        assert_eq!(loaded.residual_scale, 0.5);
        assert_eq!(loaded.routing_mode().unwrap(), Routing::SampledTopK);
        assert_eq!(loaded.router_noise, 0.25);
        assert_eq!(loaded.deep_supervision, 0.5);
        assert!(loaded.balance_mean_over_passes().unwrap());
        let again = LoopMindConfig::from_toml_str(&toml::to_string(&loaded).unwrap()).unwrap();
        assert_eq!(again, loaded);

        let soft = LoopMindConfig {
            routing: "soft".into(),
            ..LoopMindConfig::default()
        };
        assert_eq!(soft.routing_mode().unwrap(), Routing::Soft);
        assert_eq!(soft.active_experts_per_token(), soft.n_experts);
        assert_eq!(
            LoopMindConfig::default().active_experts_per_token(),
            LoopMindConfig::default().experts_per_token
        );
    }

    #[test]
    fn rejects_unknown_variant_names_and_bad_scales() {
        let cases: [(LoopMindConfig, &str); 6] = [
            (
                LoopMindConfig {
                    balance_over_passes: "average".into(),
                    ..LoopMindConfig::default()
                },
                "balance_over_passes",
            ),
            (
                LoopMindConfig {
                    inject: "concat".into(),
                    ..LoopMindConfig::default()
                },
                "inject",
            ),
            (
                LoopMindConfig {
                    routing: "topk".into(),
                    ..LoopMindConfig::default()
                },
                "routing",
            ),
            (
                LoopMindConfig {
                    residual_scale: 0.0,
                    ..LoopMindConfig::default()
                },
                "residual_scale",
            ),
            (
                LoopMindConfig {
                    router_noise: -1.0,
                    ..LoopMindConfig::default()
                },
                "router_noise",
            ),
            (
                LoopMindConfig {
                    deep_supervision: f64::NAN,
                    ..LoopMindConfig::default()
                },
                "deep_supervision",
            ),
        ];
        for (config, field) in cases {
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains(field), "{err}");
        }
    }

    #[test]
    fn rejects_heads_that_do_not_divide_width() {
        let config = LoopMindConfig {
            n_q_heads: 3,
            ..LoopMindConfig::default()
        };
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("divisible by n_q_heads"));
    }

    #[test]
    fn rejects_topk_above_expert_count() {
        let config = LoopMindConfig {
            experts_per_token: 64,
            ..LoopMindConfig::default()
        };
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("experts_per_token"));
    }
}
