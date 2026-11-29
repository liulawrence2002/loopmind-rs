//! Parameter census derived from [`crate::LoopMindConfig`].
//!
//! Counting rules:
//! - Bias-free linear maps. RMSNorm contributes one scale vector of `d_model`.
//! - Each transformer layer has a pre-attention norm and a pre-SwiGLU norm.
//!   One final RMSNorm sits in front of the output head.
//! - Attention is grouped-query: Q and the output projection are `d_model` by
//!   `n_q_heads * head_dim`; K and V are `d_model` by `n_kv_heads * head_dim`.
//! - SwiGLU is three matrices (gate, up, down): `3 * d_model * intermediate`.
//! - A router is `d_model` by `n_experts`.
//! - Tied embeddings are stored once. An untied head adds a second `vocab * d_model`.
//! - The core is stored once, however many times the loop runs.
//! - Active parameters are one pass over the unique layers with top-k experts
//!   per core layer. Embeddings and the output head are excluded. Inactive
//!   experts are excluded. Routers are included.
//! - Under `routing = "soft"` every expert contributes to every token, so all
//!   experts are active. `"sampled-top-k"` uses k experts per token like `"top-k"`.
//! - `inject`, `residual_scale`, `router_noise`, `deep_supervision`, and
//!   `balance_over_passes` add no parameters.

use crate::config::{ConfigError, LoopMindConfig};

/// Stored and active parameter counts for one config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamBreakdown {
    /// Token embedding matrix. Shared with the head when embeddings are tied.
    pub embeddings: u64,
    /// Untied output projection. Zero when embeddings are tied.
    pub head: u64,
    /// Q, K, V, and output projections across every unique layer.
    pub attention: u64,
    /// Pre-norm scales plus the final RMSNorm.
    pub norms: u64,
    /// Dense SwiGLU weights in the prelude and coda.
    pub dense_ffn: u64,
    /// Core routers. Counted in full in both total and active.
    pub routers: u64,
    /// Every expert in the shared core.
    pub experts: u64,
    /// Experts one token uses on one pass through the core: the top-k path, or every
    /// expert under soft routing.
    pub active_experts: u64,
    /// All stored parameters. The shared core is included once.
    pub total: u64,
    /// Parameters touched by one token on one pass, excluding embeddings and head.
    pub active: u64,
}

impl ParamBreakdown {
    /// Experts that exist in the checkpoint and that one token does not use.
    pub fn inactive_experts(self) -> u64 {
        self.experts - self.active_experts
    }
}

impl LoopMindConfig {
    /// Derive the parameter census from this config's widths and layer counts.
    pub fn param_breakdown(&self) -> Result<ParamBreakdown, ConfigError> {
        self.validate()?;

        let d = dim(self.d_model)?;
        let n_q = dim(self.n_q_heads)?;
        let n_kv = dim(self.n_kv_heads)?;
        let head_dim = d / n_q;
        let q_width = mul(n_q, head_dim)?;
        let kv_width = mul(n_kv, head_dim)?;
        let attn_one = add(&[
            mul(d, q_width)?,
            mul(d, kv_width)?,
            mul(d, kv_width)?,
            mul(q_width, d)?,
        ])?;

        let n_prelude = dim(self.n_prelude_layers)?;
        let n_core = dim(self.n_core_layers)?;
        let n_coda = dim(self.n_coda_layers)?;
        let n_layers = add(&[n_prelude, n_core, n_coda])?;
        let n_dense = add(&[n_prelude, n_coda])?;

        let attention = mul(attn_one, n_layers)?;
        let layer_norms = mul(mul(2, n_layers)?, d)?;
        let final_norm = if n_layers == 0 { 0 } else { d };
        let state_norm = if self.state_norm { d } else { 0 };
        let norms = add(&[layer_norms, final_norm, state_norm])?;

        let dense_one = mul(mul(3, d)?, dim(self.dense_intermediate_size)?)?;
        let dense_ffn = mul(dense_one, n_dense)?;

        let n_experts = dim(self.n_experts)?;
        let router_one = mul(d, n_experts)?;
        let routers = mul(router_one, n_core)?;

        let expert = mul(mul(3, d)?, dim(self.expert_intermediate_size)?)?;
        let experts = mul(mul(expert, n_experts)?, n_core)?;
        let active_experts = mul(mul(expert, dim(self.active_experts_per_token())?)?, n_core)?;

        let embeddings = mul(dim(self.vocab_size)?, d)?;
        let head = if self.tie_embeddings { 0 } else { embeddings };

        let total = add(&[
            embeddings, head, attention, norms, dense_ffn, routers, experts,
        ])?;
        let active = add(&[attention, norms, dense_ffn, routers, active_experts])?;

        Ok(ParamBreakdown {
            embeddings,
            head,
            attention,
            norms,
            dense_ffn,
            routers,
            experts,
            active_experts,
            total,
            active,
        })
    }

    /// Forward-plus-backward FLOPs for one token when the core runs `mean_loops` times.
    ///
    /// Counts 6 FLOPs per active parameter (2 forward, 4 backward). The prelude and
    /// coda run once. The core's active parameters run `mean_loops` times. Embeddings
    /// are a lookup and are not included.
    ///
    /// Soft routing counts every expert, through the census. Deep supervision sends a
    /// second state through the coda and the final norm, so they are counted twice when
    /// it is on and a sequence can have an earlier pass to read. A sequence that draws
    /// a single loop skips that second read, which this estimate ignores.
    pub fn train_flops_per_token(&self, mean_loops: f64) -> Result<f64, ConfigError> {
        let params = self.param_breakdown()?;
        let width = self.d_model as u64;
        let n_core = self.n_core_layers as u64;
        let n_dense = (self.n_prelude_layers + self.n_coda_layers) as u64;
        let n_layers = n_dense + n_core;
        let attn_one = params.attention.checked_div(n_layers).unwrap_or(0);
        let dense_one = params.dense_ffn.checked_div(n_dense).unwrap_or(0);
        let norms_per_layer = 2 * width;
        let final_norm = if n_layers == 0 { 0 } else { width };
        let core_once =
            attn_one * n_core + norms_per_layer * n_core + params.routers + params.active_experts;
        let non_core =
            attn_one * n_dense + dense_one * n_dense + norms_per_layer * n_dense + final_norm;
        let second_read =
            if self.deep_supervision > 0.0 && self.bptt_passes >= 2 && mean_loops > 1.0 {
                let n_coda = self.n_coda_layers as u64;
                (attn_one + dense_one + norms_per_layer) * n_coda + final_norm
            } else {
                0
            };
        Ok(6.0 * ((non_core + second_read) as f64 + mean_loops * core_once as f64))
    }

    /// Multi-line census for the `params` command.
    pub fn report(&self) -> Result<String, ConfigError> {
        let params = self.param_breakdown()?;
        Ok(render(self, &params))
    }
}

fn render(config: &LoopMindConfig, params: &ParamBreakdown) -> String {
    let backends = crate::compiled_backends().join(", ");
    let mut out = String::new();
    line(&mut out, format_args!("loopmind parameter census"));
    line(
        &mut out,
        format_args!("framework: {} ({backends})", crate::framework_name()),
    );
    line(
        &mut out,
        format_args!(
            "d_model: {}   q_heads: {}   kv_heads: {}   head_dim: {}",
            config.d_model,
            config.n_q_heads,
            config.n_kv_heads,
            config.head_dim()
        ),
    );
    line(
        &mut out,
        format_args!(
            "rope_theta: {}   rms_norm_eps: {}",
            config.rope_theta, config.rms_norm_eps
        ),
    );
    line(
        &mut out,
        format_args!(
            "vocab: {} {}   context: {}",
            config.vocab_size,
            if config.tie_embeddings {
                "tied"
            } else {
                "untied"
            },
            config.context_length
        ),
    );
    line(
        &mut out,
        format_args!(
            "layers: {} dense prelude + {} moe core (looped) + {} dense coda",
            config.n_prelude_layers, config.n_core_layers, config.n_coda_layers
        ),
    );
    line(
        &mut out,
        format_args!(
            "experts: {} x width {}, top-{}, re-route each pass: {}",
            config.n_experts,
            config.expert_intermediate_size,
            config.experts_per_token,
            config.reroute_every_pass
        ),
    );
    line(
        &mut out,
        format_args!(
            "loops: mean {}, max {}, backprop through last {}",
            config.loop_count_mean, config.loop_count_max, config.bptt_passes
        ),
    );
    line(
        &mut out,
        format_args!("aux loss coef: {}", config.aux_loss_coef),
    );
    // Variant options are listed only when they differ from the default model.
    if config.inject != "add" {
        line(&mut out, format_args!("inject: {}", config.inject));
    }
    if config.residual_scale != 1.0 {
        line(
            &mut out,
            format_args!("core residual scale: {}", config.residual_scale),
        );
    }
    match config.routing.as_str() {
        "soft" => line(
            &mut out,
            format_args!(
                "routing: soft, all {} experts weighted per token (top-{} is not used)",
                config.n_experts, config.experts_per_token
            ),
        ),
        "sampled-top-k" => line(
            &mut out,
            format_args!(
                "routing: sampled-top-k in training (Gumbel noise x {}), top-k at inference",
                config.router_noise
            ),
        ),
        _ => {}
    }
    if config.deep_supervision > 0.0 {
        line(
            &mut out,
            format_args!(
                "deep supervision: {} x loss at one earlier pass",
                config.deep_supervision
            ),
        );
    }
    if config.balance_over_passes != "sum" {
        line(
            &mut out,
            format_args!("balance loss over passes: {}", config.balance_over_passes),
        );
    }
    line(&mut out, format_args!(""));

    let embed_label = if config.tie_embeddings {
        "embeddings (tied)"
    } else {
        "embeddings"
    };
    let mut rows = vec![
        (embed_label, params.embeddings),
        ("attention", params.attention),
        ("rmsnorm", params.norms),
        ("dense swiglu", params.dense_ffn),
        ("routers", params.routers),
        ("experts (all)", params.experts),
    ];
    if params.head > 0 {
        rows.insert(1, ("output head (untied)", params.head));
    }
    rows.push(("total", params.total));
    rows.push(("active experts", params.active_experts));
    rows.push(("inactive experts", params.inactive_experts()));
    rows.push(("active per token", params.active));
    push_table(&mut out, &rows);

    line(&mut out, format_args!(""));
    line(
        &mut out,
        format_args!(
            "active excludes embeddings and the output head; the shared core is counted once"
        ),
    );
    line(
        &mut out,
        format_args!("active = attention + rmsnorm + dense swiglu + routers + active experts"),
    );
    line(
        &mut out,
        format_args!("total = active + inactive experts + embeddings + untied head"),
    );
    out
}

fn push_table(out: &mut String, rows: &[(&str, u64)]) {
    let label_width = rows.iter().map(|(label, _)| label.len()).max().unwrap_or(0);
    let value_width = rows
        .iter()
        .map(|(_, value)| format_count(*value).len())
        .max()
        .unwrap_or(0);
    for (label, value) in rows {
        line(
            out,
            format_args!(
                "  {label:<label_width$}  {value:>value_width$}",
                value = format_count(*value)
            ),
        );
    }
}

fn format_count(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn line(out: &mut String, args: std::fmt::Arguments<'_>) {
    std::fmt::Write::write_fmt(out, args).expect("formatting into a string");
    out.push('\n');
}

fn dim(value: usize) -> Result<u64, ConfigError> {
    u64::try_from(value).map_err(|_| ConfigError::Invalid("dimension does not fit in u64".into()))
}

fn mul(left: u64, right: u64) -> Result<u64, ConfigError> {
    left.checked_mul(right)
        .ok_or_else(|| ConfigError::Invalid("parameter count overflowed".into()))
}

fn add(values: &[u64]) -> Result<u64, ConfigError> {
    values.iter().try_fold(0u64, |acc, value| {
        acc.checked_add(*value)
            .ok_or_else(|| ConfigError::Invalid("parameter count overflowed".into()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_census_matches_hand_expansion() {
        let config = LoopMindConfig::default();
        let params = config.param_breakdown().unwrap();

        let d = 256u64;
        let attn_one = d * d + d * 128 + d * 128 + d * d;
        assert_eq!(attn_one, 196_608);
        let attention = attn_one * 4;
        let norms = 4 * 2 * d + d;
        let dense = 2 * 3 * d * 768;
        let routers = 2 * d * 32;
        let expert = 3 * d * 128;
        let experts = 2 * 32 * expert;
        let active_experts = 2 * 2 * expert;
        let embeddings = 6_400 * d;

        assert_eq!(params.attention, attention);
        assert_eq!(params.norms, norms);
        assert_eq!(params.dense_ffn, dense);
        assert_eq!(params.routers, routers);
        assert_eq!(params.experts, experts);
        assert_eq!(params.active_experts, active_experts);
        assert_eq!(params.embeddings, embeddings);
        assert_eq!(params.head, 0);
        assert_eq!(
            params.total,
            embeddings + attention + norms + dense + routers + experts
        );
        assert_eq!(
            params.active,
            attention + norms + dense + routers + active_experts
        );
        assert_eq!(params.total, 9_914_624);
        assert_eq!(params.active, 2_377_984);

        // The M0 brief's 9_654_016 / 2_117_376 uses the same embedding and MoE
        // terms. Both figures are short by the dense-block residual below.
        // No integer dense width hits that residual for this pre-norm block.
        assert_eq!(params.total - 9_654_016, params.active - 2_117_376);
        assert_eq!(
            params.total - params.active - embeddings,
            params.inactive_experts()
        );
    }

    #[test]
    fn loop_settings_and_context_do_not_add_parameters() {
        let base = LoopMindConfig::default().param_breakdown().unwrap();
        let shifted = LoopMindConfig {
            context_length: 128,
            loop_count_mean: 1.0,
            loop_count_max: 4,
            bptt_passes: 1,
            reroute_every_pass: false,
            rope_theta: 10_000.0,
            ..LoopMindConfig::default()
        };
        assert_eq!(shifted.param_breakdown().unwrap(), base);
    }

    #[test]
    fn untying_the_head_adds_an_embedding_sized_matrix_to_the_total_only() {
        let tied = LoopMindConfig::default().param_breakdown().unwrap();
        let untied = LoopMindConfig {
            tie_embeddings: false,
            ..LoopMindConfig::default()
        };
        let untied = untied.param_breakdown().unwrap();
        assert_eq!(untied.head, tied.embeddings);
        assert_eq!(untied.total, tied.total + tied.embeddings);
        assert_eq!(untied.active, tied.active);
    }

    #[test]
    fn routing_all_experts_grows_active_without_growing_the_checkpoint() {
        let sparse = LoopMindConfig::default().param_breakdown().unwrap();
        let dense_route = LoopMindConfig {
            experts_per_token: LoopMindConfig::default().n_experts,
            ..LoopMindConfig::default()
        };
        let dense_route = dense_route.param_breakdown().unwrap();
        assert_eq!(dense_route.total, sparse.total);
        assert_eq!(dense_route.active_experts, dense_route.experts);
        assert!(dense_route.active > sparse.active);
        assert_eq!(
            dense_route.active - sparse.active,
            sparse.inactive_experts()
        );
    }

    #[test]
    fn soft_routing_makes_every_expert_active() {
        let base = LoopMindConfig::default().param_breakdown().unwrap();
        let soft_config = LoopMindConfig {
            routing: "soft".into(),
            ..LoopMindConfig::default()
        };
        let soft = soft_config.param_breakdown().unwrap();
        assert_eq!(soft.total, base.total);
        assert_eq!(soft.total, 9_914_624);
        assert_eq!(soft.experts, base.experts);
        assert_eq!(soft.active_experts, soft.experts);
        assert_eq!(soft.inactive_experts(), 0);
        assert_eq!(soft.active, base.active + base.inactive_experts());
        // attention + norms + dense + routers + all 2 * 32 experts of 3 * 256 * 128.
        assert_eq!(soft.active, 2_377_984 + 2 * 30 * 3 * 256 * 128);
        assert_eq!(soft.total, soft.active + soft.embeddings);

        // The same census as top-k with k set to every expert.
        let all_k = LoopMindConfig {
            experts_per_token: 32,
            ..LoopMindConfig::default()
        };
        assert_eq!(soft, all_k.param_breakdown().unwrap());

        // The core's expert cost per loop grows by the experts that were inactive.
        let base_flops = LoopMindConfig::default()
            .train_flops_per_token(4.0)
            .unwrap();
        let soft_flops = soft_config.train_flops_per_token(4.0).unwrap();
        assert_eq!(
            soft_flops - base_flops,
            6.0 * 4.0 * base.inactive_experts() as f64
        );
        let report = soft_config.report().unwrap();
        assert!(report.contains("routing: soft"));
        let inactive = report
            .lines()
            .find(|row| row.trim_start().starts_with("inactive experts"))
            .unwrap();
        assert!(inactive.ends_with(" 0"), "{inactive}");
    }

    #[test]
    fn the_other_variants_leave_the_census_alone() {
        let base_config = LoopMindConfig::default();
        let base = base_config.param_breakdown().unwrap();
        let variant = LoopMindConfig {
            inject: "none".into(),
            residual_scale: 0.5,
            routing: "sampled-top-k".into(),
            router_noise: 2.0,
            deep_supervision: 0.5,
            balance_over_passes: "mean".into(),
            ..LoopMindConfig::default()
        };
        assert_eq!(variant.param_breakdown().unwrap(), base);

        // Deep supervision reads the coda and the final norm a second time.
        let d = 256.0;
        let coda = 196_608.0 + 3.0 * d * 768.0 + 2.0 * d;
        let extra = variant.train_flops_per_token(4.0).unwrap()
            - base_config.train_flops_per_token(4.0).unwrap();
        assert_eq!(extra, 6.0 * (coda + d));
        // One loop leaves no earlier pass, and neither does a one-pass backprop window.
        assert_eq!(
            variant.train_flops_per_token(1.0).unwrap(),
            base_config.train_flops_per_token(1.0).unwrap()
        );
        let one_pass_window = LoopMindConfig {
            bptt_passes: 1,
            ..variant.clone()
        };
        assert_eq!(
            one_pass_window.train_flops_per_token(4.0).unwrap(),
            base_config.train_flops_per_token(4.0).unwrap()
        );

        let report = variant.report().unwrap();
        assert!(report.contains("inject: none"));
        assert!(report.contains("core residual scale: 0.5"));
        assert!(report.contains("routing: sampled-top-k"));
        assert!(report.contains("deep supervision: 0.5"));
        assert!(report.contains("balance loss over passes: mean"));
        let default_report = base_config.report().unwrap();
        for word in [
            "inject",
            "residual scale",
            "routing",
            "deep supervision",
            "balance loss",
        ] {
            assert!(!default_report.contains(word), "{word}");
        }
    }

    #[test]
    fn report_prints_the_default_totals() {
        let config = LoopMindConfig::default();
        let report = config.report().unwrap();
        assert!(report.contains("9,914,624"));
        assert!(report.contains("2,377,984"));
        assert!(report.contains("burn"));
        assert!(report.contains("flex"));
        assert!(report.contains("embeddings (tied)"));
    }

    #[test]
    fn format_count_groups_thousands() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(512), "512");
        assert_eq!(format_count(2_048), "2,048");
        assert_eq!(format_count(1_638_400), "1,638,400");
        assert_eq!(format_count(9_914_624), "9,914,624");
    }
}
