//! NucleusMoE image prediction with expert-selected image tokens.
use super::*;
use choice::{ChoiceBlock, ChoiceFlow};
use nxrt_mobius::nn::ExpertChoice;
use refiners::RefinerWeights;

#[derive(Deserialize)]
#[serde(untagged)]
enum Capacity {
    Uniform(f64),
    Layers(Vec<f64>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _name_or_path: Option<String>,
    _diffusers_version: Option<String>,
    patch_size: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    num_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    joint_attention_dim: usize,
    axes_dims_rope: [usize; 3],
    mlp_ratio: f64,
    moe_enabled: bool,
    dense_moe_strategy: String,
    num_experts: usize,
    moe_intermediate_dim: usize,
    capacity_factors: Capacity,
    use_sigmoid: bool,
    route_scale: f32,
    #[serde(rename = "use_grouped_mm")]
    _use_grouped_mm: bool,
}
impl Snapshot {
    fn routed(&self, i: usize) -> Result<bool> {
        let enabled = match self.dense_moe_strategy.as_str() {
            "leave_first_three_and_last_block_dense" => i >= 3 && i + 1 < self.num_layers,
            "leave_first_three_blocks_dense" => i >= 3,
            "leave_first_block_dense" => i >= 1,
            "all_moe" => true,
            "all_dense" => false,
            _ => anyhow::bail!("unknown NucleusMoE dense strategy"),
        };
        Ok(self.moe_enabled && enabled)
    }
    fn capacity(&self, i: usize, n: usize) -> Result<usize> {
        let factor = match &self.capacity_factors {
            Capacity::Uniform(v) => *v,
            Capacity::Layers(v) => {
                ensure!(
                    v.len() == self.num_layers,
                    "expected one capacity factor per layer"
                );
                v[i]
            }
        };
        let cap = (factor * n as f64 / self.num_experts as f64).ceil();
        ensure!(factor > 0. && cap <= n as f64, "invalid expert capacity");
        Ok((cap as usize).max(1))
    }
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Import a packed image grid with a visibility mask for caption keys.
pub fn import_nucleus_image(
    dir: &Path,
    g: FlowGeometry,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "NucleusMoEImageTransformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let head = c.attention_head_dim;
    let heads = c.num_attention_heads;
    let kv = c.num_key_value_heads.unwrap_or(heads);
    let d = hidden_width(c.axes_dims_rope, head, heads)?;
    let e = c.num_experts;
    let p = c.patch_size;
    let out = c.out_channels.unwrap_or(c.in_channels);
    let t = c.joint_attention_dim;
    ensure!(
        kv > 0
            && heads.is_multiple_of(kv)
            && (1..=256).contains(&c.num_layers)
            && (1..=64).contains(&p)
            && (1..=4096).contains(&e)
            && [g.batch, g.rows, g.columns, g.text_tokens]
                .iter()
                .all(|v| (1..=8192).contains(v))
            && g.rows.max(g.columns) / 2 + g.text_tokens <= 4096
            && [c.in_channels, out, t, c.moe_intermediate_dim]
                .iter()
                .all(|v| (1..=262144).contains(v)),
        "invalid NucleusMoE grid, attention or expert dimensions"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let mut b = Bindings::new(&c, &inspected)?;
    // Diffusers saves a query norm for the KV-only caption stream.
    for i in 0..c.num_layers {
        let key = format!("transformer_blocks.{i}.attn.norm_added_q.weight");
        b.parameter(key.clone(), &[head])?;
        b.tensors.remove(&key);
    }
    let r = RefinerWeights {
        b: &b,
        d,
        head,
        ff: c.moe_intermediate_dim,
        eps: 1e-6,
        qk_eps: Some(1e-6),
    };
    let blocks = (0..c.num_layers)
        .map(|i| {
            let n = format!("transformer_blocks.{i}");
            let mlp = format!("{n}.img_mlp");
            let (stem, f, routed) = if c.routed(i)? {
                let f = c.moe_intermediate_dim;
                let experts = ExpertChoice {
                    router: b.linear(&format!("{mlp}.gate"), 2 * d, e, false)?,
                    gate_up: b.parameter(format!("{mlp}.experts.gate_up_proj"), &[e, d, 2 * f])?,
                    down: b.parameter(format!("{mlp}.experts.down_proj"), &[e, f, d])?,
                    capacity: c.capacity(i, g.rows * g.columns)?,
                    sigmoid: c.use_sigmoid,
                    scale: c.route_scale,
                };
                (format!("{mlp}.shared_expert"), f, Some(experts))
            } else {
                let f = (d as f64 * c.mlp_ratio * 2. / 3.) as usize / 128 * 128;
                ensure!((128..=262144).contains(&f), "invalid dense SwiGLU width");
                (mlp, f, None)
            };
            Ok(ChoiceBlock {
                modulation: b.linear(&format!("{n}.img_mod.1"), d, 4 * d, true)?,
                context: b.linear(&format!("{n}.encoder_proj"), t, d, true)?,
                text_key: b.linear(&format!("{n}.attn.add_k_proj"), d, kv * head, false)?,
                text_value: b.linear(&format!("{n}.attn.add_v_proj"), d, kv * head, false)?,
                text_norm: r.norm(&format!("{n}.attn.norm_added_k"), head)?,
                attention: r.grouped_proj(&format!("{n}.attn"), d, kv * head)?,
                up: b.linear(&format!("{stem}.net.0.proj"), d, 2 * f, false)?,
                down: b.linear(&format!("{stem}.net.2"), f, d, false)?,
                routed,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = ChoiceFlow {
        grid: JointGrid {
            batch: g.batch,
            text: g.text_tokens,
            rows: g.rows,
            columns: g.columns,
            heads,
            axes: c.axes_dims_rope,
        },
        image: b.linear("img_in", c.in_channels, d, true)?,
        text: r.norm("txt_norm", t)?,
        text_width: t,
        time: TimeEmbedding {
            features: TimeFeatures {
                width: d,
                frequency_shift: 0.,
                max_period: 10000.,
                cosine_first: true,
            },
            input: b.linear("time_text_embed.timestep_embedder.linear_1", d, 4 * d, true)?,
            output: b.linear("time_text_embed.timestep_embedder.linear_2", 4 * d, d, true)?,
            dtype: b.dtype,
        },
        time_norm: r.norm("time_text_embed.norm", d)?,
        blocks,
        final_modulation: b.linear("norm_out.linear", d, 2 * d, true)?,
        output: b.linear("proj_out", d, p * p * out, false)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
