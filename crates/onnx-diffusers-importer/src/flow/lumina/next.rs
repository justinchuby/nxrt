//! Lumina-Next with time-dependent two-axis rotary schedules.
use super::*;
use nxrt_mobius::nn::LayerNorm;
use refined::{MixedAttention, MixedFlow};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    sample_size: usize,
    patch_size: usize,
    in_channels: usize,
    hidden_size: usize,
    num_layers: usize,
    num_attention_heads: usize,
    num_kv_heads: Option<usize>,
    multiple_of: usize,
    ffn_dim_multiplier: Option<f64>,
    norm_eps: f32,
    learn_sigma: bool,
    qk_norm: bool,
    cross_attention_dim: usize,
    scaling_factor: f32,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

#[derive(Clone, Copy)]
pub struct LuminaNextOptions {
    /// Switch from linear interpolation to NTK scaling at this transformer time.
    pub scaling_watershed: f32,
    pub proportional_attention: bool,
}
impl Default for LuminaNextOptions {
    fn default() -> Self {
        Self {
            scaling_watershed: 1.,
            proportional_attention: true,
        }
    }
}

/// Import a packed patch predictor. Resolution scaling follows the Lumina pipeline.
pub fn import_lumina_next(
    dir: &Path,
    g: FlowGeometry,
    options: LuminaNextOptions,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "LuminaNextDiT2DModel".into(),
        config,
    )?;
    let c: Config =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c.hidden_size;
    let heads = c.num_attention_heads;
    let kv = c.num_kv_heads.unwrap_or(heads);
    let head = d.checked_div(heads).context("zero attention heads")?;
    let p = c.patch_size;
    let cap = c.cross_attention_dim;
    ensure!(
        (1..=65536).contains(&d)
            && head > 0
            && head.is_multiple_of(4)
            && head * heads == d
            && kv > 0
            && heads.is_multiple_of(kv),
        "invalid Lumina-Next head groups"
    );
    ensure!(
        (1..=64).contains(&p)
            && (4..=65536).contains(&c.sample_size)
            && (1..=256).contains(&c.num_layers)
            && [
                cap,
                c.in_channels,
                g.batch,
                g.text_tokens,
                g.rows,
                g.columns
            ]
            .iter()
            .all(|v| (1..=65536).contains(v)),
        "invalid Lumina-Next geometry"
    );
    ensure!(
        c.scaling_factor.is_finite()
            && c.scaling_factor > 0.
            && c.norm_eps.is_finite()
            && c.norm_eps > 0.
            && options.scaling_watershed.is_finite(),
        "invalid Lumina-Next scaling"
    );
    let ff = ff_width(8 * d / 3, c.ffn_dim_multiplier, c.multiple_of)?;
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let mut b = Bindings::new(&c, &inspected)?;
    // Upstream declares this parameter but never reads it for dense raster batches.
    b.parameter("pad_token".into(), &[d])?;
    b.tensors.remove("pad_token");
    let r = RefinerWeights {
        b: &b,
        d,
        head,
        ff,
        eps: c.norm_eps,
        qk_eps: None,
    };
    let norm = |n: &str, width| -> Result<_> {
        Ok(LayerNorm::new(
            b.parameter(format!("{n}.weight"), &[width])?,
            Some(b.parameter(format!("{n}.bias"), &[width])?),
            1e-5,
            b.dtype,
        )?)
    };
    let stream = |n: &str, input| -> Result<_> {
        let w = kv * head;
        Ok(AttentionStream {
            query: b.linear(&format!("{n}.to_q"), d, d, false)?,
            key: b.linear(&format!("{n}.to_k"), input, w, false)?,
            value: b.linear(&format!("{n}.to_v"), input, w, false)?,
            norms: if c.qk_norm {
                Some(HeadNorm::Across(Box::new([
                    norm(&format!("{n}.norm_q"), d)?,
                    norm(&format!("{n}.norm_k"), w)?,
                ])))
            } else {
                None
            },
        })
    };
    let layers = (0..c.num_layers)
        .map(|i| {
            let n = format!("layers.{i}");
            let attn = MixedAttention {
                image: stream(&format!("{n}.attn1"), d)?,
                text: stream(&format!("{n}.attn2"), cap)?,
                text_norm: r.norm(&format!("{n}.norm1_context"), cap)?,
                gate: b.parameter(format!("{n}.gate"), &[heads])?,
                output: b.linear(&format!("{n}.attn2.to_out.0"), d, d, false)?,
            };
            block(&r, &n, true, attn)
        })
        .collect::<Result<Vec<_>>>()?;
    let t = d.min(1024);
    let channels = c.in_channels;
    let out = if c.learn_sigma {
        2 * channels
    } else {
        channels
    };
    let graph = MixedFlow {
        patches: PatchGrid {
            batch: g.batch,
            channels,
            extent: [g.rows * p, g.columns * p],
            patch: p,
            width: d,
            positions: PatchPositions::Rotary,
            kernel: b.parameter("patch_embedder.proj.weight".into(), &[d, channels * p * p])?,
            bias: b.parameter("patch_embedder.proj.bias".into(), &[d])?,
        },
        heads,
        text_tokens: g.text_tokens,
        time: b.flow_time("time_caption_embed.timestep_embedder", t, 10000., true)?,
        caption_norm: norm("time_caption_embed.caption_embedder.0", cap)?,
        caption: b.linear("time_caption_embed.caption_embedder.1", cap, t, true)?,
        layers,
        final_scale: b.linear("norm_out.linear_1", t, d, true)?,
        output: b.linear("norm_out.linear_2", d, p * p * out, true)?,
        resolution_scale: ((g.rows * g.columns) as f64).sqrt() * p as f64 / c.sample_size as f64,
        watershed: options.scaling_watershed,
        base_sequence: options
            .proportional_attention
            .then_some((c.sample_size / 2).pow(2)),
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
