//! Interleaved reference-image and text conditioning.
use super::*;
use interleaved::{InterleavedBlock, InterleavedFlow};
use nxrt_mobius::nn::{Activation, GatedMlp, Mlp, ProjectionPair};

#[derive(Clone, Copy)]
pub struct OmniReference {
    /// Number of original text IDs before this image, excluding other images.
    pub after_tokens: usize,
    pub rows: usize,
    pub columns: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scaling {
    short_factor: Vec<f32>,
    long_factor: Vec<f32>,
    #[serde(rename = "type")]
    kind: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    in_channels: usize,
    patch_size: usize,
    hidden_size: usize,
    rms_norm_eps: f32,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    intermediate_size: usize,
    num_layers: usize,
    pad_token_id: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    original_max_position_embeddings: usize,
    rope_base: f32,
    rope_scaling: Scaling,
    pos_embed_max_size: usize,
    time_step_dim: usize,
    flip_sin_to_cos: bool,
    downscale_freq_shift: f32,
    timestep_activation_fn: String,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Import a fixed unpadded layout shared by all batch rows.
pub fn import_omnigen(
    dir: &Path,
    g: FlowGeometry,
    refs: &[OmniReference],
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "OmniGenTransformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c.hidden_size;
    let f = c.intermediate_size;
    let p = c.patch_size;
    let heads = c.num_attention_heads;
    let t = c.time_step_dim;
    let orig = c.original_max_position_embeddings;
    let max = c.max_position_embeddings;
    ensure!(
        [g.batch, g.text_tokens, d, f, heads, t, c.in_channels]
            .iter()
            .all(|n| (1..=262144).contains(n))
            && c.pad_token_id < c.vocab_size
            && c.vocab_size <= 16777216
            && (1..=256).contains(&c.num_layers)
            && t.is_multiple_of(2)
            && c.timestep_activation_fn == "silu"
            && heads == c.num_key_value_heads
            && d.is_multiple_of(heads)
            && refs.len() <= 128,
        "invalid OmniGen dimensions, activation or head count"
    );
    let head = d / heads;
    ensure!(
        orig > 1
            && head.is_multiple_of(2)
            && matches!(
                c.rope_scaling.kind.as_deref(),
                None | Some("su" | "longrope")
            )
            && [&c.rope_scaling.short_factor, &c.rope_scaling.long_factor]
                .iter()
                .all(|v| v.len() == head / 2 && v.iter().all(|x| x.is_finite() && *x > 0.)),
        "invalid OmniGen short or long rotary factors"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let mut b = Bindings::new(&c, &inspected)?;
    let grid = |geometry, projection| {
        b.cropped_grid(
            geometry,
            c.in_channels,
            p,
            d,
            c.pos_embed_max_size,
            PatchStorage::Convolution {
                projection,
                bank: "patch_embedding.pos_embed",
            },
        )
    };
    let image = grid(g, "patch_embedding.output_image_proj")?;
    let mut length = g.text_tokens + 1 + g.rows * g.columns;
    let mut references = Vec::new();
    let mut last = 0;
    for r in refs {
        ensure!(
            (last..=g.text_tokens).contains(&r.after_tokens),
            "expected ordered reference offsets inside the caption"
        );
        last = r.after_tokens;
        let patches = grid(
            FlowGeometry {
                rows: r.rows,
                columns: r.columns,
                ..g
            },
            "patch_embedding.input_image_proj",
        )?;
        length = length
            .checked_add(r.rows * r.columns)
            .context("OmniGen sequence overflow")?;
        references.push((last, patches));
    }
    ensure!(length <= max, "OmniGen sequence exceeds maximum positions");
    if refs.is_empty() {
        // Still validate the unused reference branch for a text-only layout.
        grid(g, "patch_embedding.input_image_proj")?;
        b.tensors.remove("patch_embedding.input_image_proj.weight");
        b.tensors.remove("patch_embedding.input_image_proj.bias");
    }
    let ratio = max as f64 / orig as f64;
    let amplitude = (1. + ratio.max(1.).ln() / (orig as f64).ln()).sqrt() as f32;
    let linear = |name: &str, i, o| b.linear(name, i, o, true);
    let norm = |n: &str| -> Result<_> {
        Ok(RmsNorm::new(
            b.parameter(format!("{n}.weight"), &[d])?,
            c.rms_norm_eps,
            b.dtype,
        )?)
    };
    let time = |n: &str| -> Result<_> {
        Ok(Mlp::new(
            linear(&format!("{n}.linear_1"), t, d)?,
            linear(&format!("{n}.linear_2"), d, d)?,
            Activation::Silu,
        )?)
    };
    let blocks = (0..c.num_layers)
        .map(|i| {
            let n = format!("layers.{i}");
            Ok(InterleavedBlock {
                norms: [
                    norm(&format!("{n}.input_layernorm"))?,
                    norm(&format!("{n}.post_attention_layernorm"))?,
                ],
                attention: CaptionAttention {
                    stream: b.flow_stream(
                        &format!("{n}.self_attn"),
                        false,
                        d,
                        head,
                        None,
                        false,
                    )?,
                    output: b.linear(&format!("{n}.self_attn.to_out.0"), d, d, false)?,
                },
                mlp: GatedMlp::new(
                    ProjectionPair::concatenated(
                        b.linear(&format!("{n}.mlp.gate_up_proj"), d, 2 * f, false)?,
                        [f, f],
                    )?,
                    b.linear(&format!("{n}.mlp.down_proj"), f, d, false)?,
                    Activation::Silu,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = InterleavedFlow {
        image,
        references,
        tokens: g.text_tokens,
        embedding: b.parameter("embed_tokens.weight".into(), &[c.vocab_size, d])?,
        features: TimeFeatures {
            width: t,
            frequency_shift: c.downscale_freq_shift,
            max_period: 10000.,
            cosine_first: c.flip_sin_to_cos,
        },
        time_token: time("time_token")?,
        condition: time("t_embedder")?,
        heads,
        base: c.rope_base,
        amplitude,
        factors: if length > orig {
            c.rope_scaling.long_factor.clone()
        } else {
            c.rope_scaling.short_factor.clone()
        },
        blocks,
        norm: norm("norm")?,
        modulation: linear("norm_out.linear", d, 2 * d)?,
        output: linear("proj_out", d, p * p * c.in_channels)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
