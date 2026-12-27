//! SD3 and SD3.5 joint transformer bindings.
use super::*;
use multimodal::{CaptionStream, MultimodalBlock, MultimodalFlow};
use nxrt_mobius::{
    models::diffusion::patch::{PatchGrid, PatchPositions},
    nn::{Activation, Mlp},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    sample_size: usize,
    patch_size: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    num_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    joint_attention_dim: usize,
    caption_projection_dim: usize,
    pooled_projection_dim: usize,
    pos_embed_max_size: usize,
    #[serde(default)]
    dual_attention_layers: Vec<usize>,
    qk_norm: Option<String>,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
/// Import SD3 or SD3.5. Geometry rows and columns count patches, not latent pixels.
pub fn import_sd3(
    dir: &Path,
    geometry: FlowGeometry,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "SD3Transformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c
        .num_attention_heads
        .checked_mul(c.attention_head_dim)
        .filter(|d| (1..=65536).contains(d))
        .context("invalid joint attention width")?;
    let p = c.patch_size;
    let side = c.pos_embed_max_size;
    let out = c.out_channels.unwrap_or(c.in_channels);
    let FlowGeometry {
        batch,
        text_tokens,
        rows,
        columns,
    } = geometry;
    ensure!(
        c.caption_projection_dim == d
            && [
                c.in_channels,
                out,
                c.joint_attention_dim,
                c.pooled_projection_dim
            ]
            .into_iter()
            .all(|x| (1..=262144).contains(&x)),
        "invalid SD3 caption, pool or channel width"
    );
    ensure!(
        (1..=64).contains(&p)
            && c.sample_size >= p
            && (1..=65536).contains(&side)
            && rows > 0
            && columns > 0
            && rows <= side
            && columns <= side
            && batch > 0
            && text_tokens > 0,
        "expected complete SD3 patches within the stored position grid"
    );
    ensure!(
        (1..=256).contains(&c.num_layers) && c.dual_attention_layers.len() <= c.num_layers,
        "invalid SD3 depth or secondary attention count"
    );
    let mut parallel = vec![false; c.num_layers];
    for &i in &c.dual_attention_layers {
        ensure!(
            i < c.num_layers && !parallel[i],
            "invalid or repeated secondary attention index {i}"
        );
        parallel[i] = true;
    }
    let eps = match c.qk_norm.as_deref() {
        None => None,
        Some("rms_norm") => Some(1e-6),
        Some(value) => bail!("unsupported SD3 qk_norm {value}"),
    };
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |key: &str, i, o| b.linear(key, i, o, true);
    let blocks = parallel
        .into_iter()
        .enumerate()
        .map(|(i, extra)| {
            let n = format!("transformer_blocks.{i}");
            let stream = |suffix: &str, text| {
                b.flow_stream(
                    &format!("{n}.{suffix}"),
                    text,
                    d,
                    c.attention_head_dim,
                    eps,
                    true,
                )
            };
            let caption = if i + 1 == c.num_layers {
                CaptionStream::Final {
                    modulation: linear(&format!("{n}.norm1_context.linear"), d, 2 * d)?,
                    attention: stream("attn", true)?,
                }
            } else {
                CaptionStream::Update(Box::new(b.dual_stream(
                    &n,
                    true,
                    d,
                    4 * d,
                    6,
                    stream("attn", true)?,
                )?))
            };
            Ok(MultimodalBlock {
                image: b.dual_stream(
                    &n,
                    false,
                    d,
                    4 * d,
                    if extra { 9 } else { 6 },
                    stream("attn", false)?,
                )?,
                caption,
                parallel: if extra {
                    Some((
                        stream("attn2", false)?,
                        linear(&format!("{n}.attn2.to_out.0"), d, d)?,
                    ))
                } else {
                    None
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = MultimodalFlow {
        grid: PatchGrid {
            batch,
            channels: c.in_channels,
            extent: [rows * p, columns * p],
            patch: p,
            width: d,
            positions: PatchPositions::Cropped {
                side,
                bank: b.parameter("pos_embed.pos_embed".into(), &[1, side * side, d])?,
            },
            kernel: b.parameter("pos_embed.proj.weight".into(), &[d, c.in_channels, p, p])?,
            bias: b.parameter("pos_embed.proj.bias".into(), &[d])?,
        },
        heads: c.num_attention_heads,
        text_tokens,
        context: linear("context_embedder", c.joint_attention_dim, d)?,
        pooled_width: c.pooled_projection_dim,
        pooled: Mlp::new(
            linear(
                "time_text_embed.text_embedder.linear_1",
                c.pooled_projection_dim,
                d,
            )?,
            linear("time_text_embed.text_embedder.linear_2", d, d)?,
            Activation::Silu,
        )?,
        time: b.flow_time("time_text_embed.timestep_embedder", d, 10000., true)?,
        blocks,
        final_modulation: linear("norm_out.linear", d, 2 * d)?,
        output: linear("proj_out", d, p * p * out)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
