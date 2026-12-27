//! FLUX.2 packed token prediction with optional guidance.
use super::*;
use shared::{ParallelBlock, SharedFlow};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    patch_size: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    num_layers: usize,
    num_single_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    joint_attention_dim: usize,
    timestep_guidance_channels: usize,
    mlp_ratio: f64,
    axes_dims_rope: [usize; 4],
    rope_theta: f64,
    eps: f32,
    guidance_embeds: bool,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Predict one packed image from a rectangular grid and an unpadded caption.
pub fn import_flux2(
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
        "Flux2Transformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let head = c.attention_head_dim;
    let d = head
        .checked_mul(c.num_attention_heads)
        .filter(|d| (1..=65536).contains(d))
        .context("invalid FLUX.2 width")?;
    let out = c.out_channels.unwrap_or(c.in_channels);
    let freq = c.timestep_guidance_channels;
    ensure!(
        c.patch_size == 1
            && c.eps == 1e-6
            && freq.is_multiple_of(2)
            && [c.in_channels, out, c.joint_attention_dim, freq]
                .iter()
                .all(|x| (1..=262144).contains(x)),
        "expected packed FLUX.2 dimensions, even time features and eps=1e-6"
    );
    ensure!(
        c.axes_dims_rope
            .iter()
            .try_fold(0usize, |s, &a| s.checked_add(a))
            == Some(head),
        "FLUX.2 rotary axes must span one head"
    );
    ensure!(
        (1..=256).contains(&c.num_layers) && (1..=256).contains(&c.num_single_layers),
        "invalid FLUX.2 depth"
    );
    let hidden = d as f64 * c.mlp_ratio;
    ensure!(
        (1.0..=262144.).contains(&hidden),
        "invalid FLUX.2 MLP ratio"
    );
    let ff = hidden as usize;
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |name: &str, i, o| b.linear(name, i, o, false);
    let time = |key: &str| -> Result<_> {
        let stem = format!("time_guidance_embed.{key}_embedder");
        b.flow_time_features(&stem, d, 10000., false, freq)
    };
    let dual = (0..c.num_layers)
        .map(|i| {
            let n = format!("transformer_blocks.{i}");
            let stream = |text: bool| -> Result<_> {
                let (suffix, output) = if text {
                    ("_context", "to_add_out")
                } else {
                    ("", "to_out.0")
                };
                Ok(DualStream {
                    modulation: (),
                    attention: b.flow_stream(
                        &format!("{n}.attn"),
                        text,
                        d,
                        head,
                        Some(c.eps),
                        false,
                    )?,
                    output: linear(&format!("{n}.attn.{output}"), d, d)?,
                    up: linear(&format!("{n}.ff{suffix}.linear_in"), d, 2 * ff)?,
                    down: linear(&format!("{n}.ff{suffix}.linear_out"), ff, d)?,
                })
            };
            Ok(DualBlock {
                text: stream(true)?,
                image: stream(false)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let single = (0..c.num_single_layers)
        .map(|i| {
            let n = format!("single_transformer_blocks.{i}.attn");
            let norm = |k: &str| -> Result<_> {
                Ok(RmsNorm::new(
                    b.parameter(format!("{n}.norm_{k}.weight"), &[head])?,
                    c.eps,
                    b.dtype,
                )?)
            };
            Ok(ParallelBlock {
                projection: linear(&format!("{n}.to_qkv_mlp_proj"), d, 3 * d + 2 * ff)?,
                norms: HeadNorm::Rms([norm("q")?, norm("k")?]),
                output: linear(&format!("{n}.to_out"), d + ff, d)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = SharedFlow {
        grid: JointGrid {
            batch: geometry.batch,
            text: geometry.text_tokens,
            rows: geometry.rows,
            columns: geometry.columns,
            heads: c.num_attention_heads,
            axes: c.axes_dims_rope,
        },
        rotary_base: c.rope_theta,
        image: linear("x_embedder", c.in_channels, d)?,
        text: linear("context_embedder", c.joint_attention_dim, d)?,
        time: time("timestep")?,
        guidance: c.guidance_embeds.then(|| time("guidance")).transpose()?,
        dual_modulation: [
            linear("double_stream_modulation_txt.linear", d, 6 * d)?,
            linear("double_stream_modulation_img.linear", d, 6 * d)?,
        ],
        single_modulation: linear("single_stream_modulation.linear", d, 3 * d)?,
        dual,
        single,
        final_modulation: linear("norm_out.linear", d, 2 * d)?,
        output: linear("proj_out", d, out)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
