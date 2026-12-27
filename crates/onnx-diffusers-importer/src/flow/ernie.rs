//! Length-conditioned Ernie Image denoising.
use super::*;
use length::{LengthBlock, LengthConditionedFlow};
use nxrt_mobius::nn::{Activation, GatedMlp, ProjectionPair};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    hidden_size: usize,
    num_attention_heads: usize,
    num_layers: usize,
    ffn_hidden_size: usize,
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    text_in_dim: usize,
    rope_theta: f32,
    rope_axes_dim: [usize; 3],
    eps: f32,
    qk_layernorm: bool,
}

impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Build an image-first prediction. Geometry counts patches and padded text slots.
pub fn import_ernie_image(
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
        "ErnieImageTransformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let p = c.patch_size;
    let d = c.hidden_size;
    let f = c.ffn_hidden_size;
    ensure!(
        c.qk_layernorm
            && (1..=256).contains(&c.num_layers)
            && (1..=64).contains(&p)
            && [
                g.batch,
                g.rows,
                g.columns,
                g.text_tokens,
                f,
                c.text_in_dim,
                c.in_channels,
                c.out_channels,
                c.num_attention_heads
            ]
            .iter()
            .all(|v| (1..=262144).contains(v)),
        "expected Ernie Image with QK RMSNorm and bounded patch and text dimensions"
    );
    let head = d / c.num_attention_heads;
    ensure!(
        hidden_width(c.rope_axes_dim, head, c.num_attention_heads)? == d,
        "inconsistent Ernie Image attention width"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |n: &str, i, o| b.linear(n, i, o, true);
    let blocks = (0..c.num_layers)
        .map(|i| {
            let n = format!("layers.{i}");
            let norm = |k: &str| -> Result<_> {
                Ok(RmsNorm::new(
                    b.parameter(format!("{n}.adaLN_{k}_ln.weight"), &[d])?,
                    c.eps,
                    b.dtype,
                )?)
            };
            let up = |k: &str| b.linear(&format!("{n}.mlp.{k}_proj"), d, f, false);
            Ok(LengthBlock {
                norms: [norm("sa")?, norm("mlp")?],
                attention: CaptionAttention {
                    stream: b.flow_stream(
                        &format!("{n}.self_attention"),
                        false,
                        d,
                        head,
                        Some(c.eps),
                        false,
                    )?,
                    output: b.linear(&format!("{n}.self_attention.to_out.0"), d, d, false)?,
                },
                mlp: GatedMlp::new(
                    ProjectionPair::separate(up("gate")?, up("up")?)?,
                    b.linear(&format!("{n}.mlp.linear_fc2"), f, d, false)?,
                    Activation::GeluErf,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut time = b.flow_time_features("time_embedding", d, 10000., true, d)?;
    time.features.cosine_first = false;
    let graph = LengthConditionedFlow {
        grid: PatchGrid {
            batch: g.batch,
            channels: c.in_channels,
            extent: [g.rows * p, g.columns * p],
            patch: p,
            width: d,
            positions: PatchPositions::Rotary,
            kernel: b.parameter("x_embedder.proj.weight".into(), &[d, c.in_channels, p, p])?,
            bias: b.parameter("x_embedder.proj.bias".into(), &[d])?,
        },
        text_tokens: g.text_tokens,
        text: (c.text_in_dim != d)
            .then(|| b.linear("text_proj", c.text_in_dim, d, false))
            .transpose()?,
        heads: c.num_attention_heads,
        axes: c.rope_axes_dim,
        base: c.rope_theta,
        time,
        modulation: linear("adaLN_modulation.1", d, 6 * d)?,
        blocks,
        epsilon: c.eps,
        final_modulation: linear("final_norm.linear", d, 2 * d)?,
        output: linear("final_linear", d, p * p * c.out_channels)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
