//! PRX latent and pixel-space prediction.
use super::*;
use nxrt_mobius::nn::{Activation, GatedMlp, Mlp, ProjectionPair};
use prefix_kv::{PrefixKvBlock, PrefixKvFlow};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    in_channels: usize,
    patch_size: usize,
    context_in_dim: usize,
    hidden_size: usize,
    mlp_ratio: f64,
    num_heads: usize,
    depth: usize,
    axes_dim: Option<[usize; 2]>,
    theta: f64,
    time_factor: f32,
    time_max_period: f32,
    bottleneck_size: Option<usize>,
    #[serde(default)]
    resolution_embeds: bool,
}

impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Import a PRX prediction with patch-grid geometry and a padded caption.
pub fn import_prx(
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
        "PRXTransformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c.hidden_size;
    let p = c.patch_size;
    let axes = c.axes_dim.unwrap_or([32, 32]);
    let width = c.bottleneck_size.unwrap_or(d);
    ensure!(
        [
            g.batch,
            g.rows,
            g.columns,
            g.text_tokens,
            c.in_channels,
            c.context_in_dim,
            c.num_heads,
            width
        ]
        .iter()
        .all(|n| (1..=262144).contains(n))
            && (1..=64).contains(&p)
            && (1..=256).contains(&c.depth),
        "invalid PRX dimensions"
    );
    let head = d / c.num_heads;
    ensure!(
        hidden_width(axes, head, c.num_heads)? == d,
        "invalid PRX attention width"
    );
    let ff = c.mlp_ratio * d as f64;
    ensure!((1.0..=262144.).contains(&ff), "invalid PRX MLP ratio");
    let ff = ff as usize;
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |key: &str, i, o| b.linear(key, i, o, true);
    let blocks = (0..c.depth)
        .map(|i| {
            let n = format!("blocks.{i}");
            let attention = |key: &str, o| b.linear(&format!("{n}.attention.{key}"), d, o, false);
            let norm = |key: &str| -> Result<_> {
                Ok(RmsNorm::new(
                    b.parameter(format!("{n}.attention.norm_{key}.weight"), &[head])?,
                    1e-6,
                    b.dtype,
                )?)
            };
            let up = |key: &str| b.linear(&format!("{n}.{key}_proj"), d, ff, false);
            Ok(PrefixKvBlock {
                modulation: linear(&format!("{n}.modulation.lin"), d, 6 * d)?,
                image_qkv: attention("img_qkv_proj", 3 * d)?,
                image_norm: HeadNorm::Rms([norm("q")?, norm("k")?]),
                text_kv: attention("txt_kv_proj", 2 * d)?,
                text_norm: norm("added_k")?,
                output: attention("to_out.0", d)?,
                mlp: GatedMlp::new(
                    ProjectionPair::separate(up("gate")?, up("up")?)?,
                    b.linear(&format!("{n}.down_proj"), ff, d, false)?,
                    Activation::GeluTanh,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let input = if c.bottleneck_size.is_some() {
        "img_in.0"
    } else {
        "img_in"
    };
    let patch_dim = c.in_channels * p * p;
    let graph = PrefixKvFlow {
        grid: PatchGrid {
            batch: g.batch,
            channels: c.in_channels,
            extent: [g.rows * p, g.columns * p],
            patch: p,
            width,
            positions: PatchPositions::Rotary,
            kernel: b.parameter(format!("{input}.weight"), &[width, patch_dim])?,
            bias: b.parameter(format!("{input}.bias"), &[width])?,
        },
        axes,
        heads: c.num_heads,
        base: c.theta,
        expand: c
            .bottleneck_size
            .map(|v| linear("img_in.1", v, d))
            .transpose()?,
        text_tokens: g.text_tokens,
        text: linear("txt_in", c.context_in_dim, d)?,
        time: TimeEmbedding {
            features: TimeFeatures {
                width: 256,
                frequency_shift: 0.,
                max_period: c.time_max_period,
                cosine_first: true,
            },
            input: linear("time_in.in_layer", 256, d)?,
            output: linear("time_in.out_layer", d, d)?,
            dtype: b.dtype,
        },
        time_scale: c.time_factor,
        resolution: if c.resolution_embeds {
            Some(Mlp::new(
                linear("resolution_embedder.mlp.in_layer", 256, d)?,
                linear("resolution_embedder.mlp.out_layer", d, d)?,
                Activation::Silu,
            )?)
        } else {
            None
        },
        blocks,
        final_modulation: linear("final_layer.adaLN_modulation.1", d, 2 * d)?,
        output: linear("final_layer.linear", d, patch_dim)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
