//! Standard single-frame Z-Image with learned alignment tokens.
use super::*;
use refined::PaddedFlow;
use refiners::RefinerWeights;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    all_patch_size: Vec<usize>,
    all_f_patch_size: Vec<usize>,
    in_channels: usize,
    dim: usize,
    n_layers: usize,
    n_refiner_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    norm_eps: f32,
    qk_norm: bool,
    cap_feat_dim: usize,
    siglip_feat_dim: Option<usize>,
    rope_theta: f64,
    t_scale: f32,
    axes_dims: [usize; 3],
    axes_lens: [usize; 3],
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Predict one velocity field from a single-frame NCHW latent and unpadded caption rows.
pub fn import_z_image(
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
        "ZImageTransformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let [p] = c.all_patch_size.as_slice() else {
        anyhow::bail!("expected one Z-Image patch scale")
    };
    let p = *p;
    let d = c.dim;
    let cap = c.cap_feat_dim;
    let head = d.checked_div(c.n_heads).context("zero Z-Image heads")?;
    ensure!(
        c.n_heads == c.n_kv_heads
            && hidden_width(c.axes_dims, head, c.n_heads)? == d
            && c.norm_eps.is_finite()
            && c.norm_eps > 0.
            && c.t_scale.is_finite()
            && c.t_scale > 0.,
        "invalid Z-Image widths or scales"
    );
    ensure!(
        c.siglip_feat_dim.is_none()
            && c.all_f_patch_size == [1]
            && (1..=64).contains(&p)
            && [cap, c.in_channels, g.batch, g.text_tokens]
                .iter()
                .all(|v| (1..=262144).contains(v)),
        "expected standard single-frame Z-Image"
    );
    ensure!(
        (1..=256).contains(&c.n_layers) && (1..=256).contains(&c.n_refiner_layers),
        "invalid Z-Image depth"
    );
    ensure!(
        g.text_tokens.next_multiple_of(32) + 1 < c.axes_lens[0]
            && (1..=c.axes_lens[1].min(65536)).contains(&g.rows)
            && (1..=c.axes_lens[2].min(65536)).contains(&g.columns),
        "Z-Image grid outside rotary bounds"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let mut b = Bindings::new(&c, &inspected)?;
    let r = RefinerWeights {
        b: &b,
        d,
        head,
        ff: d * 8 / 3,
        eps: c.norm_eps,
        qk_eps: c.qk_norm.then_some(1e-5),
    };
    let blocks = |name: &str, depth: usize, modulated: bool| {
        (0..depth)
            .map(|i| r.block(&format!("{name}.{i}"), modulated, None))
            .collect::<Result<Vec<_>>>()
    };
    let patch_width = c.in_channels * p * p;
    let input = format!("all_x_embedder.{p}-1");
    let output = format!("all_final_layer.{p}-1");
    let graph = PaddedFlow {
        grid: JointGrid {
            batch: g.batch,
            text: g.text_tokens,
            rows: g.rows,
            columns: g.columns,
            heads: c.n_heads,
            axes: c.axes_dims,
        },
        patches: PatchGrid {
            batch: g.batch,
            channels: c.in_channels,
            extent: [g.rows * p, g.columns * p],
            patch: p,
            width: d,
            positions: PatchPositions::Rotary,
            kernel: b.parameter(format!("{input}.weight"), &[d, patch_width])?,
            bias: b.parameter(format!("{input}.bias"), &[d])?,
        },
        base: c.rope_theta,
        time: r.time()?,
        time_scale: c.t_scale,
        silu_before_modulation: false,
        caption_norm: r.norm("cap_embedder.0", cap)?,
        caption: b.linear("cap_embedder.1", cap, d, true)?,
        alignment: refined::Alignment::Learned {
            image: b.parameter("x_pad_token".into(), &[1, d])?,
            caption: b.parameter("cap_pad_token".into(), &[1, d])?,
        },
        image_layers: blocks("noise_refiner", c.n_refiner_layers, true)?,
        caption_layers: blocks("context_refiner", c.n_refiner_layers, false)?,
        layers: blocks("layers", c.n_layers, true)?,
        final_scale: b.linear(&format!("{output}.adaLN_modulation.1"), d.min(256), d, true)?,
        output: b.linear(&format!("{output}.linear"), d, patch_width, true)?,
    }
    .build(budget)?;
    // Both learned tokens were shape- and dtype-checked above. An aligned
    // profile has no consumer for the corresponding padding parameter.
    if (g.rows * g.columns).is_multiple_of(32) {
        b.tensors.remove("x_pad_token");
    }
    if g.text_tokens.is_multiple_of(32) {
        b.tensors.remove("cap_pad_token");
    }
    b.finish(graph, inspected, admission)
}
