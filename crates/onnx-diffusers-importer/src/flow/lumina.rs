//! Lumina caption and image refinement with grouped query attention.
use super::*;
use refined::{Alignment, PaddedFlow, Refiner};
use refiners::RefinerWeights;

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
    hidden_size: usize,
    num_layers: usize,
    num_refiner_layers: usize,
    num_attention_heads: usize,
    num_kv_heads: usize,
    multiple_of: usize,
    ffn_dim_multiplier: Option<f64>,
    norm_eps: f32,
    scaling_factor: f32,
    axes_dim_rope: [usize; 3],
    axes_lens: [usize; 3],
    cap_feat_dim: usize,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

fn ff_width(base: usize, multiplier: Option<f64>, multiple: usize) -> Result<usize> {
    let raw = base as f64 * multiplier.unwrap_or(1.);
    ensure!(
        (1.0..=262144.).contains(&raw) && (1..=262144).contains(&multiple),
        "invalid Lumina MLP multiplier or alignment"
    );
    Ok((raw as usize).next_multiple_of(multiple))
}

/// Import a single Lumina 2 velocity prediction with right-padded caption masks.
pub fn import_lumina2(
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
        "Lumina2Transformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let p = c.patch_size;
    let d = c.hidden_size;
    let cap = c.cap_feat_dim;
    let out = c.out_channels.unwrap_or(c.in_channels);
    let heads = c.num_attention_heads;
    let head = d.checked_div(heads).context("zero Lumina heads")?;
    ensure!(
        hidden_width(c.axes_dim_rope, head, heads)? == d
            && c.num_kv_heads > 0
            && heads.is_multiple_of(c.num_kv_heads)
            && c.norm_eps.is_finite()
            && c.norm_eps > 0.,
        "invalid Lumina head groups, rotary axes or epsilon"
    );
    ensure!(
        (1..=64).contains(&p)
            && c.sample_size >= p
            && c.scaling_factor.is_finite()
            && c.scaling_factor > 0.
            && [cap, c.in_channels, out, g.batch, g.text_tokens]
                .iter()
                .all(|v| (1..=262144).contains(v)),
        "invalid Lumina geometry"
    );
    ensure!(
        (1..=256).contains(&c.num_layers) && (1..=256).contains(&c.num_refiner_layers),
        "invalid Lumina depth"
    );
    ensure!(
        g.text_tokens < c.axes_lens[0]
            && (1..=c.axes_lens[1].min(65536)).contains(&g.rows)
            && (1..=c.axes_lens[2].min(65536)).contains(&g.columns),
        "Lumina grid outside rotary bounds"
    );
    let ff = ff_width(4 * d, c.ffn_dim_multiplier, c.multiple_of)?;
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let r = RefinerWeights {
        b: &b,
        d,
        head,
        ff,
        eps: c.norm_eps,
        qk_eps: Some(1e-5),
    };
    let t = d.min(1024);
    let blocks = |name: &str, depth: usize, modulated: bool| {
        (0..depth)
            .map(|i| {
                let n = format!("{name}.{i}");
                let attention = r.grouped_proj(&format!("{n}.attn"), d, c.num_kv_heads * head)?;
                block(&r, &n, modulated, attention)
            })
            .collect::<Result<Vec<_>>>()
    };
    let graph = PaddedFlow {
        grid: JointGrid {
            batch: g.batch,
            text: g.text_tokens,
            rows: g.rows,
            columns: g.columns,
            heads,
            axes: c.axes_dim_rope,
        },
        patches: PatchGrid {
            batch: g.batch,
            channels: c.in_channels,
            extent: [g.rows * p, g.columns * p],
            patch: p,
            width: d,
            positions: PatchPositions::Rotary,
            kernel: b.parameter("x_embedder.weight".into(), &[d, c.in_channels * p * p])?,
            bias: b.parameter("x_embedder.bias".into(), &[d])?,
        },
        base: 10000.,
        time: b.flow_time("time_caption_embed.timestep_embedder", t, 10000., true)?,
        time_scale: 1.,
        silu_before_modulation: true,
        caption_norm: r.norm("time_caption_embed.caption_embedder.0", cap)?,
        caption: b.linear("time_caption_embed.caption_embedder.1", cap, d, true)?,
        alignment: Alignment::MaskedCaption,
        image_layers: blocks("noise_refiner", c.num_refiner_layers, true)?,
        caption_layers: blocks("context_refiner", c.num_refiner_layers, false)?,
        layers: blocks("layers", c.num_layers, true)?,
        final_scale: b.linear("norm_out.linear_1", t, d, true)?,
        output: b.linear("norm_out.linear_2", d, p * p * out, true)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}

fn block<C: SourceProfile, A>(
    r: &RefinerWeights<'_, C>,
    n: &str,
    modulated: bool,
    attention: A,
) -> Result<Refiner<A>> {
    let d = r.d;
    let t = d.min(1024);
    let b = r.b;
    let norm = |key: &str| r.norm(&format!("{n}.{key}"), d);
    Ok(Refiner {
        attention,
        modulation: modulated
            .then(|| b.linear(&format!("{n}.norm1.linear"), t, 4 * d, true))
            .transpose()?,
        attn_norm: [
            norm(if modulated { "norm1.norm" } else { "norm1" })?,
            norm("norm2")?,
        ],
        ff_norm: [norm("ffn_norm1")?, norm("ffn_norm2")?],
        mlp: r.gated_projections(&format!("{n}.feed_forward.linear_"))?,
        injection: None,
    })
}

pub mod next;
