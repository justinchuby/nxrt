//! AuraFlow register tokens, gated feed-forwards and shared patch projection.
use super::*;
use nxrt_mobius::nn::{Activation, GatedMlp, LayerNorm, ProjectionPair};
use registers::{GatedStream, RegisterFlow};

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
    num_mmdit_layers: usize,
    num_single_dit_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    joint_attention_dim: usize,
    caption_projection_dim: usize,
    pos_embed_max_size: usize,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Build a single AuraFlow prediction from raw caption states and normalized time.
pub fn import_auraflow(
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
        "AuraFlowTransformer2DModel".into(),
        config,
    )?;
    prediction(&source, geometry, limits, budget, admission, false).map(|(model, _)| model)
}

pub(crate) fn prediction(
    source: &Component,
    geometry: FlowGeometry,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
    spatial: bool,
) -> Result<(ComponentGraph, Option<Graph>)> {
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c
        .num_attention_heads
        .checked_mul(c.attention_head_dim)
        .filter(|d| (1..=65536).contains(d))
        .context("invalid AuraFlow width")?;
    let out = c.out_channels.unwrap_or(c.in_channels);
    let p = c.patch_size;
    let side = c.pos_embed_max_size.isqrt();
    ensure!(
        side * side == c.pos_embed_max_size && c.sample_size >= p,
        "expected a square AuraFlow position table and complete patches"
    );
    ensure!(
        c.caption_projection_dim == d
            && [out, c.in_channels, c.joint_attention_dim]
                .into_iter()
                .all(|n| (1..=262144).contains(&n)),
        "invalid AuraFlow channel or projection dimensions"
    );
    ensure!(
        (1..=256).contains(&c.num_mmdit_layers) && c.num_single_dit_layers <= 256,
        "invalid AuraFlow joint or single depth"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let grid = b.cropped_grid(geometry, c.in_channels, p, d, side, PatchStorage::Flattened)?;
    let linear = |n: &str, i, o| b.linear(n, i, o, false);
    let ff = (8 * d / 3).next_multiple_of(256);
    let stream = |n: &str, text: bool| -> Result<_> {
        let (suffix, out) = if text {
            ("_context", "to_add_out")
        } else {
            ("", "to_out.0")
        };
        let mut attention = b.flow_stream(
            &format!("{n}.attn"),
            text,
            d,
            c.attention_head_dim,
            None,
            false,
        )?;
        let norm = LayerNorm::without_affine(1e-5, b.dtype)?;
        attention.norms = Some(HeadNorm::Layer(norm));
        let mlp = format!("{n}.ff{suffix}");
        Ok(GatedStream {
            modulation: linear(&format!("{n}.norm1{suffix}.linear"), d, 6 * d)?,
            attention,
            output: linear(&format!("{n}.attn.{out}"), d, d)?,
            ff: GatedMlp::new(
                ProjectionPair::separate(
                    linear(&format!("{mlp}.linear_1"), d, ff)?,
                    linear(&format!("{mlp}.linear_2"), d, ff)?,
                )?,
                linear(&format!("{mlp}.out_projection"), ff, d)?,
                Activation::Silu,
            )?,
        })
    };
    let joint = (0..c.num_mmdit_layers)
        .map(|i| {
            let n = format!("joint_transformer_blocks.{i}");
            Ok([stream(&n, true)?, stream(&n, false)?])
        })
        .collect::<Result<Vec<_>>>()?;
    let single = (0..c.num_single_dit_layers)
        .map(|i| stream(&format!("single_transformer_blocks.{i}"), false))
        .collect::<Result<Vec<_>>>()?;
    let model = RegisterFlow {
        grid,
        heads: c.num_attention_heads,
        text_tokens: geometry.text_tokens,
        registers: b.parameter("register_tokens".into(), &[1, 8, d])?,
        context: linear("context_embedder", c.joint_attention_dim, d)?,
        time: b.flow_time("time_step_proj", d, 10000., true)?,
        joint,
        single,
        final_modulation: linear("norm_out.linear", d, 2 * d)?,
        output: linear("proj_out", d, p * p * out)?,
    };
    let (graph, positions) = if spatial {
        (
            model.build_spatial(budget)?,
            Some(model.grid.cropped_positions(
                budget,
                nxrt_mobius::models::diffusion::patch::CropAlignment::Cell,
            )?),
        )
    } else {
        (model.build(budget)?, None)
    };
    Ok((
        b.finish_with_auxiliary(graph, positions.as_ref(), inspected, admission)?,
        positions,
    ))
}
