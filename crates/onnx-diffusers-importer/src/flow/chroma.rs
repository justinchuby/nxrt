//! Bind the distilled guidance network and ordinary packed flow projections.
use super::*;
use distilled::DistilledFlow;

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
    axes_dims_rope: [usize; 3],
    approximator_num_channels: usize,
    approximator_hidden_dim: usize,
    approximator_layers: usize,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Predict one packed image using distilled modulation and masked captions.
pub fn import_chroma(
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
        "ChromaTransformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let head = c.attention_head_dim;
    let d = hidden_width(c.axes_dims_rope, head, c.num_attention_heads)?;
    let out = c.out_channels.unwrap_or(c.in_channels);
    let freq = c.approximator_num_channels;
    let h = c.approximator_hidden_dim;
    ensure!(
        c.patch_size == 1
            && freq.is_multiple_of(8)
            && [c.in_channels, out, c.joint_attention_dim, freq, h]
                .iter()
                .all(|x| (1..=262144).contains(x)),
        "expected packed Chroma channels and even sinusoidal feature widths"
    );
    ensure!(
        [c.num_layers, c.num_single_layers, c.approximator_layers]
            .iter()
            .all(|x| (1..=256).contains(x)),
        "invalid Chroma depth"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |name: &str, i, o| b.linear(name, i, o, true);
    let (dual, single) = b.flow_blocks(
        [c.num_layers, c.num_single_layers],
        d,
        head,
        4 * d,
        |_, _| Ok(()),
    )?;
    let prefix = "distilled_guidance_layer";
    let layers = (0..c.approximator_layers)
        .map(|i| {
            let n = format!("{prefix}.layers.{i}");
            let weight = b.parameter(format!("{prefix}.norms.{i}.weight"), &[h])?;
            Ok((
                RmsNorm::new(weight, f32::EPSILON, b.dtype)?,
                [
                    linear(&format!("{n}.linear_1"), h, h)?,
                    linear(&format!("{n}.linear_2"), h, h)?,
                ],
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = DistilledFlow {
        grid: JointGrid {
            batch: geometry.batch,
            text: geometry.text_tokens,
            rows: geometry.rows,
            columns: geometry.columns,
            heads: c.num_attention_heads,
            axes: c.axes_dims_rope,
        },
        image: linear("x_embedder", c.in_channels, d)?,
        text: linear("context_embedder", c.joint_attention_dim, d)?,
        input: linear(&format!("{prefix}.in_proj"), freq, h)?,
        layers,
        modulation: linear(&format!("{prefix}.out_proj"), h, d)?,
        dual,
        single,
        output: linear("proj_out", d, out)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
