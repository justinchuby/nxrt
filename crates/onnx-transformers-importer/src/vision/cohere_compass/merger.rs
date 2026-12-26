use super::*;
use nxrt_mobius::{
    models::grid_rotary_vision::patch_merger::{AxialPatchMerger, LayerNormPlacement, PatchNorm},
    nn::Linear,
};

/// Select the final merger or a zero-based slot in `deepstack_visual_indexes`.
#[derive(Clone, Copy)]
pub enum CohereCompassMerger {
    Final,
    DeepStack(usize),
}

/// Import a Compass vision merger without loading the vision encoder graph.
/// Feed `[groups, spatial_merge_size², hidden_size]` in processor merge order.
pub fn import_cohere_compass_merger_checkpoint(
    directory: &Path,
    selection: CohereCompassMerger,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Compass vision merger does not use a text context_limit; omit it"
    );
    let (v, dtype, prefix) = read_vision(directory)?;
    let namespace = namespace(prefix, selection);
    let geometry = geometry(&v, selection)?;
    let keys = keys(&namespace);
    let source = open_component_weights(
        directory,
        &namespace,
        &keys.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let merger = geometry.bind(&source, &namespace, dtype)?;
    let graph = merger
        .build(options.graph_limits)
        .with_context(|| format!("build the Compass merger under {namespace}"))?;
    bind_graph("cohere_compass_merger", graph, &source, admission)
}

pub(super) fn namespace(prefix: &str, selection: CohereCompassMerger) -> String {
    match selection {
        CohereCompassMerger::Final => format!("{prefix}merger."),
        CohereCompassMerger::DeepStack(slot) => format!("{prefix}deepstack_merger_list.{slot}."),
    }
}

pub(super) fn keys(namespace: &str) -> [String; 6] {
    [
        "norm.weight",
        "norm.bias",
        "linear_fc1.weight",
        "linear_fc1.bias",
        "linear_fc2.weight",
        "linear_fc2.bias",
    ]
    .map(|key| format!("{namespace}{key}"))
}

pub(super) fn taps(v: &Vision) -> &[usize] {
    v.deepstack_visual_indexes
        .as_deref()
        .unwrap_or(&DEFAULT_DEEPSTACK_LAYERS)
}

pub(super) struct MergerGeometry {
    hidden: usize,
    group: usize,
    wide: usize,
    output: usize,
    norm_width: usize,
    placement: LayerNormPlacement,
}

pub(super) fn geometry(v: &Vision, selection: CohereCompassMerger) -> Result<MergerGeometry> {
    let hidden = v.hidden_size.get();
    let side = v
        .spatial_merge_size
        .context("missing Compass spatial_merge_size; restore the original patch group geometry")?
        .get();
    let output = v
        .out_hidden_size
        .context("missing Compass out_hidden_size; restore the original feature width")?
        .get();
    let group = side
        .checked_mul(side)
        .context("Compass spatial_merge_size squared overflows; restore original geometry")?;
    let wide = group
        .checked_mul(hidden)
        .filter(|&w| i64::try_from(w).is_ok())
        .context("Compass merged projection width must fit Int64; restore original geometry")?;
    let (norm_width, placement) = match selection {
        CohereCompassMerger::Final => (hidden, LayerNormPlacement::PerPatch),
        CohereCompassMerger::DeepStack(slot) => {
            let taps = taps(v);
            ensure!(
                slot < taps.len(),
                "Compass DeepStack slot {slot} has no configured tap; choose a slot below {}",
                taps.len()
            );
            (wide, LayerNormPlacement::PerGroup)
        }
    };
    Ok(MergerGeometry {
        hidden,
        group,
        wide,
        output,
        norm_width,
        placement,
    })
}

impl MergerGeometry {
    pub(super) fn bind(
        &self,
        source: &nxrt_loader::AdmittedSafeTensors,
        namespace: &str,
        dtype: Option<DataType>,
    ) -> Result<AxialPatchMerger> {
        let Self {
            hidden,
            group,
            wide,
            output,
            norm_width,
            placement,
        } = *self;
        let mut roles = Roles::in_namespace(source, namespace, "norm.weight", dtype)?;
        let norm = PatchNorm::Layer {
            scale: roles.take_parameter("norm.weight", &[norm_width])?,
            bias: roles.take_parameter("norm.bias", &[norm_width])?,
            epsilon: 1e-6,
            placement,
        };
        let dtype = roles.dtype;
        let mut affine = |name, out| -> Result<_> {
            Ok(Linear::new(
                roles.take_parameter(&format!("{name}.weight"), &[out, wide])?,
                Some(roles.take_parameter(&format!("{name}.bias"), &[out])?),
                DataType::Float32,
            )?)
        };
        let merger = AxialPatchMerger {
            hidden,
            group,
            dtype,
            norm,
            input: affine("linear_fc1", wide)?,
            output: affine("linear_fc2", output)?,
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected Compass merger tensor {:?} under {namespace}; restore original checkpoint tensors",
            roles.source.keys().next()
        );
        Ok(merger)
    }
}
