use super::*;
use crate::vision::fused_frame_block::FusedFrameBlockSpec;
use nxrt_mobius::nn::Activation;

const MLP: [&str; 2] = ["mlp.linear_fc1", "mlp.linear_fc2"];

/// Import one original Compass vision layer using its eager attention arithmetic.
/// Feed positioned patch `hidden_states`, Float32 half-head factors, and Int64 `frame_ids`.
pub fn import_cohere_compass_frame_block_checkpoint(
    directory: &Path,
    layer: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Compass vision blocks do not use a text context_limit; omit it"
    );
    let (v, dtype, prefix) = read_vision(directory)?;
    let depth = v
        .depth
        .context("missing Compass vision depth; restore the original architecture")?
        .get();
    ensure!(
        layer < depth,
        "Compass vision layer {layer} is outside configured depth {depth}; select a layer below {depth}"
    );
    let spec = spec(&v)?;
    let namespace = format!("{prefix}blocks.{layer}.");
    let keys = keys(&namespace);
    let source = open_component_weights(
        directory,
        &namespace,
        &keys.each_ref().map(String::as_str),
        admission.clone(),
    )?;
    let block = spec.bind(&source, &namespace, dtype)?;
    let graph = block
        .build(options.graph_limits)
        .with_context(|| format!("build the Compass vision block {layer}"))?;
    bind_graph("cohere_compass_frame_block", graph, &source, admission)
}

pub(super) fn keys(namespace: &str) -> [String; 12] {
    FusedFrameBlockSpec::roles(MLP, namespace)
}

pub(super) fn spec(v: &Vision) -> Result<FusedFrameBlockSpec> {
    let width = v.hidden_size.get();
    let heads = v
        .num_heads
        .context("missing Compass vision num_heads; restore original axial geometry")?
        .get();
    ensure!(
        width.is_multiple_of(heads) && (width / heads).is_multiple_of(4),
        "Compass vision hidden_size {width} and num_heads {heads} must give a head width divisible by four"
    );
    let intermediate = v
        .intermediate_size
        .context("missing Compass vision intermediate_size; restore original MLP geometry")?
        .get();
    let activation = match v.hidden_act.as_deref().unwrap_or("gelu_pytorch_tanh") {
        "gelu_pytorch_tanh" | "gelu_new" => Activation::GeluTanh,
        "gelu" => Activation::GeluErf,
        other => anyhow::bail!(
            "Compass vision hidden_act {other:?} is unsupported; use the original GELU profile"
        ),
    };
    Ok(FusedFrameBlockSpec {
        width,
        heads,
        intermediate,
        epsilon: 1e-6,
        activation,
        mlp: MLP,
    })
}
