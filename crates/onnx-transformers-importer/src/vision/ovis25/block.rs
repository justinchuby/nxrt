use super::*;
use nxrt_mobius::{
    models::grid_rotary_vision::{
        affine_frame_block::{AffineFrameBlock, FrameQkv},
        segmented::PackedAttentionPrecision,
    },
    nn::{Activation, LayerNorm, Linear},
};

const PREFIX: &str = "visual_tokenizer.vit.vision_model.encoder.layers.";
pub(super) const ROLE_COUNT: usize = ROLES.len();
const ROLES: [&str; 16] = [
    "layer_norm1.weight",
    "layer_norm1.bias",
    "layer_norm2.weight",
    "layer_norm2.bias",
    "self_attn.q_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.weight",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.out_proj.weight",
    "self_attn.out_proj.bias",
    "mlp.fc1.weight",
    "mlp.fc1.bias",
    "mlp.fc2.weight",
    "mlp.fc2.bias",
];

/// Import one original Ovis2.5 vision encoder block. Supply positioned patch
/// rows, their Float32 half-head factors, and segment IDs for the selected layer.
pub fn import_ovis25_vision_block_checkpoint(
    directory: &Path,
    layer: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 vision blocks do not use a text context_limit; omit it"
    );
    let cfg = Parent::read(directory)?;
    let layers = depth(&cfg.vit_config)?;
    ensure!(
        layer < layers,
        "Ovis2.5 block index {layer} is outside configured depth {layers}; choose an index below {layers}"
    );
    let namespace = format!("{PREFIX}{layer}.");
    let names = block_keys(layer);
    let keys = names.each_ref().map(String::as_str);
    let source = open_component_weights(directory, &namespace, &keys, admission.clone())?;
    let block = bind_block(&cfg, &source, layer)?;
    let graph = block
        .build(options.graph_limits)
        .with_context(|| format!("build the Ovis2.5 packed vision block {layer}"))?;
    super::bind_graph("ovis25_vision_block", graph, &source, admission)
}

pub(super) fn block_keys(layer: usize) -> [String; ROLES.len()] {
    keys(&format!("{PREFIX}{layer}."))
}

pub(super) fn keys(namespace: &str) -> [String; ROLES.len()] {
    ROLES.map(|role| format!("{namespace}{role}"))
}

pub(super) fn depth(v: &Vision) -> Result<usize> {
    Ok(v.num_hidden_layers
        .context("missing Ovis2.5 vit_config.num_hidden_layers; restore the original architecture")?
        .get())
}

pub(super) fn bind_block(
    cfg: &Parent,
    source: &nxrt_loader::AdmittedSafeTensors,
    layer: usize,
) -> Result<AffineFrameBlock> {
    let v = &cfg.vit_config;
    ensure!(
        v.use_rope == Some(true) && v.hidden_act.as_deref() == Some("gelu_pytorch_tanh"),
        "Ovis2.5 vision block requires axial rotary and gelu_pytorch_tanh; restore the original vit_config.use_rope and hidden_act"
    );
    let width = v.hidden_size.get();
    let heads = v
        .num_attention_heads
        .context("missing Ovis2.5 vit_config.num_attention_heads; restore original axial geometry")?
        .get();
    let mlp = v
        .intermediate_size
        .context("missing Ovis2.5 vit_config.intermediate_size; restore original MLP geometry")?
        .get();
    let eps = v.layer_norm_eps.context(
        "missing Ovis2.5 vit_config.layer_norm_eps; restore original normalization geometry",
    )?;
    let namespace = format!("{PREFIX}{layer}.");
    BlockGeometry {
        width,
        heads,
        mlp,
        eps,
    }
    .bind(
        source,
        &namespace,
        cfg.dtype()?,
        PackedAttentionPrecision::Float32,
    )
}

#[derive(Clone, Copy)]
pub(super) struct BlockGeometry {
    pub width: usize,
    pub heads: usize,
    pub mlp: usize,
    pub eps: f32,
}

impl BlockGeometry {
    pub(super) fn bind(
        self,
        source: &AdmittedSafeTensors,
        namespace: &str,
        declared: Option<DataType>,
        attention_precision: PackedAttentionPrecision,
    ) -> Result<AffineFrameBlock> {
        let Self {
            width,
            heads,
            mlp,
            eps,
        } = self;
        ensure!(
            heads > 0
                && width >= heads
                && width.is_multiple_of(heads)
                && (width / heads).is_multiple_of(4),
            "Ovis2.5 hidden_size {width} and num_attention_heads {heads} must give a positive head width divisible by four"
        );
        let mut roles =
            Roles::in_namespace(source, namespace, "self_attn.q_proj.weight", declared)?;
        let dtype = roles.dtype;
        let norm = |roles: &mut Roles<'_>, name| -> Result<_> {
            Ok(LayerNorm::new(
                roles.take_parameter(&format!("{name}.weight"), &[width])?,
                Some(roles.take_parameter(&format!("{name}.bias"), &[width])?),
                eps,
                DataType::Float32,
            )?)
        };
        let linear = |roles: &mut Roles<'_>, name, input, output| -> Result<_> {
            Ok(Linear::new(
                roles.take_parameter(&format!("{name}.weight"), &[output, input])?,
                Some(roles.take_parameter(&format!("{name}.bias"), &[output])?),
                DataType::Float32,
            )?)
        };
        let block = AffineFrameBlock {
            attention_norm: norm(&mut roles, "layer_norm1")?,
            qkv: FrameQkv::Separate(Box::new([
                linear(&mut roles, "self_attn.q_proj", width, width)?,
                linear(&mut roles, "self_attn.k_proj", width, width)?,
                linear(&mut roles, "self_attn.v_proj", width, width)?,
            ])),
            attention_out: linear(&mut roles, "self_attn.out_proj", width, width)?,
            ffn_norm: norm(&mut roles, "layer_norm2")?,
            ffn_in: linear(&mut roles, "mlp.fc1", width, mlp)?,
            ffn_out: linear(&mut roles, "mlp.fc2", mlp, width)?,
            activation: Activation::GeluTanh,
            attention_precision,
            heads,
            dtype,
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected Ovis2.5 block tensor {:?} under {namespace}; restore original checkpoint tensors",
            roles.source.keys().next()
        );
        Ok(block)
    }
}
