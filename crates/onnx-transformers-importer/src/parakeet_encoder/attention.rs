use super::*;
use nxrt_mobius::{
    models::relative_frame_attention::RelativeFrameAttention,
    nn::{Linear, Projection3},
};

#[derive(Deserialize)]
pub(super) struct AttentionConfig {
    pub(super) encoder_config: AttentionFields,
}

#[derive(Deserialize)]
pub(super) struct AttentionFields {
    pub(super) num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    num_key_value_heads: Option<NonZeroUsize>,
    head_dim: Option<NonZeroUsize>,
    pub(super) attention_bias: bool,
}

/// Import a selected TDT encoder relative-attention branch. Pass normalized
/// hidden rows and a Boolean valid-key mask; the residual is caller-owned.
pub fn import_parakeet_attention_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Parakeet TDT encoder attention does not use a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = Parent::parse(&bytes)?;
    let c = serde_json::from_slice::<AttentionConfig>(&bytes)
        .context("read original Parakeet TDT attention geometry")?
        .encoder_config;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind_attention(
        &c,
        cfg.encoder_config.hidden_size.get(),
        &source,
        "encoder.",
        layer,
    )?
    .build(options.graph_limits)
    .context("build the Parakeet TDT relative-attention branch")?;
    bind_output("parakeet_attention", graph, &source, admission)
}

pub(super) fn bind_attention(
    c: &AttentionFields,
    hidden: usize,
    source: &AdmittedSafeTensors,
    namespace: &str,
    layer: usize,
) -> Result<RelativeFrameAttention> {
    let heads = c.num_attention_heads;
    ensure!(
        layer < c.num_hidden_layers.get() && c.num_key_value_heads.is_none_or(|kv| kv == heads),
        "Parakeet TDT relative attention requires the original encoder, layer {layer} within depth {}, and equal query and KV heads",
        c.num_hidden_layers
    );
    let width = c
        .head_dim
        .or_else(|| {
            if hidden.is_multiple_of(heads.get()) {
                NonZeroUsize::new(hidden / heads)
            } else {
                None
            }
        })
        .context("Parakeet requires head_dim or hidden_size divisible by num_attention_heads")?;
    let lanes = heads
        .get()
        .checked_mul(width.get())
        .filter(|&w| i64::try_from(w).is_ok())
        .context("Parakeet relative attention projection width exceeds Int64")?;
    let name = format!("{namespace}layers.{layer}.self_attn.");
    let mut roles = Roles::in_namespace(source, &name, "q_proj.weight", Some(DataType::Float32))?;
    let mut linear = |name, out, input, biased: bool| -> Result<_> {
        let weight = roles.take_parameter(&format!("{name}.weight"), &[out, input])?;
        let bias = biased
            .then(|| roles.take_parameter(&format!("{name}.bias"), &[out]))
            .transpose()?;
        Ok(Linear::new(weight, bias, DataType::Float32)?)
    };
    let projections = Projection3::separate(
        linear("q_proj", lanes, hidden, c.attention_bias)?,
        linear("k_proj", lanes, hidden, c.attention_bias)?,
        linear("v_proj", lanes, hidden, c.attention_bias)?,
    )?;
    let model = RelativeFrameAttention {
        heads,
        width,
        projections,
        output: linear("o_proj", hidden, lanes, c.attention_bias)?,
        relative_key: linear("relative_k_proj", lanes, hidden, false)?,
        content_bias: roles.take_parameter("bias_u", &[heads.get(), width.get()])?,
        position_bias: roles.take_parameter("bias_v", &[heads.get(), width.get()])?,
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected Parakeet attention tensor in {name}: {:?}; restore the original self-attention weights",
        roles.source.keys().next()
    );
    Ok(model)
}
