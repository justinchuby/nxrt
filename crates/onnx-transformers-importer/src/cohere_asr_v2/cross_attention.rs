use super::*;
use nxrt_mobius::models::normalized_cross_attention::NormalizedCrossAttention;

#[derive(Deserialize)]
struct DecoderConfig {
    decoder_config: Decoder,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Decoder {
    model_type: String,
    hidden_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    head_dim: Option<NonZeroUsize>,
    rms_norm_eps: Option<f32>,
    attention_bias: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

/// Import one decoder cross-attention branch. Pass already normalized query
/// rows, projected encoder memory and its Int32 valid-frame mask. At least one
/// memory row must be valid for each batch item. No mutable state is produced.
pub fn import_cohere_asr_v2_cross_attention_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Cohere ASR v2 cross-attention does not take a context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "cohere_asr_v2",
        "Cohere ASR v2 cross-attention requires the original cohere_asr_v2 parent config"
    );
    let cfg: DecoderConfig = serde_json::from_slice(&bytes)
        .context("read original Cohere ASR v2 decoder cross-attention geometry")?;
    let dec = &cfg.decoder_config;
    let depth = dec.num_hidden_layers.get();
    ensure!(
        dec.model_type == "cohere_asr_v2_decoder" && layer < depth,
        "Cohere ASR v2 cross-attention requires the original decoder and layer {layer} within depth {depth}"
    );
    let hidden = dec.hidden_size.get();
    let heads = dec.num_attention_heads;
    let width = dec.head_dim.or_else(|| {
        if hidden.is_multiple_of(heads.get()) { NonZeroUsize::new(hidden / heads.get()) } else { None }
    }).context("Cohere ASR v2 cross-attention requires head_dim or hidden_size divisible by num_attention_heads")?;
    let lanes = heads
        .get()
        .checked_mul(width.get())
        .filter(|&w| i64::try_from(w).is_ok())
        .context("Cohere ASR v2 cross-attention projection width exceeds Int64")?;
    let declared = declared_dtype(dec.dtype.as_deref(), dec.torch_dtype.as_deref())?.or(
        declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let model = bind_cross_attention(
        &source,
        layer,
        [hidden, lanes],
        [heads, width],
        declared,
        dec.attention_bias.unwrap_or(false),
        dec.rms_norm_eps.unwrap_or(2.441_406_2e-10),
    )?;
    let graph = model
        .build(options.graph_limits)
        .context("build Cohere ASR v2 decoder cross-attention")?;
    let (artifact, weights) = bind_component(
        "cohere_asr_v2_cross_attention",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}

pub(super) fn bind_cross_attention(
    source: &AdmittedSafeTensors,
    layer: usize,
    [hidden, lanes]: [usize; 2],
    [heads, width]: [NonZeroUsize; 2],
    declared: Option<DataType>,
    bias: bool,
    epsilon: f32,
) -> Result<NormalizedCrossAttention> {
    let path = format!("transf_decoder._decoder.layers.{layer}.cross_attention.");
    let mut roles = Roles::in_namespace(source, &path, "q_proj.weight", declared)?;
    let dtype = roles.dtype;
    let mut linear = |name, out, input| -> Result<_> {
        let weight = roles.take_parameter(&format!("{name}.weight"), &[out, input])?;
        let bias = bias
            .then(|| roles.take_parameter(&format!("{name}.bias"), &[out]))
            .transpose()?;
        Ok(Linear::new(weight, bias, DataType::Float32)?)
    };
    let model = NormalizedCrossAttention {
        heads,
        width,
        dtype,
        epsilon,
        query: linear("q_proj", lanes, hidden)?,
        key: linear("k_proj", lanes, hidden)?,
        value: linear("v_proj", lanes, hidden)?,
        output: linear("o_proj", hidden, lanes)?,
        query_scale: roles.take_parameter("q_norm.weight", &[width.get()])?,
        key_scale: roles.take_parameter("k_norm.weight", &[width.get()])?,
    };
    ensure!(
        roles.source.is_empty(),
        "unexpected Cohere ASR v2 cross-attention tensor in {path}: {:?}; restore the original projection and head RMS parameters",
        roles.source.keys().next()
    );
    Ok(model)
}
