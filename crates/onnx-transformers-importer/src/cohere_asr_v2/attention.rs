use super::*;
use nxrt_mobius::{
    models::{conformer_attention::ConformerAttention, normalized_qkv::SplitRotary},
    nn::Projection3,
};

#[derive(Deserialize)]
pub(super) struct AttentionConfig {
    pub(super) encoder_config: AttentionFields,
}

#[derive(Deserialize)]
pub(super) struct AttentionFields {
    num_attention_heads: NonZeroUsize,
    num_key_value_heads: Option<NonZeroUsize>,
    head_dim: Option<NonZeroUsize>,
    attention_bias: Option<bool>,
    attention_output_bias: Option<bool>,
    qk_norm: Option<bool>,
    pub(super) rms_norm_eps: Option<f32>,
    rope_parameters: Rope,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}

/// Import a selected bidirectional attention branch, without the block pre-norm
/// or residual. Each batch row must have at least one valid key.
pub fn import_cohere_asr_v2_attention_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    layer: usize,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Cohere ASR v2 encoder attention uses explicit frame visibility, not a context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = Config::parse(&bytes)?;
    let fields = serde_json::from_slice::<AttentionConfig>(&bytes)
        .context("read original Cohere ASR v2 attention geometry")?
        .encoder_config;
    let depth = cfg
        .encoder_config
        .num_hidden_layers
        .context("Cohere ASR v2 attention requires encoder_config.num_hidden_layers")?
        .get();
    ensure!(
        layer < depth,
        "Cohere ASR v2 attention layer {layer} is outside encoder depth {depth}"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind_attention(&cfg, &fields, &source, layer, &PARENT_ENCODER)?
        .build(options.graph_limits)
        .context("build Cohere ASR v2 bidirectional attention")?;
    let (artifact, weights) = bind_component(
        "cohere_asr_v2_attention",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}

pub(super) fn bind_attention(
    cfg: &Config,
    fields: &AttentionFields,
    source: &AdmittedSafeTensors,
    layer: usize,
    layout: &EncoderLayout,
) -> Result<ConformerAttention> {
    let hidden = cfg.encoder_config.hidden_size.get();
    let heads = fields.num_attention_heads;
    ensure!(
        fields.num_key_value_heads.is_none_or(|n| n == heads)
            && fields.qk_norm.unwrap_or(true)
            && fields.rope_parameters.rope_type == "default",
        "Cohere ASR v2 attention requires matching query/KV heads, head RMS normalization and default split-half RoPE"
    );
    let width = fields
        .head_dim
        .or_else(|| {
            hidden
                .is_multiple_of(heads.get())
                .then(|| NonZeroUsize::new(hidden / heads))
                .flatten()
        })
        .context(
            "Cohere ASR v2 requires head_dim or hidden_size divisible by num_attention_heads",
        )?;
    let lanes = heads
        .get()
        .checked_mul(width.get())
        .filter(|&w| i64::try_from(w).is_ok())
        .context("Cohere ASR v2 attention projected width exceeds Int64")?;
    let rotary = SplitRotary::new(width, fields.rope_parameters.rope_theta, None)?;
    let name = format!("{}layers.{layer}.self_attn.", layout.root);
    let [q, k, v, out] = layout.attention_projections;
    let mut roles = Roles::in_namespace(source, &name, &format!("{q}.weight"), cfg.dtype()?)?;
    let mut linear = |name, out, input, bias: bool| -> Result<_> {
        Ok(Linear::new(
            roles.take_parameter(&format!("{name}.weight"), &[out, input])?,
            bias.then(|| roles.take_parameter(&format!("{name}.bias"), &[out]))
                .transpose()?,
            DataType::Float32,
        )?)
    };
    let qkv_bias = fields.attention_bias.unwrap_or(false);
    let qkv = Projection3::separate(
        linear(q, lanes, hidden, qkv_bias)?,
        linear(k, lanes, hidden, qkv_bias)?,
        linear(v, lanes, hidden, qkv_bias)?,
    )?;
    let readout = linear(
        out,
        hidden,
        lanes,
        fields.attention_output_bias.unwrap_or(true),
    )?;
    let q_norm = roles.take_parameter("q_norm.weight", &[width.get()])?;
    let k_norm = roles.take_parameter("k_norm.weight", &[width.get()])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected original Cohere ASR v2 attention tensor in {name}: {:?}",
        roles.source.keys().next()
    );
    Ok(ConformerAttention {
        heads,
        width,
        dtype: roles.dtype,
        epsilon: fields.rms_norm_eps.unwrap_or(2.441_406_2e-10),
        rotary,
        qkv,
        q_norm,
        k_norm,
        readout,
    })
}
