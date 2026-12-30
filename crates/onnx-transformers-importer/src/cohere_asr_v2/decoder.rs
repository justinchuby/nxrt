use super::{cross_attention::bind_cross_attention, *};
use nxrt_mobius::{
    models::{
        clipped_swiglu::ClippedSwiGlu,
        normalized_cross_decoder::{
            DecoderMemory, NormalizedCrossDecoderLayer, build_normalized_cross_decoder,
        },
        normalized_qkv::SplitRotary,
        rounded_causal_attention::RoundedCausalAttention,
    },
    nn::Projection3,
};

#[derive(Deserialize)]
struct DecoderConfig {
    decoder_config: Text,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    model_type: String,
    hidden_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    num_key_value_heads: NonZeroUsize,
    head_dim: NonZeroUsize,
    vocab_size: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    max_position_embeddings: NonZeroUsize,
    sliding_window: Option<NonZeroUsize>,
    layer_types: Option<Vec<String>>,
    attention_bias: Option<bool>,
    mlp_bias: Option<bool>,
    tie_word_embeddings: Option<bool>,
    rms_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    rope_parameters: Rope,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}

/// Import chronological unpadded text chunks with projected encoder memory
/// and explicit append-only self-attention KV feedback.
pub fn import_cohere_asr_v2_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(ComponentArtifact, Arc<WeightStore>)> {
    Ok(import_decoder(
        directory,
        admission,
        options,
        DecoderMemory::ProjectOnDemand,
    )?
    .0)
}

pub(super) type DecoderParts = (
    (ComponentArtifact, Arc<WeightStore>),
    Vec<nxrt_mobius::models::normalized_cross_attention::NormalizedCrossAttention>,
);
pub(super) fn import_decoder(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mode: DecoderMemory,
) -> Result<DecoderParts> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "cohere_asr_v2",
        "Cohere ASR v2 decoder requires the original cohere_asr_v2 parent config"
    );
    let cfg: DecoderConfig =
        serde_json::from_slice(&bytes).context("read original Cohere ASR v2 decoder geometry")?;
    let d = cfg.decoder_config;
    let depth = d.num_hidden_layers.get();
    ensure!(
        d.model_type == "cohere_asr_v2_decoder"
            && d.tie_word_embeddings.unwrap_or(true)
            && d.hidden_act.as_deref().unwrap_or("silu") == "silu"
            && d.rope_parameters.rope_type == "default"
            && d.sliding_window.is_none()
            && d.layer_types.as_ref().is_none_or(
                |types| types.len() == depth && types.iter().all(|k| k == "full_attention")
            ),
        "Cohere ASR v2 decoder requires original tied embeddings, SiLU, default RoPE and full causal attention"
    );
    ensure!(
        depth <= options.graph_limits.max_nodes,
        "Cohere ASR v2 decoder depth {depth} exceeds the graph budget; check the original config or increase graph limits"
    );
    let h = d.hidden_size.get();
    let f = d.intermediate_size.get();
    let width = d.head_dim.get();
    let lanes = |heads: NonZeroUsize| {
        heads
            .get()
            .checked_mul(width)
            .filter(|&w| i64::try_from(w).is_ok())
            .context("Cohere ASR v2 attention width exceeds Int64")
    };
    let q = lanes(d.num_attention_heads)?;
    let kv = lanes(d.num_key_value_heads)?;
    let epsilon = d.rms_norm_eps.unwrap_or(2.441_406_2e-10);
    let rotary = SplitRotary::new(d.head_dim, d.rope_parameters.rope_theta, None)?;
    let declared = declared_dtype(d.dtype.as_deref(), d.torch_dtype.as_deref())?.or(
        declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?,
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut root = Roles::in_namespace(
        &source,
        "transf_decoder._decoder.",
        "embedding.token_embedding.weight",
        declared,
    )?;
    let dtype = root.dtype;
    let embedding =
        root.take_parameter("embedding.token_embedding.weight", &[d.vocab_size.get(), h])?;
    let final_norm = root.take_parameter("final_norm.weight", &[h])?;
    let mut layers = Vec::with_capacity(depth);
    for i in 0..depth {
        let name = format!("transf_decoder._decoder.layers.{i}.");
        let mut roles = Roles::in_namespace(&source, &name, "self_norm.weight", Some(dtype))?;
        let mut linear = |name, out, input| -> Result<_> {
            let weight =
                roles.take_parameter(&format!("self_attention.{name}.weight"), &[out, input])?;
            let bias = d
                .attention_bias
                .unwrap_or(false)
                .then(|| roles.take_parameter(&format!("self_attention.{name}.bias"), &[out]))
                .transpose()?;
            Ok(Linear::new(weight, bias, DataType::Float32)?)
        };
        let self_qkv = Projection3::separate(
            linear("q_proj", q, h)?,
            linear("k_proj", kv, h)?,
            linear("v_proj", kv, h)?,
        )?;
        let self_output = linear("o_proj", h, q)?;
        let self_head_norms = [
            roles.take_parameter("self_attention.q_norm.weight", &[width])?,
            roles.take_parameter("self_attention.k_norm.weight", &[width])?,
        ];
        let mut ffn = |name, out, input| -> Result<_> {
            let weight = roles.take_parameter(&format!("ffn.{name}.weight"), &[out, input])?;
            let bias = d
                .mlp_bias
                .unwrap_or(false)
                .then(|| roles.take_parameter(&format!("ffn.{name}.bias"), &[out]))
                .transpose()?;
            Ok((weight, bias))
        };
        let (gate, gate_bias) = ffn("gate_proj", f, h)?;
        let (up, up_bias) = ffn("up_proj", f, h)?;
        let (down, down_bias) = ffn("down_proj", h, f)?;
        layers.push(NormalizedCrossDecoderLayer {
            self_norm: roles.take_parameter("self_norm.weight", &[h])?,
            self_qkv,
            self_head_norms,
            self_output,
            cross_norm: roles.take_parameter("cross_norm.weight", &[h])?,
            cross: bind_cross_attention(
                &source,
                i,
                [h, q],
                [d.num_attention_heads, d.head_dim],
                Some(dtype),
                d.attention_bias.unwrap_or(false),
                epsilon,
            )?,
            ffn_norm: roles.take_parameter("ffn_norm.weight", &[h])?,
            ffn: ClippedSwiGlu::with_biases(
                [gate, up, down],
                [gate_bias, up_bias, down_bias],
                dtype,
                None,
            )?,
        });
        ensure!(
            roles
                .source
                .keys()
                .all(|k| k.starts_with("cross_attention.")),
            "unexpected original Cohere ASR v2 decoder tensor in {name}: {:?}",
            roles
                .source
                .keys()
                .find(|k| !k.starts_with("cross_attention."))
        );
    }
    let context_limit = options
        .context_limit
        .map_or(d.max_position_embeddings, |n| {
            n.min(d.max_position_embeddings)
        });
    let attention = RoundedCausalAttention {
        heads: d.num_attention_heads,
        kv_heads: d.num_key_value_heads,
        width: d.head_dim,
        dtype,
        context_limit,
        window: None,
    };
    let artifact = build_normalized_cross_decoder(
        &attention,
        &rotary,
        &layers,
        embedding,
        (&final_norm, epsilon),
        mode,
        options.graph_limits,
    )
    .context("build Cohere ASR v2 tied decoder with typed self KV feedback")?;
    Ok((
        bind_component("cohere_asr_v2_decoder", artifact, &source, admission)?,
        layers.into_iter().map(|l| l.cross).collect(),
    ))
}
