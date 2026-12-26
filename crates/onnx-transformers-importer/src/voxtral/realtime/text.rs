use super::*;
use nxrt_mobius::{
    models::{
        clipped_swiglu::ClippedSwiGlu,
        delay_conditioned_decoder::{DelayModulation, build_delay_conditioned_decoder},
        normalized_qkv::SplitRotary,
        rounded_causal_attention::RoundedCausalAttention,
        streaming_frame_encoder::{StreamingFrameEncoder, StreamingFrameLayer},
    },
    nn::{Linear, Projection3},
};

#[derive(Deserialize)]
struct TextConfig {
    text_config: TextFields,
}

#[derive(Deserialize)]
struct TextFields {
    vocab_size: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    num_key_value_heads: NonZeroUsize,
    head_dim: NonZeroUsize,
    rms_norm_eps: Option<f32>,
    sliding_window: NonZeroUsize,
    hidden_act: Option<String>,
    tie_word_embeddings: bool,
    rope_parameters: Rope,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}

const LAYER_KEYS: [&str; 11] = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "ada_rms_norm.linear1.weight",
    "ada_rms_norm.linear2.weight",
];

/// Import Realtime's tied text decoder with additive acoustic input, delay
/// conditioning and bounded KV history. Each token requires one aligned
/// `audio_embeds` row (zero for an unconditioned row).
pub fn import_voxtral_realtime_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(ComponentArtifact, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Voxtral Realtime text uses text_config.sliding_window, not a context_limit override"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = Config::parse(&bytes)?;
    let text = serde_json::from_slice::<TextConfig>(&bytes)
        .context("read Voxtral Realtime text geometry")?
        .text_config;
    let hidden = cfg.text_config.hidden_size.get();
    let intermediate = text.intermediate_size.get();
    let count = text.num_hidden_layers.get();
    let heads = text.num_attention_heads;
    let kv_heads = text.num_key_value_heads;
    let width = text.head_dim;
    let window = text.sliding_window;
    ensure!(
        text.tie_word_embeddings
            && text.hidden_act.as_deref().unwrap_or("silu") == "silu"
            && text.rope_parameters.rope_type == "default",
        "Voxtral Realtime text supports tied word embeddings, SiLU and default split-half RoPE; restore the original text configuration"
    );
    ensure!(
        count <= options.graph_limits.max_nodes,
        "Voxtral Realtime declares {count} text layers, exceeding the graph node budget; check num_hidden_layers or increase graph limits"
    );
    let wide = |heads: NonZeroUsize| {
        heads
            .get()
            .checked_mul(width.get())
            .filter(|&w| i64::try_from(w).is_ok())
            .context("Voxtral Realtime text head count times head_dim must fit Int64")
    };
    let (q, kv) = (wide(heads)?, wide(kv_heads)?);
    let rotary = SplitRotary::new(width, text.rope_parameters.rope_theta, None)?;
    let prefix = |has: &mut dyn FnMut(&str) -> bool| -> Result<&'static str> {
        ensure!(
            ![
                "lm_head.weight",
                "language_model.lm_head.weight",
                "model.language_model.lm_head.weight"
            ]
            .into_iter()
            .any(&mut *has),
            "Voxtral Realtime text requires the original tied readout without an independent lm_head.weight"
        );
        let mut found = ["language_model.model.", "model.language_model."]
            .into_iter()
            .filter(|p| has(&format!("{p}embed_tokens.weight")));
        match (found.next(), found.next()) {
            (Some(p), None) => Ok(p),
            _ => anyhow::bail!(
                "Voxtral Realtime text requires exactly one original language embedding namespace"
            ),
        }
    };
    let (source, name) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Voxtral Realtime SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Voxtral Realtime SafeTensors index")?;
        let name = prefix(&mut |key| index.weight_map.contains_key(key))?;
        let keys = ["embed_tokens.weight", "norm.weight"]
            .map(|key| format!("{name}{key}"))
            .into_iter()
            .chain(
                (0..count)
                    .flat_map(|i| LAYER_KEYS.map(move |key| format!("{name}layers.{i}.{key}"))),
            )
            .collect::<Vec<_>>();
        (
            index.open_selected(
                directory,
                keys.iter().map(String::as_str),
                admission.clone(),
            )?,
            name,
        )
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let name = prefix(&mut |key| source.tensors().any(|(name, _)| name == key))?;
        (source, name)
    };
    let dtype = declared_dtype(
        cfg.text_config.dtype.as_deref(),
        cfg.text_config.torch_dtype.as_deref(),
    )?
    .or(declared_dtype(
        cfg.dtype.as_deref(),
        cfg.torch_dtype.as_deref(),
    )?);
    let mut roles = Roles::in_namespace(&source, name, "embed_tokens.weight", dtype)?;
    let dtype = roles.dtype;
    let embedding =
        roles.take_parameter("embed_tokens.weight", &[text.vocab_size.get(), hidden])?;
    let final_norm = roles.take_parameter("norm.weight", &[hidden])?;
    let mut layers = Vec::with_capacity(count);
    let mut modulation = Vec::with_capacity(count);
    for i in 0..count {
        let p = format!("layers.{i}.");
        let ada = format!("{p}{}", LAYER_KEYS[9]);
        let [rank, source_width] = roles
            .source
            .get(ada.as_str())
            .map(|t| t.shape.as_slice())
            .unwrap_or_default()
        else {
            anyhow::bail!(
                "Voxtral Realtime tensor {name}{ada} must be an original rank-two delay down projection"
            );
        };
        ensure!(
            *source_width == hidden && *rank > 0,
            "Voxtral Realtime tensor {name}{ada} must map {hidden} hidden lanes to a nonempty delay bottleneck"
        );
        let rank = *rank;
        let mut take =
            |key: &str, shape: &[usize]| roles.take_parameter(&format!("{p}{key}"), shape);
        let projections = Projection3::separate(
            Linear::new(take(LAYER_KEYS[1], &[q, hidden])?, None, DataType::Float32)?,
            Linear::new(take(LAYER_KEYS[2], &[kv, hidden])?, None, DataType::Float32)?,
            Linear::new(take(LAYER_KEYS[3], &[kv, hidden])?, None, DataType::Float32)?,
        )?;
        layers.push(StreamingFrameLayer {
            attention_norm: take(LAYER_KEYS[0], &[hidden])?,
            projections,
            readout: Linear::new(take(LAYER_KEYS[4], &[hidden, q])?, None, DataType::Float32)?,
            ffn_norm: take(LAYER_KEYS[5], &[hidden])?,
            ffn: ClippedSwiGlu::new(
                take(LAYER_KEYS[6], &[intermediate, hidden])?,
                take(LAYER_KEYS[7], &[intermediate, hidden])?,
                take(LAYER_KEYS[8], &[hidden, intermediate])?,
                dtype,
                None,
            )?,
        });
        modulation.push(DelayModulation::new(
            take(LAYER_KEYS[9], &[rank, hidden])?,
            take(LAYER_KEYS[10], &[hidden, rank])?,
        )?);
    }
    ensure!(
        roles.source.is_empty(),
        "unexpected Voxtral Realtime text tensor {:?}; restore the original tied decoder checkpoint",
        roles.source.keys().next()
    );
    let attention = RoundedCausalAttention {
        heads,
        kv_heads,
        width,
        dtype,
        context_limit: window,
        window: Some(window),
    };
    let decoder = StreamingFrameEncoder {
        attention: &attention,
        rotary: &rotary,
        epsilon: text.rms_norm_eps.unwrap_or(1e-5),
        layers: &layers,
        final_norm: &final_norm,
    };
    let artifact = build_delay_conditioned_decoder(
        &decoder,
        embedding,
        &modulation,
        10000.,
        options.graph_limits,
    )
    .context("build the Voxtral Realtime decoder with additive audio and delay-conditioned RMS")?;
    bind_component("voxtral_realtime_text", artifact, &source, admission)
}
