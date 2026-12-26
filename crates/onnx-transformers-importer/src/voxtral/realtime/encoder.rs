use super::*;
use nxrt_mobius::{
    models::{
        clipped_swiglu::ClippedSwiGlu,
        normalized_qkv::SplitRotary,
        rounded_causal_attention::RoundedCausalAttention,
        streaming_frame_encoder::{
            StreamingFrameEncoder, StreamingFrameLayer, build_streaming_audio_encoder,
        },
    },
    nn::{Linear, Projection3},
};

#[derive(Deserialize)]
struct EncoderConfig {
    audio_config: Fields,
}

#[derive(Deserialize)]
struct Fields {
    intermediate_size: Option<NonZeroUsize>,
    num_hidden_layers: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    num_key_value_heads: Option<NonZeroUsize>,
    head_dim: Option<NonZeroUsize>,
    rms_norm_eps: Option<f32>,
    sliding_window: Option<NonZeroUsize>,
    hidden_act: Option<String>,
    rope_parameters: Option<Rope>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
}

const LAYER_KEYS: [&str; 13] = [
    "self_attn_layer_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.o_proj.weight",
    "self_attn.o_proj.bias",
    "final_layer_norm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "mlp.down_proj.bias",
];

/// Import Realtime's causal frame Transformer from the original audio weights.
/// Feed unpadded checkpoint-dtype `inputs_embeds` shaped `[1, frames, hidden]`
/// and chronological `position_ids`; the stem and projector are separate.
pub fn import_voxtral_realtime_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(ComponentArtifact, Arc<WeightStore>)> {
    import_audio(directory, admission, options, false)
}

/// Import the complete one-stream Realtime audio path. Feed whole mel groups
/// and the absolute encoder-frame offset for each chunk; replay both state families.
pub fn import_voxtral_realtime_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(ComponentArtifact, Arc<WeightStore>)> {
    import_audio(directory, admission, options, true)
}

fn import_audio(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    compose: bool,
) -> Result<(ComponentArtifact, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Voxtral Realtime frame encoder uses audio_config.sliding_window, not a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = Config::parse(&bytes)?;
    let fields = serde_json::from_slice::<EncoderConfig>(&bytes)
        .context("read Voxtral Realtime frame Transformer geometry")?
        .audio_config;
    let hidden = cfg.audio_config.hidden_size.get();
    let intermediate = fields
        .intermediate_size
        .context("Voxtral Realtime requires audio_config.intermediate_size")?
        .get();
    let count = fields
        .num_hidden_layers
        .context("Voxtral Realtime requires audio_config.num_hidden_layers")?
        .get();
    let heads = fields
        .num_attention_heads
        .context("Voxtral Realtime requires audio_config.num_attention_heads")?;
    let width = fields
        .head_dim
        .context("Voxtral Realtime requires audio_config.head_dim")?;
    let window = fields
        .sliding_window
        .context("Voxtral Realtime requires a positive audio_config.sliding_window")?;
    let kv_heads = fields.num_key_value_heads.unwrap_or(heads);
    let rope = fields
        .rope_parameters
        .as_ref()
        .context("Voxtral Realtime requires original audio_config.rope_parameters")?;
    ensure!(
        fields.hidden_act.as_deref().unwrap_or("silu") == "silu" && rope.rope_type == "default",
        "Voxtral Realtime frame encoder supports SiLU with default split-half RoPE; restore the original audio configuration"
    );
    ensure!(
        count <= options.graph_limits.max_nodes,
        "Voxtral Realtime declares {count} layers, exceeding the graph node budget; check num_hidden_layers or increase graph limits"
    );
    let wide = |heads: NonZeroUsize| {
        heads
            .get()
            .checked_mul(width.get())
            .filter(|&w| i64::try_from(w).is_ok())
            .context("Voxtral Realtime audio head count times head_dim must fit Int64")
    };
    let (q, kv) = (wide(heads)?, wide(kv_heads)?);
    let rotary = SplitRotary::new(width, rope.rope_theta, None)?;
    let prefixes =
        |has: &mut dyn FnMut(&str) -> bool| -> Result<(&'static str, Option<&'static str>)> {
            let mut found = ["audio_tower.", "model.audio_tower."]
                .into_iter()
                .filter(|p| has(&format!("{p}norm.weight")));
            match (found.next(), found.next()) {
                (Some(p), None) => {
                    Ok((p, compose.then(|| projector_prefix(&mut *has)).transpose()?))
                }
                _ => anyhow::bail!(
                    "Voxtral Realtime frame encoder requires exactly one original audio tower norm namespace"
                ),
            }
        };
    let (source, (name, projector)) = if directory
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
        let prefixes = prefixes(&mut |key| index.weight_map.contains_key(key))?;
        let (name, projector) = prefixes;
        let mut keys = std::iter::once(format!("{name}norm.weight"))
            .chain(
                (0..count)
                    .flat_map(|i| LAYER_KEYS.map(move |key| format!("{name}layers.{i}.{key}"))),
            )
            .collect::<Vec<_>>();
        if let Some(projector) = projector {
            keys.extend(STEM_KEYS.map(|key| format!("{name}embedder.{key}")));
            keys.extend(PROJECTION_KEYS.map(|key| format!("{projector}{key}")));
        }
        (
            index.open_selected(
                directory,
                keys.iter().map(String::as_str),
                admission.clone(),
            )?,
            prefixes,
        )
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let prefixes = prefixes(&mut |key| source.tensors().any(|(name, _)| name == key))?;
        (source, prefixes)
    };
    let mut roles = Roles::in_namespace(&source, name, "norm.weight", cfg.dtype()?)?;
    let dtype = roles.dtype;
    let final_norm = roles.take_parameter("norm.weight", &[hidden])?;
    let layers = (0..count)
        .map(|i| -> Result<_> {
            let prefix = format!("layers.{i}.");
            let mut take =
                |key: &str, shape: &[usize]| roles.take_parameter(&format!("{prefix}{key}"), shape);
            let query = Linear::new(
                take(LAYER_KEYS[1], &[q, hidden])?,
                Some(take(LAYER_KEYS[2], &[q])?),
                DataType::Float32,
            )?;
            let key = Linear::new(take(LAYER_KEYS[3], &[kv, hidden])?, None, DataType::Float32)?;
            let value = Linear::new(
                take(LAYER_KEYS[4], &[kv, hidden])?,
                Some(take(LAYER_KEYS[5], &[kv])?),
                DataType::Float32,
            )?;
            Ok(StreamingFrameLayer {
                attention_norm: take(LAYER_KEYS[0], &[hidden])?,
                projections: Projection3::separate(query, key, value)?,
                readout: Linear::new(
                    take(LAYER_KEYS[6], &[hidden, q])?,
                    Some(take(LAYER_KEYS[7], &[hidden])?),
                    DataType::Float32,
                )?,
                ffn_norm: take(LAYER_KEYS[8], &[hidden])?,
                ffn: ClippedSwiGlu::with_down_bias(
                    take(LAYER_KEYS[9], &[intermediate, hidden])?,
                    take(LAYER_KEYS[10], &[intermediate, hidden])?,
                    take(LAYER_KEYS[11], &[hidden, intermediate])?,
                    Some(take(LAYER_KEYS[12], &[hidden])?),
                    dtype,
                    None,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !roles.source.keys().any(|key| key.starts_with("layers.")),
        "unexpected Voxtral Realtime encoder layer tensor {:?}; restore the original parameter set",
        roles.source.keys().find(|key| key.starts_with("layers."))
    );
    let attention = RoundedCausalAttention {
        heads,
        kv_heads,
        width,
        dtype,
        context_limit: window,
        window: Some(window),
    };
    let encoder = StreamingFrameEncoder {
        attention: &attention,
        rotary: &rotary,
        epsilon: fields.rms_norm_eps.unwrap_or(1e-5),
        layers: &layers,
        final_norm: &final_norm,
    };
    let (component, artifact) = if let Some(projector) = projector {
        let (stem, _) = bind_stem(&source, &format!("{name}embedder."), Some(dtype), &cfg)?;
        let (_, inner, output) = cfg.projector_geometry()?;
        let (up, down, _) = bind_projector(&source, projector, Some(dtype), inner, output)?;
        cfg.validate_projector_dtype(dtype)?;
        let activation = projector_activation(cfg.projector_hidden_act.as_deref())?;
        (
            "voxtral_realtime_audio",
            build_streaming_audio_encoder(
                &stem,
                &encoder,
                (up, down, activation),
                options.graph_limits,
            )
            .context(
                "compose the Voxtral Realtime mel stem, frame Transformer and audio projector",
            )?,
        )
    } else {
        (
            "voxtral_realtime_encoder",
            encoder.build(options.graph_limits).context(
                "build the Voxtral Realtime frame Transformer with bounded typed KV feedback",
            )?,
        )
    };
    bind_component(component, artifact, &source, admission)
}
