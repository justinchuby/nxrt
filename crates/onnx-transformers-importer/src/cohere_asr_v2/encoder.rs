use super::{
    attention::{AttentionFields, bind_attention},
    boundary::bind_boundary,
    *,
};
use nxrt_mobius::{
    builder::Parameter,
    models::{
        clipped_swiglu::ClippedSwiGlu,
        conformer_encoder::{ConformerLayer, ConformerReadout, build_conformer_encoder},
    },
};

#[derive(Deserialize)]
struct NestedEncoder {
    encoder_config: EncoderFields,
}

#[derive(Deserialize)]
struct EncoderFields {
    #[serde(flatten)]
    attention: AttentionFields,
    #[serde(flatten)]
    macaron: MacaronFields,
}

#[derive(Deserialize)]
struct MacaronFields {
    intermediate_size: NonZeroUsize,
    mlp_bias: Option<bool>,
    feed_forward_residual_scale: Option<f32>,
}

#[derive(Deserialize)]
struct BridgeConfig {
    decoder_config: BridgeFields,
}

#[derive(Deserialize)]
struct BridgeFields {
    model_type: String,
    hidden_size: NonZeroUsize,
    encoder_hidden_size: Option<NonZeroUsize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct TimestampConfig {
    alignment_head_config: TimestampFields,
}

#[derive(Deserialize)]
struct TimestampFields {
    model_type: String,
    word_timestamp_layer: usize,
    vocab_size: NonZeroUsize,
}

#[derive(Clone, Copy)]
pub(super) enum EncoderTask<'a> {
    Paired(&'a [nxrt_mobius::models::normalized_cross_attention::NormalizedCrossAttention]),
    Raw,
    DecoderMemory,
    WordTimestamps,
    Alignment,
}

/// Emit original word timestamp and boundary logits from their respective
/// intermediate encoder layers in a single mel-to-logits graph.
pub fn import_cohere_asr_v2_alignment_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    import_encoder(directory, admission, options, EncoderTask::Alignment)
}

/// Import a standalone Cohere ASR v2 encoder or the original parent's tower.
/// Feed checkpoint-dtype
/// mel rows and a Boolean right-padding mask with at least one valid frame.
pub fn import_cohere_asr_v2_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    import_encoder(directory, admission, options, EncoderTask::Raw)
}

/// Import the mel encoder plus the original biasless cross-attention bridge.
/// Returns raw encoder states, their mask and the projected `encoder_memory`.
pub fn import_cohere_asr_v2_projected_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    import_encoder(directory, admission, options, EncoderTask::DecoderMemory)
}

/// Import the mel encoder and Float32 CTC word-timestamp logits from the
/// configured encoder layer, before final RMS normalization.
pub fn import_cohere_asr_v2_timestamp_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    import_encoder(directory, admission, options, EncoderTask::WordTimestamps)
}

pub(super) fn import_encoder(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    task: EncoderTask<'_>,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Cohere ASR v2 encoder does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (cfg, fields, layout) = match resolver::checkpoint_identity(&bytes)?.model_type.as_str() {
        "cohere_asr_v2" => (
            Config::parse(&bytes)?,
            serde_json::from_slice::<NestedEncoder>(&bytes)
                .context("read original Cohere ASR v2 block geometry")?
                .encoder_config,
            &PARENT_ENCODER,
        ),
        "cohere_asr_v2_encoder" if matches!(task, EncoderTask::Raw) => {
            let encoder_config: Encoder = serde_json::from_slice(&bytes)
                .context("read standalone Cohere ASR v2 encoder config")?;
            ensure!(
                encoder_config
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["CohereAsrV2Encoder"]),
                "standalone Cohere ASR v2 encoder must declare CohereAsrV2Encoder; restore the original config"
            );
            (
                Config {
                    encoder_config,
                    dtype: None,
                    torch_dtype: None,
                },
                serde_json::from_slice(&bytes)
                    .context("read standalone Cohere ASR v2 block geometry")?,
                &STANDALONE_ENCODER,
            )
        }
        other => anyhow::bail!(
            "Cohere ASR v2 encoder route cannot read model_type {other:?}; projected and alignment routes require the original cohere_asr_v2 parent, while the raw route also accepts cohere_asr_v2_encoder"
        ),
    };
    let EncoderFields {
        attention: attn,
        macaron: ffn,
    } = fields;
    let enc = &cfg.encoder_config;
    let depth = enc
        .num_hidden_layers
        .context("Cohere ASR v2 encoder requires encoder_config.num_hidden_layers")?
        .get();
    ensure!(
        depth <= options.graph_limits.max_nodes,
        "Cohere ASR v2 encoder declares {depth} layers exceeding the graph node budget; check the original config or increase graph limits"
    );
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let stem = bind_subsampler(&cfg, &source, layout)?;
    let h = enc.hidden_size.get();
    let bridge = matches!(task, EncoderTask::DecoderMemory | EncoderTask::Paired(_)).then(|| -> Result<Linear> {
        let dec = serde_json::from_slice::<BridgeConfig>(&bytes)
            .context("read original Cohere ASR v2 encoder bridge geometry")?.decoder_config;
        ensure!(dec.model_type == "cohere_asr_v2_decoder"
            && dec.encoder_hidden_size.is_none_or(|width| width.get() == h),
            "Cohere ASR v2 encoder bridge requires the original decoder configured for encoder width {h}");
        let declared = declared_dtype(dec.dtype.as_deref(), dec.torch_dtype.as_deref())?;
        ensure!(declared.is_none_or(|dtype| dtype == stem.dtype),
            "Cohere ASR v2 decoder dtype {declared:?} disagrees with encoder {:?}; restore matching original configs", stem.dtype);
        let mut role = Roles::in_namespace(
            &source, "transf_decoder._decoder.encoder_bridge.", "weight", Some(stem.dtype),
        )?;
        ensure!(!role.source.contains_key("bias"),
            "Cohere ASR v2 encoder bridge is biasless; supply the original projection matrix");
        Ok(Linear::new(role.take_parameter("weight", &[dec.hidden_size.get(), h])?, None, DataType::Float32)?)
    }).transpose()?;
    let timestamp = matches!(
        task,
        EncoderTask::WordTimestamps | EncoderTask::Alignment | EncoderTask::Paired(_)
    )
    .then(|| bind_timestamp(&bytes, &source, depth, h, stem.dtype))
    .transpose()?;
    let boundary = matches!(task, EncoderTask::Alignment | EncoderTask::Paired(_))
        .then(|| bind_boundary(&bytes, &cfg, &source, options.graph_limits.max_nodes))
        .transpose()?;
    let inner = ffn.intermediate_size.get();
    let mut layers = Vec::with_capacity(depth);
    for i in 0..depth {
        let prefix = format!("{}layers.{i}.", layout.root);
        let mut roles = Roles::in_namespace(
            &source,
            &prefix,
            "norm_feed_forward1.weight",
            Some(stem.dtype),
        )?;
        let mut bind_ffn = |name: &str, norm: &str| -> Result<_> {
            let gate = roles.take_parameter(&format!("{name}.gate_proj.weight"), &[inner, h])?;
            let up = roles.take_parameter(&format!("{name}.up_proj.weight"), &[inner, h])?;
            let down = roles.take_parameter(&format!("{name}.down_proj.weight"), &[h, inner])?;
            let mut bias = |role, n| {
                ffn.mlp_bias
                    .unwrap_or(true)
                    .then(|| roles.take_parameter(&format!("{name}.{role}_proj.bias"), &[n]))
                    .transpose()
            };
            let biases = [bias("gate", inner)?, bias("up", inner)?, bias("down", h)?];
            Ok((
                roles.take_parameter(norm, &[h])?,
                ClippedSwiGlu::with_biases([gate, up, down], biases, stem.dtype, None)?,
            ))
        };
        let first_ffn = bind_ffn("feed_forward1", "norm_feed_forward1.weight")?;
        let last_ffn = bind_ffn("feed_forward2", "norm_feed_forward2.weight")?;
        let attention = (
            roles.take_parameter("norm_self_att.weight", &[h])?,
            bind_attention(&cfg, &attn, &source, i, layout)?,
        );
        let convolution = (
            roles.take_parameter("norm_conv.weight", &[h])?,
            bind_convolution(&cfg, &source, i, layout)?,
        );
        ensure!(
            roles
                .source
                .keys()
                .all(|k| k.starts_with("self_attn.") || k.starts_with("conv.")),
            "unexpected original Cohere ASR v2 block tensor in {prefix}: {:?}",
            roles
                .source
                .keys()
                .find(|k| !k.starts_with("self_attn.") && !k.starts_with("conv."))
        );
        layers.push(ConformerLayer {
            first_ffn,
            attention,
            convolution,
            last_ffn,
        });
    }
    let mut roles =
        Roles::in_namespace(&source, layout.root, layout.output_norm, Some(stem.dtype))?;
    let final_norm = roles.take_parameter(layout.output_norm, &[h])?;
    let graph = build_conformer_encoder(
        &stem,
        &layers,
        &final_norm,
        attn.rms_norm_eps.unwrap_or(2.441_406_2e-10),
        ffn.feed_forward_residual_scale.unwrap_or(0.5),
        match (&bridge, &timestamp) {
            (Some(bridge), None) => ConformerReadout::DecoderMemory(bridge),
            (_, Some((index, projection))) => ConformerReadout::LayerLogits {
                memory: match (task, &bridge) {
                    (EncoderTask::Paired(layers), Some(bridge)) => Some((bridge, layers)),
                    _ => None,
                },
                index: *index,
                projection,
                boundary: boundary.as_ref().map(|(index, head)| (*index, head)),
            },
            _ => ConformerReadout::None,
        },
        options.graph_limits,
    )
    .context("compose the Cohere ASR v2 mel subsampler and Macaron encoder")?;
    let (artifact, weights) = bind_component(
        match task {
            EncoderTask::Raw => "cohere_asr_v2_encoder",
            EncoderTask::DecoderMemory => "cohere_asr_v2_projected_encoder",
            EncoderTask::WordTimestamps => "cohere_asr_v2_timestamp_encoder",
            EncoderTask::Alignment | EncoderTask::Paired(_) => "cohere_asr_v2_alignment_encoder",
        },
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}

fn bind_timestamp(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    depth: usize,
    hidden: usize,
    dtype: DataType,
) -> Result<(usize, Linear)> {
    let cfg = serde_json::from_slice::<TimestampConfig>(bytes)
        .context("read original Cohere ASR v2 timestamp configuration")?
        .alignment_head_config;
    let index = cfg.word_timestamp_layer;
    ensure!(
        cfg.model_type == "cohere_asr_v2_alignment_head" && index < depth,
        "Cohere ASR v2 timestamp head needs the original alignment configuration and layer {index} within depth {depth}"
    );
    let vocab = cfg.vocab_size.get();
    let prefix = format!("aux_ctc.heads.{index}.net.1.");
    let mut roles = Roles::in_namespace(source, &prefix, "weight", Some(dtype))?;
    let weight = roles.take_parameter("weight", &[vocab, hidden, 1])?;
    let bias = roles.take_parameter("bias", &[vocab])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Cohere ASR v2 timestamp tensor under {prefix}: {:?}; restore the original pointwise CTC head",
        roles.source.keys().next()
    );
    let mut binding = weight.binding().clone();
    binding.logical_shape = vec![vocab, hidden];
    Ok((
        index,
        Linear::new(Parameter::new(binding), Some(bias), DataType::Float32)?,
    ))
}
