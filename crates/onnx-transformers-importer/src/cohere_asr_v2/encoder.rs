use super::{
    attention::{AttentionConfig, bind_attention},
    *,
};
use nxrt_mobius::models::{
    clipped_swiglu::ClippedSwiGlu,
    conformer_encoder::{ConformerLayer, build_conformer_encoder},
};

#[derive(Deserialize)]
struct MacaronConfig {
    encoder_config: MacaronFields,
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

/// Import the original mel-to-encoder-state graph. Feed checkpoint-dtype
/// mel rows and a Boolean right-padding mask with at least one valid frame.
pub fn import_cohere_asr_v2_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    import_encoder(directory, admission, options, false)
}

/// Import the mel encoder plus the original biasless cross-attention bridge.
/// Returns raw encoder states, their mask and the projected `encoder_memory`.
pub fn import_cohere_asr_v2_projected_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    import_encoder(directory, admission, options, true)
}

fn import_encoder(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    project: bool,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Cohere ASR v2 encoder does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = Config::parse(&bytes)?;
    let attn = serde_json::from_slice::<AttentionConfig>(&bytes)
        .context("read original Cohere ASR v2 attention geometry")?
        .encoder_config;
    let ffn = serde_json::from_slice::<MacaronConfig>(&bytes)
        .context("read original Cohere ASR v2 feed-forward geometry")?
        .encoder_config;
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
    let stem = bind_subsampler(&cfg, &source)?;
    let h = enc.hidden_size.get();
    let bridge = project.then(|| -> Result<Linear> {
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
    let inner = ffn.intermediate_size.get();
    let mut layers = Vec::with_capacity(depth);
    for i in 0..depth {
        let prefix = format!("encoder.layers.{i}.");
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
            bind_attention(&cfg, &attn, &source, i)?,
        );
        let convolution = (
            roles.take_parameter("norm_conv.weight", &[h])?,
            bind_convolution(&cfg, &source, i)?,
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
        Roles::in_namespace(&source, "encoder.", "final_norm.weight", Some(stem.dtype))?;
    let final_norm = roles.take_parameter("final_norm.weight", &[h])?;
    let graph = build_conformer_encoder(
        &stem,
        &layers,
        &final_norm,
        attn.rms_norm_eps.unwrap_or(2.441_406_2e-10),
        ffn.feed_forward_residual_scale.unwrap_or(0.5),
        bridge.as_ref(),
        options.graph_limits,
    )
    .context("compose the Cohere ASR v2 mel subsampler and Macaron encoder")?;
    let (artifact, weights) = bind_component(
        if project {
            "cohere_asr_v2_projected_encoder"
        } else {
            "cohere_asr_v2_encoder"
        },
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok((artifact.into_parts().0, weights))
}
