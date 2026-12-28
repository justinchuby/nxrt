use super::contrastive_stack::{PreNormText, TOKENS};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, bind_component,
    config::{checkpoint_metadata_field, declared_dtype},
    family_registry::FamilyRegistration,
    open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::absolute_seq2seq::{AbsoluteSequence, EncoderStack, TokenPool},
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("clip_text_model")
    .with_explicit_component("import_clip_text_checkpoint");

pub struct ImportedClipText {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub projected_width: Option<usize>,
}

pub struct ImportedSam3Prompt {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub projection_width: usize,
}

/// Import `Sam3Model.get_text_features`: causal CLIP features and the
/// parent's biased projection of each token into detector width.
/// For `Sam3VideoModel`, resolve the nested detector and bind its original
/// `detector_model.*` weights. `pooler_output` contains the projected token rows.
pub fn import_sam3_prompt_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3Prompt> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (bytes, prefix) = crate::vision::sam3::detector_config(bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let text = bind_sam3_prompt(&bytes, &source, prefix)?;
    let graph = text
        .sequence
        .build_causal_projected_text(&text.stack, &text.projector, options.graph_limits)
        .context("build the SAM3 per-token prompt projection")?;
    let (artifact, weights) = bind_component(
        "sam3_prompt",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    let max_sequence_length = options
        .context_limit
        .map_or(text.positions, |limit| limit.get().min(text.positions));
    Ok(ImportedSam3Prompt {
        graph: artifact.into_parts().0,
        weights,
        max_sequence_length,
        vocab_size: text.vocab,
        projection_width: text.projection_width,
    })
}

pub(crate) struct Sam3Text {
    pub sequence: AbsoluteSequence,
    pub stack: EncoderStack,
    pub projector: LinearWeights,
    pub positions: usize,
    pub vocab: usize,
    pub projection_width: usize,
}

pub(crate) fn bind_sam3_prompt(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    prefix: &str,
) -> Result<Sam3Text> {
    ensure!(
        checkpoint_identity(bytes)?.model_type == "sam3",
        "SAM3 prompt projection requires the full Sam3Model checkpoint"
    );
    let config: Sam3PromptConfig = serde_json::from_slice(bytes)
        .context("read the SAM3 CLIP text and detector projection configuration")?;
    ensure!(
        config
            .architectures
            .as_deref()
            .is_none_or(|a| matches!(a,[name] if name == "Sam3Model")),
        "SAM3 prompt projection requires the built-in Sam3Model architecture"
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let clip_width = config.text_config.projection_dim.unwrap_or(512);
    let profile = Profile::from_config(config.text_config, Some(clip_width), dtype, true)?;
    let projection_width = config
        .detr_encoder_config
        .and_then(|c| c.hidden_size)
        .unwrap_or(256);
    ensure!(
        projection_width > 0 && i64::try_from(projection_width).is_ok(),
        "SAM3 DETR hidden_size={projection_width} must be a positive ONNX Int64 dimension"
    );
    let text_encoder = format!("{prefix}text_encoder.");
    let text_projection = format!("{prefix}text_projection");
    let (stack, mut roles) = profile
        .backbone
        .bind(source, &format!("{text_encoder}text_model."))?;
    roles.linear(
        &format!("{text_encoder}text_projection"),
        clip_width,
        profile.backbone.hidden,
        false,
    )?;
    let projector = roles.linear(
        &text_projection,
        projection_width,
        profile.backbone.hidden,
        true,
    )?;
    if let Some(key) = roles.source.keys().find(|key| {
        key.starts_with(&text_encoder)
            || key
                .strip_prefix(&text_projection)
                .is_some_and(|suffix| suffix.starts_with('.'))
    }) {
        anyhow::bail!(
            "unexpected SAM3 text tensor {key:?}; restore the original text tower and detector projection"
        );
    }
    let sequence = profile.backbone.finish(roles);
    Ok(Sam3Text {
        sequence,
        stack,
        projector,
        positions: profile.positions(),
        vocab: profile.vocab(),
        projection_width,
    })
}

#[derive(Deserialize)]
struct Sam3PromptConfig {
    architectures: Option<Vec<String>>,
    text_config: TextConfig,
    detr_encoder_config: Option<Sam3DetrEncoderConfig>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Sam3DetrEncoderConfig {
    hidden_size: Option<usize>,
}

/// Import standalone CLIP text features or extract the text tower from a
/// paired `CLIPModel` checkpoint. Supply Int64 `input_ids` and a binary
/// `attention_mask`, both `[batch, sequence]`. For no padding, supply ones.
/// Outputs are `last_hidden_state` and `pooler_output`, or unnormalized
/// `text_embeds` followed by `last_hidden_state` when projection is present.
pub fn import_clip_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedClipText> {
    import_text(directory, admission, options, TextUse::Features)
}

/// For standalone conditioning towers, legacy `torch_dtype` can describe
/// training precision even when the stored checkpoint has a different dtype.
/// The header selects storage in that case. Explicit `dtype` remains binding.
/// Pass None for the final text features, or select the hidden rows entering
/// a block counted from the end.
/// One selects the penultimate hidden state. A projected tower also returns
/// its final normalized and projected text embedding.
pub fn import_clip_text_conditioning(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    from_end: Option<std::num::NonZeroUsize>,
) -> Result<ImportedClipText> {
    import_text(
        directory,
        admission,
        options,
        TextUse::Conditioning(from_end),
    )
}

enum TextUse {
    Features,
    Conditioning(Option<std::num::NonZeroUsize>),
}

fn import_text(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    usage: TextUse,
) -> Result<ImportedClipText> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let mut profile = Profile::read(&bytes)?;
    let max_sequence_length = options.context_limit.map_or(profile.positions(), |limit| {
        limit.get().min(profile.positions())
    });
    let source = open_checkpoint_weights(directory, admission.clone())?;
    if matches!(usage, TextUse::Conditioning(_))
        && profile.legacy_hint
        && let Some((_, embedding)) = source.tensors().find(|(key, _)| {
            *key == TOKENS || *key == "text_model.embeddings.token_embedding.weight"
        })
        && matches!(
            embedding.dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32
        )
    {
        profile.storage = embedding.dtype;
    }
    let (sequence, stack, projector) = profile.bind(&source)?;
    let graph = match usage {
        TextUse::Conditioning(Some(depth)) => sequence.build_text_conditioning(
            &stack,
            depth,
            profile.pool(),
            projector.as_ref(),
            options.graph_limits,
        ),
        TextUse::Features | TextUse::Conditioning(None) => sequence.build_pooled_text(
            &stack,
            profile.pool(),
            projector.as_ref(),
            options.graph_limits,
        ),
    }
    .context("build the CLIP text graph; check original tensor geometry and graph limits")?;
    let (artifact, weights) = bind_component(
        "clip_text",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedClipText {
        graph: artifact.into_parts().0,
        weights,
        max_sequence_length,
        vocab_size: profile.vocab(),
        projected_width: profile.projected_width,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JointConfig {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Vec<String>,
    text_config: TextConfig,
    projection_dim: Option<usize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    text_config_dict: Option<IgnoredAny>,
    #[serde(rename = "vision_config")]
    _vision_config: IgnoredAny,
    #[serde(rename = "vision_config_dict")]
    _vision_config_dict: Option<IgnoredAny>,
    #[serde(rename = "initializer_factor")]
    _initializer_factor: Option<IgnoredAny>,
    #[serde(rename = "logit_scale_init_value")]
    _logit_scale_init_value: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

#[derive(Deserialize)]
struct TextConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    vocab_size: Option<usize>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    max_position_embeddings: Option<usize>,
    projection_dim: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    #[serde(default = "default_eos")]
    eos_token_id: Option<u32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_attn_implementation")]
    attention_implementation: Option<String>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    add_cross_attention: Option<bool>,
    is_encoder_decoder: Option<bool>,
    is_decoder: Option<bool>,
    pruned_heads: Option<BTreeMap<usize, Vec<usize>>>,
    chunk_size_feed_forward: Option<usize>,
    use_bfloat16: Option<bool>,
    #[serde(flatten)]
    metadata: BTreeMap<String, IgnoredAny>,
}

fn default_eos() -> Option<u32> {
    Some(49_407)
}

pub(crate) struct Profile {
    storage: DataType,
    legacy_hint: bool,
    backbone: PreNormText,
    pub(crate) projected_width: Option<usize>,
    eos: u32,
    paired: bool,
}

impl Profile {
    pub(crate) fn read(bytes: &[u8]) -> Result<Self> {
        let identity = checkpoint_identity(bytes)?;
        let paired = match identity.model_type.as_str() {
            "clip_text_model" => false,
            "clip" => true,
            value => anyhow::bail!(
                "CLIP text import does not support model_type={value:?}; use a standalone text encoder or paired CLIPModel"
            ),
        };
        let (cfg, projected_width, dtype) = if paired {
            let outer: JointConfig = serde_json::from_slice(bytes)
                .context("read joint CLIP config.json; supply the original paired checkpoint")?;
            ensure!(
                outer.architectures.as_slice() == ["CLIPModel"] && outer.text_config_dict.is_none(),
                "paired CLIP text extraction requires CLIPModel without text_config_dict overrides"
            );
            let dtype = declared_dtype(outer.dtype.as_deref(), outer.torch_dtype.as_deref())?;
            (
                outer.text_config,
                Some(outer.projection_dim.unwrap_or(512)),
                dtype,
            )
        } else {
            let cfg: TextConfig = serde_json::from_slice(bytes).context(
                "read CLIP text config.json; supply the original standalone text config",
            )?;
            let projected_width = match cfg.architectures.as_deref() {
                None => None,
                Some([class]) if class == "CLIPTextModel" => None,
                Some([class]) if class == "CLIPTextModelWithProjection" => {
                    Some(cfg.projection_dim.unwrap_or(512))
                }
                other => anyhow::bail!(
                    "CLIP text architectures={other:?} is unsupported; supply CLIPTextModel or CLIPTextModelWithProjection"
                ),
            };
            (cfg, projected_width, None)
        };
        Self::from_config(cfg, projected_width, dtype, paired)
    }

    fn from_config(
        cfg: TextConfig,
        projected_width: Option<usize>,
        dtype: Option<DataType>,
        paired: bool,
    ) -> Result<Self> {
        if let Some(key) = cfg
            .metadata
            .keys()
            .find(|key| !checkpoint_metadata_field(key))
        {
            anyhow::bail!(
                "CLIP text config field {key:?} is unsupported; supply an original config without custom execution overrides"
            );
        }
        ensure!(
            cfg.model_type
                .as_deref()
                .is_none_or(|t| t == "clip_text_model")
                && cfg
                    .attention_implementation
                    .as_deref()
                    .is_none_or(|t| t == "eager")
                && cfg.output_attentions != Some(true)
                && cfg.output_hidden_states != Some(true)
                && cfg.add_cross_attention != Some(true)
                && cfg.is_encoder_decoder != Some(true)
                && cfg.is_decoder != Some(true)
                && cfg.use_bfloat16 != Some(true)
                && cfg.chunk_size_feed_forward.unwrap_or(0) == 0
                && cfg.pruned_heads.as_ref().is_none_or(BTreeMap::is_empty),
            "CLIP text requires an unpruned eager text tower without auxiliary outputs, cross-attention, or execution overrides"
        );
        let local = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
        let storage = local
            .or(dtype)
            .context("CLIP text requires an explicit original storage dtype")?;
        ensure!(
            local.zip(dtype).is_none_or(|(a, b)| a == b)
                && (!paired || storage == DataType::Float32),
            "CLIP text storage must agree across declarations and paired checkpoints require Float32; got config dtype {dtype:?} and text dtype {local:?}"
        );
        let hidden = cfg.hidden_size.unwrap_or(512);
        let intermediate = cfg.intermediate_size.unwrap_or(2048);
        let layers = cfg.num_hidden_layers.unwrap_or(12);
        let heads = cfg.num_attention_heads.unwrap_or(8);
        let positions = cfg.max_position_embeddings.unwrap_or(77);
        let vocab = cfg.vocab_size.unwrap_or(49_408);
        let positive = |n: usize| n > 0 && i64::try_from(n).is_ok();
        ensure!(
            [hidden, intermediate, heads, positions, vocab]
                .into_iter()
                .all(positive)
                && hidden.is_multiple_of(heads)
                && (1..=512).contains(&layers)
                && vocab <= i32::MAX as usize
                && projected_width.is_none_or(positive),
            "CLIP text has invalid dimensions: hidden={hidden}, intermediate={intermediate}, layers={layers}, heads={heads}, positions={positions}, vocab={vocab}, projection={projected_width:?}; restore the original positive dimensions and head partition"
        );
        let eos = cfg
            .eos_token_id
            .filter(|&token| (token as usize) < vocab)
            .with_context(|| {
                format!(
                    "CLIP text eos_token_id={:?} must identify one token in 0..{vocab}",
                    cfg.eos_token_id
                )
            })?;
        let epsilon = cfg.layer_norm_eps.unwrap_or(1e-5);
        ensure!(
            epsilon.is_finite() && epsilon > 0.,
            "CLIP text layer_norm_eps={epsilon} must be finite and positive"
        );
        let activation = match cfg.hidden_act.as_deref().unwrap_or("quick_gelu") {
            "quick_gelu" => Activation::QuickGelu,
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            other => anyhow::bail!(
                "CLIP text hidden_act={other:?} is unsupported; supply original QuickGELU or GELU weights"
            ),
        };
        Ok(Self {
            storage,
            legacy_hint: !paired && cfg.dtype.is_none(),
            backbone: PreNormText {
                vocab,
                hidden,
                intermediate,
                heads,
                layers,
                positions,
                epsilon,
                activation,
            },
            projected_width,
            eos,
            paired,
        })
    }

    pub(crate) fn vocab(&self) -> usize {
        self.backbone.vocab
    }

    pub(crate) fn positions(&self) -> usize {
        self.backbone.positions
    }

    pub(crate) fn pool(&self) -> TokenPool {
        if self.eos == 2 {
            TokenPool::GreatestTokenId
        } else {
            TokenPool::FirstMatch {
                token_id: i64::from(self.eos),
            }
        }
    }

    pub(crate) fn bind(
        &self,
        source: &AdmittedSafeTensors,
    ) -> Result<(AbsoluteSequence, EncoderStack, Option<LinearWeights>)> {
        ensure!(
            source.tensors().count() <= 16_384,
            "CLIP checkpoint exceeds the 16384-tensor limit; select a smaller original model"
        );
        let prefixed = format!("text_model.{TOKENS}");
        let prefix = match (
            source.tensor_bytes(TOKENS).is_some(),
            source.tensor_bytes(&prefixed).is_some(),
        ) {
            (true, false) if !self.paired && self.projected_width.is_none() => "",
            (false, true) => "text_model.",
            _ => anyhow::bail!(
                "CLIP text must contain exactly one original embedding namespace (projected and paired checkpoints require text_model.); restore the original weights"
            ),
        };
        let (stack, mut roles) = self.backbone.bind_typed(source, prefix, self.storage)?;
        let projector = self
            .projected_width
            .map(|width| roles.linear("text_projection", width, self.backbone.hidden, false))
            .transpose()?;
        if let Some(unexpected) = roles.source.keys().find(|key| {
            !self.paired
                || !(key.starts_with("vision_model.")
                    || **key == "visual_projection.weight"
                    || **key == "logit_scale")
        }) {
            anyhow::bail!(
                "unexpected CLIP text tensor {unexpected:?}; restore the original text tower layout"
            );
        }
        Ok((self.backbone.finish(roles), stack, projector))
    }
}
