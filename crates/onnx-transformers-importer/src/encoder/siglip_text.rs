//! SigLIP and SigLIP2 text features at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use super::{
    clip_text::metadata_field,
    contrastive_stack::{PreNormText, TOKENS},
};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::absolute_seq2seq::{AbsoluteSequence, EncoderStack},
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

struct Family {
    paired_key: &'static str,
    paired_class: &'static str,
    text_key: &'static str,
    text_class: &'static str,
}

const SIGLIP: Family = Family {
    paired_key: "siglip",
    paired_class: "SiglipModel",
    text_key: "siglip_text_model",
    text_class: "SiglipTextModel",
};
const SIGLIP2: Family = Family {
    paired_key: "siglip2",
    paired_class: "Siglip2Model",
    text_key: "siglip2_text_model",
    text_class: "Siglip2TextModel",
};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new(SIGLIP.text_key)
    .with_explicit_component("import_siglip_text_checkpoint");
pub(crate) const SIGLIP2_PAIRED: FamilyRegistration = FamilyRegistration::new(SIGLIP2.paired_key)
    .with_explicit_component("import_siglip_text_checkpoint");
pub(crate) const SIGLIP2_TEXT: FamilyRegistration = FamilyRegistration::new(SIGLIP2.text_key)
    .with_explicit_component("import_siglip_text_checkpoint");

pub struct ImportedSiglipText {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub projected_width: usize,
}

/// Import the text tower from a standalone or paired SigLIP or SigLIP2 checkpoint.
/// Supply Int64 `input_ids` and binary `attention_mask` as `[batch, sequence]`.
/// The graph returns normalized-by-LayerNorm `last_hidden_state` and a biased
/// projection of the final sequence row as `pooler_output`, even for padding.
pub fn import_siglip_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSiglipText> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (cfg, paired) = Profile::read(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (sequence, stack, projection) = cfg.bind(&source, paired)?;
    let graph = sequence
        .build_last_token_text(&stack, &projection, options.graph_limits)
        .context("build the standard ONNX SigLIP text tower")?;
    let (artifact, weights) = bind_component(
        "siglip_text",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSiglipText {
        graph: artifact.into_parts().0,
        weights,
        max_sequence_length: cfg.context_length(options),
        vocab_size: cfg.vocab(),
        projected_width: cfg.projected_width,
    })
}

#[derive(Deserialize)]
struct PairedConfig {
    architectures: Vec<String>,
    text_config: TextConfig,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "model_type")]
    _model_type: String,
    #[serde(rename = "vision_config")]
    _vision_config: IgnoredAny,
    #[serde(flatten)]
    metadata: BTreeMap<String, IgnoredAny>,
}

#[derive(Deserialize)]
struct TextConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    vocab_size: Option<usize>,
    max_position_embeddings: Option<usize>,
    projection_size: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    attention_dropout: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_attn_implementation")]
    attention_implementation: Option<String>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(flatten)]
    metadata: BTreeMap<String, IgnoredAny>,
}

pub(crate) struct Profile {
    backbone: PreNormText,
    pub(crate) projected_width: usize,
}

fn validate_metadata(fields: &BTreeMap<String, IgnoredAny>) -> Result<()> {
    if let Some(key) = fields.keys().find(|key| !metadata_field(key)) {
        anyhow::bail!(
            "SigLIP text config field {key:?} is unsupported; supply an original config without custom execution overrides"
        );
    }
    Ok(())
}

impl Profile {
    pub(crate) fn read(bytes: &[u8]) -> Result<(Self, bool)> {
        let identity = checkpoint_identity(bytes)?;
        let family = [SIGLIP, SIGLIP2].into_iter().find(|f| {
            identity.model_type == f.paired_key || identity.model_type == f.text_key
        }).with_context(|| {
            format!("SigLIP text import does not support model_type={:?}; supply a standalone or paired SigLIP or SigLIP2 checkpoint", identity.model_type)
        })?;
        let paired = identity.model_type == family.paired_key;
        let (cfg, outer_dtype) = if paired {
            let c: PairedConfig = serde_json::from_slice(bytes).with_context(|| {
                format!(
                    "read paired {} config.json; supply the original paired checkpoint",
                    family.paired_class
                )
            })?;
            ensure!(
                c.architectures.as_slice() == [family.paired_class],
                "paired {} text extraction requires {}, got {:?}; use an original paired checkpoint",
                family.paired_key,
                family.paired_class,
                c.architectures
            );
            validate_metadata(&c.metadata)?;
            let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
            (c.text_config, dtype)
        } else {
            let c: TextConfig = serde_json::from_slice(bytes).with_context(|| {
                format!(
                    "read {} config.json; supply the original standalone text checkpoint",
                    family.text_class
                )
            })?;
            (c, None)
        };
        validate_metadata(&cfg.metadata)?;
        ensure!(
            cfg.model_type
                .as_deref()
                .is_none_or(|t| t == family.text_key)
                && cfg
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == [family.text_class]),
            "text extraction for {} requires {}, got text model_type={:?}, architectures={:?}; restore the original text config",
            identity.model_type,
            family.text_class,
            cfg.model_type,
            cfg.architectures
        );
        ensure!(
            cfg.attention_implementation
                .as_deref()
                .is_none_or(|a| a == "eager")
                && cfg.output_attentions != Some(true)
                && cfg.output_hidden_states != Some(true),
            "SigLIP text imports only the eager last_hidden_state and pooler_output; disable attention and hidden history overrides"
        );
        let dtype = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
        ensure!(
            outer_dtype.or(dtype) == Some(DataType::Float32)
                && outer_dtype.zip(dtype).is_none_or(|(a, b)| a == b),
            "SigLIP text requires original explicitly declared Float32 weights; got root {outer_dtype:?}, text config {dtype:?}"
        );
        let hidden = cfg.hidden_size.unwrap_or(768);
        let intermediate = cfg.intermediate_size.unwrap_or(3072);
        let heads = cfg.num_attention_heads.unwrap_or(12);
        let layers = cfg.num_hidden_layers.unwrap_or(12);
        let vocab = cfg.vocab_size.unwrap_or(32_000);
        let positions = cfg.max_position_embeddings.unwrap_or(64);
        let projected_width = cfg.projection_size.unwrap_or(hidden);
        ensure!(
            [
                hidden,
                intermediate,
                heads,
                vocab,
                positions,
                projected_width
            ]
            .into_iter()
            .all(|n| n > 0 && i64::try_from(n).is_ok())
                && hidden.is_multiple_of(heads)
                && (1..=512).contains(&layers),
            "invalid SigLIP text geometry: hidden={hidden}, heads={heads}, layers={layers}, MLP={intermediate}, vocab={vocab}, positions={positions}, projection={projected_width}; restore the original positive dimensions and head partition"
        );
        let epsilon = cfg.layer_norm_eps.unwrap_or(1e-6);
        let dropout = cfg.attention_dropout.unwrap_or(0.);
        ensure!(
            epsilon.is_finite() && epsilon > 0. && (0. ..=1.).contains(&dropout),
            "SigLIP text requires positive finite layer_norm_eps and attention_dropout in [0, 1]; got {epsilon} and {dropout}"
        );
        let activation = match cfg.hidden_act.as_deref().unwrap_or("gelu_pytorch_tanh") {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            act => anyhow::bail!(
                "SigLIP text hidden_act={act:?} is unsupported; supply an original GELU checkpoint"
            ),
        };
        Ok((
            Self {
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
            },
            paired,
        ))
    }

    pub(crate) fn context_length(&self, options: ImportOptions) -> usize {
        options
            .context_limit
            .map_or(self.backbone.positions, |limit| {
                limit.get().min(self.backbone.positions)
            })
    }

    pub(crate) fn vocab(&self) -> usize {
        self.backbone.vocab
    }

    pub(crate) fn bind(
        &self,
        source: &AdmittedSafeTensors,
        paired: bool,
    ) -> Result<(AbsoluteSequence, EncoderStack, LinearWeights)> {
        ensure!(
            source.tensors().count() <= 16_384,
            "SigLIP checkpoint exceeds the 16384-tensor limit; select a smaller original model"
        );
        let prefixed = format!("text_model.{TOKENS}");
        let prefix = match (
            source.tensor_bytes(TOKENS).is_some(),
            source.tensor_bytes(&prefixed).is_some(),
        ) {
            (true, false) if !paired => "",
            (false, true) => "text_model.",
            _ => anyhow::bail!(
                "SigLIP text requires one original embedding namespace; paired checkpoints require text_model. keys"
            ),
        };
        let (stack, mut roles) = self.backbone.bind(source, prefix)?;
        let projection = roles.linear(
            &format!("{prefix}head"),
            self.projected_width,
            self.backbone.hidden,
            true,
        )?;
        if let Some(extra) = roles.source.keys().find(|key| {
            !paired
                || !(key.starts_with("vision_model.")
                    || matches!(**key, "logit_scale" | "logit_bias"))
        }) {
            anyhow::bail!(
                "unexpected SigLIP text tensor {extra:?}; restore the original SigLIP text weights"
            );
        }
        Ok((self.backbone.finish(roles), stack, projection))
    }
}
