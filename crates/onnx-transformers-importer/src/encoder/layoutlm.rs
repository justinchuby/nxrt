//! LayoutLM v1 base model, from Transformers revision 7c10499824af65dad91c0f7e0122ab6282d5994c.
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    component::ComponentArtifact,
    models::bounding_box_encoder::{
        BoundingBoxEmbeddings, BoundingBoxEncoder, PostNormDocumentBlock,
    },
    nn::{Activation, LayerNorm, Linear, Mlp},
};
use serde::{Deserialize, de::IgnoredAny};

use super::absolute::{BERT_LAYERS, LayerNormNames, qualified};
use crate::{
    CONFIG, ImportOptions, Roles, bind_component, config::declared_dtype, open_checkpoint_weights,
    read_checkpoint_metadata,
};

const WORDS: &str = "embeddings.word_embeddings.weight";
const PREFIX: &str = "layoutlm";
const MAX_TENSORS: usize = 16_384;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    vocab_size: NonZeroUsize,
    max_position_embeddings: NonZeroUsize,
    #[serde(default = "default_spatial_rows")]
    max_2d_position_embeddings: usize,
    type_vocab_size: NonZeroUsize,
    #[serde(default = "default_activation")]
    hidden_act: String,
    #[serde(default = "default_epsilon")]
    layer_norm_eps: f32,
    position_embedding_type: Option<String>,
    is_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    #[serde(default)]
    chunk_size_feed_forward: usize,
    pruned_heads: Option<BTreeMap<usize, Vec<usize>>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "output_past")]
    _output_past: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "tie_word_embeddings")]
    _tie_word_embeddings: Option<IgnoredAny>,
}

fn default_spatial_rows() -> usize {
    1024
}

fn default_activation() -> String {
    "gelu".into()
}

fn default_epsilon() -> f32 {
    1e-12
}

pub struct ImportedLayoutLmCheckpoint {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub max_2d_position_embeddings: usize,
}

pub(crate) const REGISTRATION: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("layoutlm")
        .with_explicit_component("import_layoutlm_checkpoint");

/// Import the FP32 base model as a document feature component (not a text-only
/// encoder). Inputs are `input_ids`, `bbox`, `attention_mask`, `token_type_ids`
/// and `position_ids`. All are Int64 `[batch, sequence]` except `attention_mask`
/// (Float32 `[batch, sequence]`, 1 for visible keys) and required `bbox`
/// (Int64 `[batch, sequence, 4]` ordered left/upper/right/lower). To reproduce
/// source defaults, pass an all-ones mask, all-zero token types and positions
/// `0..sequence` for each example. Callers enforce `max_sequence_length`.
/// Returns `last_hidden_state` and the original first-token `pooler_output`.
/// FP32 is explicit to preserve the admitted model's FP32 embedding, attention,
/// and normalization arithmetic without retyping weights.
pub fn import_layoutlm_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedLayoutLmCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let config: Config = serde_json::from_slice(&bytes).with_context(|| {
        format!(
            "read LayoutLM v1 config in {}; supply a base model config",
            directory.display()
        )
    })?;
    let activation = config.validate()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    ensure!(
        source.tensors().count() <= MAX_TENSORS,
        "LayoutLM checkpoint in {} exceeds {MAX_TENSORS} tensors; supply the original base-model SafeTensors",
        directory.display()
    );
    let graph = config
        .resolve(&source, activation)?
        .build(options.graph_limits)
        .context(
            "build the LayoutLM document feature graph; verify checkpoint geometry and graph limits",
        )?;
    let (component, weights) = bind_component(
        "LayoutLM document features",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    let positions = config.max_position_embeddings.get();
    Ok(ImportedLayoutLmCheckpoint {
        graph: component.into_parts().0,
        weights,
        max_sequence_length: options
            .context_limit
            .map_or(positions, |limit| positions.min(limit.get())),
        max_2d_position_embeddings: config.max_2d_position_embeddings,
    })
}

impl Config {
    fn validate(&self) -> Result<Activation> {
        ensure!(
            self.model_type == PREFIX
                && self.architectures.as_deref().is_none_or(|classes| {
                    matches!(classes, [class] if class == "LayoutLMModel")
                }),
            "expected LayoutLM v1 LayoutLMModel, got model_type {:?} and architectures {:?}; supply a base model, not a task head or later LayoutLM revision",
            self.model_type,
            self.architectures
        );
        ensure!(
            declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?
                == Some(DataType::Float32),
            "LayoutLM currently requires explicit dtype=float32 and original Float32 weights; half-precision inference is not implemented"
        );
        ensure!(
            self.position_embedding_type
                .as_deref()
                .is_none_or(|kind| kind == "absolute")
                && self.is_decoder != Some(true)
                && self.add_cross_attention != Some(true)
                && self.pruned_heads.as_ref().is_none_or(BTreeMap::is_empty),
            "LayoutLM requires learned absolute positions and unpruned bidirectional attention without decoder or cross-attention; check position_embedding_type, is_decoder, add_cross_attention and pruned_heads"
        );
        ensure!(
            self.output_hidden_states != Some(true) && self.output_attentions != Some(true),
            "LayoutLM exports final hidden states and the pooler only; disable output_hidden_states and output_attentions"
        );
        ensure!(
            self.chunk_size_feed_forward == 0,
            "LayoutLM does not support chunk_size_feed_forward; set it to zero for unchunked inference"
        );
        ensure!(
            self.max_2d_position_embeddings > 0,
            "LayoutLM max_2d_position_embeddings must be positive; restore the original spatial embedding row count"
        );
        let hidden = self.hidden_size.get();
        let heads = self.num_attention_heads.get();
        ensure!(
            hidden.is_multiple_of(heads),
            "LayoutLM hidden_size {hidden} must divide evenly into num_attention_heads {heads}; use the checkpoint's original head geometry"
        );
        // Seven tables, embedding norm and pooler, plus sixteen weights per block.
        ensure!(
            self.num_hidden_layers.get() <= (MAX_TENSORS - 11) / 16,
            "LayoutLM num_hidden_layers {} exceeds the {MAX_TENSORS}-tensor admission limit",
            self.num_hidden_layers
        );
        let epsilon = self.layer_norm_eps;
        ensure!(
            epsilon.is_finite() && epsilon > 0.,
            "LayoutLM layer_norm_eps={epsilon} must be finite and positive; restore the original epsilon"
        );
        match self.hidden_act.as_str() {
            "gelu" => Ok(Activation::GeluErf),
            "gelu_new" | "gelu_pytorch_tanh" => Ok(Activation::GeluTanh),
            "relu" => Ok(Activation::Relu),
            "silu" | "swish" => Ok(Activation::Silu),
            other => anyhow::bail!(
                "LayoutLM hidden_act={other:?} is unsupported; supply an exact GELU, tanh GELU, ReLU or SiLU profile"
            ),
        }
    }

    fn resolve(
        &self,
        source: &AdmittedSafeTensors,
        activation: Activation,
    ) -> Result<BoundingBoxEncoder> {
        let prefixed_words = qualified(PREFIX, WORDS);
        let bare = source.tensors().any(|(name, _)| name == WORDS);
        let prefixed = source.tensors().any(|(name, _)| name == prefixed_words);
        ensure!(
            bare != prefixed,
            "LayoutLM needs exactly one {WORDS:?} or {prefixed_words:?}; restore weights in one original namespace"
        );
        let prefix = if prefixed { PREFIX } else { "" };
        let key = |role: &str| qualified(prefix, role);
        let mut roles = Roles::new(source, &key(WORDS), Some(DataType::Float32))?;
        let hidden = self.hidden_size.get();
        let intermediate = self.intermediate_size.get();
        let positions = self.max_position_embeddings.get();
        let spatial = self.max_2d_position_embeddings;
        let epsilon = self.layer_norm_eps;
        roles.omit_position_ids(source, &key("embeddings.position_ids"), positions)?;
        let embeddings = BoundingBoxEmbeddings {
            words: parameter(&mut roles, &key(WORDS), &[self.vocab_size.get(), hidden])?,
            positions: parameter(
                &mut roles,
                &key("embeddings.position_embeddings.weight"),
                &[positions, hidden],
            )?,
            x: parameter(
                &mut roles,
                &key("embeddings.x_position_embeddings.weight"),
                &[spatial, hidden],
            )?,
            y: parameter(
                &mut roles,
                &key("embeddings.y_position_embeddings.weight"),
                &[spatial, hidden],
            )?,
            height: parameter(
                &mut roles,
                &key("embeddings.h_position_embeddings.weight"),
                &[spatial, hidden],
            )?,
            width: parameter(
                &mut roles,
                &key("embeddings.w_position_embeddings.weight"),
                &[spatial, hidden],
            )?,
            token_types: parameter(
                &mut roles,
                &key("embeddings.token_type_embeddings.weight"),
                &[self.type_vocab_size.get(), hidden],
            )?,
            norm: norm(&mut roles, &key("embeddings.LayerNorm"), hidden, epsilon)?,
        };
        let layout = &BERT_LAYERS;
        let mut layers = Vec::with_capacity(self.num_hidden_layers.get());
        for index in 0..self.num_hidden_layers.get() {
            let stem = key(&format!("{}.{index}", layout.root));
            let path = |role| format!("{stem}.{role}");
            layers.push(PostNormDocumentBlock {
                heads: self.num_attention_heads,
                query: linear(&mut roles, &path(layout.query), hidden, hidden)?,
                key: linear(&mut roles, &path(layout.key), hidden, hidden)?,
                value: linear(&mut roles, &path(layout.value), hidden, hidden)?,
                attention_out: linear(&mut roles, &path(layout.attention_output), hidden, hidden)?,
                attention_norm: norm(&mut roles, &path(layout.attention_norm), hidden, epsilon)?,
                mlp: Mlp::new(
                    linear(&mut roles, &path(layout.ffn_up), intermediate, hidden)?,
                    linear(&mut roles, &path(layout.ffn_down), hidden, intermediate)?,
                    activation,
                )?,
                output_norm: norm(&mut roles, &path(layout.ffn_norm), hidden, epsilon)?,
            });
        }
        let pooler = linear(&mut roles, &key("pooler.dense"), hidden, hidden)?;
        ensure!(
            roles.source.is_empty(),
            "unexpected LayoutLM tensors, first {:?}; restore the base LayoutLMModel checkpoint without a task head",
            roles.source.keys().next()
        );
        Ok(BoundingBoxEncoder {
            embeddings,
            layers,
            pooler,
        })
    }
}

fn parameter(roles: &mut Roles<'_>, name: &str, dims: &[usize]) -> Result<Parameter> {
    let name = roles.take(name, dims)?;
    let binding = roles
        .bindings
        .remove(&name)
        .with_context(|| format!("no validated original LayoutLM binding for {name:?}"))?;
    Ok(Parameter::new(binding))
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize, epsilon: f32) -> Result<LayerNorm> {
    let [weight, bias] = LayerNormNames::BertLegacy.select(roles, stem)?;
    Ok(LayerNorm::new(
        parameter(roles, &weight, &[width])?,
        Some(parameter(roles, &bias, &[width])?),
        epsilon,
        DataType::Float32,
    )?)
}

fn linear(roles: &mut Roles<'_>, stem: &str, out: usize, input: usize) -> Result<Linear> {
    Ok(Linear::new(
        parameter(roles, &format!("{stem}.weight"), &[out, input])?,
        Some(parameter(roles, &format!("{stem}.bias"), &[out])?),
        DataType::Float32,
    )?)
}
