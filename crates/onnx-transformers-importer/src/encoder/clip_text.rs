use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, absolute_seq2seq::norm, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata, resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::absolute_seq2seq::{
        AbsolutePositions, AbsoluteSequence, AttentionWeights, EncoderStack, Seq2SeqLayer,
        StackNormalization, TokenInput, TokenPool,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("clip_text_model")
    .with_explicit_component("import_clip_text_checkpoint");

const TOKENS: &str = "embeddings.token_embedding.weight";

pub struct ImportedClipText {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub vocab_size: usize,
    pub projected_width: Option<usize>,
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
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let profile = Profile::read(&bytes)?;
    let max_sequence_length = options.context_limit.map_or(profile.positions, |limit| {
        limit.get().min(profile.positions)
    });
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (sequence, stack, projector) = profile.bind(&source)?;
    let graph = sequence
        .build_pooled_text(
            &stack,
            profile.pool(),
            projector.as_ref(),
            options.graph_limits,
        )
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
        vocab_size: profile.vocab,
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

pub(crate) fn metadata_field(name: &str) -> bool {
    matches!(
        name,
        "_name_or_path"
            | "initializer_range"
            | "initializer_factor"
            | "transformers_version"
            | "attention_dropout"
            | "dropout"
            | "bos_token_id"
            | "pad_token_id"
            | "sep_token_id"
            | "return_dict"
            | "decoder_start_token_id"
            | "cross_attention_hidden_size"
            | "id2label"
            | "label2id"
            | "problem_type"
            | "finetuning_task"
            | "tokenizer_class"
            | "prefix"
            | "tie_encoder_decoder"
            | "tie_word_embeddings"
            | "torchscript"
            | "task_specific_params"
            | "max_length"
            | "min_length"
            | "bad_words_ids"
            | "diversity_penalty"
            | "do_sample"
            | "early_stopping"
            | "length_penalty"
            | "encoder_no_repeat_ngram_size"
            | "no_repeat_ngram_size"
            | "num_beam_groups"
            | "num_beams"
            | "num_return_sequences"
            | "output_scores"
            | "remove_invalid_values"
            | "forced_bos_token_id"
            | "forced_eos_token_id"
            | "repetition_penalty"
            | "return_dict_in_generate"
            | "temperature"
            | "top_k"
            | "top_p"
    )
}

pub(crate) struct Profile {
    pub(crate) vocab: usize,
    hidden: usize,
    intermediate: usize,
    heads: usize,
    layers: usize,
    pub(crate) positions: usize,
    epsilon: f32,
    activation: Activation,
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
        if let Some(key) = cfg.metadata.keys().find(|key| !metadata_field(key)) {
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
            "CLIP text requires an unpruned Float32 eager text tower without auxiliary outputs, cross-attention, or execution overrides"
        );
        let local = declared_dtype(cfg.dtype.as_deref(), cfg.torch_dtype.as_deref())?;
        ensure!(
            local.or(dtype) == Some(DataType::Float32)
                && local.is_none_or(|d| d == DataType::Float32)
                && dtype.is_none_or(|d| d == DataType::Float32),
            "CLIP text requires original explicitly declared Float32 weights; got config dtype {dtype:?} and text dtype {local:?}"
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
            vocab,
            hidden,
            intermediate,
            heads,
            layers,
            positions,
            epsilon,
            activation,
            projected_width,
            eos,
            paired,
        })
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
        let name = |role: &str| format!("{prefix}{role}");
        let hidden = self.hidden;
        let mut roles = Roles::new(source, &name(TOKENS), Some(DataType::Float32))?;
        let embedding = roles.take(&name(TOKENS), &[self.vocab, hidden])?;
        let position = roles.take(
            &name("embeddings.position_embedding.weight"),
            &[self.positions, hidden],
        )?;
        roles.omit_position_ids(source, &name("embeddings.position_ids"), self.positions)?;
        let output = norm(&mut roles, &name("final_layer_norm"), hidden)?;
        let mut layers = Vec::with_capacity(self.layers);
        for i in 0..self.layers {
            let key = |role| name(&format!("encoder.layers.{i}.{role}"));
            layers.push(Seq2SeqLayer {
                self_attention: AttentionWeights {
                    query: roles.linear(&key("self_attn.q_proj"), hidden, hidden, true)?,
                    key: roles.linear(&key("self_attn.k_proj"), hidden, hidden, true)?,
                    value: roles.linear(&key("self_attn.v_proj"), hidden, hidden, true)?,
                    output: roles.linear(&key("self_attn.out_proj"), hidden, hidden, true)?,
                    norm: norm(&mut roles, &key("layer_norm1"), hidden)?,
                },
                expand: roles.linear(&key("mlp.fc1"), self.intermediate, hidden, true)?,
                contract: roles.linear(&key("mlp.fc2"), hidden, self.intermediate, true)?,
                ffn_norm: norm(&mut roles, &key("layer_norm2"), hidden)?,
            });
        }
        let projector = self
            .projected_width
            .map(|width| roles.linear("text_projection", width, hidden, false))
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
        Ok((
            AbsoluteSequence {
                hidden,
                embedding_scale: 1.,
                norm_epsilon: self.epsilon,
                activation: self.activation,
                tensors: roles.bindings,
            },
            EncoderStack {
                input: TokenInput {
                    embedding,
                    positions: AbsolutePositions::Table {
                        weight: position,
                        offset: 0,
                    },
                    embedding_norm: None,
                    heads: self.heads,
                    stack_norm: StackNormalization::PreResidual { output },
                },
                layers,
            },
            projector,
        ))
    }
}
