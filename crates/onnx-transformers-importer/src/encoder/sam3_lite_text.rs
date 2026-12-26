use super::contrastive_stack::{TOKENS, bind_pre_norm_layers_at};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, absolute_seq2seq::norm, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::component::LinearWeights;
use nxrt_mobius::models::{
    absolute_seq2seq::TextReadout,
    text_repmixer::{TextMixerBatchNorm, TextMixerEdges, TextRepMixer},
};
use nxrt_mobius::{
    models::absolute_seq2seq::{
        AbsolutePositions, AbsoluteSequence, EncoderStack, StackNormalization, TokenInput,
        TokenPool,
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

const ENTRY: &str = "import_sam3_lite_text_encoder_checkpoint";
const TEXT_TYPE: &str = "sam3_lite_text_text_model";
pub(crate) const TEXT: FamilyRegistration =
    FamilyRegistration::new(TEXT_TYPE).with_explicit_component(ENTRY);
pub(crate) const IMAGE: FamilyRegistration = FamilyRegistration::new("sam3_lite_text")
    .with_explicit_component("import_sam3_text_prompted_image_checkpoint");

#[derive(Deserialize)]
struct Header {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    auto_map: Option<serde_json::Value>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

impl Header {
    fn check(&self, model_type: &str, architecture: &str) -> Result<()> {
        ensure!(
            self.auto_map.is_none()
                && self
                    .model_type
                    .as_deref()
                    .is_none_or(|name| name == model_type)
                && self
                    .architectures
                    .as_deref()
                    .is_none_or(|names| matches!(names, [name] if name == architecture)),
            "SAM3 LiteText requires a built-in {architecture} configuration (model_type={model_type}) without custom code"
        );
        let dtype = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        ensure!(
            dtype.is_none_or(|dtype| dtype == DataType::Float32),
            "SAM3 LiteText does not support {dtype:?}; supply original Float32 weights"
        );
        Ok(())
    }
}

#[derive(Deserialize)]
struct CheckpointConfig {
    #[serde(flatten)]
    header: Header,
    text_config: Option<TextConfig>,
    detr_encoder_config: Option<DetrEncoderConfig>,
}

#[derive(Deserialize)]
struct DetrEncoderConfig {
    hidden_size: Option<usize>,
}

#[derive(Deserialize)]
#[serde(default)]
struct TextConfig {
    #[serde(flatten)]
    header: Option<Header>,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    projection_dim: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    max_position_embeddings: usize,
    layer_norm_eps: f32,
    hidden_act: String,
    use_repmixer_blocks: bool,
    repmixer_kernel_size: usize,
}

impl Default for TextConfig {
    fn default() -> Self {
        Self {
            header: None,
            vocab_size: 49408,
            hidden_size: 512,
            intermediate_size: 2048,
            projection_dim: 512,
            num_hidden_layers: 12,
            num_attention_heads: 8,
            max_position_embeddings: 77,
            layer_norm_eps: 1e-5,
            hidden_act: "gelu".into(),
            use_repmixer_blocks: true,
            repmixer_kernel_size: 11,
        }
    }
}

pub struct ImportedSam3LiteTextEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub vocab_size: usize,
    pub position_rows: usize,
    pub projection_width: usize,
}

/// Import the Float32 SAM3 LiteText text tower from a
/// standalone or image checkpoint. Feed Int64 `input_ids` and binary Int64
/// `attention_mask`, both `[batch, tokens]` with at least one token.
pub fn import_sam3_lite_text_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3LiteTextEncoder> {
    import_text(directory, admission, options, false)
}

/// Import `Sam3LiteTextModel.get_text_features` with tokenwise detector
/// projections in `pooler_output` and source text features in `last_hidden_state`.
pub fn import_sam3_lite_text_prompt_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3LiteTextEncoder> {
    import_text(directory, admission, options, true)
}

fn import_text(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    prompt: bool,
) -> Result<ImportedSam3LiteTextEncoder> {
    ensure!(
        options.context_limit.is_none(),
        "SAM3 LiteText interpolates positions to the input length; omit context_limit for this stateless encoder"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let profile = TextProfile::read(&bytes, prompt)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let text = profile.bind(&source)?;
    let readout = text.prompt_projection.as_ref().map_or(
        TextReadout::Pooled(TokenPool::GreatestTokenId, &text.pooled_projection),
        TextReadout::PerToken,
    );
    let graph = text
        .sequence
        .build_bidirectional_text(
            &text.stack,
            text.mixers.as_ref(),
            readout,
            options.graph_limits,
        )
        .context("build the SAM3 LiteText interpolated text graph")?;
    let (artifact, weights) = bind_component(
        if prompt {
            "sam3_lite_text_prompt"
        } else {
            "sam3_lite_text_encoder"
        },
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3LiteTextEncoder {
        graph: artifact.into_parts().0,
        weights,
        vocab_size: text.vocab,
        position_rows: text.rows,
        projection_width: text.projection_width,
    })
}

pub(crate) struct LiteText {
    pub sequence: AbsoluteSequence,
    pub stack: EncoderStack,
    pub mixers: Option<TextMixerEdges>,
    pub prompt_projection: Option<LinearWeights>,
    pooled_projection: LinearWeights,
    pub vocab: usize,
    pub rows: usize,
    pub projection_width: usize,
}

pub(crate) fn bind_lite_text_prompt(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
) -> Result<LiteText> {
    TextProfile::read(bytes, true)?.bind(source)
}

struct TextProfile {
    config: TextConfig,
    prefix: &'static str,
    prompt_width: Option<usize>,
    activation: Activation,
}

impl TextProfile {
    fn read(bytes: &[u8], prompt: bool) -> Result<Self> {
        let root: CheckpointConfig =
            serde_json::from_slice(bytes).context("read SAM3 LiteText checkpoint config")?;
        let prompt_width = if prompt {
            ensure!(
                root.header.model_type.as_deref() == Some("sam3_lite_text"),
                "SAM3 LiteText prompt projection requires the full Sam3LiteTextModel checkpoint, not the standalone text encoder"
            );
            Some(
                root.detr_encoder_config
                    .and_then(|config| config.hidden_size)
                    .unwrap_or(256),
            )
        } else {
            None
        };
        let (config, prefix): (TextConfig, _) = match root.header.model_type.as_deref() {
            Some(TEXT_TYPE) => {
                root.header.check(TEXT_TYPE, "Sam3LiteTextTextModel")?;
                ensure!(
                    root.text_config.is_none(),
                    "standalone SAM3 LiteText must declare text fields at the root, without nested text_config"
                );
                (
                    serde_json::from_slice(bytes)
                        .context("read standalone SAM3 LiteText dimensions")?,
                    "",
                )
            }
            Some("sam3_lite_text") => {
                root.header.check("sam3_lite_text", "Sam3LiteTextModel")?;
                (root.text_config.unwrap_or_default(), "text_encoder.")
            }
            other => {
                anyhow::bail!("model_type={other:?} is not a built-in SAM3 LiteText checkpoint")
            }
        };
        if let Some(header) = &config.header {
            header.check(TEXT_TYPE, "Sam3LiteTextTextModel")?;
        }
        let kernel = config.repmixer_kernel_size;
        ensure!(
            !config.use_repmixer_blocks || (kernel % 2 == 1 && i64::try_from(kernel).is_ok()),
            "SAM3 LiteText repmixer_kernel_size={kernel} must be an odd ONNX Int64 value to preserve token length"
        );
        let hidden = config.hidden_size;
        let heads = config.num_attention_heads;
        let rows = config.max_position_embeddings;
        let projection_width = prompt_width.unwrap_or(config.projection_dim);
        let vocab = config.vocab_size;
        ensure!(
            heads > 0
                && hidden > 0
                && hidden.is_multiple_of(heads)
                && (1..=512).contains(&config.num_hidden_layers)
                && [
                    hidden,
                    rows,
                    projection_width,
                    config.projection_dim,
                    vocab,
                    config.intermediate_size
                ]
                .into_iter()
                .all(|size| size > 0 && i64::try_from(size).is_ok())
                && config.layer_norm_eps.is_finite()
                && config.layer_norm_eps > 0.,
            "invalid SAM3 LiteText dimensions or norm epsilon; use positive original tensor widths and positions, 1..=512 layers, and hidden_size divisible by num_attention_heads"
        );
        let activation = match config.hidden_act.as_str() {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "quick_gelu" => Activation::QuickGelu,
            "relu" => Activation::Relu,
            "silu" => Activation::Silu,
            other => anyhow::bail!(
                "unsupported SAM3 LiteText hidden_act={other:?}; use the original supported activation"
            ),
        };
        Ok(Self {
            config,
            prefix,
            prompt_width,
            activation,
        })
    }

    fn bind(self, source: &AdmittedSafeTensors) -> Result<LiteText> {
        let Self {
            config,
            prefix,
            prompt_width,
            activation,
        } = self;
        let hidden = config.hidden_size;
        let heads = config.num_attention_heads;
        let rows = config.max_position_embeddings;
        let vocab = config.vocab_size;
        let name = |role: &str| format!("{prefix}{role}");
        let mut roles = Roles::new(source, &name(TOKENS), Some(DataType::Float32))?;
        let input = TokenInput {
            embedding: roles.take(&name(TOKENS), &[vocab, hidden])?,
            positions: AbsolutePositions::Interpolated {
                weight: roles.take(
                    &name("embeddings.position_embedding.position_embedding"),
                    &[1, 1, rows, hidden],
                )?,
            },
            embedding_norm: None,
            heads,
            stack_norm: StackNormalization::PreResidual {
                output: norm(&mut roles, &name("final_layer_norm"), hidden)?,
            },
        };
        let layer_count = config.num_hidden_layers;
        let (layers, mixers) = if config.use_repmixer_blocks {
            let last = layer_count - 1;
            let first = bind_mixer(&mut roles, &name("layers.0"), &config, activation)?;
            let last_mixer = (last != 0)
                .then(|| {
                    bind_mixer(
                        &mut roles,
                        &name(&format!("layers.{last}")),
                        &config,
                        activation,
                    )
                })
                .transpose()?;
            (
                1..last.max(1),
                Some(TextMixerEdges {
                    first,
                    last: last_mixer,
                }),
            )
        } else {
            (0..layer_count, None)
        };
        let layers = bind_pre_norm_layers_at(
            &mut roles,
            &name("layers"),
            layers,
            hidden,
            config.intermediate_size,
        )?;
        let pooled_projection =
            roles.linear(&name("projection"), config.projection_dim, hidden, false)?;
        let prompt_projection = prompt_width
            .map(|width| roles.linear("text_projection", width, hidden, true))
            .transpose()?;
        if let Some(key) = roles.source.keys().find(|key| key.starts_with(prefix)) {
            anyhow::bail!(
                "unexpected SAM3 LiteText text tensor {key:?}; restore the weights matching the original text config"
            );
        }
        let sequence = AbsoluteSequence {
            hidden,
            embedding_scale: 1.,
            norm_epsilon: config.layer_norm_eps,
            activation,
            tensors: roles.bindings,
        };
        Ok(LiteText {
            sequence,
            stack: EncoderStack { input, layers },
            mixers,
            prompt_projection,
            pooled_projection,
            vocab,
            rows,
            projection_width: prompt_width.unwrap_or(config.projection_dim),
        })
    }
}

fn bind_mixer(
    roles: &mut Roles<'_>,
    stem: &str,
    config: &TextConfig,
    activation: Activation,
) -> Result<TextRepMixer> {
    let hidden = config.hidden_size;
    let inner = config.intermediate_size;
    let name = |role: &str| format!("{stem}.{role}");
    let depthwise = [hidden, 1, 1, config.repmixer_kernel_size];
    Ok(TextRepMixer {
        mixer_conv: roles.take_parameter(&name("token_mixer.mixer.conv.weight"), &depthwise)?,
        mixer_conv_norm: bind_batchnorm(roles, &name("token_mixer.mixer.batchnorm_conv"), hidden)?,
        mixer_skip_norm: bind_batchnorm(roles, &name("token_mixer.mixer.batchnorm_skip"), hidden)?,
        mixer_reference_norm: bind_batchnorm(
            roles,
            &name("token_mixer.reference_batchnorm"),
            hidden,
        )?,
        mixer_scale: roles.take_parameter(&name("token_mixer.layer_scale"), &[hidden, 1, 1])?,
        ffn_conv: roles
            .take_parameter(&name("conv_feed_forward.depthwise_conv.weight"), &depthwise)?,
        ffn_norm: bind_batchnorm(
            roles,
            &name("conv_feed_forward.depthwise_batchnorm"),
            hidden,
        )?,
        ffn_up: [
            roles.take_parameter(
                &name("conv_feed_forward.mlp.fc1.weight"),
                &[inner, hidden, 1, 1],
            )?,
            roles.take_parameter(&name("conv_feed_forward.mlp.fc1.bias"), &[inner])?,
        ],
        ffn_down: [
            roles.take_parameter(
                &name("conv_feed_forward.mlp.fc2.weight"),
                &[hidden, inner, 1, 1],
            )?,
            roles.take_parameter(&name("conv_feed_forward.mlp.fc2.bias"), &[hidden])?,
        ],
        ffn_scale: roles.take_parameter(&name("layer_scale"), &[hidden, 1, 1])?,
        activation,
    })
}

fn bind_batchnorm(
    roles: &mut Roles<'_>,
    name: &str,
    channels: usize,
) -> Result<TextMixerBatchNorm> {
    let counter = format!("{name}.num_batches_tracked");
    if let Some(tensor) = roles.source.remove(counter.as_str()) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape.is_empty(),
            "SAM3 LiteText {counter} must be an original scalar Int64 training counter"
        );
    }
    let mut param = |p| roles.take_parameter(&format!("{name}.{p}"), &[channels]);
    Ok(TextMixerBatchNorm {
        parameters: [
            param("weight")?,
            param("bias")?,
            param("running_mean")?,
            param("running_var")?,
        ],
    })
}
