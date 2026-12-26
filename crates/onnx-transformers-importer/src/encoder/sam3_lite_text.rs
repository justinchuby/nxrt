use super::contrastive_stack::{TOKENS, bind_pre_norm_layers_at};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, absolute_seq2seq::norm, bind_component,
    config::declared_dtype, family_registry::FamilyRegistration, open_checkpoint_weights,
    read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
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
pub(crate) const IMAGE: FamilyRegistration =
    FamilyRegistration::new("sam3_lite_text").with_explicit_component(ENTRY);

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

/// Import the transformer-only Float32 SAM3 LiteText text tower from a
/// standalone or image checkpoint. Feed Int64 `input_ids` and binary Int64
/// `attention_mask`, both `[batch, tokens]` with at least one token.
pub fn import_sam3_lite_text_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3LiteTextEncoder> {
    ensure!(
        options.context_limit.is_none(),
        "SAM3 LiteText interpolates positions to the input length; omit context_limit for this stateless encoder"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let root: CheckpointConfig =
        serde_json::from_slice(&bytes).context("read SAM3 LiteText checkpoint config")?;
    let (config, prefix): (TextConfig, _) = match root.header.model_type.as_deref() {
        Some(TEXT_TYPE) => {
            root.header.check(TEXT_TYPE, "Sam3LiteTextTextModel")?;
            ensure!(
                root.text_config.is_none(),
                "standalone SAM3 LiteText must declare text fields at the root, without nested text_config"
            );
            (
                serde_json::from_slice(&bytes)
                    .context("read standalone SAM3 LiteText dimensions")?,
                "",
            )
        }
        Some("sam3_lite_text") => {
            root.header.check("sam3_lite_text", "Sam3LiteTextModel")?;
            (root.text_config.unwrap_or_default(), "text_encoder.")
        }
        other => anyhow::bail!("model_type={other:?} is not a built-in SAM3 LiteText checkpoint"),
    };
    if let Some(header) = &config.header {
        header.check(TEXT_TYPE, "Sam3LiteTextTextModel")?;
    }
    ensure!(
        !config.use_repmixer_blocks,
        "SAM3 LiteText RepMixer blocks are not supported by the transformer-only text route; use an original checkpoint with use_repmixer_blocks=false"
    );
    let hidden = config.hidden_size;
    let heads = config.num_attention_heads;
    let rows = config.max_position_embeddings;
    let projection_width = config.projection_dim;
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
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let name = |role: &str| format!("{prefix}{role}");
    let mut roles = Roles::new(&source, &name(TOKENS), Some(DataType::Float32))?;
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
    let layers = bind_pre_norm_layers_at(
        &mut roles,
        &name("layers"),
        config.num_hidden_layers,
        hidden,
        config.intermediate_size,
    )?;
    let projection = roles.linear(&name("projection"), projection_width, hidden, false)?;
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
    let graph = sequence
        .build_bidirectional_pooled_text(
            &EncoderStack { input, layers },
            TokenPool::GreatestTokenId,
            &projection,
            options.graph_limits,
        )
        .context("build the SAM3 LiteText interpolated text graph")?;
    let (artifact, weights) = bind_component(
        "sam3_lite_text_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3LiteTextEncoder {
        graph: artifact.into_parts().0,
        weights,
        vocab_size: vocab,
        position_rows: rows,
        projection_width,
    })
}
