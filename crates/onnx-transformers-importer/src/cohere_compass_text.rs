//! Data-only Compass language import for identical temporal and spatial positions.
use crate::{
    CONFIG, ComponentArtifact, DecoderDefinition, INDEX, ImportOptions, ImportedCheckpoint,
    ShardIndex, TaskOptions, bind_component, build_dense,
    config::{Config, Geometry, declared_dtype},
    definition_in_namespace, dense_module,
    family_registry::FamilyRegistration,
    open_checkpoint_weights, read_checkpoint_metadata,
    registry::COMPASS_TEXT,
    resolver::{self, PreparedDecoder},
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::dense::{CausalLMTask, LayerRotary};
mod prompt;
pub use prompt::{
    CohereCompassPromptInputs, CompassVisualRow, ImportedCohereCompassPrompt,
    import_cohere_compass_prompt_checkpoint,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

const NAMESPACE: &str = "model.language_model.";
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("cohere_compass_text").with_causal(prepare);

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    text_config: Value,
    vision_config: Option<VisionTaps>,
    image_token_id: Option<i64>,
    video_token_id: Option<i64>,
    #[serde(default)]
    dtype: Option<String>,
    #[serde(default)]
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct VisionTaps {
    #[serde(alias = "num_hidden_layers")]
    depth: NonZeroUsize,
    deepstack_visual_indexes: Option<Vec<usize>>,
    spatial_merge_size: Option<NonZeroUsize>,
}

fn read_parent(bytes: &[u8]) -> Result<Parent> {
    let parent: Parent =
        serde_json::from_slice(bytes).context("read Compass parent configuration")?;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["CohereCompassForConditionalGeneration"]),
        "Compass needs the original CohereCompassForConditionalGeneration parent"
    );
    Ok(parent)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecoderInput {
    Text,
    Multimodal,
    DeepStack,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    mrope_section: Option<[usize; 3]>,
    mrope_interleaved: Option<bool>,
}

struct Text {
    config: Config,
    geometry: Geometry,
    rotary: Vec<(LayerRotary, Option<[usize; 3]>)>,
}

impl Text {
    fn read(mut value: Value) -> Result<Self> {
        let fields = value
            .as_object_mut()
            .context("Compass text configuration must be an object")?;
        ensure!(
            fields.get("model_type").and_then(Value::as_str) == Some("cohere_compass_text"),
            "Compass text needs the original cohere_compass_text configuration"
        );
        let layers = fields.get("num_hidden_layers").and_then(Value::as_u64).filter(|n| (1..=512).contains(n))
            .context("Compass text num_hidden_layers must be in 1..=512; restore the original architecture")? as usize;
        if fields.get("layer_types").is_none_or(Value::is_null) {
            fields.insert("layer_types".into(), json!(vec!["full_attention"; layers]));
        }
        for (name, inert) in [
            ("output_hidden_states", json!(false)),
            ("output_attentions", json!(false)),
            ("return_dict", json!(true)),
            ("is_encoder_decoder", json!(false)),
            ("chunk_size_feed_forward", json!(0)),
            ("score_shift_a", Value::Null),
            ("score_shift_b", Value::Null),
            ("problem_type", Value::Null),
        ] {
            ensure!(
                fields.remove(name).is_none_or(|actual| actual == inert),
                "Compass text does not support {name} other than {inert}; restore the original causal inference config"
            );
        }
        for name in ["id2label", "label2id", "pooling"] {
            fields.remove(name);
        }
        if fields.get("logit_scale").is_some_and(Value::is_null) {
            fields.remove("logit_scale");
        }
        let parameters = fields.remove("rope_parameters").context(
            "Compass text needs rope_parameters keyed by the declared attention regimes",
        )?;
        let parameters = parameters
            .as_object()
            .context("Compass rope_parameters must be keyed by attention type")?;
        ensure!(
            parameters
                .keys()
                .all(|key| matches!(key.as_str(), "full_attention" | "sliding_attention")),
            "Compass rope_parameters may contain only full_attention and sliding_attention regimes"
        );
        let kinds = fields["layer_types"]
            .as_array()
            .context("Compass layer_types must be an array")?;
        ensure!(
            kinds.len() == layers,
            "Compass layer_types must identify all {layers} layers"
        );
        let rotary = kinds.iter().map(|kind| {
            let kind = kind.as_str().context("Compass layer_types entries must name attention regimes")?;
            let spec: Option<Rope> = serde_json::from_value(parameters.get(kind)
                .with_context(|| format!("missing Compass rope_parameters.{kind}; declare default RoPE or explicit null for NoPE"))?.clone())
                .with_context(|| format!("read Compass rope_parameters.{kind}"))?;
            let Some(spec) = spec else { return Ok((LayerRotary::None, None)); };
            ensure!(spec.rope_type.as_deref().is_none_or(|x| x == "default")
                    && spec.partial_rotary_factor.is_none_or(|x| x == 1.),
                "Compass rope_parameters.{kind} must specify default full-width RoPE or null; scaled rotary is unsupported");
            ensure!(spec.mrope_section.is_none_or(|s| s.into_iter().all(|n| n.checked_mul(3).is_some()))
                    && spec.mrope_interleaved.is_none_or(|v| v),
                "Compass rope_parameters.{kind} must use the original interleaved section metadata");
            let base = spec.rope_theta.filter(|x| x.is_finite() && *x > 0.)
                .with_context(|| format!("Compass rope_parameters.{kind}.rope_theta must be finite and positive"));
            Ok((LayerRotary::Custom { base: base?, scale: 1., use_model_factors: false },
                Some(spec.mrope_section.unwrap_or([24,20,20]))))
        }).collect::<Result<_>>()?;
        let config: Config =
            serde_json::from_value(value).context("read original Compass text geometry")?;
        let geometry = config
            .geometry(&COMPASS_TEXT)
            .context("resolve Compass causal topology")?;
        ensure!(
            geometry.head_dim.checked_mul(config.num_attention_heads) == Some(config.hidden_size),
            "Compass head_dim must match hidden_size divided by num_attention_heads"
        );
        Ok(Self {
            config,
            geometry,
            rotary,
        })
    }

    fn sections(&self) -> Result<[usize; 3]> {
        let mut layouts = self.rotary.iter().filter_map(|(_, sections)| *sections);
        let first = layouts
            .next()
            .context("Compass three-axis decoding requires at least one rotary layer")?;
        ensure!(
            layouts.all(|sections| sections == first),
            "Compass three-axis decoding requires a shared mrope_section across rotary layers; restore the original section layout"
        );
        Ok(first)
    }

    fn bind(
        self,
        source: &AdmittedSafeTensors,
        dtype: Option<DataType>,
        namespace: &str,
        trunk: &str,
    ) -> Result<DecoderDefinition> {
        let mut definition =
            definition_in_namespace(self.config, self.geometry, dtype, source, namespace, trunk)?;
        for (i, (rotary, _)) in self.rotary.into_iter().enumerate() {
            definition.attention_extensions.entry(i).or_default().rotary = rotary;
        }
        Ok(definition)
    }
}

fn prepare(bytes: &[u8], _: Option<NonZeroUsize>) -> Result<PreparedDecoder> {
    let text =
        Text::read(serde_json::from_slice(bytes).context("read standalone Compass text config")?)?;
    let dtype = text.config.declared_dtype()?;
    Ok(Box::new(move |source| {
        text.bind(source, dtype, "", "model.")
    }))
}

/// Import the text-only decoder from the original Compass multimodal parent.
/// The graph takes plain positions and returns typed KV feedback. Image tokens,
/// three-axis multimodal positions, and DeepStack residual inputs are not admitted.
pub fn import_cohere_compass_text_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCheckpoint> {
    import_parent_decoder(directory, admission, options, DecoderInput::Text)
}

/// Import Compass's language graph from a multimodal parent. Feed prepared
/// `inputs_embeds`, Int64 `[3,batch,tokens]` temporal/height/width coordinates
/// and the typed KV feedback. This route does not inject DeepStack residuals.
pub fn import_cohere_compass_multimodal_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCheckpoint> {
    import_parent_decoder(directory, admission, options, DecoderInput::Multimodal)
}

/// Import the original Compass parent decoder with three-axis positions and
/// packed visual residuals. Supply each `deepstack_features.N` in Float32
/// and `visual_pos_mask` in batch-major prompt order.
pub fn import_cohere_compass_deepstack_decoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCheckpoint> {
    import_parent_decoder(directory, admission, options, DecoderInput::DeepStack)
}

fn import_parent_decoder(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    input: DecoderInput,
) -> Result<ImportedCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    if identity.model_type == "cohere_compass_text" {
        ensure!(
            input == DecoderInput::Text,
            "Compass three-axis decoding needs the original cohere_compass multimodal parent"
        );
        return crate::import_checkpoint(directory, admission, options);
    }
    ensure!(
        identity.model_type == "cohere_compass",
        "Compass text import requires a cohere_compass parent or cohere_compass_text checkpoint"
    );
    let parent = read_parent(&bytes)?;
    let text = Text::read(parent.text_config)?;
    let sections = (input != DecoderInput::Text)
        .then(|| text.sections())
        .transpose()?;
    let feature_count = if input == DecoderInput::DeepStack {
        let vision = parent
            .vision_config
            .context("Compass DeepStack needs the original vision_config depth and tap layout")?;
        let taps = vision
            .deepstack_visual_indexes
            .as_deref()
            .unwrap_or(&crate::vision::cohere_compass::DEFAULT_DEEPSTACK_LAYERS);
        let count = NonZeroUsize::new(taps.len()).context("Compass DeepStack decoder needs at least one vision tap; choose the ordinary multimodal decoder for no taps")?;
        ensure!(
            count.get() <= text.config.num_hidden_layers
                && taps.windows(2).all(|pair| pair[0] < pair[1])
                && taps.last().is_some_and(|&layer| layer < vision.depth.get()),
            "Compass DeepStack taps must be strictly increasing, within vision depth, and no more numerous than decoder blocks; restore the original architecture"
        );
        Some(count)
    } else {
        None
    };
    ensure!(
        text.geometry.tied_head,
        "Compass parent text requires the original tied language embedding table"
    );
    let dtype = text.config.declared_dtype()?.or(declared_dtype(
        parent.dtype.as_deref(),
        parent.torch_dtype.as_deref(),
    )?);
    let source = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Compass checkpoint index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read Compass parent SafeTensors index")?;
        let keys = index
            .weight_map
            .keys()
            .filter(|k| k.starts_with(NAMESPACE))
            .cloned()
            .collect::<Vec<_>>();
        ensure!(
            !keys.is_empty(),
            "Compass index has no {NAMESPACE} tensors; restore the original language weights"
        );
        index.open_selected(
            directory,
            keys.iter().map(String::as_str),
            admission.clone(),
        )?
    } else {
        open_checkpoint_weights(directory, admission.clone())?
    };
    let definition = text.bind(&source, dtype, NAMESPACE, "")?;
    let task = TaskOptions {
        context_limit: options.context_limit,
        ..TaskOptions::default()
    };
    let mut model = if let Some(sections) = sections {
        let mut module = dense_module(definition, options.graph_limits)?;
        module.set_interleaved_rotary_sections(sections)?;
        let task = CausalLMTask {
            options: task.with_inputs_embeds(),
        };
        if let Some(count) = feature_count {
            task.build_with_visual_residuals(&module, options.graph_limits, count)?
        } else {
            task.build(&module, options.graph_limits)?
        }
    } else {
        build_dense(definition, task, options.graph_limits)?
    };
    let (artifact, weights) = bind_component(
        "cohere_compass_text",
        ComponentArtifact::from_parts(model.graph, model.decoder.state_groups),
        &source,
        admission,
    )?;
    (model.graph, model.decoder.state_groups) = artifact.into_parts();
    Ok(ImportedCheckpoint { model, weights })
}
