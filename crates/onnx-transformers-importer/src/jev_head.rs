use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, SafeTensorsLayout, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::decision::marked_ranges::MarkedRangeDecision,
    nn::{Linear, Softcap},
};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path, sync::Arc};

const ENTRY: &str = "import_jev_decision_head_checkpoint";
const JUDGE: &str = "judge_config.json";
const HEAD: &str = "head.safetensors";
const KINDS: [&str; 3] = ["noul", "choice", "score"];
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("jev").with_explicit_component(ENTRY);

#[derive(Deserialize)]
struct Sidecar {
    hidden_size: usize,
    slots: Slots,
    kinds: Option<Vec<String>>,
    softcap: Option<f32>,
}

#[derive(Deserialize)]
struct Slots {
    num_slots: usize,
    ranges: BTreeMap<String, [i64; 2]>,
}

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    hidden_size: Option<usize>,
    num_verbalizers: Option<usize>,
    offsets: Option<BTreeMap<String, i64>>,
    softcap: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

struct Readout {
    hidden: usize,
    width: usize,
    offsets: [i64; 3],
    softcap: Option<f32>,
    dtype: Option<DataType>,
}

impl Sidecar {
    fn into_readout(self) -> Result<Readout> {
        let count =
            i64::try_from(self.slots.num_slots).context("JEV sidecar slot count exceeds Int64")?;
        ensure!(
            self.kinds.as_deref().is_none_or(|kinds| kinds == KINDS)
                && self.slots.ranges.len() == KINDS.len(),
            "JEV judge_config must describe the original noul, choice, score order and ranges"
        );
        let mut offsets = [0; 3];
        let mut ranges = Vec::new();
        for (i, kind) in KINDS.iter().enumerate() {
            let &[start, end] = self.slots.ranges.get(*kind).with_context(|| {
                format!("JEV sidecar is missing the {kind} range; restore judge_config.json")
            })?;
            ensure!(
                0 <= start && start < end && end <= count,
                "JEV sidecar {kind} range [{start}, {end}) is outside {count} slots; restore the original slot table"
            );
            offsets[i] = start;
            ranges.push([start, end]);
        }
        ranges.sort_unstable();
        ensure!(
            ranges[0][0] == 0
                && ranges[2][1] == count
                && ranges.windows(2).all(|pair| pair[0][1] == pair[1][0]),
            "JEV sidecar slot ranges must partition the projection; restore the original slot table"
        );
        Ok(Readout {
            hidden: self.hidden_size,
            width: self.slots.num_slots,
            offsets,
            softcap: self.softcap,
            // The shipped sidecar declares F32 in its header, independently of the backbone.
            dtype: Some(DataType::Float32),
        })
    }
}

impl Config {
    fn into_readout(self) -> Result<Readout> {
        ensure!(
            self.architectures
                .as_deref()
                .is_none_or(|a| a == ["JevForDecision"]),
            "JEV head requires the original consolidated JevForDecision configuration"
        );
        let mut offsets = [0, 8, 2];
        if let Some(values) = self.offsets {
            ensure!(
                values.len() == KINDS.len(),
                "JEV offsets must contain noul, choice, and score"
            );
            for (i, kind) in KINDS.iter().enumerate() {
                offsets[i] = *values.get(*kind).with_context(|| {
                    format!("JEV offsets missing {kind}; restore the original slot table")
                })?;
            }
        }
        Ok(Readout {
            hidden: self.hidden_size.unwrap_or(4096),
            width: self.num_verbalizers.unwrap_or(24),
            offsets,
            softcap: self.softcap,
            dtype: declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?,
        })
    }
}

pub struct ImportedJevDecisionHead {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub hidden_size: usize,
}

/// Import only the JEV decision readout, including from the original JEV-9B sidecar.
/// Pass batch-one Float32 backbone states, valid 1-based marks, option counts
/// within the configured type ranges, and type IDs in noul/choice/score order.
pub fn import_jev_decision_head_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedJevDecisionHead> {
    ensure!(
        options.context_limit.is_none(),
        "JEV head does not take a text context_limit; set it on the backbone"
    );
    let (readout, source) = if directory
        .join(JUDGE)
        .try_exists()
        .context("inspect JEV judge_config.json")?
    {
        let sidecar: Sidecar =
            serde_json::from_slice(&read_checkpoint_metadata(directory, JUDGE, 1024 * 1024)?)
                .context("read the original JEV judge_config.json")?;
        let readout = sidecar.into_readout()?;
        let source = AdmittedSafeTensors::open(
            directory,
            SafeTensorsLayout::Single(HEAD),
            1,
            admission.clone(),
        )
        .context("admit the original JEV head.safetensors sidecar")?;
        (readout, source)
    } else {
        let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
        ensure!(
            resolver::checkpoint_identity(&bytes)?.model_type == "jev",
            "JEV head requires the original judge_config.json sidecar or consolidated JevForDecision config"
        );
        let cfg: Config =
            serde_json::from_slice(&bytes).context("read consolidated JEV configuration")?;
        (
            cfg.into_readout()?,
            open_checkpoint_weights(directory, admission.clone())?,
        )
    };
    let hidden = readout.hidden;
    let width = readout.width;
    ensure!(
        [hidden, width]
            .into_iter()
            .all(|n| n > 0 && i64::try_from(n).is_ok()),
        "JEV head requires positive Int64 widths, got hidden {hidden}, slots {width}"
    );
    let mut roles = Roles::new(&source, "proj.weight", readout.dtype)?;
    let dtype = roles.dtype;
    let projection = Linear::new(
        roles.take_parameter("proj.weight", &[width, hidden])?,
        Some(roles.take_parameter("proj.bias", &[width])?),
        dtype,
    )?;
    let graph = MarkedRangeDecision {
        projection,
        offsets: readout.offsets,
        softcap: readout.softcap.map(Softcap::new).transpose()?,
        dtype,
    }
    .build(options.graph_limits)
    .context("build the JEV marked-position decision head with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "jev_decision_head",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedJevDecisionHead {
        graph: artifact.into_parts().0,
        weights,
        hidden_size: hidden,
    })
}

pub(crate) const TINY_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("tiny_jev").with_explicit_component("import_tiny_jev_checkpoint");

/// Import Tiny-Jev's scalar readout without executing checkpoint Python.
/// Feed final Float32 hidden states, zero-based cue positions and a boolean
/// option mask. Logits already include temperature. Softmax once per row.
pub fn import_tiny_jev_decision_head_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedJevDecisionHead> {
    ensure!(
        options.context_limit.is_none(),
        "Tiny-Jev head takes no context_limit; set it on the backbone"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = tiny_config(&bytes)?;
    let hidden = cfg.hidden_size;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = tiny_head(&source, &cfg)?
        .build(options.graph_limits)
        .context("build Tiny-Jev scalar decision head")?;
    let (artifact, weights) = bind_component(
        "tiny_jev_decision_head",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedJevDecisionHead {
        graph: artifact.into_parts().0,
        weights,
        hidden_size: hidden,
    })
}

#[derive(Deserialize)]
struct TinyConfig {
    model_type: String,
    architectures: Vec<String>,
    hidden_size: usize,
    temperature: f32,
}

fn tiny_config(bytes: &[u8]) -> Result<TinyConfig> {
    let cfg: TinyConfig = serde_json::from_slice(bytes)
        .context("read Tiny-Jev config.json with hidden_size and temperature")?;
    ensure!(
        cfg.model_type == "tiny_jev" && cfg.architectures == ["TinyJevModel"],
        "Tiny-Jev scalar head requires model_type tiny_jev and architecture TinyJevModel; check config.json"
    );
    let hidden = cfg.hidden_size;
    ensure!(
        hidden > 0 && i64::try_from(hidden).is_ok(),
        "Tiny-Jev hidden_size must be a positive Int64, got {hidden}"
    );
    Ok(cfg)
}
fn tiny_head(
    source: &AdmittedSafeTensors,
    cfg: &TinyConfig,
) -> Result<nxrt_mobius::models::decision::MarkedScalarDecision> {
    let hidden = cfg.hidden_size;
    // The checkpoint's global dtype describes the backbone. The published
    // readout is independently stored in Float32 and normalizes in Float32.
    let mut roles = Roles::new(source, "head.weight", Some(DataType::Float32))?;
    let projection = Linear::new(
        roles.take_parameter("head.weight", &[1, hidden])?,
        Some(roles.take_parameter("head.bias", &[1])?),
        DataType::Float32,
    )?;
    Ok(nxrt_mobius::models::decision::MarkedScalarDecision {
        projection,
        temperature: cfg.temperature,
        epsilon: 1e-5,
    })
}

pub struct ImportedTinyJev {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub max_sequence_length: usize,
    pub cue: String,
    pub opt_token: String,
}

/// Build the complete single-prompt Tiny-Jev graph from original weights.
/// Provide unpadded IDs and zero-based cue positions. No generation loop or
/// external KV state is needed. The returned logits already include temperature.
pub fn import_tiny_jev_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedTinyJev> {
    use nxrt_mobius::models::{decoder::TaskOptions, dense::CausalLMTask};
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = tiny_config(&bytes)?;
    let mut config: serde_json::Value = serde_json::from_slice(&bytes)?;
    let fields = config
        .as_object_mut()
        .context("Tiny-Jev requires a configuration object")?;
    let mut take_string = |name: &str| {
        fields
            .remove(name)
            .and_then(|v| v.as_str().map(str::to_owned))
            .filter(|s| !s.is_empty())
            .with_context(|| format!("Tiny-Jev requires nonempty {name}; restore config.json"))
    };
    let cue = take_string("cue")?;
    let opt_token = take_string("opt_token")?;
    // The wrapper identity was checked above. Only the decoder fields
    // participate in Qwen3 geometry. Never follow remote auto_map entries.
    for field in ["architectures", "temperature", "auto_map"] {
        fields.remove(field);
    }
    ensure!(
        fields.get("tie_word_embeddings").and_then(|v| v.as_bool()) == Some(true),
        "Tiny-Jev expects tied embeddings with no language head; restore config.json"
    );
    let config: crate::config::Config =
        serde_json::from_value(config).context("read the Tiny-Jev Qwen3 backbone")?;
    let profile = crate::registry::built_in("qwen3").context("missing Qwen3 decoder profile")?;
    let geometry = config.geometry(profile)?;
    let dtype = config.declared_dtype()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let head = tiny_head(&source, &cfg)?;
    // Exclude only the validated readout. Preserve strict unused-weight
    // checks for the rest of the checkpoint, including unexpected heads.
    let mut roles = Roles::new(&source, "model.embed_tokens.weight", dtype)?;
    roles.source.remove("head.weight");
    roles.source.remove("head.bias");
    ensure!(
        !roles.source.contains_key(crate::HEAD),
        "Tiny-Jev has no vocabulary projection; remove the unexpected lm_head.weight"
    );
    let definition = crate::definition_with_roles(config, geometry, &source, roles, "model.")?;
    let module = crate::dense_module(definition, options.graph_limits)?;
    let task = TaskOptions {
        context_limit: options.context_limit,
        ..Default::default()
    };
    let max_sequence_length = task.effective_context(module.source_context());
    let graph = CausalLMTask { options: task }
        .build_marked_decision(&module, &head, options.graph_limits)
        .context("build Tiny-Jev decision graph")?;
    let (artifact, weights) = bind_component(
        "tiny_jev",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedTinyJev {
        graph: artifact.into_parts().0,
        weights,
        max_sequence_length,
        cue,
        opt_token,
    })
}
