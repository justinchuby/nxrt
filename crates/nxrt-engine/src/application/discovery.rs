//! Model-independent discovery. A finite tensor interface does not prove
//! incremental input, even for recurrent graphs or symbolic time axes.
use super::classification::{self, ClassificationInterface, Classifier};
use super::embedding::{self, EmbeddingModel};
use super::entailment::{self, EntailmentInterface, EntailmentModel};
use super::foreground::{self, ForegroundInterface, ForegroundModel};
use super::promptable_segmentation::{self, PromptableModel};
use super::seeded_normal::{self, SeededNormalInterface, SeededNormalModel};
use super::semantic_segmentation::{self, SemanticInterface, SemanticModel};
use super::speculation::{self, SpeculativeDecoder};
use super::synthesis::{self, SynthesisInterface, Synthesizer};
use super::text::{self, TextInterface, TextModel};
use super::{ApplicationIo, ApplicationModel, EngineConfig, PreparedWorkflowPackage, interface};
use crate::transcription::acoustic::{self, AcousticInterface, AcousticModel};
use crate::transcription::paired::{SpeechContract, SpeechModel, program as speech};
use crate::transcription::transducer::{self, Profile, Transducer};
use crate::transcription::utterances;
use anyhow::{Context, Result, bail, ensure};
use nxrt_metadata::{SlotInitializer, WorkflowOutputFamily};
use nxrt_metadata::{program::feedback, transcription::paired};
use nxrt_model_io::InspectedPackage;
use serde::Serialize;

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum Interface {
    Application(ApplicationIo),
    Revisions {
        #[serde(flatten)]
        ports: ApplicationIo,
        publication: nxrt_metadata::program::Publication,
        streams: std::collections::BTreeMap<String, nxrt_metadata::program::Output>,
    },
    Registered(serde_json::Value),
    Feedback {
        #[serde(flatten)]
        ports: ApplicationIo,
        feedback: feedback::Feedback,
    },
    Publications {
        #[serde(flatten)]
        ports: ApplicationIo,
        preview: bool,
        families: std::collections::BTreeMap<String, WorkflowOutputFamily>,
        delivery: &'static str,
    },
    Speech(SpeechInterface),
    Utterances(utterances::Binding),
    Tools(nxrt_metadata::program::ToolBinding),
    DecisionSet(Box<nxrt_metadata::program::DecisionSetBinding>),
    Decision(Box<nxrt_metadata::program::text_decision::TextDecision>),
    Embedding(nxrt_metadata::program::embedding::Embedding),
    Entailment(EntailmentInterface),
    Acoustic(AcousticInterface),
    Transducer(Box<Profile>),
    Classification(ClassificationInterface),
    Foreground(ForegroundInterface),
    Video(super::video_caption::VideoInterface),
    Semantic(SemanticInterface),
    Promptable(promptable_segmentation::Interface),
    SeededNormal(SeededNormalInterface),
    Synthesis(SynthesisInterface),
    Text(TextInterface),
    Speculation(Box<speculation::Roles>),
    AcceptedTokens(nxrt_metadata::program::GraphAcceptance),
}

#[derive(Debug, Serialize)]
pub struct SpeechInterface {
    pub decoder: String,
    pub languages: Vec<String>,
    pub modes: Vec<String>,
    pub default_mode: String,
    pub sample_rate: u32,
    pub window_samples: usize,
    pub overlap_samples: usize,
    pub required_capacity: usize,
    pub delivery: &'static str,
    pub timing: &'static str,
}

impl From<paired::Profile> for SpeechInterface {
    fn from(p: paired::Profile) -> Self {
        let rate = p.frontend.sampling_rate as usize;
        SpeechInterface {
            required_capacity: p.required_capacity(),
            decoder: p.decode_program,
            languages: p.languages.into_keys().collect(),
            modes: p.modes.into_keys().collect(),
            default_mode: p.default_mode,
            sample_rate: p.frontend.sampling_rate,
            window_samples: p.frontend.max_audio_clip_s * rate,
            overlap_samples: p.frontend.overlap_chunk_second * rate,
            delivery: "windowed",
            timing: "aligned_units_in_source_samples",
        }
    }
}
use std::path::Path;

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Availability {
    /// The workflow contract fits. Graphs, placement and memory remain unchecked.
    NeedsPreparation {
        io: Interface,
    },
    Unavailable {
        field: String,
        reason: String,
    },
}

#[derive(Debug, Serialize)]
pub struct Descriptor {
    pub execution: super::Execution,
    /// None denotes the root program. Every named key is in a separate namespace.
    pub entry: Option<String>,
    pub contract: &'static str,
    pub version: u32,
    pub availability: Availability,
    /// Keyed by interface name and scoped to this program. Check the entry's
    /// own availability before attempting to use a driver.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub generation: std::collections::BTreeMap<String, super::GenerationView>,
}

enum Source {
    Workflow(Box<InspectedPackage>),
    Program(Box<super::ProgramInspection>),
}
impl Source {
    fn workflow(&self) -> Result<&InspectedPackage> {
        match self {
            Self::Workflow(package) => Ok(package),
            Self::Program(_) => bail!("select a workflow task descriptor"),
        }
    }
    fn into_workflow(self) -> Result<InspectedPackage> {
        match self {
            Self::Workflow(package) => Ok(*package),
            Self::Program(_) => bail!("select a workflow task descriptor"),
        }
    }
}

pub struct InspectedModel {
    package: Source,
    config: EngineConfig,
    descriptors: Vec<Descriptor>,
    adapters: std::collections::BTreeMap<usize, super::registry::Prepare>,
    proofs: Vec<nxrt_metadata::program::Interface>,
}

/// A selection owns its inspected source and cannot be applied to another model.
pub struct Selection {
    model: InspectedModel,
    index: usize,
}

impl InspectedModel {
    /// Validate the default entry and its generation assets for installation.
    /// This consumes the pinned inspection and builds no sessions or kernels.
    pub fn check_text_generation(self) -> Result<()> {
        match self.package {
            Source::Workflow(package) => {
                PreparedWorkflowPackage::from_inspection(*package, None, self.config)?
                    .check_text_generation()
            }
            Source::Program(inspection) => {
                let entry = inspection
                    .declaration()
                    .document()
                    .default
                    .clone()
                    .context("declare a default logits program for text generation")?;
                let descriptor = self
                    .descriptors
                    .iter()
                    .find(|d| d.contract == "nxrt.tensor" && d.entry.as_ref() == Some(&entry))
                    .with_context(|| {
                        format!("missing tensor descriptor for default program {entry:?}")
                    })?;
                if let Availability::Unavailable { field, reason } = &descriptor.availability {
                    bail!("{field}: {reason}");
                }
                ensure!(
                    !descriptor.generation.is_empty(),
                    "declare a generation interface on default program {entry:?}"
                );
                let assembly =
                    ApplicationModel::assemble_program(*inspection, self.config, self.proofs)?;
                super::generation::check_product(&assembly.product, &entry)
            }
        }
    }

    /// Discover paired speech before falling through to a raw frame or generative
    /// model. A declared but unavailable speech contract is an admission error.
    pub fn discover_speech(path: &Path, config: &EngineConfig) -> Result<Option<Selection>> {
        let model = if let Some(inspection) = nxrt_model_io::program::Inspection::discover(
            path,
            Default::default(),
            &config.onnx_load_limits,
        )? {
            Self::from_program(inspection, config.clone())?
        } else {
            let declared = if nxrt_model_io::PipelineAssets::is_archive_path(path) {
                PreparedWorkflowPackage::discover(path, None, config)?.is_some_and(|p| {
                    p.assets()
                        .directory
                        .metadata
                        .as_ref()
                        .is_some_and(|m| m.extensions.contains_key(paired::ID))
                })
            } else {
                nxrt_metadata::parser::load_metadata_from_dir(path)?
                    .is_some_and(|m| m.extensions.contains_key(paired::ID))
            };
            if !declared {
                return Ok(None);
            }
            Self::inspect_workflow(path, config.clone(), nxrt_session::DeviceRequest::Automatic)?
        };
        model.resolve(None, Some((paired::ID, 1))).map(Some)
    }

    pub fn inspect(path: &Path, config: EngineConfig) -> Result<Self> {
        Self::inspect_with(path, config, &super::TensorRegistry::default())
    }

    pub fn inspect_with(
        path: &Path,
        config: EngineConfig,
        registry: &super::TensorRegistry,
    ) -> Result<Self> {
        Self::inspect_for(
            path,
            config,
            registry,
            nxrt_session::DeviceRequest::Automatic,
        )
    }

    /// Resolve a placement request against this managed workflow owner.
    /// An unavailable device never triggers a second preparation attempt.
    pub fn inspect_for(
        path: &Path,
        config: EngineConfig,
        registry: &super::TensorRegistry,
        request: nxrt_session::DeviceRequest,
    ) -> Result<Self> {
        let Some(inspection) = nxrt_model_io::program::Inspection::discover(
            path,
            Default::default(),
            &config.onnx_load_limits,
        )?
        else {
            return Self::inspect_workflow(path, config, request);
        };
        Self::inspect_declaration(inspection, config, registry, request)
    }

    /// Bind an already selected v3 declaration without repeating discovery.
    pub fn from_program(
        inspection: nxrt_model_io::program::Inspection,
        config: EngineConfig,
    ) -> Result<Self> {
        Self::inspect_declaration(
            inspection,
            config,
            &super::TensorRegistry::default(),
            nxrt_session::DeviceRequest::Automatic,
        )
    }

    fn inspect_declaration(
        inspection: nxrt_model_io::program::Inspection,
        config: EngineConfig,
        registry: &super::TensorRegistry,
        request: nxrt_session::DeviceRequest,
    ) -> Result<Self> {
        super::validate_drivers(&config)?;
        let inspection = super::ProgramInspection::new(inspection, &config);
        let doc = inspection.declaration().document();
        let failures = inspection.declaration().host_failures(&inspection.steps)?;
        let unavailable = |view: &nxrt_metadata::program::Interface| {
            view.program
                .iter()
                .chain(view.programs.iter().flat_map(|r| r.values()))
                .find_map(|p| failures.get(p))
        };
        let mut views = super::generation::inspect(doc, &config);
        // Required interface failures reject the entire document in the
        // program resolver, including direct projections.
        let mut blocked = views
            .values()
            .flat_map(|group| group.iter())
            .find_map(|(key, view)| match view {
                super::GenerationView::Unavailable { reason }
                    if doc.interfaces[key].requirement
                        == nxrt_metadata::program::Requirement::Required =>
                {
                    Some((format!("interfaces.{key}"), reason.clone()))
                }
                _ => None,
            });
        for (key, view) in &doc.interfaces {
            if let Some(issue) = unavailable(view) {
                if view.requirement == nxrt_metadata::program::Requirement::Required {
                    blocked.get_or_insert_with(|| (format!("interfaces.{key}"), issue.to_string()));
                }
                if let Some(entry) = &view.program
                    && let Some(driver) = views.get_mut(entry).and_then(|group| group.get_mut(key))
                {
                    *driver = super::GenerationView::Unavailable {
                        reason: issue.to_string(),
                    };
                }
            }
        }
        let entries = doc
            .programs
            .keys()
            .cloned()
            .map(super::TensorEntry::Program)
            .chain(
                doc.interfaces
                    .iter()
                    .filter(|(_, v)| v.contract.is_none())
                    .map(|(key, _)| super::TensorEntry::Projection(key.clone())),
            );
        let mut descriptors = Vec::new();
        for target in entries {
            let revision = match &target {
                super::TensorEntry::Program(key) if super::finite::revising(&doc.programs[key]) => {
                    Some(key)
                }
                _ => None,
            };
            let io = match revision {
                Some(key) => super::finite::revision_io(key, &doc.programs),
                None => super::finite::declared_io(&target, doc),
            };
            let revising = revision.is_some();
            let execution = super::Execution::program(io.as_ref().ok(), &config, request);
            let (issue, entry, contract, field) = match target {
                super::TensorEntry::Program(name) => (
                    failures.get(&name),
                    name,
                    if revising {
                        "nxrt.revisions"
                    } else {
                        "nxrt.tensor"
                    },
                    "programs",
                ),
                super::TensorEntry::Projection(name) => (
                    unavailable(&doc.interfaces[&name]),
                    name,
                    "nxrt.projection",
                    "interfaces",
                ),
            };
            let io = io.and_then(|io| {
                if let Some(issue) = issue {
                    bail!("{issue}")
                }
                Ok(io)
            });
            let availability = match io {
                Ok(ports) if revising => {
                    let program = &doc.programs[&entry];
                    Availability::NeedsPreparation {
                        io: Interface::Revisions {
                            ports,
                            publication: program.publication,
                            streams: program.outputs.clone(),
                        },
                    }
                }
                Ok(io) => Availability::NeedsPreparation {
                    io: Interface::Application(io),
                },
                Err(error) => Availability::Unavailable {
                    field: format!("{field}.{entry}"),
                    reason: format!("{error:#}"),
                },
            };
            let generation = if contract == "nxrt.tensor" {
                views.remove(&entry).unwrap_or_default()
            } else {
                Default::default()
            };
            descriptors.push(Descriptor {
                generation,
                entry: Some(entry),
                contract,
                version: 1,
                execution,
                availability,
            });
        }
        let mut adapters = std::collections::BTreeMap::new();
        for (key, view) in &doc.interfaces {
            let Some(id) = view.contract.as_deref() else {
                continue;
            };
            let (contract, version, inspect) = if id == acoustic::CONTRACT {
                (acoustic::ID, 1, None)
            } else if let Some((name, revision)) = super::finite_driver_id(id) {
                (name, revision, None)
            } else if id == speech::CONTRACT {
                (paired::ID, 1, None)
            } else if id == utterances::CONTRACT {
                (utterances::ID, 1, None)
            } else if id == nxrt_metadata::program::SPECULATION {
                (speculation::ID, 1, None)
            } else if id == feedback::CONTRACT {
                (feedback::ID, 1, None)
            } else if id == transducer::CONTRACT {
                (transducer::ID, 1, None)
            } else if let Some(&(name, revision, inspect)) = registry.entries.get(id) {
                (name, revision, Some(inspect))
            } else {
                use nxrt_metadata::program::resolve::Environment;
                if view.requirement == nxrt_metadata::program::Requirement::Required {
                    let reason = if config.disabled_workflow_drivers.contains(id) {
                        Some(format!("enable application driver {id} in EngineConfig"))
                    } else {
                        crate::pipeline::program::NativeDrivers
                            .driver(id, view, &doc.programs)
                            .err()
                            .map(|error| format!("{id}: {error}"))
                    };
                    if let Some(reason) = reason {
                        blocked.get_or_insert((format!("interfaces.{key}"), reason));
                    }
                }
                continue;
            };
            let io = view
                .program
                .as_ref()
                .map(|entry| {
                    if id == text::CONTRACT
                        && doc.programs.get(entry).is_some_and(super::finite::revising)
                    {
                        return super::finite::revision_io(entry, &doc.programs);
                    }
                    super::finite::declared_io(&super::TensorEntry::Program(entry.clone()), doc)
                })
                .transpose();
            let execution = super::Execution::program(
                io.as_ref().ok().and_then(Option::as_ref),
                &config,
                request,
            );
            let result = io.and_then(|io| {
                if let Some(issue) = unavailable(view) {
                    bail!("{issue}")
                }
                ensure!(
                    !config.disabled_workflow_drivers.contains(id),
                    "enable application driver {id} in EngineConfig"
                );
                if super::finite_driver_id(id).is_some() {
                    return super::finite_interface(id, view, &doc.programs);
                }
                if id == utterances::CONTRACT {
                    ensure!(
                        !config.disabled_workflow_drivers.contains(speech::CONTRACT),
                        "enable application driver {} in EngineConfig",
                        speech::CONTRACT
                    );
                    return utterances::binding(inspection.declaration(), view)
                        .map(Interface::Utterances);
                }
                if id == speech::CONTRACT {
                    let roles = speech::Roles::read(view, &doc.programs)?;
                    roles.slot_root(inspection.declaration())?;
                    return Ok(Interface::Speech(roles.profile.into()));
                }
                if id == nxrt_metadata::program::SPECULATION {
                    if let Some(binding) = inspection.declaration().graph_acceptance(key) {
                        return Ok(Interface::AcceptedTokens(binding.clone()));
                    }
                    return speculation::Roles::read(view, &doc.programs)
                        .map(Box::new)
                        .map(Interface::Speculation);
                }
                if id == feedback::CONTRACT {
                    use nxrt_metadata::program::resolve::Environment;
                    crate::pipeline::program::NativeDrivers.driver(id, view, &doc.programs)?;
                    let roles = view.programs.as_ref().context("missing feedback roles")?;
                    let mut io = super::finite::declared_io(
                        &super::TensorEntry::Program(roles["initial"].clone()),
                        doc,
                    )?;
                    let bindings = feedback::Feedback::decode(view, &doc.programs)?;
                    for (name, binding) in &bindings.bindings {
                        if binding.initial == feedback::Initial::Zeros {
                            io.inputs.remove(name);
                        }
                    }
                    return Ok(Interface::Feedback {
                        ports: io,
                        feedback: bindings,
                    });
                }
                if id == transducer::CONTRACT {
                    return Profile::read(view, &doc.programs)
                        .map(Box::new)
                        .map(Interface::Transducer);
                }
                let io = io.context("bind one public tensor program")?;
                if let Some(inspect) = inspect {
                    let (facts, prepare) =
                        inspect(view.parameters.as_ref().unwrap_or(&Default::default()), &io)?;
                    adapters.insert(descriptors.len(), prepare);
                    Ok(Interface::Registered(facts))
                } else {
                    AcousticInterface::read(view, &doc.programs).map(Interface::Acoustic)
                }
            });
            let availability = match result {
                Ok(io) => Availability::NeedsPreparation { io },
                Err(error) => {
                    let field = format!("interfaces.{key}");
                    let reason = format!("{error:#}");
                    if view.requirement == nxrt_metadata::program::Requirement::Required {
                        blocked.get_or_insert((field.clone(), reason.clone()));
                    }
                    Availability::Unavailable { field, reason }
                }
            };
            descriptors.push(Descriptor {
                generation: Default::default(),
                entry: Some(key.clone()),
                contract,
                version,
                execution,
                availability,
            });
        }
        if let Some((field, reason)) = blocked {
            for descriptor in &mut descriptors {
                descriptor.availability = Availability::Unavailable {
                    field: field.clone(),
                    reason: reason.clone(),
                };
            }
        }
        Ok(Self::finish(
            Source::Program(Box::new(inspection)),
            config,
            descriptors,
            adapters,
        ))
    }

    fn inspect_workflow(
        path: &Path,
        config: EngineConfig,
        request: nxrt_session::DeviceRequest,
    ) -> Result<Self> {
        super::validate_drivers(&config)?;
        let package = InspectedPackage::open(path, &config.onnx_load_limits)
            .with_context(|| format!("inspect workflow package '{}'", path.display()))?;
        let metadata = package.metadata();
        let pipeline = metadata.pipeline.as_ref().context(
            "package has no pipeline.workflow, use a graph session or declare a workflow",
        )?;
        let mut descriptors = Vec::new();
        for entry in std::iter::once(None).chain(pipeline.additional_workflows.keys().map(Some)) {
            let workflow = pipeline
                .selected_workflow(entry.map(String::as_str))
                .map_err(anyhow::Error::msg)?
                .program;
            let program = metadata
                .preprocessing
                .as_ref()
                .filter(|_| entry.is_none())
                .and_then(|p| p.application.as_ref());
            let publications = workflow
                .outputs
                .values()
                .any(|o| !matches!(o.family, WorkflowOutputFamily::Materialized));
            let availability = if publications && program.is_some() {
                Availability::Unavailable {
                    field: "preprocessing.application".into(),
                    reason: "publication delivery requires direct tensor inputs, select an entry without an application transform".into(),
                }
            } else if let Some((group, slot)) =
                workflow.slot_groups.iter().find_map(|(group, g)| {
                    g.binding
                        .slots
                        .iter()
                        .find(|(_, s)| s.initializer == SlotInitializer::Required)
                        .map(|(name, _)| (group, name))
                })
            {
                Availability::Unavailable {
                    field: format!("slot_groups.{group}.binding.slots.{slot}.initializer"),
                    reason: "this entry requires supplied state, use an explicit managed workflow"
                        .into(),
                }
            } else {
                match interface(workflow, program) {
                    Ok(ports) if publications => Availability::NeedsPreparation {
                        io: Interface::Publications {
                            ports,
                            families: workflow
                                .outputs
                                .iter()
                                .map(|(name, o)| (name.clone(), o.family.clone()))
                                .collect(),
                            delivery: "committed_journal",
                            preview: workflow.publication_mode
                                == nxrt_metadata::WorkflowPublicationMode::ProvisionalRevisions,
                        },
                    },
                    Ok(io) => Availability::NeedsPreparation {
                        io: Interface::Application(io),
                    },
                    Err(e) => Availability::Unavailable {
                        field: "application".into(),
                        reason: format!("{e:#}"),
                    },
                }
            };
            descriptors.push(Descriptor {
                generation: Default::default(),
                execution: super::Execution::workflow(workflow, &config, request),
                entry: entry.cloned(),
                contract: if publications {
                    "nxrt.publications"
                } else if program.is_some() {
                    "nxrt.application"
                } else {
                    "nxrt.tensor"
                },
                version: 1,
                availability,
            });
        }
        if metadata.extensions.contains_key(paired::ID) {
            let availability = match SpeechContract::read(metadata) {
                Ok(contract) => Availability::NeedsPreparation {
                    io: Interface::Speech(contract.profile.into()),
                },
                Err(e) => Availability::Unavailable {
                    field: format!("extensions.{}", paired::ID),
                    reason: format!("{e:#}"),
                },
            };
            descriptors.push(Descriptor {
                generation: Default::default(),
                entry: None,
                execution: descriptors[0].execution.clone(),
                contract: paired::ID,
                version: 1,
                availability,
            });
        }
        Ok(Self::finish(
            Source::Workflow(Box::new(package)),
            config,
            descriptors,
            Default::default(),
        ))
    }

    fn finish(
        package: Source,
        config: EngineConfig,
        mut descriptors: Vec<Descriptor>,
        adapters: std::collections::BTreeMap<usize, super::registry::Prepare>,
    ) -> Self {
        for d in &mut descriptors {
            if let (Availability::NeedsPreparation { .. }, Some(reason)) =
                (&d.availability, &d.execution.exclusion)
            {
                d.availability = Availability::Unavailable {
                    field: "execution.device".into(),
                    reason: reason.clone(),
                };
            }
        }
        let proofs = match &package {
            Source::Workflow(_) => vec![],
            Source::Program(inspection) => adapters
                .keys()
                .filter_map(|&index| {
                    let key = descriptors[index].entry.as_ref()?;
                    inspection
                        .declaration()
                        .document()
                        .interfaces
                        .get(key)
                        .cloned()
                })
                .collect(),
        };
        Self {
            package,
            config,
            descriptors,
            adapters,
            proofs,
        }
    }

    pub fn descriptors(&self) -> &[Descriptor] {
        &self.descriptors
    }

    /// Explicit entry keys are exact. Otherwise prefer a compatible root,
    /// then require a unique alternative. A contract includes its revision.
    pub fn resolve(self, entry: Option<&str>, contract: Option<(&str, u32)>) -> Result<Selection> {
        let candidates = self
            .descriptors
            .iter()
            .enumerate()
            .filter(|(_, d)| {
                entry.is_none_or(|e| d.entry.as_deref() == Some(e))
                    && contract.is_none_or(|c| c == (d.contract, d.version))
            })
            .collect::<Vec<_>>();
        ensure!(
            !candidates.is_empty(),
            "no workflow for entry {entry:?} and contract {contract:?}, inspect available entries and versions: {:?}",
            self.descriptors
                .iter()
                .map(|d| (&d.entry, d.contract, d.version))
                .collect::<Vec<_>>()
        );
        let compatible = candidates
            .iter()
            .copied()
            .filter(|(_, d)| matches!(d.availability, Availability::NeedsPreparation { .. }))
            .collect::<Vec<_>>();
        let default = match &self.package {
            Source::Workflow(_) => None,
            Source::Program(inspection) => inspection.declaration().document().default.as_deref(),
        };
        let defaults = compatible
            .iter()
            .copied()
            .filter(|(_, d)| match &self.package {
                Source::Workflow(_) => d.entry.is_none(),
                Source::Program(_) => {
                    matches!(d.contract, "nxrt.tensor" | "nxrt.revisions")
                        && d.entry.as_deref() == default
                }
            })
            .collect::<Vec<_>>();
        let index = match (compatible.as_slice(), defaults.as_slice()) {
            ([], _) => bail!(
                "no compatible workflow: {:?}",
                candidates
                    .iter()
                    .map(|(_, d)| (&d.entry, d.contract, &d.availability))
                    .collect::<Vec<_>>()
            ),
            ([(i, _)], _) | (_, [(i, _)]) => *i,
            _ => bail!(
                "ambiguous workflow, select an explicit entry and contract from {:?}",
                compatible
                    .iter()
                    .map(|(_, d)| (&d.entry, d.contract, d.version))
                    .collect::<Vec<_>>()
            ),
        };
        Ok(Selection { model: self, index })
    }
}

/// A dynamically selected finite tensor interface. It uses the same
/// prepared drivers as the corresponding typed APIs.
pub enum FiniteModel {
    Tensors(TensorModel),
    Registered(Box<dyn super::TensorExecutor>),
    Tools(Box<super::tools::ToolModel>),
    DecisionSet(Box<crate::decision::DecisionSetModel>),
    Decision(Box<crate::decision::DecisionModel>),
    Embedding(Box<EmbeddingModel>),
    Entailment(Box<EntailmentModel>),
    Acoustic(AcousticModel),
    Classification(Classifier),
    Foreground(ForegroundModel),
    Semantic(SemanticModel),
    SeededNormal(SeededNormalModel),
    Synthesis(Synthesizer),
    Text(Box<TextModel>),
}
impl FiniteModel {
    /// Select a direct projection of the prepared program for this call only.
    pub fn run_projection(
        &mut self,
        key: &str,
        inputs: &[(&str, &nxrt_session::Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<nxrt_session::Tensor>> {
        let Self::Tensors(model) = self else {
            bail!("prepare the owning v3 tensor program before selecting a projection")
        };
        model.run_projection(key, inputs, outputs)
    }

    pub fn run(
        &mut self,
        inputs: &[(&str, &nxrt_session::Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<nxrt_session::Tensor>> {
        match self {
            Self::Registered(model) => model.run(inputs, outputs),
            Self::Tensors(model) => model.run(inputs, outputs),
            Self::Tools(model) => model.run(inputs, outputs),
            Self::DecisionSet(model) => model.run(inputs, outputs),
            Self::Decision(model) => model.run(inputs, outputs),
            Self::Embedding(model) => model.run(inputs, outputs),
            Self::Entailment(model) => model.run(inputs, outputs),
            Self::Acoustic(model) => model.run(inputs, outputs),
            Self::Classification(model) => model.run(inputs, outputs),
            Self::Foreground(model) => model.run(inputs, outputs),
            Self::Semantic(model) => model.run(inputs, outputs),
            Self::SeededNormal(model) => model.run(inputs, outputs),
            Self::Text(model) => model.dynamic(inputs, outputs),
            Self::Synthesis(model) => model.run(inputs, outputs),
        }
    }
}

struct FeedbackModel {
    runtime: crate::pipeline::program::ProgramRuntime,
    state: crate::pipeline::program::FeedbackState,
    io: ApplicationIo,
    resources: crate::EngineResources,
}

impl super::TensorExecutor for FeedbackModel {
    fn run(
        &mut self,
        inputs: &[(&str, &nxrt_session::Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<nxrt_session::Tensor>> {
        TensorModel::check_outputs(&self.io, outputs)?;
        let mut feeds = std::collections::BTreeMap::new();
        for &(name, tensor) in inputs {
            ensure!(
                self.io.inputs.contains_key(name) && !feeds.contains_key(name),
                "unknown or duplicate input {name:?}, inspect the feedback interface"
            );
            feeds.insert(name.to_owned(), tensor.try_clone()?);
        }
        self.state.run(
            &mut self.runtime,
            feeds,
            super::finite_budget(&self.resources),
            &|| false,
            |mut result| {
                outputs
                    .iter()
                    .map(|name| {
                        let value = result
                            .values
                            .remove(*name)
                            .with_context(|| format!("missing feedback program output {name}"))?;
                        match std::sync::Arc::try_unwrap(value) {
                            Ok(t) => Ok(t),
                            Err(value) => Ok(value.try_clone()?),
                        }
                    })
                    .collect()
            },
        )
    }
}

impl Selection {
    pub fn prepare_finite(mut self) -> Result<FiniteModel> {
        if let Some(prepare) = self.model.adapters.remove(&self.index) {
            let id = self.descriptor().contract;
            let (assembly, target, _) = self.driver_program()?;
            return prepare(assembly.tensors(target)?)
                .with_context(|| format!("prepare tensor adapter {id}"))
                .map(FiniteModel::Registered);
        }
        match self.descriptor().contract {
            "nxrt.tensor" | "nxrt.projection" => self.prepare_tensors().map(FiniteModel::Tensors),
            super::tools::ID => self.prepare_tools().map(Box::new).map(FiniteModel::Tools),
            crate::decision::ID if self.descriptor().version == 4 => self
                .prepare_decision_set()
                .map(Box::new)
                .map(FiniteModel::DecisionSet),
            crate::decision::ID => self
                .prepare_decision()
                .map(Box::new)
                .map(FiniteModel::Decision),
            embedding::ID => self
                .prepare_embedding()
                .map(Box::new)
                .map(FiniteModel::Embedding),
            entailment::ID => self
                .prepare_entailment()
                .map(Box::new)
                .map(FiniteModel::Entailment),
            speculation::ID => self
                .prepare_accepted_tokens()
                .map(|m| FiniteModel::Registered(Box::new(m))),
            feedback::ID => self.prepare_feedback(),
            acoustic::ID => self.prepare_acoustic().map(FiniteModel::Acoustic),
            classification::ID => self.prepare_classifier().map(FiniteModel::Classification),
            foreground::ID => self.prepare_foreground().map(FiniteModel::Foreground),
            promptable_segmentation::ID => self
                .prepare_promptable_segmentation()
                .map(|model| FiniteModel::Registered(Box::new(model))),
            super::video_caption::ID => self
                .prepare_video_caption()
                .map(|model| FiniteModel::Registered(Box::new(model))),
            semantic_segmentation::ID => self
                .prepare_semantic_segmentation()
                .map(FiniteModel::Semantic),
            seeded_normal::ID => self.prepare_seeded_normal().map(FiniteModel::SeededNormal),
            text::ID => {
                if let Availability::NeedsPreparation {
                    io: Interface::Text(binding),
                } = &self.descriptor().availability
                {
                    ensure!(
                        binding.publication == nxrt_metadata::program::Publication::CommitOnly,
                        "select prepare_text and call_revising with a transactional sink"
                    );
                }
                self.prepare_text().map(Box::new).map(FiniteModel::Text)
            }
            synthesis::ID => self.prepare_synthesis().map(FiniteModel::Synthesis),
            id => bail!("contract {id} needs a different driver, select a finite tensor contract"),
        }
    }

    fn prepare_feedback(self) -> Result<FiniteModel> {
        let key = self
            .descriptor()
            .entry
            .clone()
            .context("select a named feedback interface")?;
        let Source::Program(inspection) = self.model.package else {
            bail!("select a v3 feedback interface")
        };
        let assembly =
            ApplicationModel::assemble_program(*inspection, self.model.config, self.model.proofs)?;
        let doc = assembly
            .product
            .metadata()
            .context("missing checked declaration")?
            .declaration()
            .document();
        let roles = doc.interfaces[&key]
            .programs
            .as_ref()
            .context("bind feedback roles")?;
        let io = super::finite::declared_io(
            &super::TensorEntry::Program(roles["advance"].clone()),
            doc,
        )?;
        let runtime = assembly.steps.prepare(
            &assembly.product,
            &[&roles["initial"], &roles["advance"]],
            &assembly.options.resources,
            &Default::default(),
            Default::default(),
            assembly.options.allocator,
        )?;
        let state = runtime.feedback_state(&key)?;
        Ok(FiniteModel::Registered(Box::new(FeedbackModel {
            runtime,
            state,
            io,
            resources: assembly.resources,
        })))
    }

    pub fn prepare_transducer(mut self) -> Result<Transducer> {
        let Availability::NeedsPreparation {
            io: Interface::Transducer(profile),
        } = self.model.descriptors.remove(self.index).availability
        else {
            bail!("select a streaming transducer contract before preparation")
        };
        let Source::Program(inspection) = self.model.package else {
            bail!("select a v3 transducer interface")
        };
        let assembly =
            ApplicationModel::assemble_program(*inspection, self.model.config, self.model.proofs)?;
        profile.bind(
            &assembly.product,
            |entries| {
                assembly.steps.prepare(
                    &assembly.product,
                    entries,
                    &assembly.options.resources,
                    &Default::default(),
                    Default::default(),
                    assembly.options.allocator,
                )
            },
            assembly.resources,
        )
    }

    pub fn prepare_accepted_tokens(self) -> Result<speculation::AcceptedTokens> {
        ensure!(
            matches!(
                &self.descriptor().availability,
                Availability::NeedsPreparation {
                    io: Interface::AcceptedTokens(_)
                }
            ),
            "select graph acceptance, use prepare_speculation for split program roles"
        );
        let key = self
            .descriptor()
            .entry
            .clone()
            .context("select a graph acceptance interface")?;
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::AcceptedTokens(binding),
        } = availability
        else {
            bail!("expected a graph acceptance binding")
        };
        speculation::AcceptedTokens::new(assembly.tensors(target)?, binding, &key)
    }

    pub fn prepare_speculation(mut self) -> Result<SpeculativeDecoder> {
        let descriptor = self.model.descriptors.remove(self.index);
        let Availability::NeedsPreparation {
            io: Interface::Speculation(roles),
        } = descriptor.availability
        else {
            bail!("select a speculative decoding interface")
        };
        let Source::Program(inspection) = self.model.package else {
            bail!("select v3 programs")
        };
        let assembly =
            ApplicationModel::assemble_program(*inspection, self.model.config, self.model.proofs)?;
        roles.bind(
            assembly,
            &descriptor
                .entry
                .context("select a named speculation interface")?,
        )
    }

    /// Resolve an unambiguous buffered encoding on this text program.
    /// Explicit selection by name remains available when several views match.
    pub fn buffered_audio_interface(&self, format: crate::AudioOutputFormat) -> Result<String> {
        self.find_buffered_audio(format)?.with_context(|| {
            format!("declare a buffered {format:?} interface on the selected program")
        })
    }

    /// Missing formats may be omitted from a serving profile. Ambiguity is an error.
    pub fn find_buffered_audio(&self, format: crate::AudioOutputFormat) -> Result<Option<String>> {
        self.find_audio(format, nxrt_metadata::MediaDelivery::Buffered)
    }

    /// Select delivery and encoding independently on the same program.
    pub fn find_audio(
        &self,
        format: crate::AudioOutputFormat,
        delivery: nxrt_metadata::MediaDelivery,
    ) -> Result<Option<String>> {
        use nxrt_metadata::program::audio::CONTRACT;
        let descriptor = self.descriptor();
        ensure!(
            matches!(
                &descriptor.availability,
                Availability::NeedsPreparation {
                    io: Interface::Text(_)
                }
            ),
            "select an available text assembly interface"
        );
        ensure!(
            !self
                .model
                .config
                .disabled_workflow_drivers
                .contains(CONTRACT),
            "enable application driver {CONTRACT} in EngineConfig"
        );
        let Source::Program(inspection) = &self.model.package else {
            bail!("select a v3 program interface")
        };
        let checked = inspection.declaration();
        let views = &checked.document().interfaces;
        let key = descriptor
            .entry
            .as_ref()
            .context("select a named text interface")?;
        let program = views[key]
            .program
            .as_deref()
            .context("bind text assembly to one program")?;
        let mut candidates = Vec::new();
        for (name, view) in views {
            if view.program.as_deref() != Some(program)
                || view.contract.as_deref() != Some(CONTRACT)
            {
                continue;
            }
            let audio = crate::pipeline::ProgramAudio::bind(checked, name)?;
            if audio.format().delivery == delivery && audio.output_format() == format {
                candidates.push(name);
            }
        }
        match candidates.as_slice() {
            [name] => Ok(Some((*name).clone())),
            [] => Ok(None),
            _ => bail!(
                "programs.{program}: select one {delivery:?} {format:?} interface by name from {candidates:?}"
            ),
        }
    }

    pub fn prepare_text(self) -> Result<TextModel> {
        let (binding, assembly, target) = self.text_parts()?;
        TextModel::new(binding, assembly, target)
    }

    pub fn text_worker_factory(self) -> Result<text::TextWorkerFactory> {
        let (binding, assembly, target) = self.text_parts()?;
        text::TextWorkerFactory::new(binding, assembly, target)
    }

    fn text_parts(self) -> Result<(TextInterface, super::ProgramAssembly, super::TensorEntry)> {
        ensure!(
            self.descriptor().contract == text::ID,
            "select a text assembly interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Text(binding),
        } = availability
        else {
            bail!("select an available text assembly interface")
        };
        Ok((binding, assembly, target))
    }

    pub fn prepare_tools(self) -> Result<super::tools::ToolModel> {
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Tools(binding),
        } = availability
        else {
            bail!("select a supported chat tools interface")
        };
        let super::TensorEntry::Program(key) = &target else {
            bail!("select a token program")
        };
        let program = &assembly
            .product
            .metadata()
            .context("missing tool declaration")?
            .declaration()
            .document()
            .programs[key];
        let dtype = program.inputs[&binding.prompt].dtype;
        let tokenizer = nxrt_model_io::program::tool_tokenizer(&assembly.product, &binding)?;
        super::tools::ToolModel::bind(binding, dtype, tokenizer, assembly.tensors(target)?)
    }

    pub fn prepare_decision_set(self) -> Result<crate::decision::DecisionSetModel> {
        ensure!(
            self.descriptor().contract == crate::decision::ID && self.descriptor().version == 4,
            "select a decision set interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::DecisionSet(binding),
        } = availability
        else {
            bail!("select a supported decision set")
        };
        let super::TensorEntry::Program(key) = &target else {
            bail!("select a decision program")
        };
        let program = &assembly
            .product
            .metadata()
            .context("missing decision declaration")?
            .declaration()
            .document()
            .programs[key];
        let contract = nxrt_metadata::decision::DecisionContract::set_program(&binding, program)?;
        let tokenizer =
            nxrt_model_io::program::decision_set_tokenizer(&assembly.product, &binding)?;
        let model = assembly.tensors(target)?;
        let super::Backend::Program(owner) = &model.0.backend else {
            bail!("select a decision program")
        };
        Ok(crate::decision::DecisionSetModel::bind(
            contract,
            binding.tokens,
            tokenizer,
            owner.resources.clone(),
            model,
        ))
    }

    pub fn prepare_decision(self) -> Result<crate::decision::DecisionModel> {
        ensure!(
            self.descriptor().contract == crate::decision::ID && self.descriptor().version == 1,
            "select the text decision interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Decision(io),
        } = availability
        else {
            bail!("select a supported text decision interface")
        };
        let tokenizer = nxrt_model_io::program::decision_tokenizer(&assembly.product, &io)?;
        crate::decision::DecisionModel::bind(*io, tokenizer, assembly.tensors(target)?)
    }

    pub fn prepare_embedding(self) -> Result<EmbeddingModel> {
        ensure!(
            self.descriptor().contract == embedding::ID,
            "select the embedding interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Embedding(io),
        } = availability
        else {
            bail!("select a supported embedding interface")
        };
        let tokenizer = nxrt_model_io::program::embedding_tokenizer(&assembly.product, &io)?;
        EmbeddingModel::bind(io, tokenizer, || assembly.tensors(target))
    }

    pub fn prepare_entailment(self) -> Result<EntailmentModel> {
        ensure!(
            self.descriptor().contract == entailment::ID,
            "select the entailment interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Entailment(io),
        } = availability
        else {
            bail!("select an entailment interface before preparing text pairs")
        };
        let bytes = assembly
            .product
            .assets()
            .get(&io.tokenizer)
            .with_context(|| format!("include pair tokenizer {:?}", io.tokenizer))?
            .clone();
        let text =
            std::str::from_utf8(bytes.as_slice()).context("encode the pair tokenizer as UTF-8")?;
        io.bind(text, || assembly.tensors(target))
    }

    fn driver_program(
        mut self,
    ) -> Result<(super::ProgramAssembly, super::TensorEntry, Availability)> {
        let key = self
            .descriptor()
            .entry
            .clone()
            .context("select a named interface")?;
        let Source::Program(inspection) = self.model.package else {
            bail!("select a v3 program interface")
        };
        let entry = inspection.declaration().document().interfaces[&key]
            .program
            .clone()
            .context("select an interface on one public program")?;
        let assembly =
            ApplicationModel::assemble_program(*inspection, self.model.config, self.model.proofs)?;
        assembly
            .product
            .metadata()
            .context("missing checked declaration")?
            .interfaces()[&key]
            .as_ref()
            .map_err(Clone::clone)?;
        Ok((
            assembly,
            super::TensorEntry::Program(entry),
            self.model.descriptors.swap_remove(self.index).availability,
        ))
    }

    pub fn prepare_acoustic(self) -> Result<AcousticModel> {
        ensure!(
            self.descriptor().contract == acoustic::ID,
            "select the PCM transcription interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Acoustic(io),
        } = availability
        else {
            bail!(
                "select an available PCM transcription interface before preparing an acoustic model"
            )
        };
        let bytes = assembly
            .product
            .assets()
            .get(&io.tokens)
            .with_context(|| format!("include acoustic vocabulary {:?}", io.tokens))?
            .clone();
        let text = std::str::from_utf8(bytes.as_slice())
            .context("encode the acoustic vocabulary as UTF-8")?;
        io.bind(text, || assembly.tensors(target))
    }

    pub fn prepare_synthesis(self) -> Result<Synthesizer> {
        ensure!(
            self.descriptor().contract == synthesis::ID,
            "select the synthesis interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Synthesis(io),
        } = availability
        else {
            bail!("select character synthesis before preparing speech output")
        };
        let bytes = assembly
            .product
            .assets()
            .get(&io.vocabulary)
            .with_context(|| format!("include synthesis vocabulary {:?}", io.vocabulary))?
            .clone();
        let text = std::str::from_utf8(bytes.as_slice())
            .context("encode the synthesis vocabulary as UTF-8")?;
        let table: std::collections::BTreeMap<char, i64> =
            serde_json::from_str(text).context("expected a JSON map of characters to token IDs")?;
        ensure!(
            io.alphabet
                .chars()
                .chain((!io.separators.is_empty()).then_some(' '))
                .all(|c| table.get(&c).is_some_and(|&id| id >= 0)),
            "incomplete synthesis vocabulary, supply nonnegative IDs for the alphabet and separator space"
        );
        Ok(Synthesizer {
            model: assembly.tensors(target)?,
            io,
            table,
        })
    }

    pub fn prepare_foreground(self) -> Result<ForegroundModel> {
        ensure!(
            self.descriptor().contract == foreground::ID,
            "select the foreground interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Foreground(io),
        } = availability
        else {
            bail!("select the foreground interface before preparing a segmentation model")
        };
        Ok(ForegroundModel {
            model: assembly.tensors(target)?,
            io,
        })
    }

    pub fn prepare_promptable_segmentation(mut self) -> Result<PromptableModel> {
        let descriptor = self.model.descriptors.swap_remove(self.index);
        let Availability::NeedsPreparation {
            io: Interface::Promptable(binding),
        } = descriptor.availability
        else {
            bail!("select a promptable segmentation interface")
        };
        let Source::Program(inspection) = self.model.package else {
            bail!("select v3 programs for interactive segmentation")
        };
        let assembly =
            ApplicationModel::assemble_program(*inspection, self.model.config, self.model.proofs)?;
        binding.bind(
            assembly,
            &descriptor
                .entry
                .context("select a named promptable segmentation interface")?,
        )
    }

    pub fn prepare_video_caption(self) -> Result<super::video_caption::VideoModel> {
        ensure!(
            self.descriptor().contract == super::video_caption::ID,
            "select the video caption interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Video(io),
        } = availability
        else {
            bail!("select a video caption interface")
        };
        Ok(super::video_caption::VideoModel::new(
            assembly.tensors(target)?,
            io,
        ))
    }

    pub fn prepare_semantic_segmentation(self) -> Result<SemanticModel> {
        ensure!(
            self.descriptor().contract == semantic_segmentation::ID,
            "select the semantic segmentation interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Semantic(io),
        } = availability
        else {
            bail!(
                "select the semantic segmentation interface before preparing a segmentation model"
            )
        };
        Ok(SemanticModel {
            model: assembly.tensors(target)?,
            io,
        })
    }

    pub fn prepare_seeded_normal(self) -> Result<SeededNormalModel> {
        ensure!(
            self.descriptor().contract == seeded_normal::ID,
            "select the seeded_normal interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::SeededNormal(io),
        } = availability
        else {
            bail!("select the seeded_normal interface before preparing a sampler")
        };
        Ok(SeededNormalModel {
            model: assembly.tensors(target)?,
            io,
        })
    }

    pub fn descriptor(&self) -> &Descriptor {
        &self.model.descriptors[self.index]
    }

    pub fn prepare_speech(self) -> Result<SpeechModel> {
        self.prepare_speech_with_resources().map(|(model, _)| model)
    }

    /// Keep the same resource authority for callers budgeting audio input.
    pub fn prepare_speech_with_resources(
        self,
    ) -> Result<(SpeechModel, std::sync::Arc<crate::EngineResources>)> {
        ensure!(
            self.descriptor().contract == paired::ID,
            "select the paired speech interface before preparing speech"
        );
        let key = self.descriptor().entry.clone();
        if let Source::Program(inspection) = self.model.package {
            let key = key.context("select a paired speech interface")?;
            let assembly = ApplicationModel::assemble_program(
                *inspection,
                self.model.config,
                self.model.proofs,
            )?;
            return SpeechModel::bind_product(
                &assembly.product,
                &key,
                assembly.steps,
                assembly.options,
                assembly.resources,
            );
        }
        let contract = SpeechContract::read(self.model.package.workflow()?.metadata())?;
        let capacity = contract
            .profile
            .required_capacity()
            .try_into()
            .context("speech history needs positive capacity")?;
        let (options, governor) =
            crate::managed::ManagedLoadOptions::for_host(&self.model.config, capacity)?;
        let model = contract.bind(self.model.package.into_workflow()?, options)?;
        Ok((model, std::sync::Arc::new(governor)))
    }

    pub fn prepare_tensors(self) -> Result<TensorModel> {
        ensure!(
            matches!(
                self.descriptor().contract,
                "nxrt.tensor" | "nxrt.projection"
            ),
            "select the finite tensor interface"
        );
        Ok(TensorModel(self.prepare_application()?))
    }

    pub fn prepare_classifier(self) -> Result<Classifier> {
        ensure!(
            self.descriptor().contract == classification::ID,
            "select the classification interface"
        );
        let (assembly, target, availability) = self.driver_program()?;
        let Availability::NeedsPreparation {
            io: Interface::Classification(io),
        } = availability
        else {
            bail!("select the classification interface before preparing a classifier")
        };
        let labels =
            io.labels()
                .map(|l| {
                    let bytes =
                        assembly.product.assets().get(&l.path).with_context(|| {
                            format!("include classification labels {:?}", l.path)
                        })?;
                    l.parse(
                        std::str::from_utf8(bytes.as_slice())
                            .context("encode classification labels as UTF-8")?,
                        io.classes,
                    )
                })
                .transpose()?;
        Ok(Classifier {
            labels,
            model: assembly.tensors(target)?,
            io,
        })
    }

    pub fn prepare_application(self) -> Result<ApplicationModel> {
        ensure!(
            matches!(
                self.descriptor().availability,
                Availability::NeedsPreparation {
                    io: Interface::Application(_) | Interface::Revisions { .. }
                }
            ),
            "select an application or revision program, or use prepare_speech for paired audio"
        );
        self.bind_application()
    }

    /// Only authored provisional revision workflows support live preview.
    pub fn prepare_preview(self) -> Result<PreviewModel> {
        ensure!(
            matches!(
                self.descriptor().availability,
                Availability::NeedsPreparation {
                    io: Interface::Publications { preview: true, .. }
                }
            ),
            "live preview requires provisional_revisions, use committed journal delivery for commit_only"
        );
        Ok(PreviewModel(TensorModel(self.bind_application()?)))
    }

    pub fn prepare_publications(self) -> Result<PublicationModel> {
        ensure!(
            matches!(
                self.descriptor().availability,
                Availability::NeedsPreparation {
                    io: Interface::Publications { .. }
                }
            ),
            "select an nxrt.publications entry with direct tensor inputs"
        );
        Ok(PublicationModel(TensorModel(self.bind_application()?)))
    }

    fn bind_application(self) -> Result<ApplicationModel> {
        let journal = matches!(
            self.descriptor().availability,
            Availability::NeedsPreparation {
                io: Interface::Publications { .. }
            }
        );
        let entry = self.descriptor().entry.clone();
        let contract = self.descriptor().contract;
        let source = match self.model.package {
            Source::Program(inspection) => {
                let key = entry.context("select a named v3 entry")?;
                let target = match contract {
                    "nxrt.tensor" | "nxrt.revisions" => super::TensorEntry::Program(key),
                    "nxrt.projection" => super::TensorEntry::Projection(key),
                    _ => bail!("select a tensor program or direct projection"),
                };
                let assembly = ApplicationModel::assemble_program(
                    *inspection,
                    self.model.config,
                    self.model.proofs,
                )?;
                return Ok(assembly.tensors(target)?.0);
            }
            Source::Workflow(package) => package,
        };
        let program = source
            .metadata()
            .preprocessing
            .as_ref()
            .filter(|_| entry.is_none())
            .and_then(|p| p.application.clone());
        let package =
            PreparedWorkflowPackage::from_inspection(*source, entry.as_deref(), self.model.config)
                .with_context(|| format!("prepare inspected workflow {entry:?}"))?;
        ApplicationModel::bind(
            if journal {
                package.into_journal_engine()?
            } else {
                package.into_application_engine()?
            },
            program,
        )
    }
}

impl InspectedModel {
    /// Serialize the same bounded descriptors for bindings. Payloads remain
    /// in their native tensors and never pass through the descriptor document.
    pub fn describe_json(&self) -> Result<String> {
        serde_json::to_string(self.descriptors())
            .context("serialize inspected application interfaces")
    }

    pub fn prepare_accepted_tokens(self) -> Result<speculation::AcceptedTokens> {
        self.resolve(None, Some((speculation::ID, 1)))?
            .prepare_accepted_tokens()
    }

    pub fn prepare_speculation(self) -> Result<SpeculativeDecoder> {
        self.resolve(None, Some((speculation::ID, 1)))?
            .prepare_speculation()
    }

    pub fn prepare_speech(self) -> Result<SpeechModel> {
        self.resolve(None, Some((paired::ID, 1)))?.prepare_speech()
    }

    pub fn prepare_transducer(self) -> Result<Transducer> {
        self.resolve(None, Some((transducer::ID, 1)))?
            .prepare_transducer()
    }

    pub fn prepare_text(self) -> Result<TextModel> {
        self.resolve(None, Some((text::ID, 1)))?.prepare_text()
    }

    pub fn prepare_tools(self) -> Result<super::tools::ToolModel> {
        self.resolve(None, Some((super::tools::ID, 1)))?
            .prepare_tools()
    }

    pub fn prepare_decision_set(self) -> Result<crate::decision::DecisionSetModel> {
        self.resolve(None, Some((crate::decision::ID, 4)))?
            .prepare_decision_set()
    }
    pub fn prepare_decision(self) -> Result<crate::decision::DecisionModel> {
        self.resolve(None, Some((crate::decision::ID, 1)))?
            .prepare_decision()
    }

    pub fn prepare_embedding(self) -> Result<EmbeddingModel> {
        self.resolve(None, Some((embedding::ID, 1)))?
            .prepare_embedding()
    }

    pub fn prepare_entailment(self) -> Result<EntailmentModel> {
        self.resolve(None, Some((entailment::ID, 1)))?
            .prepare_entailment()
    }

    pub fn prepare_acoustic(self) -> Result<AcousticModel> {
        self.resolve(None, Some((acoustic::ID, 1)))?
            .prepare_acoustic()
    }

    pub fn prepare_synthesis(self) -> Result<Synthesizer> {
        self.resolve(None, Some((synthesis::ID, 1)))?
            .prepare_synthesis()
    }

    pub fn prepare_foreground(self) -> Result<ForegroundModel> {
        self.resolve(None, Some((foreground::ID, 1)))?
            .prepare_foreground()
    }

    pub fn prepare_promptable_segmentation(self) -> Result<PromptableModel> {
        self.resolve(None, Some((promptable_segmentation::ID, 1)))?
            .prepare_promptable_segmentation()
    }

    pub fn prepare_semantic_segmentation(self) -> Result<SemanticModel> {
        self.resolve(None, Some((semantic_segmentation::ID, 1)))?
            .prepare_semantic_segmentation()
    }

    pub fn prepare_seeded_normal(self) -> Result<SeededNormalModel> {
        self.resolve(None, Some((seeded_normal::ID, 1)))?
            .prepare_seeded_normal()
    }

    pub fn prepare_classifier(self) -> Result<Classifier> {
        self.resolve(None, Some((classification::ID, 1)))?
            .prepare_classifier()
    }

    /// Resolve only the finite tensor contract. Transform-specific fields and
    /// streaming inputs require their own driver.
    pub fn prepare_tensors(self, entry: Option<&str>) -> Result<TensorModel> {
        self.resolve(entry, Some(("nxrt.tensor", 1)))?
            .prepare_tensors()
    }
}

/// Proven finite tensor interface. Independent calls have fresh private state.
pub struct TensorModel(pub(crate) ApplicationModel);
impl TensorModel {
    pub(crate) fn call_host(
        &mut self,
        values: Vec<(String, nxrt_model_io::Value)>,
        control: &crate::GenerationControl,
    ) -> Result<crate::pipeline::PipelineTensors> {
        let super::Backend::Program(owner) = &self.0.backend else {
            bail!("select a tensor program")
        };
        let super::PublicPlan::Tensor { entry, .. } = &owner.plan else {
            bail!("select a tensor program")
        };
        let entry = entry.clone();
        let allocator = owner.runtime.allocator();
        let budget = owner.finite_budget();
        let feeds = values
            .into_iter()
            .map(|(key, value)| {
                let tensor =
                    crate::pipeline::value_to_native_tensor("program", &key, &value, &allocator)?;
                Ok((key, tensor))
            })
            .collect::<Result<_>>()?;
        self.0
            .call(&entry, feeds, budget, &|| control.cancellation_requested())?
            .values
            .into_iter()
            .map(|(key, value)| {
                let tensor = match std::sync::Arc::try_unwrap(value) {
                    Ok(v) => v,
                    Err(v) => v.try_clone()?,
                };
                let value = crate::pipeline::native_tensor_to_value("program", &key, tensor)?;
                Ok((key, value))
            })
            .collect()
    }

    fn arguments(
        io: &ApplicationIo,
        inputs: &[(&str, &nxrt_session::Tensor)],
    ) -> Result<super::Inputs> {
        let mut args = super::Inputs::new();
        for &(key, tensor) in inputs {
            ensure!(
                io.inputs.contains_key(key) && !args.contains_key(key),
                "unknown or duplicate input {key:?}, supply distinct names from {:?}",
                io.inputs.keys()
            );
            args.insert(key.to_owned(), super::Argument::Tensor(tensor.try_clone()?));
        }
        Ok(args)
    }

    /// Execute once and deliver the ordered journal with the finite results.
    /// Limits cover all emitted records (including automatic finalization)
    /// and their cumulative logical host tensor bytes, separately from the
    /// reduced view. Exceeding either bound aborts before transaction commit.
    pub fn run_published(
        &mut self,
        inputs: &[(&str, &nxrt_session::Tensor)],
        limits: super::transport::Limits,
    ) -> Result<(
        crate::pipeline::PipelineOutputs,
        crate::pipeline::PublicationReceiver,
    )> {
        self.publication_plan(inputs)?.execute_published(limits)
    }

    pub(super) fn publication_plan(
        &mut self,
        inputs: &[(&str, &nxrt_session::Tensor)],
    ) -> Result<crate::pipeline::WorkflowExecutionPlan<'_>> {
        let args = Self::arguments(self.0.io(), inputs)?;
        let super::Backend::Workflow { engine, io, .. } = &mut self.0.backend else {
            bail!("forecast results are finite, use ApplicationModel::run");
        };
        super::validate_args(io, &args)?;
        let request = super::tensor_request(io, args)?;
        let plan = engine.prepare_pipeline(request)?;
        crate::execution_metrics::uncovered_operation();
        Ok(plan)
    }

    pub(super) fn validate_outputs(&self, outputs: &[&str]) -> Result<()> {
        Self::check_outputs(self.0.io(), outputs)
    }

    fn check_outputs(io: &ApplicationIo, outputs: &[&str]) -> Result<()> {
        ensure!(
            !outputs.is_empty(),
            "select at least one declared tensor output"
        );
        for (i, name) in outputs.iter().enumerate() {
            ensure!(
                io.outputs.contains_key(*name) && !outputs[..i].contains(name),
                "unknown or duplicate output {name:?}, select distinct names from {:?}",
                io.outputs.keys()
            );
        }
        Ok(())
    }

    pub fn run(
        &mut self,
        inputs: &[(&str, &nxrt_session::Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<nxrt_session::Tensor>> {
        self.validate_outputs(outputs)?;
        let args = Self::arguments(self.0.io(), inputs)?;
        Self::collect(self.0.run(args)?, outputs)
    }

    /// Reuse the owning program's sessions with the projected public names.
    pub fn run_projection(
        &mut self,
        key: &str,
        inputs: &[(&str, &nxrt_session::Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<nxrt_session::Tensor>> {
        let super::Backend::Program(owner) = &mut self.0.backend else {
            bail!("select a v3 tensor program before calling a direct projection")
        };
        let target = super::TensorEntry::Projection(key.into());
        owner.authorize(&target)?;
        let io = super::finite::describe(&target, &owner.runtime)?;
        Self::check_outputs(&io, outputs)?;
        let args = Self::arguments(&io, inputs)?;
        let budget = owner.finite_budget();
        let results = super::finite::run(&mut owner.runtime, &target, &io, args, budget)?;
        Self::collect(results, outputs)
    }

    fn collect(mut results: super::Fields, outputs: &[&str]) -> Result<Vec<nxrt_session::Tensor>> {
        outputs
            .iter()
            .map(|&key| {
                results.remove(key).with_context(|| {
                    format!("workflow omitted requested tensor {key:?}, check its emit conditions")
                })
            })
            .collect()
    }
}

/// One independent transaction per call. Only expose the journal after commit.
/// Event occurrences and revisions have no implicit finite tensor fold.
pub struct PublicationModel(TensorModel);
/// A live revision workflow with an authoritative terminal decision.
pub struct PreviewModel(pub(super) TensorModel);
impl PublicationModel {
    pub fn run(
        &mut self,
        inputs: &[(&str, &nxrt_session::Tensor)],
        limits: super::transport::Limits,
    ) -> Result<crate::pipeline::PipelineOutputs> {
        self.0
            .run_published(inputs, limits)
            .map(|(outputs, _)| outputs)
    }
}

impl SpeechModel {
    /// Bind the same speech roles as an inspected archive. The caller admits
    /// the original immutable weight mappings when importing the product.
    pub fn from_product(
        product: &nxrt_model_io::program::Product,
        key: &str,
        config: EngineConfig,
    ) -> Result<Self> {
        super::validate_drivers(&config)?;
        let (options, resources) =
            crate::managed::ManagedLoadOptions::for_host(&config, std::num::NonZeroUsize::MIN)?;
        let checked = product
            .metadata()
            .context("bind a checked speech product")?
            .declaration();
        let steps = config
            .workflow_steps
            .resolve(checked)
            .configure(config.disabled_workflow_drivers)
            .placed(config.host_placement, &options.scope);
        Self::bind_product(product, key, steps, options, resources).map(|(model, _)| model)
    }

    fn bind_product(
        product: &nxrt_model_io::program::Product,
        key: &str,
        steps: crate::pipeline::program::StepBindings,
        options: crate::managed::ManagedLoadOptions,
        resources: crate::EngineResources,
    ) -> Result<(Self, std::sync::Arc<crate::EngineResources>)> {
        let metadata = product.metadata().context("missing speech declaration")?;
        let refreshed = steps.refresh(metadata)?;
        let resolved = refreshed.as_ref().unwrap_or(metadata);
        resolved
            .interfaces()
            .get(key)
            .with_context(|| format!("select a declared speech interface, missing {key:?}"))?
            .as_ref()
            .map_err(Clone::clone)?;
        let doc = resolved.declaration().document();
        let roles = speech::Roles::read(&doc.interfaces[key], &doc.programs)?;
        let resources = std::sync::Arc::new(resources);
        let model = roles.bind(
            product,
            |entries, owners| {
                steps.prepare(
                    product,
                    entries,
                    &options.resources,
                    owners,
                    Default::default(),
                    options.allocator,
                )
            },
            resources.clone(),
        )?;
        Ok((model, resources))
    }
}

#[test]
fn graphless_tensor_program_runs_from_inspection() -> Result<()> {
    let root = tempfile::tempdir()?;
    std::fs::write(
        root.path().join("inference_metadata.json"),
        r#"{"schema_version":"v3","programs":{"echo":{
            "inputs":{"x":{"dtype":"int64","shape":[1]}},
            "outputs":{"y":{"dtype":"int64","shape":[1]}},
            "body":[{"emit":{"output":"y","value":"x"}}]
        }}}"#,
    )?;
    let inspect = || InspectedModel::inspect(root.path(), Default::default());
    assert!(inspect()?.prepare_tensors(Some("unknown")).is_err());
    let mut model = inspect()?.prepare_tensors(Some("echo"))?;
    for value in [i64::MIN, i64::MAX] {
        let input = nxrt_session::Tensor::from_i64(&[1], &[value])?;
        let output = model.run(&[("x", &input)], &["y"])?;
        assert_eq!(output[0].try_as_host_bytes()?, input.try_as_host_bytes()?);
    }
    Ok(())
}
