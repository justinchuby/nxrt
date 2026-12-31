//! Model-independent discovery. A finite tensor interface does not prove
//! incremental input, even for recurrent graphs or symbolic time axes.
use super::classification::{self, ClassificationInterface, Classifier};
use super::{ApplicationIo, ApplicationSession, EngineConfig, PreparedWorkflowPackage, interface};
use crate::transcription::paired::{SpeechContract, SpeechModel};
use anyhow::{Context, Result, bail, ensure};
use nxrt_metadata::transcription::paired;
use nxrt_metadata::{SlotInitializer, WorkflowOutputFamily};
use nxrt_model_io::InspectedPackage;
use serde::Serialize;

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum Interface {
    Application(ApplicationIo),
    Speech(SpeechInterface),
    Classification(ClassificationInterface),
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
    /// None denotes the root program. Every named key is in a separate namespace.
    pub entry: Option<String>,
    pub contract: &'static str,
    pub version: u32,
    pub availability: Availability,
}

pub struct InspectedModel {
    package: InspectedPackage,
    config: EngineConfig,
    descriptors: Vec<Descriptor>,
}

/// A selection owns its inspected source and cannot be applied to another model.
pub struct Selection {
    model: InspectedModel,
    index: usize,
}

impl InspectedModel {
    pub fn inspect(path: &Path, config: EngineConfig) -> Result<Self> {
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
            let availability = if let Some((key, _)) = workflow
                .outputs
                .iter()
                .find(|(_, o)| !matches!(o.family, WorkflowOutputFamily::Materialized))
            {
                Availability::Unavailable {
                    field: format!("outputs.{key}.family"),
                    reason: "a finite call needs materialized outputs, select a publication driver"
                        .into(),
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
                entry: entry.cloned(),
                contract: if program.is_some() {
                    "nxrt.application"
                } else {
                    "nxrt.tensor"
                },
                version: 1,
                availability,
            });
        }
        if metadata.extensions.contains_key(classification::ID) {
            let root = &descriptors[0];
            let result = match &root.availability {
                Availability::NeedsPreparation {
                    io: Interface::Application(io),
                } if root.contract == "nxrt.tensor" => ClassificationInterface::read(metadata, io),
                Availability::Unavailable { reason, .. } => {
                    Err(anyhow::anyhow!("root tensor program unavailable: {reason}"))
                }
                _ => Err(anyhow::anyhow!(
                    "classification v1 requires a root tensor workflow"
                )),
            };
            descriptors.push(Descriptor {
                entry: None,
                contract: classification::ID,
                version: 1,
                availability: match result {
                    Ok(io) => Availability::NeedsPreparation {
                        io: Interface::Classification(io),
                    },
                    Err(error) => Availability::Unavailable {
                        field: format!("extensions.{}", classification::ID),
                        reason: format!("{error:#}"),
                    },
                },
            });
        }
        if metadata.extensions.contains_key(paired::ID) {
            let availability = match SpeechContract::read(metadata) {
                Ok(contract) => {
                    let p = contract.profile;
                    let rate = p.frontend.sampling_rate as usize;
                    Availability::NeedsPreparation {
                        io: Interface::Speech(SpeechInterface {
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
                        }),
                    }
                }
                Err(e) => Availability::Unavailable {
                    field: format!("extensions.{}", paired::ID),
                    reason: format!("{e:#}"),
                },
            };
            descriptors.push(Descriptor {
                entry: None,
                contract: paired::ID,
                version: 1,
                availability,
            });
        }
        Ok(Self {
            package,
            config,
            descriptors,
        })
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
        let defaults = compatible
            .iter()
            .copied()
            .filter(|(_, d)| d.entry.is_none())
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

impl Selection {
    pub fn descriptor(&self) -> &Descriptor {
        &self.model.descriptors[self.index]
    }

    pub fn prepare_speech(self) -> Result<SpeechModel> {
        ensure!(
            self.descriptor().contract == paired::ID,
            "select the paired speech interface before preparing speech"
        );
        let contract = SpeechContract::read(self.model.package.metadata())?;
        let capacity = contract
            .profile
            .required_capacity()
            .try_into()
            .context("speech history needs positive capacity")?;
        let (options, _governor) =
            crate::managed::ManagedLoadOptions::for_host(&self.model.config, capacity)?;
        contract.bind(self.model.package, options)
    }

    pub fn prepare_tensors(self) -> Result<TensorModel> {
        ensure!(
            self.descriptor().contract == "nxrt.tensor",
            "select the finite tensor interface"
        );
        Ok(TensorModel(self.prepare_application()?))
    }

    pub fn prepare_classifier(mut self) -> Result<Classifier> {
        let Availability::NeedsPreparation {
            io: Interface::Classification(io),
        } = self.model.descriptors.remove(self.index).availability
        else {
            bail!("select the classification interface before preparing a classifier")
        };
        Ok(Classifier {
            model: self.model.prepare_tensors(None)?,
            io,
        })
    }

    pub fn prepare_application(self) -> Result<ApplicationSession> {
        ensure!(
            matches!(
                self.descriptor().availability,
                Availability::NeedsPreparation {
                    io: Interface::Application(_)
                }
            ),
            "select a finite application or use prepare_speech for paired audio"
        );
        let entry = self.descriptor().entry.clone();
        let program = self
            .model
            .package
            .metadata()
            .preprocessing
            .as_ref()
            .filter(|_| entry.is_none())
            .and_then(|p| p.application.clone());
        let package = PreparedWorkflowPackage::from_inspection(
            self.model.package,
            entry.as_deref(),
            self.model.config,
        )
        .with_context(|| format!("prepare inspected workflow {entry:?}"))?;
        ApplicationSession::bind(package.into_application_engine()?, program)
    }
}

impl InspectedModel {
    /// Serialize the same bounded descriptors for bindings. Payloads remain
    /// in their native tensors and never pass through the descriptor document.
    pub fn describe_json(&self) -> Result<String> {
        serde_json::to_string(self.descriptors())
            .context("serialize inspected application interfaces")
    }

    pub fn prepare_speech(self) -> Result<SpeechModel> {
        self.resolve(None, Some((paired::ID, 1)))?.prepare_speech()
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
pub struct TensorModel(ApplicationSession);
impl TensorModel {
    fn arguments(&self, inputs: &[(&str, &nxrt_session::Tensor)]) -> Result<super::Inputs> {
        let mut args = super::Inputs::new();
        for &(key, tensor) in inputs {
            ensure!(
                self.0.io().inputs.contains_key(key) && !args.contains_key(key),
                "unknown or duplicate input {key:?}, supply distinct names from {:?}",
                self.0.io().inputs.keys()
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
        let args = self.arguments(inputs)?;
        self.0.validate_args(&args)?;
        let request = super::tensor_request(&self.0.io, args)?;
        let plan = self.0.engine.prepare_pipeline(request)?;
        crate::execution_metrics::uncovered_operation();
        plan.execute_published(limits)
    }

    pub fn run(
        &mut self,
        inputs: &[(&str, &nxrt_session::Tensor)],
        outputs: &[&str],
    ) -> Result<Vec<nxrt_session::Tensor>> {
        ensure!(
            !outputs.is_empty(),
            "select at least one declared tensor output"
        );
        for (i, name) in outputs.iter().enumerate() {
            ensure!(
                self.0.io().outputs.contains_key(*name) && !outputs[..i].contains(name),
                "unknown or duplicate output {name:?}, select distinct names from {:?}",
                self.0.io().outputs.keys()
            );
        }
        let args = self.arguments(inputs)?;
        let mut results = self.0.run(args)?;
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
