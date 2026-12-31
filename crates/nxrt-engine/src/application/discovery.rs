//! Model-independent discovery. A finite tensor interface does not prove
//! incremental input, even for recurrent graphs or symbolic time axes.
use super::{ApplicationIo, ApplicationSession, EngineConfig, PreparedWorkflowPackage, interface};
use anyhow::{Context, Result, bail, ensure};
use nxrt_metadata::{SlotInitializer, WorkflowOutputFamily};
use nxrt_model_io::InspectedPackage;
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Availability {
    /// The workflow contract fits. Graphs, placement and memory remain unchecked.
    NeedsPreparation {
        io: ApplicationIo,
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
                    Ok(io) => Availability::NeedsPreparation { io },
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
        let index = match compatible.as_slice() {
            [] => bail!(
                "no compatible workflow: {:?}",
                candidates
                    .iter()
                    .map(|(_, d)| (&d.entry, &d.availability))
                    .collect::<Vec<_>>()
            ),
            [(i, _)] => *i,
            many => many
                .iter()
                .find(|(_, d)| d.entry.is_none())
                .map(|(i, _)| *i)
                .with_context(|| {
                    format!(
                        "ambiguous workflow, select an explicit entry from {:?}",
                        many.iter().map(|(_, d)| &d.entry).collect::<Vec<_>>()
                    )
                })?,
        };
        Ok(Selection { model: self, index })
    }
}

impl Selection {
    pub fn descriptor(&self) -> &Descriptor {
        &self.model.descriptors[self.index]
    }

    pub fn prepare(self) -> Result<ApplicationSession> {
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

    /// Resolve only the finite tensor contract. Transform-specific fields and
    /// streaming inputs require their own driver.
    pub fn prepare_tensors(self, entry: Option<&str>) -> Result<TensorModel> {
        Ok(TensorModel(
            self.resolve(entry, Some(("nxrt.tensor", 1)))?.prepare()?,
        ))
    }
}

/// Proven finite tensor interface. Independent calls have fresh private state.
pub struct TensorModel(ApplicationSession);
impl TensorModel {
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
        let mut args = super::Inputs::new();
        for &(key, tensor) in inputs {
            ensure!(
                self.0.io().inputs.contains_key(key) && !args.contains_key(key),
                "unknown or duplicate input {key:?}, supply distinct names from {:?}",
                self.0.io().inputs.keys()
            );
            args.insert(key.to_owned(), super::Argument::Tensor(tensor.try_clone()?));
        }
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
