//! Named CPU tensor calls for SDKs. Graph binding, validation and publication
//! stay in the same managed interpreter as multi-component workflows.
use super::{SESSION, tensor_request};
use crate::pipeline;
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{TensorDimension, WorkflowInputSource};
use nxrt_session::Tensor;
use std::{num::NonZeroUsize, path::Path};

/// A single exclusive sequence. An explicit feedback policy is available for
/// tensor graphs whose application inputs and outputs share logical names.
/// Ordinary workflows use their own declared cells and slots.
pub struct HostWorkflow {
    workflow: Box<crate::Engine>,
    allocator: nxrt_session::HostTensorAllocator,
    feedback: pipeline::PipelineTensors,
    failed: bool,
}

impl HostWorkflow {
    pub fn open(
        root: &Path,
        entry: Option<&str>,
        capacity: Option<NonZeroUsize>,
        limits: nxrt_loader::OnnxLoadLimits,
        feedback: bool,
    ) -> Result<Self> {
        let config = crate::EngineConfig {
            onnx_load_limits: limits,
            ..Default::default()
        };
        // The ordinary interpreter also owns private execution state such as
        // random operators. Explicit slot capacity selects the managed loader.
        let workflow = if root.is_dir() && entry.is_none() && capacity.is_none() {
            Box::new(crate::Engine::from_dir(root, config)?)
        } else {
            Box::new(crate::Engine::from_workflow_package(
                root,
                entry,
                &config,
                capacity.unwrap_or(NonZeroUsize::MIN),
                None,
            )?)
        };
        let allocator = workflow.processor_allocation_scope()?.tensor_allocator()?;
        let mut result = Self {
            allocator,
            workflow,
            feedback: Default::default(),
            failed: false,
        };
        if feedback {
            result.feedback = result.empty_feedback()?;
            ensure!(
                !result.feedback.is_empty(),
                "no matching logical feedback ports"
            );
        }
        Ok(result)
    }

    fn empty_feedback(&self) -> Result<pipeline::PipelineTensors> {
        let spec = self
            .workflow
            .package_workflow()
            .context("missing workflow")?;
        initial_feedback(spec, &self.allocator)
    }

    pub fn reset(&mut self) -> Result<()> {
        let next = if self.feedback.is_empty() {
            None
        } else {
            Some(self.empty_feedback()?)
        };
        self.workflow.forget_workflow_session(SESSION)?;
        if let Some(next) = next {
            self.feedback = next;
        }
        self.failed = false;
        Ok(())
    }

    pub fn tokenizer(&self) -> Option<&nxrt_metadata::TokenizerFacts> {
        self.workflow
            .metadata()
            .package
            .as_ref()?
            .tokenizer
            .as_ref()
    }

    pub fn feedback_bytes(&self) -> Result<usize> {
        self.feedback.values().try_fold(0usize, |n, v| {
            n.checked_add(v.as_raw_bytes()?.len())
                .context("feedback size overflow")
        })
    }

    pub fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        ensure!(!self.failed, "reset workflow after an interrupted turn");
        let spec = self
            .workflow
            .package_workflow()
            .context("missing workflow")?;
        for (i, name) in outputs.iter().enumerate() {
            ensure!(
                spec.outputs.contains_key(*name) && !outputs[..i].contains(name),
                "unknown or duplicate workflow output {name}"
            );
        }
        let mut feeds = pipeline::PipelineTensors::new();
        for &(name, value) in inputs {
            ensure!(
                spec.inputs.values().any(
                    |v| matches!(&v.source, WorkflowInputSource::Application{name:n} if n==name)
                ) && !self.feedback.contains_key(name)
                    && !feeds.contains_key(name),
                "unexpected or duplicate workflow input {name}"
            );
            feeds.insert(
                name.to_owned(),
                pipeline::native_tensor_to_value("application", name, value.try_clone()?)?,
            );
        }
        for (name, v) in &self.feedback {
            feeds.insert(
                name.clone(),
                v.try_alias_clone().unwrap_or_else(|| v.clone_owned())?,
            );
        }
        self.failed = true;
        let mut result = self
            .workflow
            .run_pipeline(tensor_request(feeds).with_session_id(SESSION))?;
        let selected = outputs
            .iter()
            .map(|&name| {
                pipeline::value_to_native_tensor(
                    "workflow",
                    name,
                    result
                        .get(name)
                        .with_context(|| format!("missing output {name}"))?,
                    &self.allocator,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let next = self
            .feedback
            .keys()
            .map(|name| {
                Ok((
                    name.clone(),
                    result
                        .remove(name)
                        .with_context(|| format!("missing feedback {name}"))?,
                ))
            })
            .collect::<Result<_>>()?;
        self.feedback = next;
        self.failed = false;
        Ok(selected)
    }
}

pub(super) fn initial_feedback(
    spec: &nxrt_metadata::WorkflowSpec,
    allocator: &nxrt_session::HostTensorAllocator,
) -> Result<pipeline::PipelineTensors> {
    let mut values = pipeline::PipelineTensors::new();
    for input in spec.inputs.values() {
        let WorkflowInputSource::Application { name } = &input.source else {
            continue;
        };
        let Some(output) = spec.outputs.get(name) else {
            continue;
        };
        ensure!(
            input.contract.dtype == output.contract.dtype
                && input.contract.shape.len() == output.contract.shape.len(),
            "incompatible feedback {name}"
        );
        let dtype = nxrt_model_io::dtype::workflow_value_dtype(name, &input.contract.dtype)?;
        let shape = input
            .contract
            .shape
            .iter()
            .map(|d| match d {
                TensorDimension::Fixed(n) => {
                    usize::try_from(*n).context("negative feedback dimension")
                }
                TensorDimension::Symbol(_) => Ok(0),
                TensorDimension::Any => {
                    anyhow::bail!("ambiguous feedback dimension for {name}")
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let tensor = allocator.zeros(dtype, shape)?;
        values.insert(
            name.clone(),
            pipeline::native_tensor_to_value("feedback", name, tensor)?,
        );
    }
    Ok(values)
}
