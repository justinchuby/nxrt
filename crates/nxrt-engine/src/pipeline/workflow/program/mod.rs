//! Execution of checked, expanded tensor programs against prepared graph sessions.
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::program::{resolve::*, *};
use nxrt_session::{HostTensorAllocator, InferenceSession, IoMeta, Tensor};
use std::sync::Arc;
mod execute;
#[cfg(test)]
mod tests;
mod values;

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub instructions: usize,
    pub events: usize,
    /// Aggregate bytes admitted across fills, inputs, graph results and concatenations.
    /// Session-owned intermediates use their provider's memory policy.
    pub bytes: usize,
}

#[derive(Default)]
pub struct Committed {
    pub values: Names<Arc<Tensor>>,
    pub events: Vec<(String, Arc<Tensor>)>,
    pub invocations: Vec<usize>,
}
struct Graphs<'a>(&'a Names<InferenceSession>);
impl Environment for Graphs<'_> {
    fn graph(&self, _: &str, path: &str) -> Outcome<Signature> {
        let session = self
            .0
            .get(path)
            .ok_or_else(|| Issue::Unavailable(format!("provide the graph session for {path}")))?;
        let ports = |ports: &[IoMeta]| -> Outcome<Names<TensorType>> {
            let mut result = Names::new();
            for p in ports {
                let dtype = values::dtype(p.dtype)
                    .with_context(|| format!("unsupported port {} type {:?}", p.name, p.dtype))
                    .map_err(|e| Issue::Unavailable(e.to_string()))?;
                let shape = p
                    .shape
                    .iter()
                    .map(|d| match d {
                        nxrt_ir::Dim::Static(n) => Dim::Fixed(*n as u64),
                        nxrt_ir::Dim::Symbolic(id) => Dim::Symbol(id.0.to_string()),
                    })
                    .collect();
                if result
                    .insert(p.name.clone(), TensorType { dtype, shape })
                    .is_some()
                {
                    return Err(Issue::Invalid(format!(
                        "duplicate port {}, use unique graph names",
                        p.name
                    )));
                }
            }
            Ok(result)
        };
        Ok(Signature {
            inputs: ports(session.inputs())?,
            outputs: ports(session.outputs())?,
            ..Default::default()
        })
    }
}
struct Bound {
    session: usize,
    inputs: Vec<String>,
    outputs: Vec<usize>,
}
pub struct ProgramRuntime {
    resolved: ResolvedPackage,
    sessions: Vec<InferenceSession>,
    bindings: Vec<Option<Bound>>,
    allocator: HostTensorAllocator,
}

impl ProgramRuntime {
    /// Session keys are package-relative graph paths. Repeated references share a session.
    pub fn bind(
        document: CheckedDocument,
        sessions: Names<InferenceSession>,
        allocator: HostTensorAllocator,
    ) -> Result<Self> {
        let resolved = document.resolve(&Graphs(&sessions))?;
        let paths: Names<_> = sessions
            .keys()
            .enumerate()
            .map(|(i, k)| (k.clone(), i))
            .collect();
        let mut bindings = vec![];
        for (key, status) in resolved.components() {
            let (Component::Graph { graph, .. }, Ok(sig)) =
                (&resolved.declaration().document().components[key], status)
            else {
                bindings.push(None);
                continue;
            };
            let outputs = sessions[graph]
                .outputs()
                .iter()
                .map(|p| {
                    sig.outputs
                        .keys()
                        .position(|name| *name == p.name)
                        .context("session output changed during binding, prepare the graph again")
                })
                .collect::<Result<_>>()?;
            bindings.push(Some(Bound {
                session: paths[graph],
                inputs: sig.inputs.keys().cloned().collect(),
                outputs,
            }));
        }
        Ok(Self {
            resolved,
            sessions: sessions.into_values().collect(),
            bindings,
            allocator,
        })
    }
    pub fn package(&self) -> &ResolvedPackage {
        &self.resolved
    }
    pub fn run(
        &mut self,
        key: &str,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        self.execute(key, None, inputs, budget, cancelled)
    }
    pub fn project(
        &mut self,
        key: &str,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        let (view, _) = self.resolved.projection(key)?;
        let entry = view.program.clone().context("projection needs a program")?;
        let view = view.clone();
        self.execute(&entry, Some(&view), inputs, budget, cancelled)
    }
    fn execute(
        &mut self,
        key: &str,
        view: Option<&Interface>,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        let plan = self.resolved.program(key)?;
        let declaration = &self.resolved.declaration().document().programs[key];
        let mut frame = execute::Frame::new(
            plan,
            &self.allocator,
            &self.bindings,
            &mut self.sessions,
            budget,
            cancelled,
        );
        frame
            .run(declaration, view, inputs)
            .with_context(|| format!("programs.{key} failed before commit"))
    }
}
