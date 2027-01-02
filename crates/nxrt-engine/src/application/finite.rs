//! Public tensor ports and the materialized application adapters.
use super::{ApplicationIo, Argument, Fields, Input, Inputs, validate_args};
use crate::pipeline::program::{Budget, ProgramRuntime};
use anyhow::{Context, Result, bail, ensure};
use nxrt_metadata::{
    application::Port,
    program::{Dim, Dtype, Family, Names, Scalar},
    schema::{LiteralValue, ScalarValue, SemanticInputRole, TensorDimension, WorkflowInputSource},
};
use std::sync::Arc;

fn port(dtype: Dtype, shape: &[Dim]) -> Result<Port> {
    let dtype = serde_json::to_value(dtype)?;
    let shape = shape
        .iter()
        .map(|dim| {
            Ok(match dim {
                Dim::Fixed(n) => TensorDimension::Fixed(
                    i64::try_from(*n).context("application dimensions must fit int64")?,
                ),
                Dim::Symbol(name) => TensorDimension::Symbol(name.clone()),
            })
        })
        .collect::<Result<_>>()?;
    Ok(Port {
        dtype: dtype
            .as_str()
            .context("expected a v3 tensor dtype name")?
            .into(),
        shape,
    })
}

/// Programs and projections have independent namespaces.
#[derive(Clone)]
pub enum TensorEntry {
    Program(String),
    Projection(String),
}

fn literal(value: &Scalar) -> Result<LiteralValue> {
    Ok(LiteralValue::Scalar(match value {
        Scalar::Boolean(b) => ScalarValue::Bool(*b),
        Scalar::Text(s) => ScalarValue::String(s.clone()),
        Scalar::Number(n) if n.is_f64() => {
            ScalarValue::Float(n.as_f64().context("expected a finite scalar")?)
        }
        Scalar::Number(n) => {
            ScalarValue::Integer(n.as_i64().context(
                "use ProgramRuntime for integer defaults outside the signed 64-bit range",
            )?)
        }
    }))
}

fn aliases(bindings: Option<&Names<String>>) -> Names<String> {
    bindings
        .into_iter()
        .flatten()
        .map(|(alias, name)| (name.clone(), alias.clone()))
        .collect()
}

pub(super) fn describe(target: &TensorEntry, rt: &ProgramRuntime) -> Result<ApplicationIo> {
    let package = rt.package();
    match target {
        TensorEntry::Program(key) => {
            package.program(key)?;
        }
        TensorEntry::Projection(key) => {
            package.projection(key)?;
        }
    }
    let doc = package.declaration().document();
    if let TensorEntry::Program(key) = target
        && revising(&doc.programs[key])
    {
        return revision_io(key, &doc.programs);
    }
    declared_io(target, doc)
}

pub(super) fn declared_io(
    target: &TensorEntry,
    doc: &nxrt_metadata::program::Document,
) -> Result<ApplicationIo> {
    let (entry, view) = match target {
        TensorEntry::Program(key) => (key, None),
        TensorEntry::Projection(key) => {
            let view = doc
                .interfaces
                .get(key)
                .context("select a declared projection")?;
            ensure!(
                view.contract.is_none(),
                "interfaces.{key} requires an application driver"
            );
            (
                view.program
                    .as_ref()
                    .context("select a single program projection")?,
                Some(view),
            )
        }
    };
    program_io(entry, view, &doc.programs, false)
}

pub(super) fn revising(program: &nxrt_metadata::program::Program) -> bool {
    program.publication == nxrt_metadata::program::Publication::ProvisionalRevisions
}

pub(super) fn revision_io(
    entry: &str,
    programs: &Names<nxrt_metadata::program::Program>,
) -> Result<ApplicationIo> {
    use nxrt_metadata::program::resolve::Environment;
    let program = programs
        .get(entry)
        .context("select a declared revision program")?;
    ensure!(
        revising(program),
        "programs.{entry}: select provisional_revisions"
    );
    for (key, port) in &program.outputs {
        if port.family == Family::Revisions {
            let protocol = port.protocol.as_deref().with_context(|| {
                format!("programs.{entry}.outputs.{key}: specify the revision protocol")
            })?;
            crate::pipeline::program::NativeDrivers
                .protocol(protocol, port)
                .map_err(|e| {
                    anyhow::anyhow!("programs.{entry}.outputs.{key}.protocol: {protocol}: {e}")
                })?;
        }
    }
    program_io(entry, None, programs, true)
}

fn program_io(
    entry: &str,
    view: Option<&nxrt_metadata::program::Interface>,
    programs: &Names<nxrt_metadata::program::Program>,
    ordered: bool,
) -> Result<ApplicationIo> {
    let program = programs
        .get(entry)
        .with_context(|| format!("unknown program {entry:?}"))?;
    let inputs = aliases(view.and_then(|v| v.inputs.as_ref()));
    let outputs = aliases(view.and_then(|v| v.outputs.as_ref()));
    let mut io = ApplicationIo {
        inputs: Default::default(),
        outputs: Default::default(),
        exactly_one: vec![],
        at_most_one: vec![],
    };
    for (name, t) in &program.inputs {
        let name = inputs.get(name).unwrap_or(name);
        let default = t
            .default
            .as_ref()
            .map(literal)
            .transpose()
            .with_context(|| format!("programs.{entry}.inputs.{name}.default"))?;
        io.inputs.insert(
            name.clone(),
            Input::Tensor {
                port: port(t.dtype, &t.shape)?,
                source: WorkflowInputSource::Application { name: name.clone() },
                required: t.default.is_none(),
                default,
                role: SemanticInputRole::Opaque,
                minimum: None,
            },
        );
    }
    for (name, t) in &program.outputs {
        ensure!(
            ordered || t.family == Family::Materialized,
            "programs.{entry}.outputs.{name}: use ProgramRuntime to preserve ordered publications"
        );
        let name = outputs.get(name).unwrap_or(name);
        io.outputs.insert(name.clone(), port(t.dtype, &t.shape)?);
    }
    Ok(io)
}

pub(crate) fn finite_driver_id(contract: &str) -> Option<(&'static str, u32)> {
    let name = match contract {
        nxrt_metadata::program::DECISION_SET => return Some((crate::decision::ID, 4)),
        nxrt_metadata::program::TOOLS => Some(super::tools::ID),
        super::classification::CONTRACT => Some(super::classification::ID),
        super::foreground::CONTRACT => Some(super::foreground::ID),
        nxrt_metadata::program::PROMPTABLE_SEGMENTATION => Some(super::promptable_segmentation::ID),
        super::video_caption::CONTRACT => Some(super::video_caption::ID),
        super::semantic_segmentation::CONTRACT => Some(super::semantic_segmentation::ID),
        super::seeded_normal::CONTRACT => Some(super::seeded_normal::ID),
        nxrt_metadata::program::text_decision::CONTRACT => Some(crate::decision::ID),
        nxrt_metadata::program::embedding::CONTRACT => Some(super::embedding::ID),
        super::entailment::CONTRACT => Some(super::entailment::ID),
        super::text::CONTRACT => Some(super::text::ID),
        super::synthesis::CONTRACT => Some(super::synthesis::ID),
        _ => None,
    }?;
    Some((name, 1))
}

/// Validate application roles against the same ports used by direct execution.
pub(crate) fn finite_interface(
    contract: &str,
    view: &nxrt_metadata::program::Interface,
    programs: &Names<nxrt_metadata::program::Program>,
) -> Result<super::Interface> {
    ensure!(
        view.inputs.is_none() && view.outputs.is_none(),
        "bind application ports in parameters"
    );
    if contract == nxrt_metadata::program::PROMPTABLE_SEGMENTATION {
        return super::promptable_segmentation::Interface::read(view, programs)
            .map(super::Interface::Promptable);
    }
    let key = view
        .program
        .as_deref()
        .context("select one public tensor program")?;
    let program = programs
        .get(key)
        .with_context(|| format!("unknown tensor program {key}"))?;
    if contract == super::text::CONTRACT && revising(program) {
        let io = revision_io(key, programs)?;
        let mut binding = super::text::TextInterface::read(view.parameters.as_ref(), &io)?;
        binding.publication = program.publication;
        return Ok(super::Interface::Text(binding));
    }
    ensure!(
        program.publication == nxrt_metadata::program::Publication::CommitOnly
            && program
                .outputs
                .values()
                .all(|port| !port.optional && port.protocol.is_none()),
        "bind committed materialized outputs without optional values or protocols"
    );
    let io = program_io(key, None, programs, false)?;
    let params = view.parameters.as_ref();
    match contract {
        super::classification::CONTRACT => {
            super::classification::ClassificationInterface::read(params, &io)
                .map(super::Interface::Classification)
        }
        super::foreground::CONTRACT => super::foreground::ForegroundInterface::read(params, &io)
            .map(super::Interface::Foreground),
        super::video_caption::CONTRACT => {
            super::video_caption::VideoInterface::read(params, &io).map(super::Interface::Video)
        }
        super::semantic_segmentation::CONTRACT => {
            super::semantic_segmentation::SemanticInterface::read(params, &io)
                .map(super::Interface::Semantic)
        }
        super::seeded_normal::CONTRACT => {
            super::seeded_normal::SeededNormalInterface::read(params, &io)
                .map(super::Interface::SeededNormal)
        }
        nxrt_metadata::program::TOOLS => {
            super::tools::inspect(params, program).map(super::Interface::Tools)
        }
        nxrt_metadata::program::DECISION_SET => Ok(super::Interface::DecisionSet(Box::new(
            serde_json::from_value(serde_json::to_value(params)?)?,
        ))),
        nxrt_metadata::program::text_decision::CONTRACT => Ok(super::Interface::Decision(
            Box::new(serde_json::from_value(serde_json::to_value(params)?)?),
        )),
        nxrt_metadata::program::embedding::CONTRACT => Ok(super::Interface::Embedding(
            serde_json::from_value(serde_json::to_value(params)?)?,
        )),
        super::entailment::CONTRACT => super::entailment::EntailmentInterface::read(params, &io)
            .map(super::Interface::Entailment),
        super::text::CONTRACT => {
            super::text::TextInterface::read(params, &io).map(super::Interface::Text)
        }
        super::synthesis::CONTRACT => {
            super::synthesis::SynthesisInterface::read(params, &io).map(super::Interface::Synthesis)
        }
        _ => bail!("select an installed finite contract, got {contract}"),
    }
}

pub(super) fn run(
    rt: &mut ProgramRuntime,
    entry: &TensorEntry,
    io: &ApplicationIo,
    args: Inputs,
    budget: Budget,
) -> Result<Fields> {
    validate_args(io, &args)?;
    let feeds = args
        .into_iter()
        .map(|(key, value)| {
            let Argument::Tensor(t) = value else {
                bail!("inputs.{key}: supply a tensor")
            };
            Ok((key, t))
        })
        .collect::<Result<_>>()?;
    match entry {
        TensorEntry::Program(key) => rt.run(key, feeds, budget, &|| false),
        TensorEntry::Projection(key) => rt.project(key, feeds, budget, &|| false),
    }?
    .values
    .into_iter()
    .map(|(key, value)| {
        let tensor = match Arc::try_unwrap(value) {
            Ok(t) => t,
            Err(t) => t.try_clone()?,
        };
        Ok((key, tensor))
    })
    .collect()
}
