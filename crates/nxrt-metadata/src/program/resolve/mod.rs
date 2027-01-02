//! Bind against one immutable environment. A graph owner or registered host
//! supplies post-rewrite port facts. Resolving never opens a device session.
use super::*;
use std::collections::BTreeSet;

mod lower;
pub use lower::{Block, CarryEdge, Instruction, Register, TypedPlan};

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Issue {
    #[error("invalid declaration: {0}")]
    Invalid(String),
    #[error("capability unavailable: {0}")]
    Unavailable(String),
}
impl Issue {
    fn at(self, path: &str) -> Self {
        match self {
            Self::Invalid(message) => Self::Invalid(format!("{path}: {message}")),
            Self::Unavailable(message) => Self::Unavailable(format!("{path}: {message}")),
        }
    }
}

pub type Outcome<T> = Result<T, Issue>;

/// The graph owner supplies an opaque input only after proving its successor
/// descends from that input or proving the use read-only.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub opaque_type: String,
    pub successor: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Signature {
    /// Public inputs with graph-proven overridable initializers. Omitted
    /// inputs are evaluated by the graph using its original tensor bytes.
    pub defaults: BTreeSet<String>,
    pub inputs: Names<TensorType>,
    pub outputs: Names<TensorType>,
    pub state_inputs: Names<Transition>,
    /// Ordered domains supplied by the trusted implementation.
    pub effects: BTreeSet<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ComponentIndex(pub usize);

/// Return Invalid for a malformed known binding, even if the caller could
/// omit it. Unavailable denotes a missing provider in the current environment.
pub trait Environment {
    fn graph(&self, name: &str, artifact: &str) -> Outcome<Signature> {
        Err(Issue::Unavailable(format!(
            "provide graph {name} at {artifact}"
        )))
    }
    fn host(&self, _key: &str, contract: &str, _parameters: &Parameters) -> Outcome<Signature> {
        Err(Issue::Unavailable(format!(
            "register a workflow step implementing {contract}"
        )))
    }
    fn driver(&self, contract: &str, _view: &Interface, _programs: &Names<Program>) -> Outcome<()> {
        Err(Issue::Unavailable(format!(
            "register an application driver implementing {contract}"
        )))
    }
    fn extension(&self, id: &str, _parameters: &Parameters) -> Outcome<()> {
        Err(Issue::Unavailable(format!("enable package extension {id}")))
    }
    fn protocol(&self, id: &str, _output: &Output) -> Outcome<()> {
        Err(Issue::Unavailable(format!(
            "install the publication protocol {id}"
        )))
    }
}

/// No external capabilities. Assembly supplies its own authoritative graph facts.
pub struct EmptyEnvironment;
impl Environment for EmptyEnvironment {}

#[derive(Debug)]
pub struct ResolvedPackage {
    checked: CheckedDocument,
    components: Vec<(String, Outcome<Signature>)>,
    programs: Names<Outcome<TypedPlan>>,
    guards: Names<(String, usize, Instruction)>,
    views: Names<Outcome<()>>,
    extensions: Names<Outcome<()>>,
}

impl ResolvedPackage {
    pub fn declaration(&self) -> &CheckedDocument {
        &self.checked
    }
    pub fn components(&self) -> &[(String, Outcome<Signature>)] {
        &self.components
    }
    pub fn programs(&self) -> &Names<Outcome<TypedPlan>> {
        &self.programs
    }
    pub fn interfaces(&self) -> &Names<Outcome<()>> {
        &self.views
    }
    pub fn extensions(&self) -> &Names<Outcome<()>> {
        &self.extensions
    }
    pub fn program(&self, id: &str) -> Outcome<&TypedPlan> {
        self.programs
            .get(id)
            .ok_or_else(|| {
                Issue::Invalid(format!("unknown program {id:?}, select a declared entry"))
            })?
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Apply the selected interface's runtime constraints to its private
    /// instance. Ordinary program preparation never installs an optional guard.
    pub fn bind_interface(&mut self, key: &str) -> Outcome<()> {
        self.views
            .get(key)
            .ok_or_else(|| Issue::Invalid(format!("unknown interface {key:?}")))?
            .as_ref()
            .map_err(Clone::clone)?;
        if let Some((role, index, guard)) = self.guards.remove(key) {
            let plan = self
                .programs
                .get_mut(&role)
                .and_then(|p| p.as_mut().ok())
                .ok_or_else(|| Issue::Invalid(format!("missing resolved program {role:?}")))?;
            plan.body.insert(index, guard);
        }
        Ok(())
    }

    pub fn projection(&self, id: &str) -> Outcome<(&Interface, &TypedPlan)> {
        self.views
            .get(id)
            .ok_or_else(|| {
                Issue::Invalid(format!("unknown interface {id:?}, select a declared view"))
            })?
            .as_ref()
            .map_err(Clone::clone)?;
        let view = &self.checked.document().interfaces[id];
        if let Some(c) = &view.contract {
            return Err(Issue::Invalid(format!(
                "interface {id} requires application driver {c}, select a direct projection instead"
            )));
        }
        let program = self.program(view.program.as_deref().unwrap_or_default())?;
        Ok((view, program))
    }
}

fn check_ports(doc: &Document, component: &Component, signature: Signature) -> Outcome<Signature> {
    let state = component.slots();
    if signature.state_inputs.len() != state.len() {
        return Err(Issue::Invalid(format!(
            "bind all {} opaque inputs, found {} slots",
            signature.state_inputs.len(),
            state.len()
        )));
    }
    for (name, binding) in state {
        let slot = &doc.state[name];
        let actual = signature.state_inputs.get(&binding.input).ok_or_else(|| {
            Issue::Invalid(format!(
                "state.{name}: bind a proven opaque input instead of {:?}",
                binding.input
            ))
        })?;
        if slot.r#type != actual.opaque_type
            || binding.successor != actual.successor
            || signature.inputs.contains_key(&binding.input)
            || binding
                .successor
                .as_ref()
                .is_some_and(|s| signature.outputs.contains_key(s))
        {
            return Err(Issue::Invalid(format!(
                "state.{name}: bind {} input {:?} to its proven successor {:?} outside ordinary ports",
                actual.opaque_type, binding.input, actual.successor
            )));
        }
    }
    Ok(signature)
}

fn optional<T>(value: Outcome<T>, required: bool) -> Outcome<Outcome<T>> {
    match value {
        Err(issue @ Issue::Invalid(_)) => Err(issue),
        Err(issue) if required => Err(issue),
        other => Ok(other),
    }
}

fn resolve_component(
    doc: &Document,
    key: &str,
    c: &Component,
    env: &impl Environment,
) -> Outcome<Signature> {
    let (signature, boundary) = match c {
        Component::Graph { graph, .. } => (env.graph(key, graph), format!("graph {graph}")),
        Component::Host {
            host, parameters, ..
        } => (env.host(key, host, parameters), format!("host step {host}")),
    };
    signature
        .and_then(|s| check_ports(doc, c, s))
        .map_err(|e| e.at(&format!("components.{key} ({boundary})")))
}

impl CheckedDocument {
    /// Inspect host requirements before graph loading. Use the same component
    /// checks as full resolution and keep failures local to dependent programs.
    pub fn host_failures(&self, env: &impl Environment) -> Outcome<Names<Issue>> {
        let doc = self.document();
        let mut missing = Names::new();
        for (key, c) in &doc.components {
            if matches!(c, Component::Host { .. })
                && let Err(issue) = optional(resolve_component(doc, key, c, env), false)?
            {
                missing.insert(key.clone(), issue);
            }
        }
        let mut failures = Names::new();
        for name in doc.programs.keys() {
            if let Some(issue) = self.hosts(name).iter().find_map(|key| missing.get(key)) {
                failures.insert(name.clone(), issue.clone().at(&format!("programs.{name}")));
            }
        }
        Ok(failures)
    }

    pub fn resolve(self, env: &impl Environment) -> Outcome<ResolvedPackage> {
        let doc = self.document();
        let mut extensions = Names::new();
        for (id, ext) in &doc.extensions {
            let result = env
                .extension(id, &ext.parameters)
                .map_err(|e| e.at(&format!("extensions.{id}")));
            extensions.insert(
                id.clone(),
                optional(result, ext.requirement == Requirement::Required)?,
            );
        }
        let mut components = vec![];
        let mut indices = Names::new();
        for (key, c) in &doc.components {
            let result = resolve_component(doc, key, c, env);
            indices.insert(key.clone(), ComponentIndex(components.len()));
            components.push((key.clone(), optional(result, false)?));
        }
        let mut programs = Names::new();
        for (key, p) in &doc.programs {
            let plan = (|| {
                for (name, output) in &p.outputs {
                    if let Some(id) = &output.protocol {
                        env.protocol(id, output)
                            .map_err(|e| e.at(&format!("outputs.{name}.protocol {id}")))?;
                    }
                }
                lower::compile(doc, p, &indices, &components)
            })()
            .map_err(|e: Issue| e.at(&format!("programs.{key}")));
            programs.insert(key.clone(), optional(plan, false)?);
        }
        let mut guards = Names::new();
        let mut views = Names::new();
        for (key, view) in &doc.interfaces {
            let result = (|| {
                for role in view
                    .program
                    .iter()
                    .chain(view.programs.iter().flat_map(|roles| roles.values()))
                {
                    let plan = programs[role].as_ref().map_err(Clone::clone)?;
                    if let Some(binding) = self.graph_acceptance(key)
                        && let Some(guard) = binding.prove(plan, &components)?
                    {
                        // The validated proposal is produced by the first instruction.
                        guards.insert(key.clone(), (role.clone(), 1, guard));
                    }
                    if let Some(contract @ (crate::application::REGULAR_GRID | endpoints::TOOLS | endpoints::DECISION_SET | embedding::CONTRACT | text_decision::CONTRACT | SPECULATION | PROMPTABLE_SEGMENTATION)) = view.contract.as_deref() {
                        for id in &plan.components {
                            let (component, signature) = &components[id.0];
                            let signature = signature.as_ref().map_err(Clone::clone)?;
                            if !signature.effects.is_empty() || !signature.state_inputs.is_empty() {
                                return Err(Issue::Invalid(format!(
                                    "programs.{role}: use a stateless, effect-free step for {contract} instead of {component}"
                                )));
                            }
                        }
                    }
                }
                if let Some(id) = &view.contract {
                    env.driver(id, view, &doc.programs)
                        .map_err(|e| e.at(&format!("driver {id}")))?;
                }
                Ok(())
            })()
            .map_err(|e: Issue| e.at(&format!("interfaces.{key}")));
            views.insert(
                key.clone(),
                optional(result, view.requirement == Requirement::Required)?,
            );
        }
        Ok(ResolvedPackage {
            checked: self,
            components,
            programs,
            guards,
            views,
            extensions,
        })
    }
}
