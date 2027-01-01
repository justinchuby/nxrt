//! PT2 mutation origins become explicit program ports. The graph owns defaults.
use crate::{
    error::{ImportError, Result},
    signature::{ProgramSignature, sanitize_ident},
};
use nxrt_ir::Graph;
pub use nxrt_metadata::program::feedback::StateHint;
use nxrt_metadata::program::{
    CheckedDocument, Limits,
    feedback::{Binding, Feedback, Initial},
};
use nxrt_mobius::assembly::program::{direct_program, initializer_entry};
use std::collections::{BTreeMap, BTreeSet};

fn invalid(error: impl std::fmt::Display) -> ImportError {
    ImportError::MetadataSynthesis(error.to_string())
}

pub(crate) fn declare_inference_metadata(
    model_name: &str,
    artifact_name: &str,
    graph: &Graph,
    signature: &ProgramSignature,
    state_hints: &BTreeMap<String, StateHint>,
) -> Result<CheckedDocument> {
    let pairs = &signature.state_pairs;
    let entry = if pairs.is_empty() { "run" } else { "advance" };
    let mut doc = direct_program(entry, &sanitize_ident(model_name), artifact_name, graph)
        .map_err(invalid)?;
    let mut defaults = BTreeSet::new();
    let mut bindings = BTreeMap::new();

    for k in state_hints.keys() {
        if pairs
            .iter()
            .filter(|p| &p.fqn == k || &p.input_name == k)
            .count()
            != 1
        {
            return Err(invalid(format!(
                "state_hints.{k} must identify exactly one mutation by FQN or input port"
            )));
        }
    }
    for pair in pairs {
        let input = &pair.input_name;
        let output = &pair.output_name;
        let by_key = state_hints.get(&pair.fqn);
        let by_port = state_hints.get(input);
        if matches!((by_key,by_port),(Some(a),Some(b)) if a!=b) {
            return Err(invalid(format!(
                "state_hints.{input} and {} have conflicting hints, keep one declaration",
                pair.fqn
            )));
        }
        let hint = by_key.or(by_port).cloned().unwrap_or_default();
        if pair.has_initial_tensor {
            defaults.insert(input.clone());
        }
        let binding = Binding {
            output: output.clone(),
            initial: if pair.has_initial_tensor {
                Initial::GraphDefault
            } else {
                Initial::Input
            },
            hints: hint,
        };
        if bindings.insert(input.clone(), binding).is_some() {
            return Err(invalid(format!(
                "use one successor for mutation input {input}"
            )));
        }
    }
    if !pairs.is_empty() {
        let initial = if defaults.is_empty() {
            entry
        } else {
            initializer_entry(&mut doc, graph, entry, "initial", &defaults).map_err(invalid)?;
            "initial"
        };
        doc.interfaces.insert(
            "feedback".into(),
            Feedback { bindings }
                .interface(initial, entry)
                .map_err(invalid)?,
        );
    }
    doc.check(Limits::default()).map_err(invalid)
}
