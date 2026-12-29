//! One inference IR conversion for ONNX tooling and executable ingress.
//! Operator revisions are independent and remain under provider control.
use crate::{DEFAULT_IR_VERSION, LoaderError};
use nxrt_ir::{Attribute, Graph};

/// Upgrade an explicitly versioned inference graph without changing opsets.
/// Validate every scope before editing any of them, including unused functions.
pub fn upgrade_ir(graph: &mut Graph, target: i64) -> Result<(), LoaderError> {
    let source = graph.ir_version.ok_or_else(|| {
        LoaderError::GraphBuild(
            "missing source IR version, supply a versioned ONNX graph for explicit IR conversion"
                .into(),
        )
    })?;
    if source < 3 || target < source || target > DEFAULT_IR_VERSION {
        return Err(LoaderError::GraphBuild(format!(
            "unsupported IR upgrade {source} to {target}, expected 3 <= source <= target <= {DEFAULT_IR_VERSION}"
        )));
    }
    convert(graph, target)?;
    Ok(())
}

/// A runtime graph describes the semantics NXRT executes. Source-only reads
/// retain the declaration, including forward-compatible future versions.
/// Programmatic graphs without a declaration already use modern semantics.
pub(super) fn prepare(graph: &mut Graph) -> Result<bool, LoaderError> {
    convert(graph, DEFAULT_IR_VERSION)
}

fn convert(graph: &mut Graph, target: i64) -> Result<bool, LoaderError> {
    let mut needs_update = false;
    visit(graph, None, &mut |scope, parent| {
        if let Some(version) = scope.ir_version {
            if version < 1 {
                return Err(LoaderError::InvalidIrVersion {
                    ir_version: version,
                });
            }
            if let Some(parent) = parent
                && version != parent
            {
                return Err(LoaderError::GraphBuild(format!(
                    "nested IR {version} differs from parent {parent}, use a single model IR version"
                )));
            }
        }
        needs_update |= scope.ir_version != Some(target);
        Ok(())
    })?;
    if !needs_update {
        return Ok(false);
    }

    // The second pass is infallible. No graph or weight clone is needed.
    let mut signature_changed = false;
    visit(graph, None, &mut |scope, parent| {
        if target >= 4 && scope.ir_version.or(parent).is_some_and(|v| v < 4) {
            let inputs: Vec<_> = scope
                .inputs()
                .iter()
                .copied()
                .filter(|v| !scope.is_initializer(*v))
                .collect();
            if inputs.len() != scope.inputs().len() {
                scope.set_inputs(inputs);
                signature_changed = true;
            }
        }
        scope.ir_version = Some(target);
        Ok(())
    })?;
    Ok(signature_changed)
}

fn visit(
    scope: &mut Graph,
    parent: Option<i64>,
    f: &mut impl FnMut(&mut Graph, Option<i64>) -> Result<(), LoaderError>,
) -> Result<(), LoaderError> {
    let inherited = scope.ir_version.or(parent);
    f(scope, parent)?;
    for mut node in scope.nodes_mut() {
        for attr in node.attributes_mut().values_mut() {
            match attr {
                Attribute::Graph(child) => visit(child, inherited, f)?,
                Attribute::Graphs(children) => {
                    for child in children {
                        visit(child, inherited, f)?;
                    }
                }
                _ => {}
            }
        }
    }
    for child in scope.subgraph_values_mut() {
        visit(child, inherited, f)?;
    }
    for function in scope.model_functions.values_mut() {
        visit(&mut function.body, inherited, f)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, ModelFunction, Node, NodeId, TensorData, WeightRef};

    fn legacy() -> Graph {
        let mut graph = Graph::new();
        graph.ir_version = Some(3);
        graph.set_opset_import("", 7);
        let k = graph.create_value(DataType::Float32, vec![]);
        graph.add_input(k);
        graph.set_initializer(
            k,
            WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![], vec![0; 4]).into()),
        );
        graph
    }

    #[test]
    fn check_all_bodies_before_publishing_any_signature() {
        let mut graph = legacy();
        let mut node = Node::new(NodeId(0), "Test", vec![], vec![]);
        let mut inherited = legacy();
        inherited.ir_version = None;
        node.attributes
            .insert("branches".into(), Attribute::Graphs(vec![inherited]));
        node.attributes
            .insert("body".into(), Attribute::Graph(Box::new(legacy())));
        let id = graph.insert_node(node);
        graph.set_subgraph(id, "indexed", legacy());
        let mut function = ModelFunction {
            declaration: Default::default(),
            body: legacy(),
        };
        function.body.ir_version = Some(4);
        let key = function.key();
        graph.model_functions.insert(key.clone(), function);
        let err = prepare(&mut graph).unwrap_err();
        assert!(err.to_string().contains("nested IR"));
        assert_eq!(graph.inputs().len(), 1);
        assert_eq!(graph.ir_version, Some(3));
        assert_eq!(graph.subgraphs().values().next().unwrap().inputs().len(), 1);
        graph.model_functions.get_mut(&key).unwrap().body.ir_version = Some(3);
        assert!(prepare(&mut graph).unwrap());
        assert!(!prepare(&mut graph).unwrap());
        let mut count = 0;
        visit(&mut graph, None, &mut |body, _| {
            count += 1;
            assert!(body.inputs().is_empty());
            assert_eq!(body.ir_version, Some(DEFAULT_IR_VERSION));
            assert_eq!(body.opset_import(""), Some(7));
            Ok(())
        })
        .unwrap();
        assert_eq!(count, 5);
    }
}
