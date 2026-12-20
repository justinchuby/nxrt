//! Opt-in canonical forms for provider matching. Operate on one graph scope
//! after resolving versions. Child scopes and function definitions may have
//! different owners and are never implicitly rewritten by a parent provider.

use nxrt_ir::{Attribute, Graph, ModelFunctionKey, Node};

mod generated;

enum Literal {
    I(i64),
    F(u32),
    S(&'static str),
    Ints(&'static [i64]),
}

impl Literal {
    fn attribute(&self) -> Attribute {
        match self {
            Self::I(i) => Attribute::Int(*i),
            Self::F(bits) => Attribute::Float(f32::from_bits(*bits)),
            Self::S(s) => Attribute::String(s.as_bytes().to_vec()),
            Self::Ints(values) => Attribute::Ints(values.to_vec()),
        }
    }
}

// Each pair gives the first trailing optional slot and the fixed arity.
// (0, 0) disables padding, including all variadic signatures.
struct Facts(
    (usize, usize),
    (usize, usize),
    &'static [(&'static str, Literal)],
);

fn facts(graph: &Graph, node: &Node) -> Option<Facts> {
    if !node.overload.is_empty()
        || node.verified_function_specialization().is_some()
        || (!graph.model_functions.is_empty()
            && graph
                .model_functions
                .contains_key(&ModelFunctionKey::from_node(node)))
    {
        return None;
    }
    let version = match node.version {
        Some(_) => node.local_opset()?,
        None => graph.opset_import(node.domain())?,
    };
    generated::lookup(node.domain(), &node.op_type, version)
}

/// Select independently which equivalent ONNX spellings to unify.
/// The default preserves the graph exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Canonicalization {
    /// Pad missing fixed trailing optional inputs with absent slots.
    pub inputs: bool,
    /// Pad missing fixed trailing optional outputs with absent slots.
    pub outputs: bool,
    /// Materialize unconditional literal defaults, preserving explicit values.
    pub attributes: bool,
}

impl Canonicalization {
    /// Enable all three matching conveniences on a provider's private graph.
    pub const ALL: Self = Self {
        inputs: true,
        outputs: true,
        attributes: true,
    };

    /// Canonicalize a structurally valid graph and return the number of changed nodes.
    /// Unknown schemas, dynamic defaults and unresolved calls are left alone.
    pub fn apply(self, graph: &mut Graph) -> usize {
        if self == Self::default() {
            return 0;
        }
        let mut count = 0;
        for id in graph.nodes().keys().collect::<Vec<_>>() {
            let node = graph.node(id);
            let Some(Facts((i, ni), (o, no), defaults)) = facts(graph, node) else {
                continue;
            };
            let pad_inputs = self.inputs && (i..ni).contains(&node.inputs().len());
            let pad_outputs = self.outputs && (o..no).contains(&node.outputs().len());
            let mut changed = pad_inputs || pad_outputs;
            if pad_inputs {
                let mut inputs = node.inputs().to_vec();
                inputs.resize(ni, None);
                graph.set_node_inputs(id, inputs);
            }
            if pad_outputs {
                let mut outputs = graph.node(id).outputs().to_vec();
                outputs.resize(no, None);
                graph.set_node_outputs(id, outputs);
            }
            if self.attributes {
                for &(key, ref value) in defaults {
                    // A formal attribute reference also counts as present.
                    if graph.node(id).attr(key).is_none() {
                        graph
                            .node_mut(id)
                            .attributes_mut()
                            .insert(key.into(), value.attribute());
                        changed = true;
                    }
                }
            }
            count += usize::from(changed);
        }
        count
    }
}

// Providers can compose the same rules with their existing partition passes.
// Run on the supplied private scope only, without converting domain imports.
impl nxrt_ir::graph_rewrite::OptimizationPass for Canonicalization {
    fn name(&self) -> &str {
        "CanonicalizeOnnxSignatures"
    }

    fn run(
        &self,
        graph: &mut Graph,
        _: &nxrt_ir::graph_rewrite::PassContext,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        self.apply(graph);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
