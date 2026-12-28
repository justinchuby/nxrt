//! Specialize eligible recurrent Scan bodies for a one-iteration execution.
//! The caller must select this graph only for a single step on every
//! symbolic scan axis. Empty and multi-step inputs use ordinary Scan.
//! The session can prepare this as a sibling of the original graph.
//!
//! Splice only straight-line bodies with resolvable captures. Keep the
//! original node when axes, directions or arity are invalid. The caller
//! runs shape inference after rewriting.

use std::collections::{HashMap, HashSet};

use crate::graph::Graph;
use crate::node::{Attribute, Node, NodeId};
use crate::shape::Dim;
use crate::value::ValueId;

/// Lower every single-trip-eligible `Scan` body into the parent graph.
///
/// Returns a **new** graph; the input is never mutated (matching the crate's
/// `Graph -> Graph` pass convention). Non-eligible `Scan` nodes and graphs with
/// no eligible `Scan` are returned structurally unchanged.
///
/// Call this pass explicitly to inline eligible bodies on a private graph.
#[must_use]
pub fn inline_single_trip_scan_bodies(graph: &Graph) -> Graph {
    let mut out = graph.clone();

    // Snapshot the candidate node ids up front: the set of Scan nodes cannot
    // grow during inlining, and each body lives in its own ValueId namespace, so
    // the bodies are independent and can be lowered one at a time.
    let scan_nodes: Vec<NodeId> = out
        .nodes()
        .iter()
        .filter(|(_, node)| is_default_domain_scan(node))
        .map(|(nid, _)| nid)
        .collect();

    for scan_id in scan_nodes {
        if let Some(plan) = ScanInlinePlan::extract(&out, scan_id) {
            plan.apply(&mut out);
        }
    }

    out
}

fn is_default_domain_scan(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "Scan"
}

/// Everything the splice needs, extracted from one eligible `Scan` before any
/// mutation. Building this returns `None` for a non-eligible `Scan`, which is
/// how the transform stays a no-op on ports it must not touch.
struct ScanInlinePlan {
    scan_id: NodeId,
    body: Graph,
    /// Parent state-input value per body state formal (`num_state` entries).
    state_inputs: Vec<ValueId>,
    /// Parent scan-input value per body scan formal (`num_scan_inputs` entries).
    scan_inputs: Vec<ValueId>,
    /// Parent state-output value per body state output (`num_state` entries).
    state_outputs: Vec<ValueId>,
    /// Parent scan-output value per body scan output (`num_scan_outputs`).
    scan_outputs: Vec<ValueId>,
    /// Normalized (non-negative) scan-input axis per scan input.
    input_axes: Vec<usize>,
    /// Normalized (non-negative) scan-output axis per scan output.
    output_axes: Vec<usize>,
}

impl ScanInlinePlan {
    fn extract(graph: &Graph, scan_id: NodeId) -> Option<Self> {
        let node = graph.try_node(scan_id)?;
        let body = graph.subgraph(scan_id, &"body".into())?;

        let spec = crate::scan::ScanSpec::from_node(node).ok()?;
        let num_state = spec.carries;
        let num_scan_inputs = spec.inputs.len();
        // Recurrent state is what makes a Scan single-trip-eligible per the
        // design; a pure element-wise map (num_state == 0) is left alone.
        if num_state == 0 {
            return None;
        }
        let num_scan_outputs = spec.outputs.len();

        // The body's formal signature must line up with the node arity.
        if body.inputs().len() != num_state + num_scan_inputs
            || body.outputs().len() != num_state + num_scan_outputs
        {
            return None;
        }

        // A nested control-flow body would require recursively remapping its own
        // captures. Keep these scopes intact for ordinary execution.
        if body_has_nested_control_flow(body) {
            return None;
        }

        let state_inputs = collect_present(&node.inputs[..num_state])?;
        let scan_inputs = collect_present(&node.inputs[num_state..])?;
        let state_outputs = collect_present(&node.outputs[..num_state])?;
        let scan_outputs = collect_present(&node.outputs[num_state..])?;

        let mut input_axes = Vec::with_capacity(num_scan_inputs);
        for (scan_input, &raw_axis) in scan_inputs.iter().zip(&spec.inputs) {
            let rank = graph.value(*scan_input).shape().len();
            let axis = raw_axis.resolve(rank)?;
            // An empty scan preserves the initial state without executing the body.
            if let Some(Dim::Static(extent)) = graph.value(*scan_input).shape().get(axis)
                && *extent != 1
            {
                return None;
            }
            input_axes.push(axis);
        }

        let mut output_axes = Vec::with_capacity(num_scan_outputs);
        for (scan_output, &raw_axis) in scan_outputs.iter().zip(&spec.outputs) {
            // scan_output_axes index the *output* tensor (the body slice rank + 1).
            let shape = graph.value(*scan_output).shape();
            let axis = raw_axis.resolve(shape.len().max(1))?;
            if matches!(shape.get(axis), Some(Dim::Static(n)) if *n != 1) {
                return None;
            }
            output_axes.push(axis);
        }

        // Every lexical capture must resolve by name in the parent, exactly as
        // ChildExecutor::new does; otherwise the splice would dangle.
        let name_index = parent_name_index(graph);
        for name in body_capture_names(body) {
            if !name_index.contains_key(&name) {
                return None;
            }
        }

        Some(Self {
            scan_id,
            body: body.clone(),
            state_inputs,
            scan_inputs,
            state_outputs,
            scan_outputs,
            input_axes,
            output_axes,
        })
    }

    fn apply(self, out: &mut Graph) {
        let num_state = self.state_inputs.len();
        let name_index = parent_name_index(out);
        let formal_set: HashSet<ValueId> = self.body.inputs().iter().copied().collect();

        // body ValueId -> fresh parent ValueId (or an existing parent value for
        // formals / captures / promoted initializers).
        let mut remap: HashMap<ValueId, ValueId> = HashMap::new();

        // 1. State formals bind to the Scan's parent state inputs.
        for (i, &parent_state_in) in self.state_inputs.iter().enumerate() {
            remap.insert(self.body.inputs()[i], parent_state_in);
        }

        // 2. Scan-input formals bind to a Squeeze that drops the size-1 scan axis.
        for (j, (&parent_scan_in, &axis)) in
            self.scan_inputs.iter().zip(&self.input_axes).enumerate()
        {
            let squeezed = self.emit_squeeze(out, parent_scan_in, axis);
            remap.insert(self.body.inputs()[num_state + j], squeezed);
        }

        // 3. Lexical captures resolve by name to values already in parent scope.
        for (vid, value) in self.body.values().iter() {
            let is_capture = value.producer.is_none()
                && !formal_set.contains(&vid)
                && !self.body.initializers().contains_key(&vid);
            if is_capture
                && let Some(name) = &value.name
                && let Some(&parent) = name_index.get(name)
            {
                remap.insert(vid, parent);
            }
        }

        // 4. Body-local initializers become parent initializers.
        for (&vid, weight) in self.body.initializers() {
            let value = self.body.value(vid);
            let promoted = out.create_value(value.dtype(), value.shape().to_vec());
            if let Some(name) = &value.name {
                out.value_mut(promoted).set_name(Some(name.clone()));
            }
            out.set_initializer(promoted, weight.clone());
            remap.insert(vid, promoted);
        }

        // 5. Decide which state outputs can be written directly by their
        //    producer (the common recurrent case) versus needing an Identity
        //    (a pass-through of a formal/capture/initializer).
        let mut direct_state_out: HashSet<ValueId> = HashSet::new();
        let mut identity_state_out: Vec<(ValueId, ValueId)> = Vec::new();
        for (k, &parent_state_out) in self.state_outputs.iter().enumerate() {
            let body_out = self.body.outputs()[k];
            let producible = self
                .body
                .try_value(body_out)
                .is_some_and(|v| v.producer.is_some());
            if producible && !remap.contains_key(&body_out) && direct_state_out.insert(body_out) {
                // The producing body node will write straight into the parent
                // present-state value; no copy node needed.
                remap.insert(body_out, parent_state_out);
            } else {
                identity_state_out.push((body_out, parent_state_out));
            }
        }

        // 6. Every remaining body-produced value gets a fresh, anonymous parent
        //    value. This is where interior SSA and scan outputs get their ids.
        for (vid, value) in self.body.values().iter() {
            if remap.contains_key(&vid) || value.producer.is_none() {
                continue;
            }
            let fresh = out.create_value(value.dtype(), value.shape().to_vec());
            remap.insert(vid, fresh);
        }

        // 7. Clone body nodes into the parent in topological order with remapped
        //    edges. Topo order is well-defined because the body is acyclic.
        let order = self
            .body
            .topological_order()
            .expect("scan body must be acyclic");
        for nid in order {
            let bn = self.body.node(nid);
            let inputs = bn
                .inputs
                .iter()
                .map(|slot| slot.map(|v| remap[&v]))
                .collect();
            let outputs = bn
                .outputs
                .iter()
                .map(|slot| slot.map(|v| remap[&v]))
                .collect();
            let mut nn =
                Node::new_with_output_slots(NodeId(0), bn.op_type.clone(), inputs, outputs);
            nn.name = bn.name.clone();
            nn.domain = bn.domain.clone();
            nn.overload = bn.overload.clone();
            nn.version = bn.version;
            nn.attributes = bn.attributes.clone();
            nn.doc_string = bn.doc_string.clone();
            out.insert_node(nn);
        }

        // 8. Pass-through state outputs get an Identity from their bound value.
        for (body_out, parent_state_out) in identity_state_out {
            let src = remap[&body_out];
            out.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(src)],
                vec![parent_state_out],
            ));
        }

        // 9. Scan outputs get an Unsqueeze re-adding the size-1 scan axis to
        //    match the Scan's declared scan-output rank.
        for (m, (&parent_scan_out, &axis)) in
            self.scan_outputs.iter().zip(&self.output_axes).enumerate()
        {
            let src = remap[&self.body.outputs()[num_state + m]];
            self.emit_unsqueeze(out, src, parent_scan_out, axis);
        }

        // 10. Delete the Scan node and drop its subgraph entries so a recycled
        //     NodeId can never re-inherit the stale body.
        out.remove_node(self.scan_id);
        out.retain_subgraphs(|(owner, _), _| *owner != self.scan_id);
    }

    /// Emit `Squeeze(parent_scan_in, axes=[axis])` and return its output value.
    fn emit_squeeze(&self, out: &mut Graph, parent_scan_in: ValueId, axis: usize) -> ValueId {
        let (dtype, mut shape) = {
            let v = out.value(parent_scan_in);
            (v.dtype(), v.shape().to_vec())
        };
        if axis < shape.len() {
            shape.remove(axis);
        }
        let squeezed = out.create_value(dtype, shape);
        out.insert_node(squeeze_like("Squeeze", parent_scan_in, squeezed, axis));
        squeezed
    }

    /// Emit `Unsqueeze(src, axes=[axis]) -> parent_scan_out`.
    fn emit_unsqueeze(&self, out: &mut Graph, src: ValueId, parent_scan_out: ValueId, axis: usize) {
        out.insert_node(squeeze_like("Unsqueeze", src, parent_scan_out, axis));
    }
}

/// Build a `Squeeze`/`Unsqueeze` node using the opset-1 attribute form of
/// `axes`, pinned via `version` so the merged graph resolves it regardless of
/// the parent's model-level opset.
fn squeeze_like(op: &str, input: ValueId, output: ValueId, axis: usize) -> Node {
    let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
    node.version = Some(1);
    node.attributes
        .insert("axes".to_string(), Attribute::Ints(vec![axis as i64]));
    node
}

/// Whether a subgraph body itself contains control-flow subgraphs (which PR-1
/// intentionally does not descend into).
fn body_has_nested_control_flow(body: &Graph) -> bool {
    if !body.subgraphs().is_empty() {
        return true;
    }
    body.nodes().iter().any(|(_, node)| {
        node.attributes
            .values()
            .any(|attr| matches!(attr, Attribute::Graph(_) | Attribute::Graphs(_)))
    })
}

/// The names of a body's lexical captures: producer-less, named values that are
/// neither formals nor local initializers (mirrors `ChildExecutor::new`).
fn body_capture_names(body: &Graph) -> Vec<String> {
    let formal_set: HashSet<ValueId> = body.inputs().iter().copied().collect();
    body.values()
        .iter()
        .filter_map(|(vid, value)| {
            (value.producer.is_none()
                && !formal_set.contains(&vid)
                && !body.initializers().contains_key(&vid))
            .then(|| value.name.clone())
            .flatten()
        })
        .collect()
}

/// Map each parent value name to its [`ValueId`] for capture resolution.
fn parent_name_index(graph: &Graph) -> HashMap<String, ValueId> {
    let mut index = HashMap::new();
    for (vid, value) in graph.values().iter() {
        if let Some(name) = &value.name {
            index.entry(name.clone()).or_insert(vid);
        }
    }
    index
}

/// Collect the present (non-omitted) value ids of a node input slice, or `None`
/// if any slot is empty (ONNX forbids omitted Scan state/scan inputs).
fn collect_present(slots: &[Option<ValueId>]) -> Option<Vec<ValueId>> {
    slots.iter().copied().collect()
}

#[cfg(test)]
mod tests;
