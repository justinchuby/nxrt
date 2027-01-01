//! Admit complete decoded graphs without invoking compound discovery.
use super::*;

// Emission still verifies the actual weight spans and output geometry.
fn runtime_step(graph: &Graph, node: &Node, subgroup: bool) -> Option<Operation> {
    if node.domain() != nxrt_ir::RUNTIME_DOMAIN
        || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(graph, node)
    {
        return None;
    }
    if node.op_type == nxrt_ir::sample_logits::OP {
        return direct::select(graph, node, subgroup, direct::Route::Replay);
    }
    let version = graph.effective_opset(node)?;
    if crate::packed_matmul::admits_replay(graph, node, version).is_some() {
        return Some(Operation::Standard);
    }
    if !crate::packed_grouped::accepts_graph_at(node, version) {
        return None;
    }
    let [Some(y)] = node.outputs() else {
        return None;
    };
    if graph.try_value(*y)?.tensor_dtype()? != DataType::Float32 {
        return None;
    }
    let mut shapes = Vec::new();
    let mut types = Vec::new();
    for id in node.input_values() {
        let v = graph.try_value(id)?;
        shapes.push(v.tensor_shape()?.to_vec());
        types.push(v.tensor_dtype()?);
    }
    crate::packed_grouped::admit(node, &shapes, &types).ok()?;
    Some(Operation::Standard)
}

// Check edges, not adjacency in a particular topological order. Exposed raw
// logits and biased scores remain outputs. A branch may end at any stage.
// A second reader, gate or shared activation can enable a compound kernel.
fn independent_head(g: &Graph, n: &Node) -> bool {
    let ([Some(x), Some(_)], [Some(raw)]) = (n.inputs(), n.outputs()) else {
        return false;
    };
    let activation = g.value(*x);
    if g.uses(*x).len() != 1
        || !(g.inputs().contains(x)
            || activation
                .producer()
                .is_some_and(|id| g.node(id).domain() == crate::drift::DRIFT_DOMAIN))
    {
        return false;
    }
    let mut value = *raw;
    if let [(id, _)] = g.uses(value).as_slice() {
        let add = g.node(*id);
        if add.is_default_domain() && add.op_type == "Add" {
            // A second live projection feeding Add is a join, not a bias.
            if add
                .input_values()
                .any(|v| v != value && g.value(v).producer().is_some())
            {
                return false;
            }
            let [Some(y)] = add.outputs() else {
                return false;
            };
            value = *y;
        }
    }
    // The ordinary step loop checks the full schemas of the Add and sampler.
    match g.uses(value).as_slice() {
        [] => true,
        [(id, 0)] => {
            let next = g.node(*id);
            crate::sample_logits::accepts_graph(g, next)
                && next.output_values().all(|v| g.uses(v).is_empty())
        }
        _ => false,
    }
}

/// Replay typed calls, simple arithmetic, validated cache reads and state convolution. Other standard
/// nodes still need layout planning and source discovery. Never bypass
/// discovery for a plain standard graph.
pub(in crate::drift::graph) fn lowered(
    graph: &Graph,
    subgroup: bool,
) -> Result<Option<LoweringPlan<'_>>> {
    if graph.num_nodes() == 1
        && let Some((anchor, node)) = graph.nodes().iter().next()
        && let Some(op) = runtime_step(graph, node, subgroup)
    {
        let layout = Layout::new(graph, &[anchor], subgroup)?;
        let program =
            crate::drift::graph::emission::private::Revision::borrowed(&layout.selection)?;
        return Ok(Some(LoweringPlan {
            layout,
            steps: vec![Step { anchor, op }],
            program,
        }));
    }
    let private = graph
        .nodes()
        .values()
        .any(|n| n.domain() == crate::drift::DRIFT_DOMAIN);
    let projection =
        |n: &Node| n.domain() == nxrt_ir::RUNTIME_DOMAIN && n.op_type == nxrt_ir::packed_matmul::OP;
    if !private && !graph.nodes().values().any(projection) {
        return Ok(None);
    }
    if graph
        .outputs()
        .iter()
        .any(|&id| graph.value(id).dtype() == DataType::Bool)
    {
        return Ok(None);
    }
    // A single private call does not prove that neighbouring source
    // expressions have been prepared. Preserve Swish and Snake opportunities
    // without running the pattern matcher on terminal arithmetic.
    if nxrt_optimizer::standard_fusion::LocalSwish::applicable(graph)
        || graph.nodes().values().any(|n| {
            n.is_default_domain()
                && n.op_type == "Sin"
                && n.output_values().any(|wave| {
                    graph.consumers(wave).iter().any(|&id| {
                        let square = graph.node(id);
                        square.is_default_domain()
                            && square.op_type == "Mul"
                            && square.inputs() == [Some(wave), Some(wave)]
                    })
                })
        })
    {
        return Ok(None);
    }
    let order = graph
        .topological_order()
        .map_err(|e| invalid(format!("Invalid lowered graph order: {e:?}")))?;
    let mut layout = Layout::new(graph, &order, subgroup)?;
    let packed = packed_attention_casts(graph);
    let filters = half_conv_weight_casts(graph);
    let mut steps = Vec::with_capacity(order.len());
    let mut pairs = Vec::new();
    let mut recurrent = false;
    for &anchor in &order {
        let n = graph.node(anchor);
        if fixed_parameter(graph, n)
            || matches!(n.outputs(), [Some(id)] if packed.contains_key(id) || filters.contains_key(id) || layout.grouped_banks.contains_key(id))
        {
            continue;
        }
        let op = if projection(n) {
            let Some(op) = runtime_step(graph, n, subgroup) else {
                return Ok(None);
            };
            if !independent_head(graph, n) {
                return Ok(None);
            }
            op
        } else if let Some(op) = direct::select(graph, n, subgroup, direct::Route::Replay) {
            recurrent |= matches!(&op, Operation::Direct(Direct::Recurrence(_)));
            op
        } else if n.is_default_domain() {
            if replay_standard(graph, n).is_none() {
                return Ok(None);
            }
            Operation::Standard
        } else {
            match fixed::select(graph, n) {
                Some(fixed::Kernel::Pair(op)) => pairs.push(op),
                Some(fixed::Kernel::Routed(op)) => pairs.push(op.projection()),
                Some(_) => {}
                None => return Ok(None),
            }
            Operation::Fixed(anchor)
        };
        steps.push(Step { anchor, op });
    }
    if recurrent {
        layout.recurrent_layouts = recurrent_boundary_layouts(graph, subgroup)?;
    }
    layout.packed_cache_casts = packed;
    layout.half_conv_casts = filters;
    for op in pairs {
        layout.pair_layout(op.ports(graph)?)?;
    }
    let program = crate::drift::graph::emission::private::Revision::borrowed(&layout.selection)?;
    Ok(Some(LoweringPlan {
        layout,
        steps,
        program,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, RUNTIME_DOMAIN, packed_matmul, static_shape};

    fn restored(g: Graph) -> anyhow::Result<Graph> {
        g.validate().unwrap();
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?;
        drop(g);
        Ok(nxrt_loader::load_model_ir_bytes(
            &bytes,
            &Default::default(),
        )?)
    }

    fn private_activation(g: &mut Graph) -> ValueId {
        g.set_opset_import("", 29);
        g.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
        let [x, alpha, gain, output] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 32])));
        for id in [x, alpha, gain] {
            g.add_input(id);
        }
        g.insert_node(
            snake::Snake {
                x,
                alpha,
                gain,
                output,
            }
            .into_node(),
        );
        output
    }

    #[test]
    fn independent_heads_replay_without_claiming_shared_projections() -> anyhow::Result<()> {
        let mut g = Graph::new();
        g.set_opset_import(RUNTIME_DOMAIN, 1);
        let branches = [private_activation(&mut g), private_activation(&mut g)];
        let mut outputs = Vec::new();
        for x in branches {
            let w = g.create_value(DataType::Uint8, static_shape([136]));
            g.add_input(w);
            let y = g.create_value(DataType::Float32, static_shape([1, 4]));
            let mut head = Node::new(
                NodeId(0),
                packed_matmul::OP,
                vec![Some(x), Some(w)],
                vec![y],
            )
            .with_domain(RUNTIME_DOMAIN);
            head.attributes
                .insert("format".into(), Attribute::String("gguf:q8_0".into()));
            head.attributes
                .insert("shape".into(), Attribute::Ints(vec![4, 32]));
            g.insert_node(head);
            outputs.push(y);
        }
        g.set_outputs(outputs);
        let mut g = restored(g)?;
        let plan = lowered(&g, true)?.expect("two independent heads");
        assert_eq!(plan.steps.len(), 4);
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| matches!(s.op, Operation::Fixed(_)))
                .count(),
            2
        );
        drop(plan);
        let [a, b] = [0, 1].map(|i| g.value(g.outputs()[i]).producer().unwrap());
        let shared = g.node(a).inputs()[0];
        let mut bad = g.clone();
        bad.replace_input(b, 0, shared);
        assert!(lowered(&bad, true)?.is_none());
        let mut joined = g.clone();
        let sum = joined.create_value(DataType::Float32, static_shape([1, 4]));
        joined.insert_node(Node::new(
            NodeId(0),
            "Add",
            g.outputs().iter().copied().map(Some).collect(),
            vec![sum],
        ));
        joined.add_output(sum);
        assert!(lowered(&joined, true)?.is_none());
        let weight = g.node(b).inputs()[1].unwrap();
        g.value_mut(weight).set_shape(static_shape([132]));
        assert!(lowered(&g, true)?.is_none());
        Ok(())
    }

    #[test]
    fn terminal_sequence_bindings_survive_reload_and_guard_geometry() -> anyhow::Result<()> {
        for name in ["Attention", "LinearAttention", "CausalConvWithState"] {
            let mut g = Graph::new();
            let other = private_activation(&mut g);
            g.add_output(other);
            let conv = name == "CausalConvWithState";
            let shape = if name == "Attention" {
                static_shape([1, 1, 2, 8])
            } else {
                static_shape([1, 2, 8])
            };
            let mut slots = Vec::new();
            for i in 0..if conv { 2 } else { 3 } {
                let x = g.create_value(
                    DataType::Float32,
                    if conv && i == 1 {
                        static_shape([2, 1, 3])
                    } else {
                        shape.clone()
                    },
                );
                g.add_input(x);
                slots.push(Some(x));
            }
            let y = g.create_value(DataType::Float32, shape);
            let mut outputs = vec![y];
            if name == "LinearAttention" {
                let state = static_shape([1, 1, 8, 8]);
                let past = g.create_value(DataType::Float32, state.clone());
                g.add_input(past);
                slots.push(Some(past));
                outputs.push(g.create_value(DataType::Float32, state));
            }
            if conv {
                outputs.push(g.create_value(DataType::Float32, static_shape([1, 2, 2])));
            }
            for &id in &outputs {
                g.add_output(id);
            }
            let mut n = Node::new(NodeId(0), name, slots, outputs);
            if name == "LinearAttention" {
                for key in ["q_num_heads", "kv_num_heads"] {
                    n.attributes.insert(key.into(), Attribute::Int(1));
                }
                n.attributes
                    .insert("update_rule".into(), Attribute::String("linear".into()));
            }
            g.insert_node(n);
            let mut g = restored(g)?;
            let y = g.outputs()[1];
            let id = g.value(y).producer().unwrap();
            let node = g.node(id);
            let plan = lowered(&g, true)?.unwrap_or_else(|| panic!("{name} did not replay"));
            let source = direct::select(&g, node, true, direct::Route::Source);
            let step = plan.steps.iter().find(|s| s.anchor == id).unwrap();
            let (Some(Operation::Direct(a)), Operation::Direct(b)) = (source, &step.op) else {
                panic!("{name}")
            };
            assert_eq!(std::mem::discriminant(&a), std::mem::discriminant(b));
            drop(plan);
            if !conv {
                let mut consumed = g.clone();
                let extra = consumed.create_value(DataType::Float32, g.value(y).shape().to_vec());
                consumed.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![extra]));
                consumed.add_output(extra);
                assert!(lowered(&consumed, true)?.is_none(), "{name}");
            }
            let mut bad = g.clone();
            bad.node_mut(id).set_overload("unknown");
            assert!(lowered(&bad, true)?.is_none(), "{name}");
            if name == "LinearAttention" {
                let mut wrong_state = g.clone();
                wrong_state
                    .value_mut(g.outputs()[2])
                    .set_shape(static_shape([1, 1, 8, 7]));
                assert!(lowered(&wrong_state, true)?.is_none());
            }
            g.value_mut(y).set_shape(static_shape([1, 2, 7]));
            assert!(lowered(&g, true)?.is_none(), "{name}");
        }
        Ok(())
    }
}
