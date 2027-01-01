//! Two independent opset-24 TensorScatter writes share a start vector.
//! Storage aliasing belongs to the active bindings, never to the wire.
use super::*;

nxrt_ir::define_operator!(pub(in crate::drift::graph) TensorPair,crate::drift::DRIFT_DOMAIN,"TensorScatterPair",1,
    inputs [past_a,update_a,past_b,update_b],optional [starts],
    outputs [present_a,present_b],optional [],
    attributes [axis:i64="axis"=>return None,circular:i64="circular"=>0]);

// A disabled graph rewrite must still have a standalone path when
// session partitioning separates the two casts from their writers.
pub(in crate::drift::graph) fn standalone(g: &Graph, n: &Node) -> bool {
    let check = || -> Option<()> {
        if !crate::scatter::is_tensor_scatter(n, g.effective_opset(n)?)
            || !n.overload.is_empty()
            || n.has_runtime_artifact()
        {
            return None;
        }
        let (data, update, starts) = match n.inputs() {
            [Some(d), Some(u)] => (*d, *u, None),
            [Some(d), Some(u), s] => (*d, *u, *s),
            _ => return None,
        };
        let [Some(out)] = n.outputs() else {
            return None;
        };
        let dtype = g.try_value(data)?.dtype();
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
        ) || g.try_value(update)?.dtype() != dtype
            || g.try_value(*out)?.dtype() != dtype
        {
            return None;
        }
        // Grouped attention can compute a live BNSH capacity via Slice.
        // Only the sequence extent may vary. The concrete specialization
        // repeats all bounds and layout checks before selecting a writer.
        let dims = g.value(data).tensor_shape()?;
        if dtype == DataType::Float32 && dims.len() == 4 && !dims[2].is_static() {
            let delta = g.value(update).tensor_shape()?;
            if crate::scatter::tensor_scatter_axis_mode(n, 4)? != (2, false)
                || delta.len() != 4
                || delta[2].as_static()? == 0
                || [0, 1, 3]
                    .into_iter()
                    .any(|i| !dims[i].is_static() || dims[i] != delta[i])
                || g.value(*out).shape() != dims
                || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, n)
                || starts.is_some_and(|v| {
                    g.value(v).dtype() != DataType::Int64 || g.value(v).shape() != [dims[0]]
                })
            {
                return None;
            }
            return Some(());
        }
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for v in n.input_values().chain(n.output_values()) {
            tensor(g, v).ok()?;
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
        }
        let shape = logical_shape(g, data).ok()?;
        if logical_shape(g, *out).ok()? != shape {
            return None;
        }
        if let Some(v) = starts
            && g.try_value(v)?.dtype() != DataType::Int64
        {
            return None;
        }
        let idx = starts.map(|v| logical_shape(g, v)).transpose().ok()?;
        crate::scatter::parse_tensor_scatter_geometry(
            n,
            &shape,
            &logical_shape(g, update).ok()?,
            idx.as_deref(),
            dtype,
            false,
        )
        .ok()?;
        Some(())
    };
    check().is_some()
}

impl TensorPair {
    pub(in crate::drift::graph) fn call(self) -> Node {
        let n = self.into_node();
        if self.starts.is_some() {
            n
        } else {
            n.with_inputs(vec![
                Some(self.past_a),
                Some(self.update_a),
                Some(self.past_b),
                Some(self.update_b),
            ])
        }
    }

    // Reuse the standard shader's attribute decoder and checked geometry.
    // The descriptor is derived entirely from the call, with no source IDs.
    pub(in crate::drift::graph) fn descriptor(&self) -> Node {
        let mut n = Node::new(NodeId(0), "TensorScatter", vec![], vec![]);
        n.attributes
            .insert("axis".into(), nxrt_ir::Attribute::Int(self.axis));
        if self.circular == 1 {
            n.attributes
                .insert("mode".into(), nxrt_ir::Attribute::String("circular".into()));
        }
        n
    }
    fn valid(&self, g: &Graph) -> Option<()> {
        if !matches!(self.circular, 0 | 1) || self.axis <= 0 || self.present_a == self.present_b {
            return None;
        }
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        let check = |v, dtype, shape: &[usize]| -> Option<()> {
            if g.try_value(v)?.dtype() != dtype || logical_shape(g, v).ok()? != shape {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, v).ok()?;
            Some(())
        };
        let dtype = g.try_value(self.past_a)?.dtype();
        let update = g.try_value(self.update_a)?.dtype();
        if update != dtype && update != DataType::Float32 {
            return None;
        }
        let shape = logical_shape(g, self.past_a).ok()?;
        let upd = logical_shape(g, self.update_a).ok()?;
        for id in [self.past_a, self.past_b, self.present_a, self.present_b] {
            check(id, dtype, &shape)?
        }
        for id in [self.update_a, self.update_b] {
            check(id, update, &upd)?
        }
        let idx = [*shape.first()?];
        if let Some(v) = self.starts {
            check(v, DataType::Int64, &idx)?
        }
        let geometry = crate::scatter::parse_tensor_scatter_geometry(
            &self.descriptor(),
            &shape,
            &upd,
            self.starts.map(|_| idx.as_slice()),
            dtype,
            dtype != update,
        )
        .ok()?;
        geometry.aligned_vector.then_some(())
    }

    pub(in crate::drift::graph) fn candidate(
        g: &Graph,
        a: NodeId,
        b: NodeId,
        casts: &HashMap<ValueId, ValueId>,
    ) -> Option<(Self, selection::Candidate)> {
        let mut body = vec![a];
        let mut ports = |id| {
            let n = g.node(id);
            let (data, updates, starts) = match n.inputs() {
                [Some(d), Some(u)] => (*d, *u, None),
                [Some(d), Some(u), s] => (*d, *u, *s),
                _ => return None,
            };
            let out = n.outputs()[0]?;
            if g.value(data).dtype() != g.value(updates).dtype()
                || (!selection::observable(g, out) && g.consumers(out).is_empty())
            {
                return None;
            }
            let src = if let Some(&v) = casts.get(&updates) {
                body.push(g.value(updates).producer()?);
                v
            } else {
                updates
            };
            let mode =
                crate::scatter::tensor_scatter_axis_mode(n, logical_shape(g, data).ok()?.len())?;
            Some((data, src, starts, out, mode))
        };
        let (past_a, update_a, starts, present_a, (axis, circular)) = ports(a)?;
        let (past_b, update_b, other, present_b, mode) = ports(b)?;
        // A pair must read two independent versions. Selection permits
        // internal edges, but this signature cannot express a second
        // writer reading the first result, even through a folded Cast.
        if starts != other || mode != (axis, circular) || [past_b, update_b].contains(&present_a) {
            return None;
        }
        let op = Self {
            past_a,
            update_a,
            past_b,
            update_b,
            starts,
            present_a,
            present_b,
            axis: axis as i64,
            circular: i64::from(circular),
        };
        op.valid(g)?;
        Some((
            op,
            selection::Candidate::new(b, body).publish([present_a, present_b]),
        ))
    }
}

pub(super) struct Kernel;
impl nxrt_ep_api::registry::KernelSpec for Kernel {
    type Op<'g> = TensorPair;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &TensorPair, g: &Graph) -> bool {
        op.valid(g).is_some()
    }
}

pub(crate) struct FuseTensorPair;
impl OptimizationPass for FuseTensorPair {
    fn name(&self) -> &str {
        "DriftTensorScatterFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        rewrite_pairs(g, scatter_pairs::Kind::Tensor, "TensorScatter")
    }
}
pub(crate) struct FuseElementsPair;
impl OptimizationPass for FuseElementsPair {
    fn name(&self) -> &str {
        "DriftScatterElementsFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        rewrite_pairs(g, scatter_pairs::Kind::Elements, "ScatterElements")
    }
}
fn rewrite_pairs(
    g: &mut Graph,
    kind: scatter_pairs::Kind,
    standard: &str,
) -> nxrt_ir::graph_rewrite::Result<()> {
    if g.nodes()
        .values()
        .filter(|n| n.is_default_domain() && n.op_type == standard)
        .take(2)
        .count()
        < 2
    {
        return Ok(());
    }
    // Symbolic partitions negotiate aliasing before specialization.
    if has_symbolic_shapes(g) {
        return Ok(());
    }
    let Ok(order) = g.topological_order() else {
        return Ok(());
    };
    let casts = packed_scatter_casts(g, &[]);
    let mut selection = selection::Selection::new(g, &order);
    let mut skipped = std::collections::HashSet::new();
    let mut calls = Vec::new();
    for p in scatter_pairs::discover(g, &order, &skipped, &casts, &Default::default()) {
        if p.kind != kind {
            continue;
        }
        let proposal = match kind {
            scatter_pairs::Kind::Tensor => {
                TensorPair::candidate(g, p.first, p.anchor, &casts).map(|(op, r)| (op.call(), r))
            }
            scatter_pairs::Kind::Elements => ElementsPair::candidate(g, p.first, p.anchor, &casts)
                .map(|(op, r)| (op.into_node(), r)),
        };
        let Some((call, region)) = proposal else {
            continue;
        };
        // Readers such as Attention may require a flat output binding.
        // Leave their layout decisions to whole-partition compilation.
        if call
            .output_values()
            .any(|v| !g.outputs().contains(&v) || !g.consumers(v).is_empty())
        {
            continue;
        }

        if unique_inputs(&call) && selection.commit(region, &mut skipped, || true) {
            calls.push((p.anchor, call));
        }
    }
    if !calls.is_empty() {
        *g = selection
            .rewrite_specialized::<emission::private::Kind, _>(
                [],
                |_| calls.into_iter(),
                encoded_parameter,
            )?
            .finish()?
            .into_owned();
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, static_shape};

    fn source(starts: bool, circular: bool) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 24);
        let mut inputs = vec![];
        let idx = starts.then(|| g.create_value(DataType::Int64, static_shape([2])));
        for i in 0..2 {
            let past = g.create_value(DataType::Float32, static_shape([2, 2, 8, 4]));
            let update = g.create_value(DataType::Float32, static_shape([2, 2, 3, 4]));
            let present = g.create_value(DataType::Float32, static_shape([2, 2, 8, 4]));
            inputs.extend([past, update]);
            let mut ports = vec![Some(past), Some(update)];
            if starts || i == 1 {
                ports.push(idx)
            }
            let mut node = Node::new(NodeId(i), "TensorScatter", ports, vec![present]);
            node.attributes
                .insert("axis".into(), Attribute::Int(if i == 0 { -2 } else { 2 }));
            if circular {
                node.attributes
                    .insert("mode".into(), Attribute::String("circular".into()));
            }
            g.insert_node(node);
            g.add_output(present);
        }
        inputs.extend(idx);
        g.set_inputs(inputs);
        g
    }

    #[test]
    fn terminal_layout_survives_reload_without_donating_the_past() -> anyhow::Result<()> {
        let mut g = source(true, false);
        assert_eq!(terminal_cache_layouts(&g)?.len(), 4);
        FuseTensorPair.run(&mut g, &PassContext::new())?;
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g))?;
        drop(g);
        let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        let [a, b] = [g.inputs()[0], g.inputs()[2]];
        let [x, y] = [g.outputs()[0], g.outputs()[1]];
        let layout = plan::lowered(&g, true)?.unwrap().layout;
        assert!(layout.aliased_inputs.is_empty());
        assert!(layout.in_place_scatter_outputs.is_empty());
        for edge in [a, b, x, y] {
            assert_eq!(layout.flat_cache_layouts[&edge].shape(), [1, 1, 1, 128]);
        }
        drop(layout);

        // A reader of A still expects the logical layout. It does not
        // prevent a flat binding on the independent B side.
        for input in [a, x] {
            let mut shared = g.clone();
            let out = shared.create_value(DataType::Float32, static_shape([2, 2, 8, 4]));
            shared.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(input)],
                vec![out],
            ));
            shared.add_output(out);
            let ports = terminal_cache_layouts(&shared)?;
            assert_eq!(ports.len(), 2);
            assert!(ports.contains_key(&b) && ports.contains_key(&y));
        }
        g.set_opset_import(crate::drift::DRIFT_DOMAIN, 2);
        assert!(terminal_cache_layouts(&g)?.is_empty());
        Ok(())
    }

    #[test]
    fn tensor_pair_requires_independent_matching_writers() -> anyhow::Result<()> {
        let mut g = source(true, false);
        // The control arm separates Cast from TensorScatter. Check that
        // port-only upgrades preserve the writer even at opset 24.
        let mut narrow = g.clone();
        let first = narrow.node(NodeId(0)).clone();
        for v in first.input_values().take(2).chain(first.output_values()) {
            let mut shape = logical_shape(&narrow, v)?;
            shape[3] = 8;
            narrow
                .value_mut(v)
                .set_tensor_facts(DataType::Float16, static_shape(shape));
        }
        let resolved = |n: &Node, supported| {
            crate::registry::GraphOp::resolve_converted(&narrow, n, 29, || supported).is_some()
        };
        assert!(resolved(&first, true));
        assert!(!resolved(&first, false));
        let mut wrong = first.clone();
        wrong
            .attributes
            .insert("mode".into(), Attribute::String("circular".into()));
        assert!(!resolved(&wrong, true));
        let mut chained = g.clone();
        chained.replace_input(NodeId(1), 0, Some(chained.outputs()[0]));
        assert!(TensorPair::candidate(&chained, NodeId(0), NodeId(1), &HashMap::new()).is_none());
        let mut mode = g.clone();
        mode.node_mut(NodeId(1))
            .attributes_mut()
            .insert("mode".into(), Attribute::String("circular".into()));
        let mut index = g.clone();
        let v = index.create_value(DataType::Int64, static_shape([2]));
        index.add_input(v);
        index.replace_input(NodeId(1), 2, Some(v));
        for mut reject in [chained, mode, index] {
            FuseTensorPair.run(&mut reject, &PassContext::new())?;
            assert_eq!(reject.nodes().len(), 2);
        }
        FuseTensorPair.run(&mut g, &PassContext::new())?;
        assert_eq!(g.nodes().len(), 1);
        let id = g.nodes().keys().next().unwrap();
        assert!(standalone_graph_op(&g, g.node(id)));
        assert!(discover_host_alias_pairs(&g).is_empty());
        for (key, value) in [("axis", 0), ("axis", 1), ("circular", 2)] {
            let mut bad = g.clone();
            bad.node_mut(id)
                .attributes_mut()
                .insert(key.into(), Attribute::Int(value));
            assert!(!admits_source(&bad));
        }
        Ok(())
    }

    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_reloaded_tensor_pair_checks_both_caches() -> anyhow::Result<()> {
        use crate::drift::tests::decoder_block::host_run;
        for (explicit, circular, starts) in [
            (false, false, [0_i64, 0]),
            (true, false, [2, 5]),
            (true, true, [6, (1_i64 << 35) + 1]),
        ] {
            check_replay(
                source(explicit, circular),
                crate::fusion::Rules::DriftTensorScatterPair,
                "TensorScatterPair",
                |exe| {
                    let mut values = vec![
                        vec![-1.; 128],
                        (0..48).map(|i| i as f32).collect(),
                        vec![-2.; 128],
                        (100..148).map(|i| i as f32).collect(),
                        vec![0.; 4],
                        vec![0.; 128],
                        vec![0.; 128],
                        vec![f32::NAN],
                    ];
                    let ins: &[usize] = if explicit {
                        &[0, 1, 2, 3, 4]
                    } else {
                        &[0, 1, 2, 3]
                    };
                    let outs: &[usize] = if explicit { &[5, 6, 7] } else { &[5, 6] };
                    let encode = |idx: [i64; 2]| {
                        idx.into_iter()
                            .flat_map(|x| {
                                [f32::from_bits(x as u32), f32::from_bits((x >> 32) as u32)]
                            })
                            .collect()
                    };
                    if explicit {
                        values[4] = encode([0, if circular { -1 } else { 6 }]);
                        host_run(exe, &mut values, ins, outs)?;
                        assert_eq!(values[7], [1.]);
                    }
                    values[4] = encode(starts);
                    host_run(exe, &mut values, ins, outs)?;
                    if explicit {
                        assert_eq!(values[7], [0.]);
                    }
                    for side in 0..2 {
                        let mut want = values[2 * side].clone();
                        for (i, &value) in values[2 * side + 1].iter().enumerate() {
                            let row = i / 12;
                            let dst = (row * 8 + (starts[row / 2] as usize + (i / 4) % 3) % 8) * 4
                                + i % 4;
                            want[dst] = value;
                        }
                        assert_eq!(values[5 + side], want);
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }
}
