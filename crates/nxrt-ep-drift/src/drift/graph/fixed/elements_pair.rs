//! Two overwrite scatters with one INT64 position per update row.
//! The call captures broadcast semantics. Only live bindings may donate storage.
use super::*;
nxrt_ir::define_operator!(pub(in crate::drift::graph) ElementsPair,crate::drift::DRIFT_DOMAIN,"ScatterElementsPair",1,
 inputs [past_a,update_a,past_b,update_b,positions],optional [],
 outputs [present_a,present_b],optional [],attributes [axis:i64="axis"=>return None]);

impl ElementsPair {
    fn valid(&self, g: &Graph) -> Option<()> {
        let axis = usize::try_from(self.axis).ok()?;
        let shape = logical_shape(g, self.past_a).ok()?;
        let upd = logical_shape(g, self.update_a).ok()?;
        let dtype = g.try_value(self.past_a)?.dtype();
        let align = match dtype {
            DataType::Float32 => 4,
            DataType::Float16 => 8,
            DataType::Float8E4M3FN => 16,
            _ => return None,
        };
        if self.present_a == self.present_b
            || shape.len() > 4
            || shape.len() != upd.len()
            || axis >= shape.len().checked_sub(1)?
            || !shape.last()?.is_multiple_of(align)
            || upd[axis] > shape[axis]
            || shape
                .iter()
                .zip(&upd)
                .enumerate()
                .any(|(i, (a, b))| i != axis && a != b)
        {
            return None;
        }
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        let check = |v, t, s: &[usize]| -> Option<()> {
            let count = nxrt_ir::checked_numel(s)?;
            if count == 0
                || count > (i32::MAX - 3) as usize
                || g.try_value(v)?.dtype() != t
                || logical_shape(g, v).ok()? != s
            {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, v).ok()?;
            Some(())
        };
        for v in [self.past_a, self.past_b, self.present_a, self.present_b] {
            check(v, dtype, &shape)?;
        }
        for v in [self.update_a, self.update_b] {
            check(v, DataType::Float32, &upd)?;
        }
        let mut idx = vec![1; shape.len()];
        idx[axis] = upd[axis];
        check(self.positions, DataType::Int64, &idx)
    }
    pub(in crate::drift::graph) fn candidate(
        g: &Graph,
        a: NodeId,
        b: NodeId,
        casts: &HashMap<ValueId, ValueId>,
    ) -> Option<(Self, selection::Candidate)> {
        let mut body = vec![a];
        let mut bypass = Vec::new();
        let mut ports = |id| {
            let n = g.node(id);
            let ([Some(d), Some(i), Some(u)], [Some(o)]) = (n.inputs(), n.outputs()) else {
                return None;
            };
            let version = g.effective_opset(n)?;
            if !crate::scatter::is_scatter_elements(n, version)
                || n.attributes
                    .keys()
                    .any(|k| !matches!(k.as_str(), "axis" | "reduction"))
                || nxrt_ir::scatter::ScatterReduction::parse(n, version).ok()?
                    != nxrt_ir::scatter::ScatterReduction::None
                || g.value(*d).dtype() != g.value(*u).dtype()
                || logical_shape(g, *i).ok()? != logical_shape(g, *u).ok()?
                || (!selection::observable(g, *o) && g.consumers(*o).is_empty())
            {
                return None;
            }
            let axis = crate::scatter::elements_axis(n, logical_shape(g, *d).ok()?.len())?;
            let p = g.value(*i).producer()?;
            let expand = g.node(p);
            let (pos, _, _) = scatter_index_expand(g, expand, g.effective_opset(expand)?)?;
            if selection::observable(g, *i) || g.consumers(*i).iter().any(|&r| r != a && r != b) {
                bypass.push((id, p));
            } else if !body.contains(&p) {
                body.push(p);
            }
            let src = if let Some(&v) = casts.get(u) {
                body.push(g.value(*u).producer()?);
                v
            } else {
                *u
            };
            Some((*d, src, pos, *o, axis))
        };
        let (past_a, update_a, positions, present_a, axis) = ports(a)?;
        let (past_b, update_b, other, present_b, axis_b) = ports(b)?;
        if positions != other || axis != axis_b || [past_b, update_b].contains(&present_a) {
            return None;
        }
        let op = Self {
            past_a,
            update_a,
            past_b,
            update_b,
            positions,
            present_a,
            present_b,
            axis: axis as i64,
        };
        op.valid(g)?;
        let mut region = selection::Candidate::new(b, body).publish([present_a, present_b]);
        for (reader, p) in bypass {
            region = region.bypass_producer(reader, p);
        }
        Some((op, region))
    }
}
pub(super) struct Kernel;
impl nxrt_ep_api::registry::KernelSpec for Kernel {
    type Op<'g> = ElementsPair;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &ElementsPair, g: &Graph) -> bool {
        op.valid(g).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, static_shape};
    fn source() -> Graph {
        rows(1)
    }
    fn rows(n: usize) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let pos = g.create_value(DataType::Int64, static_shape([1, 1, n, 1]));
        let index = g.create_value(DataType::Int64, static_shape([1, 2, n, 8]));
        let shape = g.create_value(DataType::Int64, static_shape([4]));
        g.set_initializer(
            shape,
            nxrt_ir::WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![4],
                [1i64, 2, n as i64, 8]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            ))),
        );
        g.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(pos), Some(shape)],
            vec![index],
        ));
        for side in 0..2 {
            let data = g.create_value(DataType::Float32, static_shape([1, 2, 4, 8]));
            let update = g.create_value(DataType::Float32, static_shape([1, 2, n, 8]));
            let out = g.create_value(DataType::Float32, static_shape([1, 2, 4, 8]));
            g.add_input(data);
            g.add_input(update);
            let mut n = Node::new(
                NodeId(side + 1),
                "ScatterElements",
                vec![Some(data), Some(index), Some(update)],
                vec![out],
            );
            n.attributes.insert(
                "axis".into(),
                Attribute::Int(if side == 0 { -2 } else { 2 }),
            );
            g.insert_node(n);
            g.add_output(out);
        }
        g.add_input(pos);
        g
    }
    #[test]
    fn elements_pair_preserves_shared_broadcast_and_rejects_dependencies() -> anyhow::Result<()> {
        let mut g = source();
        assert_eq!(terminal_cache_layouts(&g)?.len(), 4);
        let idx = g.node(NodeId(0)).outputs()[0].unwrap();
        g.add_output(idx);
        FuseElementsPair.run(&mut g, &PassContext::new())?;
        assert_eq!(g.nodes().len(), 2);
        assert_eq!(g.value(idx).producer(), Some(NodeId(0)));
        let mut chained = source();
        chained.replace_input(NodeId(2), 0, Some(chained.outputs()[0]));
        let mut add = source();
        add.node_mut(NodeId(2))
            .attributes_mut()
            .insert("reduction".into(), Attribute::String("add".into()));
        for mut reject in [chained, add] {
            FuseElementsPair.run(&mut reject, &PassContext::new())?;
            assert_eq!(reject.nodes().len(), 3);
        }
        let mut g = source();
        FuseElementsPair.run(&mut g, &PassContext::new())?;
        assert_eq!(g.nodes().len(), 1);
        let n = g.nodes().values().next().unwrap();
        assert!(standalone_graph_op(&g, n));
        assert!(discover_host_alias_pairs(&g).is_empty());
        let layout = plan::lowered(&g, true)?.unwrap().layout;
        assert_eq!(layout.flat_cache_layouts.len(), 4);
        assert!(layout.in_place_scatter_outputs.is_empty());
        drop(layout);
        let ids = g.inputs().to_vec();
        for i in [1, 3] {
            g.value_mut(ids[i])
                .set_tensor_facts(DataType::Float32, static_shape([1, 2, 2, 8]));
        }
        g.value_mut(ids[4])
            .set_tensor_facts(DataType::Int64, static_shape([1, 2, 1, 1]));
        assert!(!admits_source(&g));
        g.value_mut(ids[4])
            .set_tensor_facts(DataType::Int64, static_shape([1, 1, 2, 1]));
        assert!(admits_source(&g));
        Ok(())
    }
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_reloaded_elements_pair_checks_signed_positions() -> anyhow::Result<()> {
        use crate::drift::tests::decoder_block::host_run;
        check_replay(
            source(),
            crate::fusion::Rules::DriftScatterPair,
            "ScatterElementsPair",
            |exe| {
                let mut values = vec![
                    vec![-1.; 64],
                    (0..16).map(|i| i as f32).collect(),
                    vec![-2.; 64],
                    (100..116).map(|i| i as f32).collect(),
                    vec![],
                    vec![0.; 64],
                    vec![0.; 64],
                    vec![0.],
                ];
                for pos in [1_i64 << 35, -5, 4, -1, 0] {
                    values[4] = vec![
                        f32::from_bits(pos as u32),
                        f32::from_bits((pos >> 32) as u32),
                    ];
                    host_run(exe, &mut values, &[0, 1, 2, 3, 4], &[5, 6, 7])?;
                    if !(-4..4).contains(&pos) {
                        assert_eq!(values[7], [1.]);
                        continue;
                    }
                    assert_eq!(values[7], [0.]);
                    for side in 0..2 {
                        let mut expected = values[side * 2].clone();
                        for head in 0..2 {
                            let offset = (head * 4 + pos.rem_euclid(4) as usize) * 8;
                            expected[offset..offset + 8]
                                .copy_from_slice(&values[side * 2 + 1][head * 8..head * 8 + 8]);
                        }
                        assert_eq!(values[5 + side], expected);
                    }
                }
                Ok(())
            },
        )?;
        // Discover with live donation, then deserialize and run both
        // implementations with independent outputs and no alias rights.
        let mut graph = rows(2);
        for side in 0..2 {
            let writer = NodeId(side + 1);
            let n = graph.node(writer);
            let (past, src, out) = (
                n.inputs()[0].unwrap(),
                n.inputs()[2].unwrap(),
                n.outputs()[0].unwrap(),
            );
            for v in [past, out] {
                graph
                    .value_mut(v)
                    .set_tensor_facts(DataType::Float16, static_shape([1, 2, 4, 8]));
            }
            let upd = graph.create_value(DataType::Float16, static_shape([1, 2, 2, 8]));
            let mut cast = Node::new(NodeId(3 + side), "Cast", vec![Some(src)], vec![upd]);
            cast.attributes.insert("to".into(), Attribute::Int(10));
            graph.insert_node(cast);
            graph.replace_input(writer, 2, Some(upd));
        }
        super::super::tests::check_replay_with_aliases(
            graph,
            crate::fusion::Rules::DriftScatterPair,
            "ScatterElementsPair",
            &[true, true],
            |exe| {
                let mut values = vec![
                    vec![-1.; 32],
                    (0..32).map(|i| i as f32).collect(),
                    vec![-2.; 32],
                    (100..132).map(|i| i as f32).collect(),
                    vec![],
                    vec![0.; 32],
                    vec![0.; 32],
                    vec![0.],
                ];
                for positions in [[1i64, 4], [-1, 1]] {
                    values[4] = positions
                        .into_iter()
                        .flat_map(|x| [f32::from_bits(x as u32), f32::from_bits((x >> 32) as u32)])
                        .collect();
                    host_run(exe, &mut values, &[0, 1, 2, 3, 4], &[5, 6, 7])?;
                    if positions[1] == 4 {
                        assert_eq!(values[7], [1.]);
                        continue;
                    }
                    assert_eq!(values[7], [0.]);
                    for side in 0..2 {
                        let mut expected = values[side * 2].clone();
                        for (row, update) in values[side * 2 + 1].chunks_exact(8).enumerate() {
                            let offset =
                                (row / 2 * 4 + positions[row % 2].rem_euclid(4) as usize) * 4;
                            for (dst, pair) in expected[offset..offset + 4]
                                .iter_mut()
                                .zip(update.chunks_exact(2))
                            {
                                let bits = |x| u32::from(half::f16::from_f32(x).to_bits());
                                *dst = f32::from_bits(bits(pair[0]) | bits(pair[1]) << 16);
                            }
                        }
                        assert_eq!(
                            values[5 + side]
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>(),
                            expected.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                        );
                    }
                }
                Ok(())
            },
        )?;
        Ok(())
    }
}
