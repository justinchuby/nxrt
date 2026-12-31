use nxrt_ir::Graph;
use nxrt_ir::graph_rewrite::{ClosedReplacement, OptimizationPass, PassContext, Result};

use super::rewrite::apply_closed_replacements;
use crate::fused_matmul;

pub(crate) struct Fuse;

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "TransposeMatMulFusion"
    }

    fn closed_replacements(&self, graph: &Graph) -> Result<Vec<ClosedReplacement>> {
        Ok(nxrt_optimizer::transpose_matmul::closed_matches(graph)?
            .into_iter()
            .filter_map(|matched| {
                let mut replacement = fused_matmul::TransposedProduct {
                    left: matched.left,
                    right: matched.right,
                    output: matched.output,
                    trans_b: 1,
                }
                .into_node();
                replacement.set_id(matched.matmul);
                replacement
                    .name
                    .clone_from(&graph.node(matched.matmul).name);
                fused_matmul::private_kernel(graph, &replacement)?;
                Some(ClosedReplacement {
                    source_nodes: vec![matched.transpose, matched.matmul],
                    replacement,
                })
            })
            .collect())
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let replacements = self.closed_replacements(graph)?;
        apply_closed_replacements(graph, replacements);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drift::DRIFT_DOMAIN;
    use nxrt_ir::{Attribute, DataType, Dim, Node, NodeId, static_shape};

    #[test]
    fn transpose_matmul_emits_a_claimable_private_graph_operator() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 18);
        let dtype = DataType::Float32;
        let batch = Dim::Symbolic(graph.intern_symbol("batch"));
        let left = graph.create_named_value("left", dtype, vec![batch, Dim::Static(4)]);
        let right = graph.create_named_value("right", dtype, static_shape([3, 4]));
        let transposed = graph.create_value(dtype, static_shape([4, 3]));
        let out = graph.create_named_value("out", dtype, vec![batch, Dim::Static(3)]);
        graph.set_inputs(vec![left, right]);
        graph.set_outputs(vec![out]);
        let transpose = graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(right)],
            vec![transposed],
        ));
        let mut matmul = Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(left), Some(transposed)],
            vec![out],
        );
        matmul.name = "projection".into();
        let matmul = graph.insert_node(matmul);

        let proposals = Fuse.closed_replacements(&graph).unwrap();
        assert_eq!(proposals.len(), 1);
        assert_eq!(proposals[0].source_nodes, [transpose, matmul]);
        assert_eq!(proposals[0].replacement.id(), matmul);

        let mut strided = graph.clone();
        strided
            .value_mut(right)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![1, 3]));
        assert!(Fuse.closed_replacements(&strided).unwrap().is_empty());

        let mut exposed = graph.clone();
        exposed.add_output(transposed);
        Fuse.run(&mut exposed, &PassContext::new()).unwrap();
        assert_eq!(exposed.num_nodes(), 2);
        assert!(!exposed.opset_imports().contains_key(DRIFT_DOMAIN));

        Fuse.run(&mut graph, &PassContext::new()).unwrap();
        graph.validate().unwrap();
        assert_eq!(graph.num_nodes(), 1);
        assert_eq!(graph.outputs(), [out]);
        assert_eq!(graph.opset_imports().get(DRIFT_DOMAIN), Some(&1));
        assert!(!graph.opset_imports().contains_key("com.microsoft"));
        let fused = graph.node(graph.value(out).producer().unwrap());
        assert_eq!(fused.name, "projection");
        assert_eq!(fused.inputs(), [Some(left), Some(right)]);
        assert_eq!(fused.outputs(), [Some(out)]);
        assert_eq!(fused.attributes.len(), 1);
        assert_eq!(fused.attr("transB").and_then(Attribute::as_int), Some(1));
        assert!(fused_matmul::private_kernel(&graph, fused).is_some());
        assert!(!fused_matmul::matches(fused, 1));

        let mut strided = graph.clone();
        strided
            .value_mut(right)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![1, 3]));
        assert!(fused_matmul::private_kernel(&strided, fused).is_none());
        let mut invalid = fused.clone();
        invalid
            .attributes
            .insert("transA".into(), Attribute::Int(1));
        assert!(fused_matmul::private_kernel(&graph, &invalid).is_none());
        invalid.attributes.clear();
        assert!(fused_matmul::private_kernel(&graph, &invalid).is_none());

        let mut contrib = fused.clone();
        contrib.set_domain("com.microsoft");
        assert!(fused_matmul::matches(&contrib, 1));
        assert!(fused_matmul::private_kernel(&graph, &contrib).is_none());
    }
    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_reloaded_projection_dispatches_without_discovery() -> anyhow::Result<()> {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::DeviceId;
        use nxrt_loader::{Model, encode_model, load_model_ir_bytes};
        use std::sync::Arc;
        let bytes = {
            let mut graph = Graph::new();
            graph.set_opset_import("", 29);
            let mut tensor =
                |name, dims| graph.create_named_value(name, DataType::Float32, static_shape(dims));
            let x = tensor("x", [1, 4]);
            let w = tensor("w", [3, 4]);
            let t = tensor("t", [4, 3]);
            let y = tensor("y", [1, 3]);
            graph.set_inputs(vec![x, w]);
            graph.add_output(y);
            graph.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(w)], vec![t]));
            graph.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(x), Some(t)],
                vec![y],
            ));
            Fuse.run(&mut graph, &PassContext::new())?;
            assert_eq!(graph.num_nodes(), 1);
            encode_model(&Model::new(&graph))?
        };
        // No source graph, match session or proof can reach the resolver.
        let graph = load_model_ir_bytes(&bytes, &Default::default())?;
        let node = graph.nodes().values().next().unwrap();
        let Some(crate::registry::GraphOp::PrivateMatMul(product)) =
            crate::registry::GraphOp::resolve(
                &graph,
                node,
                graph.effective_opset(node).unwrap(),
                || panic!("unexpected whole-graph discovery"),
            )
        else {
            anyhow::bail!("expected a typed private projection after reload")
        };
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
        let kernel = product.prepare(Arc::new(crate::Backend::load(std::path::Path::new(&path))?));
        let x = [1f32, 2., 3., 4.];
        let w = [1f32, 0., 0., 0., 0., 1., 1., 0., -1., 0., 0., 2.];
        let mut y = [f32::NAN; 3];
        let cpu = DeviceId::cpu();
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(x.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 4],
                    &[4, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(w.as_ptr().cast()),
                    DataType::Float32,
                    &[3, 4],
                    &[4, 1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(y.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 3],
                &[3, 1],
                cpu,
            )],
        )?;
        assert_eq!(y, [1., 5., 7.]);
        Ok(())
    }
}
