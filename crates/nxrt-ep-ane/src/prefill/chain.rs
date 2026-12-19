//! Fuse a private activated packed projection into its FP16 consumer.
//! Only rewrite fully static regions selected in their entirety. A session
//! negotiating individual placements must retain both original offers.
use super::*;
use nxrt_ir::graph_rewrite::{PassContext, Result as PassResult};

pub(super) struct Pair {
    shapes: Vec<Vec<usize>>,
    pub(super) region: Region,
}
pub(super) struct Fuse(pub Profile);
impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "FuseActivatedProjectionPair"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> PassResult<()> {
        if !g.subgraphs().is_empty()
            || g.model_functions
                .values()
                .any(|f| !f.body.required_outer_names().is_empty())
        {
            return Ok(());
        }
        let candidates: Vec<_> = g
            .nodes()
            .iter()
            .filter_map(|(id, n)| (n.op_type == HALF_OP).then_some(id))
            .collect();
        for id in candidates {
            let down = g.node(id);
            if !self.0.candidate(g, down) || down.has_runtime_artifact() {
                continue;
            }
            let Some((up, mid, fused)) = self.collapse(g, down) else {
                continue;
            };
            g.set_node_outputs(id, vec![]);
            g.remove_node(id);
            g.replace_node(up, fused);
            g.gc_value_if_orphan(mid);
        }
        g.validate()?;
        Ok(())
    }
}
impl Fuse {
    fn collapse(
        &self,
        g: &Graph,
        down: &Node,
    ) -> Option<(nxrt_ir::NodeId, nxrt_ir::ValueId, Node)> {
        let [Some(mid), Some(w)] = down.inputs() else {
            return None;
        };
        if g.num_uses(*mid) != 1 || g.outputs().contains(mid) {
            return None;
        }
        let up = g.node(g.value(*mid).producer()?);
        if !packed::prefill_candidate(g, up) || up.has_runtime_artifact() {
            return None;
        }
        let dims = |id| nxrt_ir::as_static_shape(g.value(id).tensor_shape()?);
        let mut shapes = up
            .inputs()
            .iter()
            .map(|x| dims((*x)?))
            .collect::<Option<Vec<_>>>()?;
        let first = Region::parse(up, &shapes)?;
        let Operation::Activated {
            format,
            activation,
            bias,
            ..
        } = first.op
        else {
            return None;
        };
        let mut expected = shapes[0].clone();
        *expected.last_mut()? = first.n;
        if dims(*mid)? != expected {
            return None;
        }
        let weight = dims(*w)?;
        let second = Region::parse(down, &[expected.clone(), weight.clone()])?;
        *expected.last_mut()? = second.n;
        if dims(down.outputs()[0]?)? != expected {
            return None;
        }
        let region = Region {
            rows: first.rows,
            k: first.k,
            n: second.n,
            op: Operation::Activated {
                format,
                activation,
                bias,
                hidden: Some(first.n),
            },
        };
        if !self.0.select(up, &first)
            || !self.0.select(down, &second)
            || !self.0.select(up, &region)
        {
            return None;
        }
        let mut fused = up.clone();
        fused.op_type = "ActivatedProjectionPair".into();
        fused.attributes.clear();
        fused.extend_inputs([Some(*w)]);
        fused.set_outputs(down.outputs().to_vec());
        shapes.push(weight);
        fused.set_required_runtime_artifact(Arc::new(Pair { shapes, region }));
        Some((up.id(), *mid, fused))
    }
}
impl Pair {
    pub(super) fn region(&self, shapes: &[Vec<usize>]) -> Option<Region> {
        (shapes == self.shapes).then(|| self.region.clone())
    }
}
