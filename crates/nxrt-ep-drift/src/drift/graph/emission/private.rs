//! Batch fixed-schema operators with positional graph definitions.
//! Fixed calls are decoded from the new revision. Only the remaining
//! body-based calls carry compiler-local discovery data.
use super::*;
use crate::drift::{packed_rhs_matmul as packed, rotary_layout::RotaryLayout};
use nxrt_ir::operator::{BodyCall, BodyKind};

pub(in super::super) struct Call {
    node: NodeId,
    proof: Proof,
}

// Define the operator, the expected proof and the lowering together. Keep
// codes independent of the optional ablation feature. A new registered
// instruction cannot compile without an implementation.
macro_rules! operators {
    ([$($late:ident),+], $($name:ident($data:ty $(,)?) => |$ep:ident, $id:ident, $value:pat_param| $emit:expr;)+) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(in super::super) enum Kind { $($name,)+ $($late,)+ }
        impl BodyKind for Kind {
            const DOMAIN: &'static str = crate::drift::DRIFT_DOMAIN;
            const VERSION: i64 = 1;
            fn name(self)->&'static str {match self {$(Self::$name=>stringify!($name),)+ $(Self::$late=>stringify!($late),)+}}
            fn parse(name:&str)->Option<Self>{match name {$(stringify!($name)=>Some(Self::$name),)+ $(stringify!($late)=>Some(Self::$late),)+ _=>None}}
        }
        impl nxrt_ep_api::registry::KernelSpec for Kind {
            type Op<'g> = BodyCall<'g,Kind>;
            type Context = ();
            fn admits(&self,op:&Self::Op<'_>, _: &()) -> bool { *self == op.kind }
        }
        const REGISTRATIONS:&[Kind]=&[$(Kind::$name,)+ $(Kind::$late,)+];
        // A cache local to one compile. Reopening a program below drops it
        // and reruns selection for the current device and ablation policy.
        pub(in super::super) enum Proof {
            $($name($data),)+
        }
        impl Proof {
            pub(in super::super) fn lower(self, anchor: NodeId) -> Box<Call> {
                Box::new(Call {node:anchor,proof:self})
            }
            fn kind(&self) -> Kind {
                match self { $(Self::$name(_) => Kind::$name,)+ }
            }
        }
        impl Call {
            #[cfg(test)]
            pub(in super::super) fn decision(&self) -> (NodeId,&Proof) { (self.node,&self.proof) }

            pub(super) fn emit(self, anchor: NodeId, emitter: &mut Emitter<'_, '_>) -> Result<()> {
                let Self { node, proof } = self;
                let implementation = emitter.revision.resolve(node)?;
                match (implementation, proof) {
                    $((Kind::$name, Proof::$name($value)) => {
                        let $ep = emitter;
                        let $id = anchor;
                        $emit
                    },)+
                    _ => Err(invalid(format!("Drift private operator {}::{} at {:?} has no matching lowering proof. Recompile the source graph.",Kind::DOMAIN, implementation.name(), node))),
                }
            }
        }
    };
}

pub(in super::super) struct Revision<'g>(selection::RewrittenCalls<'g>);
impl<'g> Revision<'g> {
    pub(in super::super) fn borrowed(selection: &selection::Selection<'g>) -> Result<Self> {
        selection
            .rewrite_calls::<Kind>([])
            .map(Self)
            .map_err(|error| invalid(format!("Invalid lowered program: {error}")))
    }
    pub(in super::super) fn graph(&self) -> &Graph {
        self.0.graph()
    }
    pub(super) fn selected(&self, anchor: NodeId) -> bool {
        self.0.call(anchor).is_some()
    }
    fn resolve(&self, id: NodeId) -> Result<Kind> {
        nxrt_ep_api::registry::select_typed(REGISTRATIONS, self.0.graph(), id, &())
            .map(|choice| *choice.implementation)
            .ok_or_else(|| {
                invalid(format!(
                    "Invalid private call at {id:?}. Check its revision and body signature."
                ))
            })
    }

    pub(super) fn upgrade(
        &mut self,
        selection: &selection::Selection<'_>,
        anchor: NodeId,
        kind: Kind,
    ) -> Result<()> {
        let id = self
            .0
            .extend(selection, anchor, kind)
            .map_err(|e| invalid(e.to_string()))?;
        if self.resolve(id)? != kind {
            return Err(invalid(format!(
                "Invalid Drift {} at {anchor:?}. Check the bound region signature.",
                kind.name()
            )));
        }
        Ok(())
    }
    pub(super) fn finish(self) -> Result<()> {
        self.0
            .finish()
            .map(|_| ())
            .map_err(|e| invalid(format!("Invalid Drift region ports after binding: {e}")))
    }
}

/// Replace winners together so bridge values survive between adjacent
/// regions. The original revision owns the patterns and physical proofs.
/// Only this derived graph may issue a private call.
pub(in super::super) fn materialize<'g>(
    selection: &selection::Selection<'g>,
    steps: &mut [plan::Step],
    direct: &HashMap<NodeId, ValueId>,
) -> Result<Revision<'g>> {
    let calls = steps.iter().filter_map(|step| match &step.op {
        Operation::Private(call) => Some((step.anchor, call.proof.kind())),
        _ => None,
    });
    let revision = selection
        .rewrite_mixed(calls, |graph| {
            steps
                .iter()
                .filter_map(|step| {
                    let Operation::Product(id) = step.op else {
                        return None;
                    };
                    let &right = direct.get(&id)?;
                    let n = graph.node(id);
                    let op = crate::fused_matmul::TransposedProduct {
                        left: n.inputs()[0].expect("admitted projection input"),
                        right,
                        output: n.outputs()[0].expect("admitted projection output"),
                        trans_b: 1,
                    };
                    Some((id, op.into_node()))
                })
                .collect::<Vec<_>>()
        })
        .map_err(|e| {
            invalid(format!(
                "Cannot rewrite Drift calls. Check the selected boundaries: {e}"
            ))
        })?;
    for step in steps {
        if let Operation::Product(id) = &mut step.op
            && let Some(call) = revision.call(step.anchor)
        {
            *id = call;
        }
        if let Operation::Private(call) = &mut step.op {
            call.node = revision
                .call(step.anchor)
                .expect("each submitted call has a replacement");
        }
    }
    Ok(Revision(revision))
}

/// A private graph can be compiled on another device or after a rewrite.
/// Expand positional definitions before discovery. An op name never grants
/// permission to elide a producer, alias storage or execute a fast path.
pub(in super::super) fn reopen(graph: &Graph) -> Result<std::borrow::Cow<'_, Graph>> {
    let mut result = std::borrow::Cow::Borrowed(graph);
    for (id, node) in graph.nodes().iter() {
        if node.domain() == Kind::DOMAIN
            && Kind::parse(&node.op_type).is_some()
            && (node.attr("body").is_some() || graph.subgraph(id, &"body".into()).is_some())
        {
            result
                .to_mut()
                .inline_body::<Kind>(id)
                .map_err(|err| unsupported(node, err))?;
        }
    }
    Ok(result)
}

operators! {
    [PackedBias, GroupSwish, ResizeConv, ConvChannelParts, ConvInputPrefix],
    Embedding(nxrt_ir::affine_projection::AffineEmbedding) => |ep, id, value| ep.embedding(id, value);
    Affine(nxrt_ir::affine_projection::AffineProjection) => |ep, id, value| ep.affine(id, value);
    Writeback(Writeback) => |ep, id, value| ep.writeback(id, value);
    StreamTail(crate::drift::stream_writeback::ProjectionTail) => |ep, id, value| ep.stream_tail(id, value);
    RotaryRms((RotaryLayout, RotaryLayout)) => |ep, id, value| ep.rotary_rms(id, value);
    QkvGate((Q8SplitGate, Q8KvPair, NodeId)) => |ep, id, value| ep.qkv_gate(id, value);
    SwiGluRouter((PackedSwiGluPair, [ProjectionPort; 2])) => |ep, _id, value| ep.swi_glu_router(value);
    Rotary(crate::drift::rotary_layout::RotaryLayout) => |ep, id, value| ep.rotary(id, value);
    Router(RouterProjection) => |ep, _id, value| ep.router(value);
    RoutedExpert((RouterProjection, Option<(Q8ScalarGate, usize)>)) => |ep, id, (router, down)| ep.routed_expert(id, router, down);
    SharedDown((Q8ScalarGate, usize)) => |ep, id, down| ep.emit_operator(id, None, Some(down));
    Filter(ValueId) => |ep, id, filter| ep.emit_operator(id, Some(filter), None);
    PermutedGate(PermutedGate) => |ep, _id, value| ep.permuted_gate(value);
    PairedProjection([ProjectionPort; 2]) => |ep, id, value| ep.paired_projection(id, value);
    PackedRhs((packed::Match, Option<ValueId>, Option<packed::MaskedScores>)) => |ep, id, value| ep.packed_rhs(id, value);
    BiasedProjection(half_projection::Biased) => |ep, _id, value| ep.biased_projection(value);
    SplitGate(math29::split::Gate) => |ep, _id, value| ep.split_gate(value);
    FlatPair(flat_swiglu::Pair) => |ep, id, value| ep.flat_pair(id, value);
    NgramGate(crate::drift::prologue_fusion::FusedConditionedNgramGate) => |ep, _id, value| ep.ngram_gate(value);
    ResidualRms(crate::drift::prologue_fusion::FusedResidualAddRms) => |ep, _id, value| ep.residual_rms(value);
    NgramHash(crate::drift::prologue_fusion::FusedNgramHash) => |ep, _id, value| ep.ngram_hash(value);
    FlatNorm(FlatStreamRms) => |ep, _id, value| ep.flat_norm(value);
    SplitProjection(Q8SplitGate) => |ep, id, value| ep.split_projection(id, value);
    KvPair(Q8KvPair) => |ep, id, value| ep.kv_pair(id, value);
    HalfPair(Q8HalfPair) => |ep, id, value| ep.half_pair(id, value);
    ScatterPair((NodeId, NodeId)) => |ep, _id, value| ep.scatter_pair(value);
    TensorScatterPair((NodeId, NodeId)) => |ep, _id, value| ep.tensor_scatter_pair(value);
    PackedSwiGlu(PackedSwiGluPair) => |ep, _id, value| ep.packed_swi_glu(value);
    GatedProjection(Q8ScalarGate) => |ep, _id, value| ep.gated_projection(value);
    InputGate(Q8VectorInputGate) => |ep, id, value| ep.input_gate(id, value);
    GatedNorm(GatedRms) => |ep, id, value| ep.gated_norm(id, value);
    Snake(snake::Snake) => |ep, _id, value| ep.snake(value);
    L2Norm(ValueId) => |ep, id, value| ep.l2_norm(id, value);
    TokenMajorConv(plan::TokenMajorConv) => |ep, id, token| ep.causal_conv(id, Some(token));
    LinearAttention(plan::Recurrence) => |ep, id, payload| ep.recurrence(id, payload);
    SparseAttention((crate::attention::AttentionSpec,(ValueId,usize))) => |ep, id, (spec, sparse)| ep.attention(id, spec, Some(sparse));
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, operator::Operator, static_shape};
    use nxrt_loader::{Model, encode_model, load_model_ir_bytes};

    #[test]
    fn independent_body_survives_wire_round_trip_and_rebinding() -> anyhow::Result<()> {
        let bytes = {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let [x, square] = ["x", "square"]
                .map(|name| g.create_named_value(name, DataType::Float32, static_shape([2])));
            let y = g.create_named_value("y", DataType::Float32, static_shape([1]));
            g.add_input(x);
            let mul = g.insert_node(Node::new(
                NodeId(0),
                "Mul",
                vec![Some(x), Some(x)],
                vec![square],
            ));
            let sum = g.insert_node(Node::new(
                NodeId(0),
                "ReduceSum",
                vec![Some(square)],
                vec![y],
            ));
            g.add_output(y);
            let mut selection = selection::Selection::new(&g, &[mul, sum]);
            assert!(selection.commit(
                selection::Candidate::new(sum, [mul]),
                &mut Default::default(),
                || true
            ));
            let mut steps = [plan::Step {
                anchor: sum,
                op: Operation::Private(Proof::L2Norm(x).lower(sum)),
            }];
            assert!(
                selection
                    .rewrite_calls([(sum, Kind::L2Norm), (sum, Kind::L2Norm)])
                    .is_err()
            );
            assert!(selection.rewrite_calls([(mul, Kind::L2Norm)]).is_err());
            assert!(
                selection
                    .rewrite_calls([(NodeId(u32::MAX), Kind::L2Norm)])
                    .is_err()
            );
            let fixed = |input| {
                crate::fused_matmul::TransposedProduct {
                    left: input,
                    right: input,
                    output: y,
                    trans_b: 1,
                }
                .into_node()
            };
            // A private intermediate cannot leak into a replacement.
            assert!(
                selection
                    .rewrite_mixed::<Kind, _>([], |_| [(sum, fixed(square))])
                    .is_err()
            );
            // Body and fixed rewrites share one ownership check.
            assert!(
                selection
                    .rewrite_mixed([(sum, Kind::L2Norm)], |_| [(sum, fixed(x))])
                    .is_err()
            );
            g.validate().unwrap();
            let mut revision = materialize(&selection, &mut steps, &HashMap::new())?;
            let other = g.clone();
            let mut unrelated = selection::Selection::new(&other, &[mul, sum]);
            assert!(unrelated.commit(
                selection::Candidate::new(sum, [mul]),
                &mut Default::default(),
                || true
            ));
            assert!(revision.upgrade(&unrelated, sum, Kind::L2Norm).is_err());
            let lowered = revision.0.finish()?;
            assert_eq!(lowered.nodes().len(), 1);
            assert_eq!(g.nodes().len(), 2);
            encode_model(&Model::new(&lowered))?
        };
        // No reference to any of the source graph, node IDs or match cache survives.
        let mut g = load_model_ir_bytes(&bytes, &Default::default())?;
        let id = g.nodes().keys().next().unwrap();
        let call = BodyCall::<Kind>::decode(&g, g.node(id)).expect("decode private body");
        assert_eq!(call.kind, Kind::L2Norm);
        assert_eq!(call.body.inputs().len(), 1);
        assert_eq!(call.body.nodes().len(), 2);
        let mut fresh = nxrt_ep_api::registry::KernelTable::default();
        fresh.register(Kind::FlatNorm);
        assert!(fresh.resolve(&g, id, &()).is_none());
        fresh.register(Kind::L2Norm);
        assert_eq!(
            *fresh.resolve(&g, id, &()).unwrap().implementation,
            Kind::L2Norm
        );
        let other = g.create_named_value("other", DataType::Float32, static_shape([2]));
        g.add_input(other);
        g.replace_node(id, g.node(id).clone().with_inputs(vec![Some(other)]));
        let expanded = reopen(&g)?;
        expanded.validate().unwrap();
        assert_eq!(expanded.nodes().len(), 2);
        assert_eq!(expanded.num_uses(other), 2);
        assert_eq!(expanded.num_uses(g.inputs()[0]), 0);
        let mut wrong = g.node(id).clone();
        wrong.version = Some(2);
        g.replace_node(id, wrong);
        assert!(reopen(&g).is_err());
        Ok(())
    }
}
