//! Fixed signatures are the complete executable contract. Decode again
//! on the selected revision so replay and initial compilation use the same
//! admission checks. Dispatch never consults a discovery payload.
use super::*;
use crate::fused_matmul::{DenseProduct, TransposedProduct};
use nxrt_ep_api::registry::select_typed_node;
pub(super) mod rotary;
pub(crate) use rotary::FuseRotary;
pub(super) mod banks;
pub(super) mod compound;
mod rounded;
pub(super) mod sequence;
pub(super) mod spatial;
pub(in crate::drift) mod streams;
pub(crate) use rounded::FuseRounded;
pub(super) use rounded::Rounded;
mod elements_pair;
pub(super) use elements_pair::ElementsPair;
pub(crate) use tensor_pair::FuseElementsPair;
mod tensor_pair;
pub(crate) use tensor_pair::FuseTensorPair;
pub(super) use tensor_pair::{TensorPair, standalone as standalone_tensor_scatter};
mod dense_swiglu;
pub(super) use dense_swiglu::Dense;
pub(crate) use dense_swiglu::FuseDense;
mod ngram_index;
pub(crate) use ngram_index::FuseIndex;
pub(in crate::drift) use ngram_index::{NgramIndex, encoded as index_parameter};
mod ngram;
pub(crate) use ngram::FuseNgram;
pub(in crate::drift) use ngram::Gate as Ngram;
mod stream_rms;
pub(crate) use stream_rms::FuseStreamRms;
pub(super) use stream_rms::{Flat, Geometry as StreamGeometry, Residual};
pub(super) mod partition;
mod qkv;
pub(crate) use qkv::{FuseJoint, FuseSplit};
pub(super) use qkv::{Qkv, Split};
mod mixed;
pub(crate) use mixed::FuseMixed;
pub(super) use mixed::{Mixed, mixed_pairs};
mod q8_pair;
pub(crate) use q8_pair::FuseQ8Pair;
pub(super) use q8_pair::Q8KvPair;
mod q8_gate;
pub(crate) use q8_gate::FuseQ8Gate;
pub(super) use q8_gate::GatedProjection;
mod packed_swiglu;
pub(crate) use packed_swiglu::{FusePacked, FuseRouter};
pub(super) use packed_swiglu::{Packed, Routed};
mod gated_rms;
pub(super) use gated_rms::{GateLayout, GatedNorm};
mod permuted_gate;
pub(super) use permuted_gate::PermutedGate;
// Match compound consumers without committing unrelated decompositions.
struct ProjectionView<'a> {
    view: std::borrow::Cow<'a, Graph>,
    members: HashMap<NodeId, Vec<NodeId>>,
}
fn projection_view(g: &Graph) -> nxrt_ir::graph_rewrite::Result<ProjectionView<'_>> {
    let proposals = PackedMatMulFusion::selecting(crate::packed_matmul::accepts_graph)
        .closed_replacements(g)?;
    let mut view = std::borrow::Cow::Borrowed(g);
    let mut members = HashMap::new();
    for proposal in proposals {
        let id = proposal.replacement.id();
        members.insert(id, proposal.source_nodes);
        view.to_mut().replace_node(id, proposal.replacement);
    }
    Ok(ProjectionView { view, members })
}

pub(super) fn unique_inputs(n: &Node) -> bool {
    n.inputs()
        .iter()
        .enumerate()
        .all(|(i, v)| v.is_some() && !n.inputs()[..i].contains(v))
}

// The source matcher verified each view and slice. Only their shape
// parameters are represented by the serialized head mapping and range.
pub(super) fn encoded_parameter(call: &Node, source: &Node, slot: usize) -> bool {
    if matches!(call.op_type.as_str(), "RotaryLayout" | "RotaryRmsPair") {
        return source.is_default_domain()
            && matches!(
                (source.op_type.as_str(), slot),
                ("Slice", 1..=4) | ("Unsqueeze" | "Reshape", 1)
            );
    }
    if matches!(
        call.op_type.as_str(),
        "SplitGLU" | "ProjectedGLU" | "Q8Partition"
    ) {
        return source.is_default_domain() && source.op_type == "Slice" && (1..=4).contains(&slot);
    }
    if call.op_type == "ScatterElementsPair" {
        return source.is_default_domain() && source.op_type == "Expand" && slot == 1;
    }
    if source.is_default_domain() {
        match call.op_type.as_str() {
            "PaddedTopK" => {
                return matches!(
                    (source.op_type.as_str(), slot),
                    ("Pad", 1 | 2) | ("TopK", 1)
                );
            }
            "SelectedRowDot" => return source.op_type == "ReduceSum" && slot == 1,
            "AnyNonFinite" | "ArgMaxWithNonFinite" => {
                return matches!(source.op_type.as_str(), "LessOrEqual" | "ReduceMax") && slot == 1;
            }
            "Writeback" | "StreamTail" => {
                return matches!(
                    (source.op_type.as_str(), slot),
                    ("Reshape" | "Unsqueeze" | "ReduceMean", 1) | ("Slice", 1..=4)
                );
            }
            "AffineProjection" | "AffineEmbedding" => {
                return source.op_type == "Unpack" && slot == 1;
            }
            "ResizeConv" => return source.op_type == "Resize" && matches!(slot, 1..=3),
            "TokenMajorConv" | "ConvInputPrefix" | "ConvChannelParts" | "LinearAttention" => {
                return matches!(
                    (source.op_type.as_str(), slot),
                    ("Slice", 1..=4)
                        | ("Reshape" | "Unsqueeze" | "ReduceSum" | "ReduceSumSquare", 1)
                        | ("Where", 2)
                        | ("Less", 0)
                        | ("Range", 0..=2)
                        | ("Add" | "Max" | "Mul", 0 | 1)
                );
            }
            "SparseAttention" => {
                return slot == 1
                    && matches!(
                        source.op_type.as_str(),
                        "Unsqueeze" | "Reshape" | "Max" | "Mul" | "Add" | "Equal" | "Where"
                    );
            }
            "RoutedExpert" | "SharedDown" | "NormalizedRouter" => {
                return matches!(
                    (source.op_type.as_str(), slot),
                    ("TopK" | "ReduceSum" | "Clip", 1)
                );
            }
            "PackedRhsScores" => {
                return matches!(
                    (source.op_type.as_str(), slot),
                    ("Unsqueeze" | "ReduceSum" | "Div", 1) | ("Where", 2)
                );
            }
            _ => {}
        }
    }
    if call.op_type == "NgramIndex" {
        return index_parameter(source, slot);
    }
    if call.op_type == "ConditionedNgramGate" {
        return source.is_default_domain()
            && matches!(
                (source.op_type.as_str(), slot),
                ("Reshape" | "ReduceSum" | "Unsqueeze" | "Div", 1) | ("Max", 0 | 1)
            );
    }
    if matches!(call.op_type.as_str(), "FlatStreamRMS" | "ResidualAddRMS") {
        return source.is_default_domain() && source.op_type == "Reshape" && slot == 1;
    }
    if call.op_type == "Q8GatedProjection" {
        return call.attr("input_gate").and_then(nxrt_ir::Attribute::as_int) == Some(1)
            && source.is_default_domain()
            && source.op_type == "Reshape"
            && slot == 1;
    }
    matches!(
        call.op_type.as_str(),
        "GatedRMS" | "Q8SplitGate" | "Q8QKVGatedProjection"
    ) && source.is_default_domain()
        && matches!(
            (source.op_type.as_str(), slot),
            ("Reshape", 1) | ("Slice", 1..=4)
        )
}

// One declaration owns the wire names, decoder and payload type. Generate
// static dispatch so unknown calls never probe unrelated operator families.
// Private calls always decode against the current revision, including after
// materialization. A source binding cannot survive a graph rewrite.
macro_rules! register_kernels {
    (@decode typed($entry:path), $g:ident, $n:ident) => {
        select_typed_node(&[$entry], $g, $n, $g).map(|choice| choice.op)
    };
    (@decode contiguous($ty:path), $g:ident, $n:ident) => {
        nxrt_ep_api::registry::select_contiguous_node::<$ty>($g, $n)
    };
    (@decode boxed($ty:path), $g:ident, $n:ident) => {
        register_kernels!(@decode contiguous($ty), $g, $n).map(Box::new)
    };
    (@decode custom($decode:path), $g:ident, $n:ident) => { $decode($g, $n) };
    ($($variant:ident($payload:ty) { $($names:pat => $kind:ident($entry:path)),+ })+) => {
        pub(super) enum Kernel {
            $($variant($payload),)+
        }
        #[deny(unreachable_patterns)]
        pub(super) fn select(graph: &Graph, n: &Node) -> Option<Kernel> {
            if n.domain() != crate::drift::DRIFT_DOMAIN {
                return None;
            }
            match n.op_type.as_str() {
                $($($names => register_kernels!(@decode $kind($entry), graph, n)
                    .map(Kernel::$variant),)+)+
                _ => None,
            }
        }
    };
}

fn mixed_pair(g: &Graph, n: &Node) -> Option<Mixed> {
    Some(select_typed_node(&[mixed::Pair], g, n, g)?.op.q8_first(g))
}

register_kernels! {
    Glu(math29::split::wire::Spec) {
        "SplitGLU" => custom(math29::split::wire::plain),
        "ProjectedGLU" => custom(math29::split::wire::projected)
    }
    Rotary(rotary::Rotary) { "RotaryLayout" => typed(rotary::Single) }
    RotaryPair(rotary::Paired) { "RotaryRmsPair" => typed(rotary::Joint) }
    Spatial(Box<spatial::Spatial>) {
        "GroupSwish" | "ResizeConv" | "Filter" => boxed(spatial::Spatial)
    }
    State(Box<sequence::State>) { "LinearAttention" => boxed(sequence::State) }
    Conv(Box<sequence::Conv>) {
        "ConvChannelParts" | "ConvInputPrefix" | "TokenMajorConv" => boxed(sequence::Conv)
    }
    Sparse(compound::Sparse) { "SparseAttention" => contiguous(compound::Sparse) }
    Expert(Box<compound::Expert>) { "RoutedExpert" | "SharedDown" => boxed(compound::Expert) }
    Tail(crate::drift::stream_writeback::ProjectionTail) { "StreamTail" => custom(streams::tail) }
    Write(streams::Write) {
        "StreamWriteback" => custom(streams::plain),
        "Writeback" => typed(streams::Update)
    }
    Slices(streams::Slices) { "StreamProjectionSlices" => typed(streams::SliceKernel) }
    Mix(streams::Mix) { "StreamMix" => typed(streams::MixKernel) }
    Visibility(streams::Visibility) { "IndexVisibility" => typed(streams::VisibilityKernel) }
    Affine(banks::Table) { "AffineProjection" => custom(banks::projection) }
    Embedding(banks::Table) { "AffineEmbedding" => custom(banks::embedding) }
    Scores(banks::Scores) { "PackedRhsScores" => typed(banks::Packed) }
    PaddedTopK(banks::PaddedTopK) { "PaddedTopK" => typed(banks::PaddedRank) }
    Router(banks::Router) { "NormalizedRouter" => typed(banks::Rank) }
    Rounded(Rounded) { "RoundedProjection" => typed(rounded::Kernel) }
    ElementsPair(ElementsPair) { "ScatterElementsPair" => typed(elements_pair::Kernel) }
    TensorPair(TensorPair) { "TensorScatterPair" => typed(tensor_pair::Kernel) }
    Dense(Dense) { "DenseSwiGLU" => typed(dense_swiglu::Kernel) }
    Index(NgramIndex) { "NgramIndex" => typed(ngram_index::Lookup) }
    Ngram(Ngram) { "ConditionedNgramGate" => typed(ngram::Kernel) }
    Flat(Flat) { "FlatStreamRMS" => typed(stream_rms::Normalize) }
    Residual(Residual) { "ResidualAddRMS" => typed(stream_rms::AddNormalize) }
    Partition(partition::Partition) { "Q8Partition" => typed(partition::Kernel) }
    Split(Split) { "Q8SplitGate" => typed(qkv::SplitKernel) }
    Qkv(Qkv) { "Q8QKVGatedProjection" => typed(qkv::JointKernel) }
    Mixed(Mixed) { "Q8HalfPair" => custom(mixed_pair) }
    KvPair(Q8KvPair) { "Q8ProjectionPair" => typed(q8_pair::Pair) }
    ProjectionGate(GatedProjection) { "Q8GatedProjection" => typed(q8_gate::Project) }
    Packed(Packed) { "PackedSwiGLU" => typed(packed_swiglu::Banks) }
    Routed(Routed) { "Q8SwiGLURouter" => typed(packed_swiglu::Router) }
    Gated(GatedNorm) { "GatedRMS" => typed(gated_rms::Normalize) }
    Permuted(PermutedGate) { "PermutedGate" => typed(permuted_gate::Permuted) }
    Product(TransposedProduct) { crate::fused_matmul::OP => typed(DenseProduct) }
    Pair(ProjectionPair) { "ProjectionPair" => typed(PairedProduct) }
    CheckedMax(finite::CheckedMax) { "ArgMaxWithNonFinite" => typed(finite::CheckedRows) }
    SelectedDot(selected_dot::SelectedRowDot) { "SelectedRowDot" => typed(selected_dot::Rows) }
    NonFinite(finite::AnyNonFinite) { "AnyNonFinite" => typed(finite::Rows) }
    Snake(snake::Snake) { "Snake" => typed(snake::Broadcast) }
    SumSquares(SumSquares) { "SumSquares" => typed(HeadReduction) }
}

// The region owns only Mul and ReduceSum. Its consumer still owns epsilon,
// square root and division. Retain axes as an ordinary immutable input.
nxrt_ir::define_operator!(pub(super) SumSquares,crate::drift::DRIFT_DOMAIN,"SumSquares",1,
    inputs [x,axes], optional [], outputs [sum], optional [], attributes []);

impl SumSquares {
    pub(super) fn admitted(&self, g: &Graph) -> bool {
        // Source proposals have no private opset import yet.
        nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, &self.into_node())
            && nxrt_ep_api::registry::KernelSpec::admits(&HeadReduction, self, g)
    }
}
struct HeadReduction;
impl nxrt_ep_api::registry::KernelSpec for HeadReduction {
    type Op<'g> = SumSquares;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &SumSquares, g: &Graph) -> bool {
        if [op.x, op.sum].into_iter().any(|v| {
            g.try_value(v)
                .is_none_or(|x| x.dtype() != DataType::Float32)
        }) || g
            .try_value(op.axes)
            .is_none_or(|x| x.dtype() != DataType::Int64 || x.shape() != [nxrt_ir::Dim::Static(1)])
            || !constant_i64(g, &op.into_node(), 1)
                .is_ok_and(|axes| matches!(axes.as_slice(), [-1] | [3]))
        {
            return false;
        }
        let Ok(shape) = logical_shape(g, op.x) else {
            return false;
        };
        let [1, rows, heads, 128] = *shape.as_slice() else {
            return false;
        };
        rows > 0
            && heads > 0
            && nxrt_ir::checked_numel(&shape).is_some_and(|n| n <= i32::MAX as usize)
            && logical_shape(g, op.sum).is_ok_and(|s| s == [1, rows, heads, 1])
    }
}

#[cfg(test)]
mod terminal_tests;
#[cfg(all(test, feature = "fusion-ablation", target_os = "macos"))]
mod tests;
#[cfg(test)]
mod view_tests;
#[cfg(all(test, feature = "fusion-ablation", target_os = "macos"))]
pub(in crate::drift) use tests::check_replay;

/// Only the individual layout changes. A declaration must be rechecked
/// on the live graph even after a successful selection on the same IDs.
#[cfg(test)]
fn check_dense_ports(g: &mut Graph, id: NodeId) {
    let admitted = |graph: &Graph| {
        let n = graph.node(id);
        if n.is_default_domain() {
            plan::replay_standard(graph, n).is_some()
        } else {
            select(graph, n).is_some()
        }
    };
    assert!(admitted(g), "{}", g.node(id).op_type);
    let n = g.node(id);
    let ports: Vec<_> = n.input_values().chain(n.output_values()).collect();
    for port in ports {
        let old = g.value(port).layout.clone();
        let rank = g.value(port).shape().len();
        g.value_mut(port)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![0; rank.max(1)]));
        assert!(
            !admitted(g),
            "{} accepted invalid strides on {port:?}",
            g.node(id).op_type
        );
        g.value_mut(port).set_layout(old);
    }
    assert!(admitted(g), "{}", g.node(id).op_type);
}

#[cfg(test)]
const POINTWISE: &[(&str, bool)] = &[
    ("Tanh", false),
    ("Log", false),
    ("Exp", false),
    ("Abs", false),
    ("Sign", false),
    ("Neg", false),
    ("Sqrt", false),
    ("Sigmoid", false),
    ("Reciprocal", false),
    ("Relu", false),
    ("Softplus", false),
    ("Cos", false),
    ("Sin", false),
    ("Pow", true),
    ("Add", true),
    ("Mul", true),
    ("Sub", true),
    ("Div", true),
    ("Min", true),
    ("Max", true),
    ("Swish", false),
    ("Gelu", false),
    ("Expm1", false),
    ("Log1p", false),
    ("LogCumSumExp", false),
    ("SwiGLU", true),
    ("GeGLU", true),
];

#[test]
fn replay_checks_pointwise_ports_and_keeps_source_candidates() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let [x, alpha, gain, y, z] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 2, 3, 5])));
    for v in [x, alpha, gain] {
        g.add_input(v);
    }
    g.insert_node(
        snake::Snake {
            x,
            alpha,
            gain,
            output: y,
        }
        .into_node(),
    );
    g.add_output(z);
    let wrong_shape = g.create_value(DataType::Float32, static_shape([1, 2, 3, 6]));
    let wrong_type = g.create_value(DataType::Int32, static_shape([1, 2, 3, 5]));
    for &(name, binary) in POINTWISE {
        let args = if binary {
            vec![Some(y), Some(x)]
        } else {
            vec![Some(y)]
        };
        let mut n = Node::new(NodeId(0), name, args, vec![z]);
        let mut candidate = g.clone();
        let id = candidate.insert_node(n.clone());
        check_dense_ports(&mut candidate, id);
        assert!(plan::lowered(&candidate, true)?.is_some(), "{name}");
        for output in [wrong_shape, wrong_type] {
            n.set_output(0, Some(output));
            assert!(plan::replay_standard(&g, &n).is_none(), "{name}");
        }
        n.set_output(0, Some(z));
        n.set_input(0, None);
        assert!(plan::replay_standard(&g, &n).is_none(), "{name}");
        n.set_input(0, Some(y));
        n.overload = "other".into();
        assert!(plan::replay_standard(&g, &n).is_none(), "{name}");
    }
    for (op, rhs) in [("Sin", z), ("Sigmoid", y)] {
        let mut candidate = g.clone();
        candidate.insert_node(Node::new(NodeId(0), op, vec![Some(y)], vec![z]));
        let w = candidate.create_value(DataType::Float32, static_shape([1, 2, 3, 5]));
        candidate.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(z), Some(rhs)],
            vec![w],
        ));
        candidate.set_outputs(vec![w]);
        assert!(plan::lowered(&candidate, true)?.is_none(), "{op}");
    }
    Ok(())
}

#[test]
fn replay_checks_reduction_axis_and_arithmetic_ports() -> anyhow::Result<()> {
    use nxrt_ir::{TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(crate::drift::DRIFT_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 1, 3, 128]));
    let sum = g.create_value(DataType::Float32, static_shape([1, 1, 3, 1]));
    let y = g.create_value(DataType::Float32, static_shape([1, 1, 3, 128]));
    let axes = g.create_value(DataType::Int64, static_shape([1]));
    let axis = |a: i64| {
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], a.to_le_bytes().to_vec()).into(),
        )
    };
    g.set_initializer(axes, axis(3));
    g.add_input(x);
    g.add_output(y);
    let call = SumSquares { x, axes, sum };
    let id = g.insert_node(call.into_node());
    check_dense_ports(&mut g, id);
    g.value_mut(axes)
        .set_layout(nxrt_ir::TensorLayout::strided(vec![2]));
    assert!(!call.admitted(&g));
    g.value_mut(axes)
        .set_layout(nxrt_ir::TensorLayout::contiguous());
    g.insert_node(Node::new(
        NodeId(0),
        "Div",
        vec![Some(x), Some(sum)],
        vec![y],
    ));
    assert!(plan::lowered(&g, true)?.is_some());
    g.set_initializer(axes, axis(2));
    assert!(plan::lowered(&g, true)?.is_none());
    g.set_initializer(axes, axis(-1));
    assert!(plan::lowered(&g, true)?.is_some());
    g.remove_initializer(axes);
    let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![axes]);
    constant
        .attributes
        .insert("value_ints".into(), nxrt_ir::Attribute::Ints(vec![-1]));
    g.insert_node(constant);
    assert!(plan::lowered(&g, true)?.is_some());
    let mut exposed = g.clone();
    exposed.add_output(axes);
    assert!(plan::lowered(&exposed, true)?.is_none());
    let bad = g
        .nodes()
        .keys()
        .find(|&id| g.node(id).op_type == "Div")
        .unwrap();
    g.node_mut(bad).set_op_type("Sqrt");
    assert!(plan::lowered(&g, true)?.is_none());
    Ok(())
}

// The gate is sigmoid(x @ gate_weights.T). A dense [K,1] gate bank
// represents the same vector as [1,K] and needs no transpose.
nxrt_ir::define_operator!(pub(super) ProjectionPair,crate::drift::DRIFT_DOMAIN,"ProjectionPair",1,
    inputs [x,router,gate_weights], optional [], outputs [scores,gate], optional [], attributes []);

impl ProjectionPair {
    pub(super) fn from_ports(x: ValueId, [wide, gate]: [ProjectionPort; 2]) -> Self {
        let logical = |port: ProjectionPort| match port.rhs {
            ProjectionRhs::Transposed(rhs) => rhs,
            ProjectionRhs::Column => port.weights,
        };
        Self {
            x,
            router: logical(wide),
            gate_weights: logical(gate),
            scores: wide.output,
            gate: gate.output,
        }
    }

    // Reconstruct physical ports from the logical matrices. A static
    // Reshape may remain outside the contracted region. Its backing is
    // already bound even when its view is scheduled after the first use.
    pub(super) fn ports(&self, g: &Graph) -> Result<[ProjectionPort; 2]> {
        let port = |rhs, output, column| -> Result<ProjectionPort> {
            let layout = tensor(g, rhs)?;
            if column {
                let [_, _, k, _] = layout.shape();
                return Ok(ProjectionPort {
                    weights: rhs,
                    rhs: ProjectionRhs::Column,
                    layout: Tensor::new([1, 1, 1, k], Scalar::F32)?,
                    output,
                });
            }
            let weights = projection_input(g, rhs).unwrap_or(rhs);
            Ok(ProjectionPort {
                weights,
                rhs: ProjectionRhs::Transposed(rhs),
                layout,
                output,
            })
        };
        Ok([
            port(self.router, self.scores, false)?,
            port(self.gate_weights, self.gate, self.column(g))?,
        ])
    }

    fn column(&self, g: &Graph) -> bool {
        matches!(
            g.value(self.gate_weights).shape(),
            [_, nxrt_ir::Dim::Static(1)]
        ) && g.value(self.gate_weights).shape()[0] != nxrt_ir::Dim::Static(1)
    }

    pub(super) fn admitted(&self, g: &Graph) -> bool {
        nxrt_ep_api::registry::KernelSpec::admits(&PairedProduct, self, g)
    }
}

struct PairedProduct;
impl nxrt_ep_api::registry::KernelSpec for PairedProduct {
    type Op<'g> = ProjectionPair;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &ProjectionPair, g: &Graph) -> bool {
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        if [op.x, op.router, op.gate_weights, op.scores, op.gate]
            .into_iter()
            .any(|id| {
                g.try_value(id)
                    .is_none_or(|v| v.dtype() != DataType::Float32)
                    || layout
                        .select(id, &[nxrt_ir::LayoutConstraint::Contiguous])
                        .is_none()
                    || tensor(g, id).is_err()
            })
        {
            return false;
        }
        let [Ok(mut x), Ok(router), Ok(weights), Ok(scores), Ok(gate)] =
            [op.x, op.router, op.gate_weights, op.scores, op.gate].map(|id| logical_shape(g, id))
        else {
            return false;
        };
        let [columns, inner] = *router.as_slice() else {
            return false;
        };
        let [batch @ .., rows, k] = x.as_slice() else {
            return false;
        };
        if batch.iter().any(|&d| d != 1)
            || !(1..=16).contains(rows)
            || *k != inner
            || inner == 0
            || inner > i32::MAX as usize - 128
            || columns < 4
            || !(weights == [1, inner]
                || (weights == [inner, 1] && *rows == 1 && inner % 32 == 0 && columns % 4 == 0))
        {
            return false;
        }
        x.pop();
        scores.strip_suffix(&[columns]) == Some(x.as_slice())
            && gate.strip_suffix(&[1]) == Some(x.as_slice())
    }
}

// Claim the same closed region before single-product provider passes.
// The compiler still owns device selection and the independent kernel
// switch, including when a serialized call bypasses this rewrite.
pub(crate) struct FuseProjectionPair;
impl OptimizationPass for FuseProjectionPair {
    fn name(&self) -> &str {
        "DriftProjectionPair"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g.nodes().values().any(|n| n.op_type == "Sigmoid") {
            return Ok(());
        }
        let mut separate: HashMap<_, _> = g
            .nodes()
            .values()
            .filter_map(|n| {
                let (id, w, _) = direct_matmul_source(g, n)?;
                Some((id, w))
            })
            .collect();
        if separate.is_empty() {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut selection = selection::Selection::new(g, &order);
        let Ok(pairs) = pair_ordered_matmuls(
            &mut selection,
            |op| {
                // Isolated graph kernels bind each input once.
                op.x != op.router && op.x != op.gate_weights && op.router != op.gate_weights
            },
            g,
            &order,
            &mut separate,
            &mut Default::default(),
        ) else {
            return Ok(());
        };
        if pairs.is_empty() {
            return Ok(());
        }
        let calls = order.iter().filter_map(|&id| {
            let &ports = pairs.get(&id)?;
            let x = g.node(id).inputs()[0]?;
            Some((id, ProjectionPair::from_ports(x, ports).into_node()))
        });
        let next = selection
            .rewrite_mixed::<emission::private::Kind, _>([], |_| calls)?
            .finish()?
            .into_owned();
        *g = next;
        Ok(())
    }
}

/// Exercise the same generated arithmetic and cache models as the Metal
/// matrix on hosts without a device. The host check covers only rewrites.
#[cfg(all(test, feature = "fusion-ablation"))]
#[test]
#[ignore = "requires the model directory from scripts/check_drift_ablation.py"]
fn source_ablation_matrix() -> anyhow::Result<()> {
    use crate::fusion::Rules;
    use nxrt_optimizer::ablation::Ablation;
    let root = std::env::var_os("NXRT_DRIFT_TEST_MODELS").expect("set NXRT_DRIFT_TEST_MODELS");
    let expected = [
        ("PackedRows", "DriftPackedRows", 6),
        ("PairwiseDistance", "DriftPairwiseDistance", 2),
        ("RoundedProjection", FuseRounded.name(), 4),
        ("SplitGLU", super::FuseSplitGlu.name(), 4),
        ("ProjectedGLU", super::FuseSplitGlu.name(), 4),
        ("DenseSwiGLU", FuseDense.name(), 2),
        ("ScatterElementsPair", FuseElementsPair.name(), 3),
        ("TensorScatterPair", FuseTensorPair.name(), 4),
        ("PackedSwiGLU", FusePacked.name(), 2),
        ("Q8SwiGLURouter", FuseRouter.name(), 1),
        ("Q8GatedProjection", FuseQ8Gate.name(), 3),
        ("Q8ProjectionPair", FuseQ8Pair.name(), 5),
        ("Q8HalfPair", FuseMixed.name(), 4),
        ("Q8SplitGate", FuseSplit.name(), 1),
        ("Q8QKVGatedProjection", FuseJoint.name(), 4),
        ("ProjectionPair", FuseProjectionPair.name(), 2),
        ("GatedRMS", super::FuseGatedRms.name(), 3),
        ("FlatStreamRMS", FuseStreamRms.name(), 1),
        ("ResidualAddRMS", FuseStreamRms.name(), 2),
        ("ConditionedNgramGate", FuseNgram.name(), 3),
        ("NgramIndex", FuseIndex.name(), 1),
        ("RotaryLayout", FuseRotary.name(), 2),
        ("RotaryRmsPair", FuseRotary.name(), 1),
    ];
    let mut totals = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_none_or(|ext| ext != "onnx") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let name = stem.split_once('-').unwrap().0;
        let (_, target, _) = expected
            .iter()
            .find(|(op, _, _)| *op == name)
            .ok_or_else(|| anyhow::anyhow!("unexpected model {path:?}"))?;
        let rule = Rules::RULES.iter().find(|r| r.key().1 == *target).unwrap();
        let source = std::fs::read(&path)?;
        for enabled in [false, true] {
            let mut graph = nxrt_loader::load_model_ir_bytes(&source, &Default::default())?;
            let mut passes = crate::ProjectionPasses {
                metal: true,
                subgroup: true,
                whole: true,
                tensor_ops: true,
            }
            .build()
            .into_iter();
            // QKV, mixed and router winners consume earlier packed calls.
            // Compare both arms at the same point in the provider pipeline.
            let pass = loop {
                let pass = passes
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing {target} for {path:?}"))?;
                if pass.name() == *target {
                    break pass;
                }
                pass.run(&mut graph, &PassContext::new())?;
            };
            let before = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
            let policy = if enabled {
                Ablation::default()
            } else {
                Ablation::default().without_exact([rule.clone()])
            }
            .with_registry(Rules::RULES)
            .observed();
            policy.run(pass.as_ref(), &mut graph, &PassContext::new())?;
            graph.validate().unwrap();
            let counts = policy.snapshot();
            let count = &counts[rule];
            assert_eq!(
                (count.changed, count.skipped),
                (usize::from(enabled), usize::from(!enabled)),
                "{path:?}"
            );
            let winners = graph
                .nodes()
                .values()
                .filter(|n| n.domain() == crate::drift::DRIFT_DOMAIN && n.op_type == name)
                .collect::<Vec<_>>();
            if enabled {
                assert_eq!(winners.len(), 1, "{path:?}");
                let standalone = matches!(name, "PackedRows" | "PairwiseDistance");
                if !standalone {
                    assert!(select(&graph, winners[0]).is_some(), "{path:?}");
                }
                let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
                drop(graph);
                let mut reloaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
                let id = reloaded
                    .nodes()
                    .values()
                    .find(|n| n.domain() == crate::drift::DRIFT_DOMAIN && n.op_type == name)
                    .unwrap()
                    .id();
                if standalone {
                    let n = reloaded.node(id);
                    assert!(
                        crate::registry::GraphOp::resolve(
                            &reloaded,
                            n,
                            reloaded.effective_opset(n).unwrap(),
                            || panic!("standalone call unexpectedly requested hardware"),
                        )
                        .is_some(),
                        "{path:?}"
                    );
                } else {
                    if stem.contains("-shared-") {
                        let n = reloaded.node(id);
                        assert!(standalone_graph_op(&reloaded, n));
                        assert!(!unique_inputs(n));
                        let formal = standalone::isolate_call(&reloaded, n)?;
                        assert!(unique_inputs(formal.node(id)));
                        assert_eq!(
                            formal.inputs(),
                            formal.node(id).input_values().collect::<Vec<_>>()
                        );
                        assert_eq!(formal.node(id).outputs(), n.outputs());
                        assert!(plan::lowered(&formal, true)?.is_some());
                    }
                    check_dense_ports(&mut reloaded, id);
                    assert!(plan::lowered(&reloaded, true)?.is_some(), "{path:?}");
                }
            } else {
                assert!(winners.is_empty(), "{path:?}");
                assert_eq!(
                    before,
                    nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?,
                    "{path:?}"
                );
            }
        }
        *totals.entry(name.to_owned()).or_insert(0) += 1;
    }
    assert_eq!(
        totals,
        expected
            .into_iter()
            .map(|(op, _, count)| (op.to_owned(), count))
            .collect()
    );
    Ok(())
}

/// Load independently authored nodes on CI without a device. The kernel
/// must reject a runtime recipe even if it has the same declared shape.
#[cfg(all(test, feature = "fusion-ablation"))]
#[test]
#[ignore = "requires scripts/check_drift_ablation.py --immutable-calls fixtures"]
fn immutable_call_matrix() -> anyhow::Result<()> {
    let root = std::path::PathBuf::from(std::env::var_os("NXRT_DRIFT_TEST_MODELS").unwrap());
    for (name, live, slots) in [
        ("SumSquares-axis-1", 1, 2),
        ("SumSquares-axis3", 1, 2),
        ("PermutedGate-direct", 2, 3),
        ("PermutedGate-empty", 2, 4),
        ("PermutedGate-flat", 2, 4),
    ] {
        let bytes = std::fs::read(root.join(format!("{name}.onnx")))?;
        let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        let id = g.nodes().keys().next().unwrap();
        assert_eq!(g.nodes().len(), 1);
        assert_eq!(g.node(id).inputs().len(), slots, "{name}");
        check_dense_ports(&mut g, id);
        assert!(standalone_graph_op(&g, g.node(id)), "{name}");
        for param in g.node(id).input_values().skip(live) {
            let mut dynamic = g.clone();
            dynamic.remove_initializer(param);
            dynamic.add_input(param);
            assert!(!standalone_graph_op(&dynamic, dynamic.node(id)), "{name}");
        }
    }
    Ok(())
}
