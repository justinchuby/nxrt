//! Drift registrations pair admission with preparation on the cold path.
//! Graph kernels need the surrounding IR. Control flow remains owned by the
//! enclosing GraphKernelCompiler, and whole partitions use the graph compiler.

use super::*;
use nxrt_ep_api::GraphKernelRequest;
use nxrt_ir::Graph;

/// A successful graph lookup carries the validated arguments into preparation.
/// Both callbacks resolve against their current graph, including after rewrites.
pub(super) enum GraphOp<'a> {
    PairwiseDistance(matrix_ops::Spec),
    VisibleScores(Box<multi_head_attention::VisibleScores>),
    PackedRows(Box<gather_block_quantized::Gather>),
    Indexed(Box<attention::indexed::Plan>),
    Prefix(Box<std::borrow::Cow<'a, Graph>>),
    Standalone,
    PrivateMatMul(fused_matmul::DenseProduct),
    OnnxMatrixProduct,
    Reduction(reduction::Reduction),
    DilatedConv,
    NonZero,
    Elementary(elementary_contrib::Spec),
    Normalization(layer_normalization::Spec),
    PackedNormalization(axis_math::Operation),
    Decode(image_decoder::DecodeImage),
    SigmoidMul(usize),
    NarrowBinary(u32),
    SignedUnary(bitwise::SignedUnary),
    CompareSelect(region::CompareSelect),
    CastView(Vec<usize>),
    Region,
}

impl<'a> GraphOp<'a> {
    pub(super) fn resolve<'device>(
        graph: &'a Graph,
        node: &'a Node,
        opset: u64,
        device: impl FnOnce() -> &'device Backend,
    ) -> Option<Self> {
        // A serialized call can originate on another device. Repeat the
        // same capability checks at claim and construction, before lowering.
        if node.domain() == drift::DRIFT_DOMAIN {
            match node.op_type.as_str() {
                region::COMPARE_SELECT => {
                    if opset != 1 {
                        return None;
                    }
                    return region::CompareSelect::decode(graph, node).map(Self::CompareSelect);
                }
                pairwise_distance::OP => {
                    return pairwise_distance::decode(graph, node, opset)
                        .map(Self::PairwiseDistance);
                }
                packed_rows::OP => {
                    return Some(Self::PackedRows(Box::new(packed_rows::decode(
                        graph, node, opset,
                    )?)));
                }
                attention::indexed::OP => {
                    if opset != 1 {
                        return None;
                    }
                    let backend = device();
                    if !backend.supports_whole_graph() {
                        return None;
                    }
                    let plan = attention::indexed::Plan::decode(
                        graph,
                        node,
                        backend.builder_api.supports_subgroup(),
                    )?;
                    return Some(Self::Indexed(Box::new(plan)));
                }
                drift::graph::prefix::OP => {
                    if opset != 1 || !device().supports_whole_graph() {
                        return None;
                    }
                    return Some(Self::Prefix(Box::new(drift::graph::prefix::body(
                        graph, node,
                    )?)));
                }
                layer_normalization::GROUP_SWISH => {
                    if opset != 1 {
                        return None;
                    }
                    let spec = layer_normalization::Spec::claim_channel(node, graph, opset)?;
                    let backend = device();
                    if backend.name != "metal"
                        || !backend.builder_api.supports_subgroup()
                        || (graph.value(node.inputs()[0]?).dtype() == DataType::BFloat16
                            && !backend.builder_api.supports_tensor_ops())
                    {
                        return None;
                    }
                    return Some(Self::Normalization(spec));
                }
                _ => {}
            }
        }
        if let Some(plan) = multi_head_attention::MultiHeadAttention::scores(graph, node, opset) {
            return Some(Self::VisibleScores(Box::new(plan)));
        }
        if region::is_region(node, opset) {
            return Some(Self::Region);
        }
        if opset == 1
            && let Some(output) = region::cast_view_shape(graph, node)
        {
            return Some(Self::CastView(output));
        }
        if drift::graph::standalone_graph_op(graph, node) && device().supports_whole_graph() {
            return Some(Self::Standalone);
        }
        if opset == 1
            && let Some(kernel) = fused_matmul::private_kernel(graph, node)
        {
            return Some(Self::PrivateMatMul(kernel));
        }
        if fused_matmul::claims_onnx_matrix_product(graph, node) {
            return Some(Self::OnnxMatrixProduct);
        }
        if let Some(spec) = reduction::collapsible(graph, node) {
            return Some(Self::Reduction(spec));
        }
        if causal_conv::claims_dilated(node, graph) {
            return Some(Self::DilatedConv);
        }
        if nonzero::claims(node, graph, opset) {
            return Some(Self::NonZero);
        }
        if let Some(spec) = elementary_contrib::Spec::claim(node, graph, opset) {
            return Some(Self::Elementary(spec));
        }
        if let Some(spec) = layer_normalization::Spec::claim_rms(node, graph, opset)
            .or_else(|| layer_normalization::Spec::claim_channel(node, graph, opset))
        {
            return Some(Self::Normalization(spec));
        }
        if let Some(op) = axis_math::packed_normalization(node, graph, opset) {
            return Some(Self::PackedNormalization(op));
        }
        if let Some(image) = image_decoder::claim(node, graph, opset) {
            return Some(Self::Decode(image));
        }
        if let Some(slot) = elementwise::claim_sigmoid_mul(node, graph, opset) {
            return Some(Self::SigmoidMul(slot));
        }
        Self::resolve_ports(graph, node, opset)
    }

    // A one-node upgrade preserves every operand and result ID. Only
    // kernels that use the source graph for port metadata alone may
    // dispatch from the converted node without rewriting its siblings.
    pub(super) fn resolve_converted(
        graph: &Graph,
        node: &Node,
        opset: u64,
        supports_whole_graph: impl FnOnce() -> bool,
    ) -> Option<Self> {
        // Standalone preparation isolates the original node by ID. Only
        // reuse it across revisions when both describe the same writer.
        if scatter::is_tensor_scatter(node, opset)
            && let Some(source) = graph.try_node(node.id())
            && source.op_type == node.op_type
            && source.inputs() == node.inputs()
            && source.outputs() == node.outputs()
            && drift::graph::standalone_graph_op(graph, source)
            && let Some(data) = source.input_values().next()
            && let Some(shape) = graph.value(data).tensor_shape()
            && let Some(mode) = scatter::tensor_scatter_axis_mode(source, shape.len())
            && scatter::tensor_scatter_axis_mode(node, shape.len()) == Some(mode)
            && supports_whole_graph()
        {
            return Some(Self::Standalone);
        }
        Self::resolve_ports(graph, node, opset)
    }

    fn resolve_ports(graph: &Graph, node: &Node, opset: u64) -> Option<Self> {
        if let Some(op) = bitwise::SignedUnary::claim(graph, node, opset) {
            return Some(Self::SignedUnary(op));
        }
        elementwise::narrow_binary_code(node, graph, opset).map(Self::NarrowBinary)
    }

    pub(super) fn prepare(
        self,
        provider: &DriftProvider,
        request: GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        let backend = &provider.backend;
        let (graph, node) = (request.graph, request.node);
        match self {
            Self::PairwiseDistance(spec) => Ok(spec.prepare(Arc::clone(backend))),
            Self::VisibleScores(plan) => plan.prepare(node, Arc::clone(backend)),
            Self::PackedRows(spec) => spec.compile(backend),
            Self::Indexed(plan) => plan.prepare(Arc::clone(backend)),
            Self::Prefix(body) => {
                provider.prepare_graph(&body, request.execution_resources, request.scope)
            }
            Self::Standalone => {
                drift::graph::prepare_graph_op(backend.primitive_api.clone(), graph, node)
            }
            Self::PrivateMatMul(kernel) => Ok(kernel.prepare(Arc::clone(backend))),
            Self::OnnxMatrixProduct => Ok(fused_matmul::prepare_onnx(Arc::clone(backend))),
            Self::Reduction(spec) => spec.compile(Arc::clone(backend), shapes),
            Self::DilatedConv => {
                Ok(causal_conv::Spec::parse(node, opset)?.prepare(Arc::clone(backend)))
            }
            Self::NonZero => Ok(nonzero::prepare(Arc::clone(backend), opset)),
            Self::Elementary(spec) => Ok(spec.prepare(Arc::clone(backend))),
            Self::Normalization(spec) => Ok(spec.prepare(Arc::clone(backend))),
            Self::PackedNormalization(op) => Ok(op.prepare(Arc::clone(backend))),
            Self::Decode(image) => Ok(Box::new(image)),
            Self::SigmoidMul(slot) => {
                Ok(elementwise::prepare_sigmoid_mul(Arc::clone(backend), slot))
            }
            // Use checked kernel metadata sizing instead of the generic broadcast rule.
            Self::SignedUnary(op) => Ok(elementwise::prepare_signed_unary(
                Arc::clone(backend),
                node.op_type.clone(),
                op,
            )),
            Self::NarrowBinary(code) => Ok(elementwise::prepare(
                Arc::clone(backend),
                node.op_type.clone(),
                code,
                2,
            )),
            Self::CompareSelect(spec) => spec.prepare(backend, shapes),
            Self::Region => region::compile(backend, graph, node, shapes),
            Self::CastView(output) => CastF32Kernel::compile(backend, shapes, output),
        }
    }
}

// These kernels validate symbolic shapes and only need rank at preparation.
// Shape-specialized kernels, backend-dependent routes and graph rewrites have
// different contracts and are selected separately.
type Admit = fn(&Node, u64, &[Shape], &[DataType]) -> Result<()>;
type Prepare = fn(&Node, u64, usize, Arc<Backend>) -> Result<Box<dyn Kernel>>;

type Layouts = fn(&Node) -> (Option<usize>, usize);

struct Registration {
    matches: fn(&Node, u64) -> bool,
    admit: Admit,
    prepare: Prepare,
    layouts: Layouts,
}

const fn register(
    matches: fn(&Node, u64) -> bool,
    admit: Admit,
    prepare: Prepare,
    layouts: Layouts,
) -> Registration {
    Registration {
        matches,
        admit,
        prepare,
        layouts,
    }
}

fn single_output(node: &Node) -> (Option<usize>, usize) {
    (Some(node.inputs().len()), 1)
}

fn all_ports(node: &Node) -> (Option<usize>, usize) {
    (Some(node.inputs().len()), node.outputs().len())
}

// Every entry supplies a schema predicate, symbolic admission, a constructor
// and the positional layout contract. Keep optional ports in schema order.
static METADATA: &[Registration] = &[
    register(
        multi_head_attention::matches,
        |n, v, s, t| {
            require(
                multi_head_attention::admits(n, v, s, t),
                "ML Drift MultiHeadAttention requires FP32 activations and compatible Q/K/V, mask, and cache ranks",
            )
        },
        |n, _, _, backend| Ok(multi_head_attention::prepare(n, backend)),
        all_ports,
    ),
    register(
        block_fp4_matmul::matches,
        |n, _, s, t| block_fp4_matmul::admit(n, s, t),
        |n, _, _, backend| block_fp4_matmul::prepare(n, backend),
        single_output,
    ),
    // LATENT can omit the trailing value-cache output.
    register(
        paged_attention::matches,
        |n, _, s, t| paged_attention::admit(n, s, t),
        |n, _, _, backend| paged_attention::prepare(n, backend),
        |n| (Some(n.inputs().len()), 3),
    ),
    register(
        packed_attention::matches,
        |n, _, s, t| packed_attention::admit(n, s, t),
        |n, _, _, backend| packed_attention::prepare(n, backend),
        single_output,
    ),
    // Preselected caches can omit the position input.
    register(
        rotary::dynamic,
        rotary::admit_dynamic,
        |n, v, _, backend| Ok(rotary::prepare_dynamic(n, v, backend)),
        |_| (Some(4), 1),
    ),
    register(
        linear_attention::matches,
        |n, v, s, t| linear_attention::Spec::parse(n, v)?.validate(s, t),
        |n, v, _, backend| Ok(linear_attention::Spec::parse(n, v)?.prepare(backend)),
        all_ports,
    ),
    register(
        packed_ssm::matches,
        |n, _, s, t| packed_ssm::admit(n, s, t),
        |n, _, _, backend| packed_ssm::prepare(n, backend),
        all_ports,
    ),
    register(
        causal_conv::matches,
        |n, v, s, t| causal_conv::Spec::parse(n, v)?.validate(s, t),
        |n, v, _, backend| Ok(causal_conv::Spec::parse(n, v)?.prepare(backend)),
        all_ports,
    ),
    register(
        |node, _| deform_conv::matches(node),
        deform_conv::validate,
        |n, v, _, backend| deform_conv::prepare(n, v, backend),
        single_output,
    ),
    register(
        |node, _| nxrt_ep_api::rnn::CellKind::from_node(node).is_some(),
        |n, v, s, t| recurrent::admit(n, s, t, v),
        |n, _, _, backend| recurrent::prepare(n, backend),
        all_ports,
    ),
    // Random*Like only reads input metadata.
    register(
        |node, _| random::matches(node),
        |n, v, _, t| random::validate(n, v, t),
        |n, v, _, backend| random::prepare(n, v, backend),
        |_| (None, 1),
    ),
    register(
        |node, _| sampler::matches(node),
        |n, v, s, t| {
            require(
                t == [DataType::Float32],
                "ML Drift samplers require a single FP32 input",
            )?;
            sampler::Sampler::parse(n, v, s.first().map_or(0, Vec::len))?;
            nxrt_ep_api::random::CounterStream::from_node(n)?;
            Ok(())
        },
        |n, v, rank, backend| sampler::Sampler::parse(n, v, rank)?.prepare(n, backend),
        |_| (Some(1), 1),
    ),
    register(
        |node, _| node.is_default_domain() && node.op_type == "STFT",
        |n, v, s, t| {
            require(
                stft::supports(n, t) && stft::parse(n, v, s.first().map_or(0, Vec::len)).is_some(),
                "ML Drift STFT needs a rank-3 FP32 signal, a positive integer frame step and valid frame controls",
            )
        },
        |n, v, rank, backend| {
            let mode = stft::parse(n, v, rank).ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift STFT needs valid attributes and rank-3 signal".into(),
                )
            })?;
            Ok(stft::prepare(mode, backend))
        },
        single_output,
    ),
    register(
        |node, _| node.is_default_domain() && node.op_type == "Einsum",
        |n, v, s, t| einsum::admit(n, s, t, v),
        |n, v, _, backend| Ok(einsum::prepare(n, v, backend)),
        single_output,
    ),
    register(
        |node, opset| opset >= 12 && nxrt_ep_api::negative_log_likelihood_loss::is_loss(node),
        loss::admit,
        |n, v, _, backend| loss::prepare(n, v, backend),
        all_ports,
    ),
    register(
        |node, _| grouped_matmul::matches(node),
        grouped_matmul::admit,
        |n, v, _, backend| grouped_matmul::prepare(n, v, backend),
        single_output,
    ),
    register(
        packed_codecs::is_packing,
        |n, _, s, t| {
            require(
                packed_codecs::packing_admit(n, s, t),
                "ML Drift Pack/Unpack requires valid radix and word geometry",
            )
        },
        |n, _, _, backend| packed_codecs::prepare_packing(n, backend),
        single_output,
    ),
    register(
        |node, opset| layer_normalization::matches(node) && opset >= 17,
        layer_normalization::admit,
        layer_normalization::prepare,
        all_ports,
    ),
    register(
        fused_matmul::matches,
        |n, _, s, t| fused_matmul::admit(n, s, t),
        |n, _, _, backend| fused_matmul::prepare(n, backend),
        |_| (Some(2), 1),
    ),
    register(
        qmoe::matches,
        |n, _, s, t| {
            require(
                qmoe::admit(n, s, t),
                "ML Drift QMoE requires matching symmetric INT4/INT8 expert geometry and float inputs",
            )
        },
        |n, _, _, backend| Ok(qmoe::prepare(n, backend)),
        single_output,
    ),
    register(
        ml_linear::matches,
        |n, _, s, t| ml_linear::admit(n, s, t),
        |n, _, _, backend| ml_linear::prepare(n, backend),
        single_output,
    ),
    register(
        feature_vectorizer::matches,
        |n, _, s, t| feature_vectorizer::admit(n, s, t),
        |n, _, _, backend| feature_vectorizer::prepare(n, backend),
        single_output,
    ),
    register(
        array_feature_extractor::matches,
        |n, _, s, t| array_feature_extractor::admit(n, s, t),
        |_, _, _, backend| Ok(array_feature_extractor::prepare(backend)),
        |_| (Some(2), 1),
    ),
    register(
        ml_preprocess::matches,
        |n, _, s, t| ml_preprocess::admit(n, s, t),
        |n, _, _, backend| ml_preprocess::prepare(n, backend),
        |_| (Some(1), 1),
    ),
    register(
        one_hot_encoder::matches,
        |n, _, _, t| one_hot_encoder::admit(n, t),
        |n, _, _, backend| one_hot_encoder::prepare(n, backend),
        |_| (Some(1), 1),
    ),
    register(
        label_encoder::matches,
        |n, v, _, t| label_encoder::admit(n, v, t),
        |n, v, _, backend| label_encoder::prepare(n, v, backend),
        |_| (Some(1), 1),
    ),
    register(
        |node, _| tree_ensemble::matches(node),
        tree_ensemble::admit,
        |n, v, _, backend| tree_ensemble::prepare(n, v, backend),
        |_| (Some(1), 1),
    ),
    register(
        |node, opset| opset >= 9 && node.is_default_domain() && node.op_type == tfidf::OP,
        |n, _, s, t| tfidf::admit(n, s, t),
        |n, _, _, backend| tfidf::prepare(n, backend),
        |_| (Some(1), 1),
    ),
    register(
        sum_to_shape::matches,
        |n, _, s, t| sum_to_shape::admit(n, s, t),
        |_, _, _, backend| Ok(sum_to_shape::prepare(backend)),
        |_| (Some(2), 1),
    ),
];

/// Resolve the domain and opset once per callback. The node and registration
/// stay paired through validation or construction. No runtime registry setup.
pub(super) struct MetadataOp<'a> {
    node: &'a Node,
    opset: u64,
    registration: &'static Registration,
}

impl<'a> MetadataOp<'a> {
    pub(super) fn resolve(node: &'a Node, opset: u64) -> Option<Self> {
        let registration =
            nxrt_ep_api::registry::select_kernel(METADATA, |op| (op.matches)(node, opset))?
                .implementation;
        Some(Self {
            node,
            opset,
            registration,
        })
    }

    pub(super) fn supports(&self, shapes: &[Shape], dtypes: &[DataType]) -> KernelMatch {
        if let Err(error) = (self.registration.admit)(self.node, self.opset, shapes, dtypes) {
            return KernelMatch::unsupported(error.to_string());
        }
        let (inputs, outputs) = (self.registration.layouts)(self.node);
        KernelMatch::Supported {
            workspace_planning: WorkspacePlanning::Metadata,
            cost: nxrt_ep_api::Cost::ZERO,
            required_input_layouts: inputs.map(|count| vec![TensorLayout::contiguous(); count]),
            output_layouts: vec![TensorLayout::contiguous(); outputs],
        }
    }

    pub(super) fn prepare(
        self,
        shapes: &[Vec<usize>],
        backend: &Arc<Backend>,
    ) -> Result<Box<dyn Kernel>> {
        (self.registration.prepare)(
            self.node,
            self.opset,
            shapes.first().map_or(0, Vec::len),
            Arc::clone(backend),
        )
    }
}

fn require(valid: bool, reason: &'static str) -> Result<()> {
    if valid {
        Ok(())
    } else {
        Err(EpError::KernelFailed(reason.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, Dim, NodeId, ValueId, static_shape};

    fn node(name: &str, inputs: u32) -> Node {
        Node::new(
            NodeId(0),
            name,
            (0..inputs).map(|i| Some(ValueId(i))).collect(),
            vec![ValueId(inputs)],
        )
    }

    #[test]
    fn metadata_selection_requires_the_matching_domain_and_revision() {
        for (name, since) in [
            ("TfIdfVectorizer", 9),
            ("NegativeLogLikelihoodLoss", 12),
            ("SoftmaxCrossEntropyLoss", 12),
            ("LayerNormalization", 17),
            ("RotaryEmbedding", 23),
        ] {
            let mut op = node(name, 3);
            assert!(MetadataOp::resolve(&op, since - 1).is_none(), "{name}");
            assert!(MetadataOp::resolve(&op, since).is_some(), "{name}");
            op.set_domain("example.org");
            assert!(MetadataOp::resolve(&op, since).is_none(), "{name}");
        }
        let mut op = node("FusedMatMul", 2);
        op.set_domain("com.microsoft");
        assert!(MetadataOp::resolve(&op, 1).is_some());
        assert!(MetadataOp::resolve(&op, 2).is_none());
        op.set_domain(drift::DRIFT_DOMAIN);
        assert!(MetadataOp::resolve(&op, 1).is_none());
    }

    #[test]
    fn rotary_checks_metadata_and_reserves_the_optional_position_slot() {
        let op = node("RotaryEmbedding", 3);
        let entry = MetadataOp::resolve(&op, 29).unwrap();
        let shapes = [
            static_shape([1, 4, 2, 16]),
            static_shape([1, 2, 8]),
            static_shape([1, 2, 8]),
        ];
        let KernelMatch::Supported {
            workspace_planning,
            required_input_layouts,
            output_layouts,
            ..
        } = entry.supports(&shapes, &[DataType::Float32; 3])
        else {
            panic!("valid preselected caches rejected")
        };
        assert!(matches!(workspace_planning, WorkspacePlanning::Metadata));
        assert_eq!(required_input_layouts.unwrap().len(), 4);
        assert_eq!(output_layouts.len(), 1);
        assert!(
            !entry
                .supports(&shapes, &[DataType::Int32; 3])
                .is_supported()
        );
    }

    #[test]
    fn latent_attention_keeps_the_optional_value_cache_slot() {
        let mut op = Node::new(
            NodeId(0),
            "PagedAttention",
            (0..8)
                .map(|i| (!matches!(i, 2 | 4)).then_some(ValueId(i)))
                .collect(),
            vec![ValueId(8), ValueId(9)],
        );
        op.set_domain("com.microsoft");
        op.attributes
            .insert("kv_cache_layout".into(), Attribute::String("LATENT".into()));
        for (key, value) in [("num_heads", 2), ("kv_num_heads", 1), ("v_head_size", 2)] {
            op.attributes.insert(key.into(), Attribute::Int(value));
        }
        let token = Dim::Symbolic(Graph::new().intern_symbol("token"));
        let shapes = [
            vec![token, Dim::Static(6)],
            vec![token, Dim::Static(3)],
            vec![],
            static_shape([4, 1, 4, 3]),
            vec![],
            static_shape([3]),
            static_shape([2]),
            static_shape([2, 2]),
        ];
        use DataType::{Float16, Int32, Undefined};
        let types = [
            Float16, Float16, Undefined, Float16, Undefined, Int32, Int32, Int32,
        ];
        let matched = MetadataOp::resolve(&op, 1)
            .unwrap()
            .supports(&shapes, &types);
        let KernelMatch::Supported { output_layouts, .. } = matched else {
            panic!("{matched:?}")
        };
        assert_eq!(output_layouts.len(), 3);
    }

    #[test]
    fn random_like_requires_no_input_layout_and_rejects_string_storage() {
        let op = node("RandomUniformLike", 1);
        let entry = MetadataOp::resolve(&op, 22).unwrap();
        let shapes = [static_shape([3])];
        assert!(matches!(
            entry.supports(&shapes, &[DataType::Float32]),
            KernelMatch::Supported {
                required_input_layouts: None,
                ..
            }
        ));
        assert!(matches!(entry.supports(&shapes, &[DataType::String]),
            KernelMatch::Unsupported { reason } if reason.contains("RandomUniformLike")));
    }

    #[test]
    #[ignore = "requires the --region-calls ONNX fixtures"]
    fn region_call_matrix() -> anyhow::Result<()> {
        use crate::drift::rewrite::{controlled, reload};
        use nxrt_ir::graph_rewrite::OptimizationPass;
        let root = std::path::PathBuf::from(std::env::var("NXRT_DRIFT_TEST_MODELS")?);
        for (name, pass) in [
            (
                "CastInt64View-insert",
                &region::FuseCastViews as &dyn OptimizationPass,
            ),
            ("CompareSelect-repeated-port", &region::FuseCompareSelect),
            ("Region-repeated-port", &region::FuseCompareSelect),
            ("SigmoidMul-0", &elementwise::FuseSigmoidMul),
            ("SigmoidMul-1", &elementwise::FuseSigmoidMul),
            ("HalfConv-fp16", &region::HalfConvFusion),
            ("HalfConv-bf16", &region::HalfConvFusion),
        ] {
            let bytes = std::fs::read(root.join(format!("{name}.onnx")))?;
            let mut g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
            controlled(pass, &mut g);
            if name.starts_with("Region-") {
                g = reload(g);
                controlled(&region::FuseRegions, &mut g);
            }
            let mut g = reload(g);
            assert_eq!(g.num_nodes(), 1, "{name}");
            let n = g.nodes().values().next().unwrap().clone();
            assert_eq!(n.op_type, name.split_once('-').unwrap().0);
            assert!(n.local_opset().is_none());
            let accepts = |g: &Graph, n: &Node| {
                let version = g.effective_opset(n).unwrap();
                if n.op_type == "HalfConv" {
                    let inputs = n.input_values().map(|v| g.value(v)).collect::<Vec<_>>();
                    let shapes = inputs
                        .iter()
                        .map(|v| v.shape().to_vec())
                        .collect::<Vec<_>>();
                    let types = inputs.iter().map(|v| v.dtype()).collect::<Vec<_>>();
                    return region::supports_half_conv(n, version, &shapes, &types);
                }
                GraphOp::resolve(g, n, version, || {
                    panic!("unexpected partition probe for {name}")
                })
                .is_some()
            };
            assert!(accepts(&g, &n), "{name}");
            let mut bad = n.clone();
            bad.overload = "foreign".into();
            assert!(!accepts(&g, &bad), "{name}");
            if matches!(
                n.op_type.as_str(),
                "CastInt64View" | "CompareSelect" | "SigmoidMul"
            ) {
                let wrong = g.create_value(DataType::Float32, static_shape([3, 2]));
                let mut bad = n.clone();
                bad.set_output(0, Some(wrong));
                assert!(!accepts(&g, &bad), "{name}");
            }
            g.set_opset_import(drift::DRIFT_DOMAIN, 2);
            assert!(!accepts(&g, &n), "{name}");
        }
        Ok(())
    }

    #[test]
    fn private_graph_dispatch_requires_valid_geometry_before_preparation() {
        for (dtype, width, valid) in [
            (DataType::Float32, 4, true),
            (DataType::Int32, 4, false),
            (DataType::Float32, 5, false),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import(drift::DRIFT_DOMAIN, 1);
            let x = graph.create_named_value("x", dtype, static_shape([2, 4]));
            let y = graph.create_named_value("y", dtype, static_shape([2, width]));
            let out = graph.create_named_value("out", dtype, static_shape([2, 2]));
            let mut op = Node::new(NodeId(0), "FusedMatMul", vec![Some(x), Some(y)], vec![out]);
            op.version = Some(1);
            op.set_domain(drift::DRIFT_DOMAIN);
            op.attributes.insert("transB".into(), Attribute::Int(1));
            let no_probe = || panic!("unrelated backend probe");
            assert_eq!(
                matches!(
                    GraphOp::resolve(&graph, &op, 1, no_probe),
                    Some(GraphOp::PrivateMatMul(_))
                ),
                valid
            );
            let mut gate = op.clone();
            gate.op_type = elementwise::SIGMOID_MUL.into();
            let gate_out = graph.create_value(dtype, static_shape([2, 4]));
            gate.set_output(0, Some(gate_out));
            gate.attributes.clear();
            gate.attributes
                .insert("sigmoid_slot".into(), Attribute::Int(1));
            assert_eq!(
                matches!(
                    GraphOp::resolve(&graph, &gate, 1, no_probe),
                    Some(GraphOp::SigmoidMul(1))
                ),
                valid
            );
            gate.overload = "foreign".into();
            assert!(GraphOp::resolve(&graph, &gate, 1, no_probe).is_none());
        }
    }
}
