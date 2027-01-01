use super::*;

pub(super) fn is_control_flow(node: &Node) -> bool {
    node.is_default_domain() && matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
}

impl DriftProvider {
    pub(super) fn with_native_compiler(backend: Backend) -> Result<Self> {
        Self::new(
            backend,
            Some(Arc::new(nxrt_executor::NativeGraphCompiler::default())),
        )
    }

    pub(super) fn new(
        backend: Backend,
        graph_compiler: Option<Arc<dyn GraphKernelCompiler>>,
    ) -> Result<Self> {
        let host_backing = Arc::new(nxrt_memory_governor::LargeAllocCache::default());
        let row_host = drift::row_host::RowHost::new(nxrt_tensor::host_allocator_with_cache(
            Arc::clone(&host_backing),
        ));
        Ok(Self {
            #[cfg(feature = "fusion-ablation")]
            diagnostic: None,
            backend: Arc::new(backend),
            host_backing,
            row_host: Arc::new(row_host),
            graph_compiler,
        })
    }

    pub(super) fn prepare_graph(
        &self,
        graph: &nxrt_ir::Graph,
        execution_resources: Option<&Arc<ExecutionResources>>,
        scope: GraphKernelScope,
    ) -> Result<Box<dyn Kernel>> {
        let row_compiler = self
            .graph_compiler
            .as_ref()
            .map(|compiler| drift::RowIndexCompiler {
                compiler: Arc::clone(compiler),
                host: Arc::clone(&self.row_host),
                execution_resources: execution_resources.cloned(),
                scope,
            });
        drift::graph::prepare_partition(
            self.backend.primitive_api.clone(),
            graph,
            packed_codecs::PACKED_ROW_CHUNK_LIMIT,
            row_compiler,
        )
    }

    pub(super) fn control_flow_leaf(&self) -> Self {
        // The nested executor owns native control flow and delegates its tensor
        // work to this same Drift backend. Turning off graph compilation in
        // that executor prevents the enclosing control-flow node re-claiming
        // itself while its graph kernel is still being built.
        Self {
            #[cfg(feature = "fusion-ablation")]
            diagnostic: None,
            backend: Arc::clone(&self.backend),
            host_backing: Arc::clone(&self.host_backing),
            row_host: Arc::clone(&self.row_host),
            graph_compiler: None,
        }
    }
}

pub(super) fn accepts_specialized_gguf(
    is_metal: bool,
    specialized: &Node,
    dtypes: &[DataType],
) -> bool {
    if packed_matmul::matches(specialized) {
        return is_metal && packed_matmul::accepts_dtypes(specialized, dtypes);
    }
    if packed_grouped::matches(specialized) {
        return is_metal && packed_grouped::accepts_dtypes(specialized, dtypes);
    }
    if packed_codecs::is_dequantize_gather(specialized, 1) {
        return packed_codecs::dequantize_gather_retains(specialized, dtypes);
    }
    if packed_codecs::is_dequantize(specialized, 29) {
        return packed_codecs::dequantize_retains(specialized, dtypes);
    }
    false
}

// These two source forms are normalized by the existing sampling and
// evaluation parsers. Converting their attributes to extra tensor inputs
// would change the call signature. In particular, generic Resize permits
// downsampling, which must still fail for an Upsample scales input.
pub(super) fn direct_port_conversion(node: &Node, opset: u64) -> bool {
    (node.is_default_domain() && node.op_type == "Upsample" && (1..=9).contains(&opset))
        || dropout::Dropout::legacy_identity(node, opset)
}

pub(super) fn fixed_channel_geometry(node: &Node) -> bool {
    matches!(
        node.op_type.as_str(),
        "BatchNormalization" | "GroupNormalization" | "InstanceNormalization" | "ConvTranspose"
    )
}

pub(super) fn batch_specializable(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && (fixed_channel_geometry(node)
            || matches!(
                node.op_type.as_str(),
                "MaxPool" | "AveragePool" | "LpPool" | "Gemm"
            )
            || dropout::Dropout::legacy_identity(node, opset))
}

// Use representative dimensions only where they cannot change parameter
// compatibility. Keep channel counts fixed.
// The runtime kernel repeats those checks on the actual input shapes.
pub(super) fn admission_input_shape(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
) -> Option<Vec<usize>> {
    let shape = shapes.first()?;
    if !batch_specializable(node, opset) || shape.iter().all(|d| d.as_static().is_some()) {
        return as_static_shape(shape);
    }
    if fixed_channel_geometry(node) {
        return shape
            .iter()
            .enumerate()
            .map(|(axis, d)| {
                d.as_static().or_else(|| match axis {
                    0 => Some(1),
                    // Per-channel affine vectors constrain C even after a
                    // dynamic Reshape. Older GroupNormalization uses groups.
                    1 if matches!(
                        node.op_type.as_str(),
                        "InstanceNormalization" | "BatchNormalization"
                    ) || (node.op_type == "GroupNormalization" && opset >= 21) =>
                    {
                        let [channels] = shapes.get(1)?.as_slice() else {
                            return None;
                        };
                        channels.as_static().filter(|&n| n > 0)
                    }
                    1 => None,
                    _ if node.op_type == "ConvTranspose" => {
                        region::Deconvolution::representative_extent(
                            node,
                            shape.len() - 2,
                            axis - 2,
                        )
                    }
                    _ => Some(1),
                })
            })
            .collect();
    }
    shape
        .iter()
        .enumerate()
        .map(|(i, d)| d.as_static().or_else(|| (i == 0).then_some(1)))
        .collect()
}

pub(super) fn region_defaults() -> onnx_std::canonical::Canonicalization {
    onnx_std::canonical::Canonicalization {
        attributes: true,
        ..Default::default()
    }
}
