use super::*;

impl ExecutionProvider for DriftProvider {
    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        Some(nxrt_ep_api::source_region::IndependentRegions::from_kernel_registry(self))
    }

    fn conv_chain_compiler(
        &self,
    ) -> Option<&dyn nxrt_ep_api::state_region::StateCompiler<nxrt_ir::state::ConvChainRegion>>
    {
        whole_partition_enabled().then_some(self)
    }

    fn conv_chunk_compiler(
        &self,
    ) -> Option<&dyn nxrt_ep_api::state_region::StateCompiler<nxrt_ir::state::ConvRegion>> {
        Some(self)
    }

    fn name(&self) -> &str {
        "ml_drift"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }
    #[cfg(feature = "fusion-ablation")]
    fn plugin_session_option_keys(&self) -> &'static [&'static str] {
        &[nxrt_ep_api::abi::extensions::FUSION_OPTIONS_V1]
    }

    fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        if let Some(request) = _config
            .options
            .get(nxrt_ep_api::abi::extensions::FUSION_OPTIONS_V1)
        {
            let (guard, policy) = fusion::DIAGNOSTICS
                .register(request)
                .map_err(|e| EpError::KernelFailed(format!("Drift fusion diagnostics: {e}")))?;
            Arc::make_mut(&mut self.backend).primitive_api.ablation = policy;
            self.diagnostic = Some(guard);
        }
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        function: &nxrt_ir::onnx::FunctionProto,
        has_local_calls: bool,
    ) -> bool {
        if !has_local_calls
            && let Some(specialized) = nxrt_ep_ops::gguf::specialize_for_function(node, function)
        {
            if accepts_specialized_gguf(self.backend.name == "metal", &specialized, dtypes) {
                return true;
            }
            if packed_matmul::matches(&specialized)
                || packed_grouped::matches(&specialized)
                || packed_codecs::is_dequantize_gather(&specialized, 1)
                || packed_codecs::is_dequantize(&specialized, 29)
            {
                return false;
            }
            let specialized_opset = if specialized.is_default_domain() {
                29
            } else {
                1
            };
            return self
                .supports_op(&specialized, specialized_opset, &[], dtypes, &[])
                .is_supported();
        }
        self.supports_op(node, opset, &[], dtypes, &[])
            .is_supported()
    }

    fn custom_passes(&self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        let is_metal = self.backend.name == "metal";
        let mut passes = ProjectionPasses {
            metal: is_metal,
            subgroup: self.backend.builder_api.supports_subgroup(),
            whole: whole_partition_enabled() && self.backend.supports_whole_graph(),
            tensor_ops: self.backend.builder_api.supports_tensor_ops(),
        }
        .build();
        // Let compound consumers see the standard gate. A distinct-input
        // broadcast product still reaches the private SigmoidMul pass below.
        passes.push(Box::new(nxrt_optimizer::standard_fusion::LocalSwish));
        // Keep the direct Add + GroupNormalization path ahead of general
        // region formation, which may otherwise claim the Add for a Conv.
        if is_metal && self.backend.builder_api.supports_subgroup() {
            passes.push(Box::new(layer_normalization::FuseSwish {
                tensor_ops: self.backend.builder_api.supports_tensor_ops(),
            }));
        }
        // Match the authored GGUF and projection topology first. Region
        // lowering can rely on literal ONNX defaults, but Drift still uses
        // physical arity to select kernels. Keep optional ports untouched.
        if whole_partition_enabled() && self.backend.supports_whole_graph() {
            passes.push(Box::new(attention::indexed::Fuse {
                subgroup: self.backend.builder_api.supports_subgroup(),
            }));
            passes.push(Box::new(drift::graph::prefix::Fuse));
        }
        passes.push(Box::new(region_defaults()));
        // Each semantic call can execute without region formation. Keep
        // their controls independent even when the region pass is disabled.
        passes.push(Box::new(region::FuseCastViews));
        passes.push(Box::new(region::FuseCompareSelect));
        passes.push(Box::new(region::FuseRegions));
        passes.push(Box::new(elementwise::FuseSigmoidMul));
        #[cfg(feature = "fusion-ablation")]
        self.backend.primitive_api.ablation.register(&mut passes);
        passes
    }

    fn claim_graph(&self, graph: &nxrt_ir::Graph) -> Result<Vec<nxrt_ir::NodeId>> {
        // One-node conversion keeps port identities. Graph-dependent
        // rewrites still require a fully current private region.
        let mut claims: Vec<_> = graph
            .nodes()
            .values()
            .filter(|node| {
                let opset = graph.effective_opset(node).unwrap_or(0);
                route(
                    node,
                    opset,
                    self.name(),
                    |current, version| {
                        registry::GraphOp::resolve_converted(graph, current, version, || {
                            self.backend.supports_whole_graph()
                        })
                        .is_some()
                    },
                    |_| false,
                )
                .unwrap_or_else(|| {
                    registry::GraphOp::resolve(graph, node, opset, || &self.backend).is_some()
                })
            })
            .map(|node| node.id())
            .collect();
        if let Some(compiler) = &self.graph_compiler {
            claims.extend(compiler.claim_graph(graph, &self.control_flow_leaf())?);
        }
        Ok(claims)
    }

    // A legacy operator may lower to several current nodes. Let the
    // shared runner check the entire expansion against the original ports
    // when neither a whole Drift graph nor a single kernel can claim it.
    fn lower_closed_region(
        &self,
        source: &nxrt_ir::Graph,
    ) -> nxrt_ir::graph_rewrite::Result<Option<nxrt_ir::Graph>> {
        if source
            .nodes()
            .values()
            .any(|node| direct_port_conversion(node, source.effective_opset(node).unwrap_or(0)))
        {
            return Ok(None);
        }
        nxrt_ep_ops::optimize::lower_closed_region(source, self.name())
    }

    fn admits_whole_partition(
        &self,
        graph: &nxrt_ir::Graph,
        _weights: &nxrt_ep_api::provider::PartitionWeights<'_>,
    ) -> bool {
        current_opset(graph).is_ok_and(|graph| self.admits_current_partition(&graph))
    }

    fn compile_claimed_partition(
        &self,
        graph: &nxrt_ir::Graph,
        _weights: &nxrt_ep_api::provider::PartitionWeights<'_>,
    ) -> Result<Option<Box<dyn Kernel>>> {
        let Ok(graph) = current_opset(graph) else {
            return Ok(None);
        };
        if !self.admits_current_partition(&graph) {
            return Ok(None);
        }
        match self.prepare_graph(&graph, None, GraphKernelScope::Unscoped) {
            Ok(kernel) => Ok(Some(kernel)),
            Err(err) if whole_partition_strict() => Err(err),
            Err(err) => {
                if std::env::var_os("NXRT_DRIFT_METAL_TIMING").is_some() {
                    eprintln!(
                        "drift-whole-partition-declined nodes={} reason={err}",
                        graph.nodes().len()
                    );
                }
                Ok(None)
            }
        }
    }

    fn get_tensor_body_kernel(
        &self,
        request: nxrt_ep_api::TensorBodyRequest<'_>,
    ) -> Result<Box<dyn Kernel>> {
        if request.output_storage != nxrt_ep_api::TensorBodyOutputStorage::CallerProvided {
            return Err(EpError::KernelFailed(
                "ML Drift tensor body requires caller-provided boundary outputs".into(),
            ));
        }
        let graph = request.isolate()?;
        let graph = current_opset(&graph)?;
        self.prepare_graph(&graph, request.execution_resources, request.scope)
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if is_control_flow(request.node) {
            let compiler = self.graph_compiler.as_ref().ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift {} requires the enclosing native graph compiler",
                    request.node.op_type
                ))
            })?;
            return compiler.compile(request, Arc::new(self.control_flow_leaf()), shapes, opset);
        }
        if let Some(kernel) = route(
            request.node,
            opset,
            self.name(),
            |node, opset| {
                if let Some(op) =
                    registry::GraphOp::resolve_converted(request.graph, node, opset, || {
                        self.backend.supports_whole_graph()
                    })
                {
                    op.prepare(
                        self,
                        nxrt_ep_api::GraphKernelRequest { node, ..request },
                        shapes,
                        opset,
                    )
                } else {
                    self.get_kernel(node, shapes, opset)
                }
            },
            |reason| Err(EpError::KernelFailed(reason)),
        ) {
            return kernel;
        }
        let Some(op) =
            registry::GraphOp::resolve(request.graph, request.node, opset, || &self.backend)
        else {
            return Err(EpError::KernelFailed(format!(
                "ML Drift has no graph kernel for {}::{} at opset {opset}. Check the node schema and input metadata before compiling the partition",
                request.node.domain(),
                request.node.op_type
            )));
        };
        op.prepare(self, request, shapes, opset)
    }

    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        // Single-node conversion has no dtype facts. Validate the
        // authored mode here before routing to the current kernel.
        if node.is_default_domain()
            && node.op_type == "Mod"
            && opset < nxrt_ir::modulo::FLOAT_FLOOR_SINCE
            && let Some(&dtype) = dtypes.first()
            && let Err(reason) = nxrt_ir::modulo::ModMode::parse(node)
                .and_then(|mode| mode.validate_dtype(opset, dtype))
        {
            return KernelMatch::unsupported(reason);
        }
        if !direct_port_conversion(node, opset)
            && let Some(matched) = route(
                node,
                opset,
                self.name(),
                |node, opset| self.supports_op(node, opset, shapes, dtypes, _layouts),
                KernelMatch::unsupported,
            )
        {
            return matched;
        }
        let host_bytes = constant_bytes(node, opset).or_else(|| {
            TensorMetadataQuery::for_node(node, opset)
                .map(|_| nxrt_ep_api::structural_input_bytes(shapes, dtypes))
        });
        if let Some(bytes) = host_bytes {
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::None,
                cost: nxrt_ep_api::Cost::ZERO.with_bytes_moved(bytes),
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if let Some(entry) = registry::MetadataOp::resolve(node, opset) {
            return entry.supports(
                registry::Target::from(self.backend.as_ref()),
                shapes,
                dtypes,
            );
        }
        let gguf_get_rows = nxrt_ep_ops::gguf::specialize_packed_get_rows(node);
        let gather_node = gguf_get_rows.as_ref().unwrap_or(node);
        let gather_opset = if gguf_get_rows.is_some() { 1 } else { opset };
        if packed_codecs::is_dequantize_gather(gather_node, gather_opset)
            && packed_codecs::dequantize_gather_admit(gather_node, shapes, dtypes)
        {
            return contiguous_matmul();
        }
        if packed_codecs::is_gather(node, opset) {
            if !packed_codecs::gather_admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift packed row gather needs a supported rank-two GGUF bank and integer vector indices",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        let gguf_dequant = nxrt_ep_ops::gguf::specialize_packed_dequantize(node);
        let dequant_node = gguf_dequant.as_ref().unwrap_or(node);
        let dequant_opset = if gguf_dequant.is_some() { 29 } else { opset };
        if packed_codecs::is_dequantize(dequant_node, dequant_opset) {
            if !packed_codecs::dequantize_admit(dequant_node, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift DequantizePacked needs a supported GGUF format and float output",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if axis_math::matches_scan(node) {
            if !self.backend.builder_api.supports_shader() {
                return KernelMatch::unsupported(
                    "ML Drift LogCumSumExp requires the multi-output shader and packed float conversion primitives",
                );
            }
            if let Err(error) =
                axis_math::validate_scan(node, opset, shapes.first().map_or(0, Vec::len), dtypes)
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if stable_unary::operation(node, opset).is_some() {
            if matches!(dtypes, [DataType::Float16 | DataType::BFloat16])
                && !self.backend.builder_api.supports_shader()
            {
                return KernelMatch::unsupported(
                    "ML Drift Expm1/Log1p packed inputs require the float16 word conversion primitive",
                );
            }
            return if matches!(dtypes, [dtype] if stable_unary::supports(*dtype)) {
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                    output_layouts: vec![TensorLayout::contiguous()],
                }
            } else {
                KernelMatch::unsupported("ML Drift Expm1/Log1p requires FP32, FP16 or BF16 input")
            };
        }
        match matrix_ops::Spec::resolve(node, opset) {
            Ok(Some(spec)) => {
                if let Err(error) = spec.admit(shapes, dtypes) {
                    return KernelMatch::unsupported(error.to_string());
                }
                return KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        node.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous()],
                };
            }
            Ok(None) => {}
            Err(error) => return KernelMatch::unsupported(error.to_string()),
        }
        if let Some(config) = attention_vjp::config(node, opset) {
            if let Err(error) = attention_vjp::admit(&config, node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if node.is_default_domain() && node.op_type == "Det" {
            if opset < 11
                || !matches!(dtypes, [dtype] if det::Storage::from_dtype(*dtype).is_some())
            {
                return KernelMatch::unsupported(
                    "ML Drift Det needs opset 11+ and FP16 or FP32 input",
                );
            }
            if let Some(reason) = nxrt_ep_api::det::unsupported_reason(node, opset, shapes, dtypes)
            {
                return KernelMatch::unsupported(reason);
            }
            let [input_shape] = shapes else {
                return KernelMatch::unsupported(
                    "ML Drift Det needs one input shape with rank at least two",
                );
            };
            if let Some(shape) = as_static_shape(input_shape)
                && let Err(reason) =
                    nxrt_ep_api::det::Geometry::from_shape(&shape).and_then(det::checked_geometry)
            {
                return KernelMatch::unsupported(reason.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "DFT" {
            if !dft::Dft::supports(node, dtypes)
                || shapes
                    .first()
                    .and_then(|shape| dft::Dft::parse(node, opset, shape.len()))
                    .is_none()
            {
                return KernelMatch::unsupported(
                    "ML Drift DFT needs FP32 signal with rank at least 2 and valid integer controls",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "Unique" {
            if !unique::supports(node, opset, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift Unique requires a supported fixed-width numeric or boolean input and valid attributes",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if node.is_default_domain() && node.op_type == "NonMaxSuppression" {
            let ranks: Vec<_> = shapes.iter().map(Vec::len).collect();
            if non_max_suppression::parse(node, opset).is_none()
                || !non_max_suppression::supports(node, dtypes, &ranks)
            {
                return KernelMatch::unsupported(
                    "ML Drift NonMaxSuppression needs rank-3 FP32 boxes and scores and valid optional threshold inputs",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "MaxUnpool" {
            use nxrt_ir::max_unpool as rules;
            if let Err(reason) = rules::validate_claim(node, opset, dtypes).and_then(|()| {
                rules::Geometry::from_node(node, shapes.first().map_or(0, Vec::len)).map(|_| ())
            }) {
                return KernelMatch::unsupported(reason);
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "MaxRoiPool" {
            if dtypes != [DataType::Float32, DataType::Float32] {
                return KernelMatch::unsupported("ML Drift MaxRoiPool needs FP32 X and rois");
            }
            if let Err(reason) = nxrt_ir::max_roi_pool::validate_claim(node, opset, shapes, dtypes)
            {
                return KernelMatch::unsupported(reason);
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "RoiAlign" {
            use nxrt_ir::roi_align::RoiAlign;
            if dtypes != [DataType::Float32, DataType::Float32, DataType::Int64] {
                return KernelMatch::unsupported(
                    "ML Drift RoiAlign needs FP32 X and rois and INT64 batch_indices",
                );
            }
            let [x, rois, indices] = shapes else {
                return KernelMatch::unsupported(
                    "ML Drift RoiAlign needs X, rois and batch_indices",
                );
            };
            if let Err(reason) = RoiAlign::parse(node, opset).and_then(|_| {
                RoiAlign::validate_shapes(Some(x), Some(rois), Some(indices), |dim| dim.as_static())
            }) {
                return KernelMatch::unsupported(reason);
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 3]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if resize::is_sampling(node) {
            if !resize::supports(node, dtypes, opset)
                || shapes
                    .first()
                    .and_then(|shape| resize::parse(node, opset, shape.len()))
                    .is_none()
            {
                return KernelMatch::unsupported(
                    "ML Drift Resize/Upsample needs rank 1–4 FP32, FP16 or BF16 data, valid shape controls and antialias=0",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "GridSample" {
            let ranks: Vec<_> = shapes.iter().map(Vec::len).collect();
            if dtypes != [DataType::Float32, DataType::Float32]
                || grid_sample::GridSample::parse(node, opset, &ranks).is_none()
            {
                return KernelMatch::unsupported(
                    "ML Drift GridSample needs two FP32 tensors with compatible spatial ranks and sampling attributes",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if matches!(opcode(node, opset), Some(Lowering::MatMul))
            && dtypes == [DataType::Float32; 2]
            && let [left, right] = shapes
            && fused_matmul::supports_dynamic_fp32(left, right)
            && shapes.iter().flatten().any(|dim| dim.as_static().is_none())
        {
            return contiguous_matmul();
        }
        let dynamic_support = if let Some(options) = region::GemmOptions::parse(node, opset) {
            Some((
                shapes.len() == node.inputs().len()
                    && dtypes.len() == shapes.len()
                    && dtypes.iter().all(|d| *d == DataType::Float32)
                    && options.supports_shapes(&shapes.iter().collect::<Vec<_>>(), opset),
                "ML Drift standalone Gemm needs compatible FP32 matrix and bias shapes within device index and broadcast limits",
            ))
        } else if let [left, right] = dtypes
            && left == right
            && bitwise::word_arithmetic(node, opset)
                .is_some_and(|operation| operation.paired_opcode(*left).is_some())
        {
            Some((
                bitwise::supports_paired_shapes(shapes),
                "ML Drift paired-word arithmetic needs compatible broadcast shapes of rank at most four within the GPU word capacity",
            ))
        } else if bitwise::Bitwise::opcode(node, opset).is_some()
            && shapes.iter().flatten().any(|dim| dim.as_static().is_none())
        {
            Some((
                bitwise::Bitwise::supports_shapes(node, opset, shapes, dtypes),
                "ML Drift bitwise and Mod need supported dtypes and compatible rank at most four",
            ))
        } else if bitwise::word_arithmetic(node, opset).is_some()
            && dtypes == [DataType::Float32; 2]
        {
            Some((
                elementwise::supports(2, shapes, dtypes),
                "ML Drift FP32 pointwise arithmetic needs compatible broadcast shapes",
            ))
        } else if matches!(node.op_type.as_str(), "ArgMax" | "ArgMin") {
            Some((
                arg_reduce::supports(node, opset, shapes, dtypes),
                "ML Drift ArgMax and ArgMin need dense FP32 or INT64 inputs with a nonempty axis",
            ))
        } else if node.is_default_domain() && node.op_type == "Split" {
            let admitted = nxrt_ir::split::Split::parse(node, opset).is_ok_and(|spec| {
                let Some(data) = shapes.first() else {
                    return false;
                };
                let Some(axis) = nxrt_ir::try_resolve_axis(spec.axis, data.len()) else {
                    return false;
                };
                if !data[axis].is_static() && !matches!(spec.parts, nxrt_ir::split::Parts::Input) {
                    return false;
                }
                let concrete = shapes
                    .iter()
                    .map(|shape| {
                        shape
                            .iter()
                            .map(|dim| dim.as_static().unwrap_or(1))
                            .collect()
                    })
                    .collect::<Vec<_>>();
                region::SplitKernel::admits(&spec, &concrete, dtypes)
            });
            Some((
                admitted,
                "ML Drift Split needs a nonscalar FP32 tensor with valid split sizes",
            ))
        } else if slice::is_slice(node, opset) {
            Some((
                slice::supports(node, shapes, dtypes),
                "ML Drift Slice needs nonscalar UINT8, INT32, FP16, BF16, FP32 or INT64 data and equally sized INT64 bound vectors",
            ))
        } else if gather_elements::is_gather_elements(node, opset) {
            Some((
                gather_elements::supports(node, shapes, dtypes),
                "ML Drift GatherElements needs compatible rank 1–4 whole-word data and INT32 or INT64 indices",
            ))
        } else if scatter::is_indexed_scatter(node, opset) {
            Some((
                scatter::supports_indexed(node, opset, shapes, dtypes),
                "ML Drift ScatterElements or ScatterND needs compatible data, indices, updates and reduction",
            ))
        } else if let Some(reduction) = reduction::Reduction::for_node(node, opset) {
            Some((
                reduction.supports(shapes, dtypes),
                "ML Drift reduction needs supported data and compatible integer axes",
            ))
        } else if let Some(select) = SelectOp::for_node(node, opset) {
            Some((
                select.supports(shapes, dtypes),
                "ML Drift comparison or Where needs compatible broadcast inputs",
            ))
        } else if matches!(opcode(node, opset), Some(Lowering::Concat)) {
            Some((
                concat::supports(node, shapes, dtypes),
                "ML Drift Concat needs compatible BOOL, FP16, BF16, FP32 or INT64 inputs",
            ))
        } else if node.is_default_domain() && node.op_type == "RMSNormalization" {
            Some((
                layer_normalization::supports_rms_fp32(node, opset, shapes, dtypes),
                "ML Drift FP32 RMSNormalization needs a valid axis and scale broadcast",
            ))
        } else if elementwise::swish_alpha(node, opset).is_some() {
            Some((
                elementwise::supports(1, shapes, dtypes),
                "ML Drift Swish requires one FP32 input",
            ))
        } else if node.is_default_domain() && node.op_type == "TopK" {
            Some((
                shapes
                    .first()
                    .and_then(|shape| top_k::TopK::parse(node, opset, shape.len()))
                    .is_some_and(|top_k| top_k.supports(node, opset, shapes, dtypes)),
                "ML Drift TopK needs rank 1–4 supported data and an INT64 K",
            ))
        } else if matches!(
            opcode(node, opset),
            Some(Lowering::Layout(LayoutOp::Softmax))
        ) {
            Some((
                matches!(shapes, [data] if (1..=4).contains(&data.len())
                    && node.attr("axis").and_then(|value| value.as_int())
                        .is_none_or(|axis| axis == -1 || axis == data.len() as i64 - 1))
                    && dtypes == [DataType::Float32],
                "ML Drift Softmax needs rank 1–4 FP32 data and the final axis",
            ))
        } else if let Some(attention) = attention::AttentionSpec::parse(node, opset) {
            Some((
                attention.supports(shapes, dtypes),
                "ML Drift Attention needs valid FP32 activations and caches with an optional mask",
            ))
        } else if is_expand(node, opset) || is_tile(node, opset) {
            Some((
                repeat::supports(is_tile(node, opset), shapes, dtypes),
                "ML Drift Expand or Tile needs FP32 or INT64 data and a rank-one INT64 shape. Expand also accepts Boolean, FP16 and BF16 data",
            ))
        } else if constant_fill(node, opset).is_some() {
            Some((
                dtypes == [DataType::Int64]
                    && matches!(shapes, [shape] if shape.len() == 1 && shape[0].as_static().is_none_or(|rank| rank <= 4)),
                "ML Drift ConstantOfShape needs a rank-one INT64 shape",
            ))
        } else if node.is_default_domain() && node.op_type == "Clip" {
            Some((
                region::Clip::supports(node, opset, shapes, dtypes),
                "ML Drift Clip requires rank at most four FP32 data and scalar bounds",
            ))
        } else if node.is_default_domain() && node.op_type == "Gather" {
            Some((
                GatherShape::admit(node, opset, shapes, dtypes),
                "ML Drift Gather needs whole-word or little-endian packed byte/halfword data and signed integer indices",
            ))
        } else if node.is_default_domain() && node.op_type == "GatherND" {
            Some((
                GatherNd::admit(node, opset, shapes, dtypes),
                "ML Drift GatherND needs whole-word data and supported signed tuple indices",
            ))
        } else if node.is_default_domain() && node.op_type == "Transpose" {
            Some((
                matches!(shapes, [input] if transpose::FlatTranspose::parse(
                    node, opset, &[input.iter().map(|dim| dim.as_static().unwrap_or(1)).collect()]
                ).is_some_and(|transpose| transpose.admits(dtypes))),
                "ML Drift Transpose needs a valid permutation and supported storage",
            ))
        } else if node.is_default_domain() && node.op_type == "Conv" {
            Some((
                region::supports_conv(node, opset, shapes, dtypes)
                    || (self.backend.builder_api.supports_subgroup()
                        && region::supports_packed_conv(node, opset, shapes, dtypes)),
                "ML Drift Conv requires supported FP32 or packed FP16/BF16 geometry and matching weights",
            ))
        } else if node.is_default_domain() && node.op_type == "Pad" {
            Some((
                nxrt_ir::pad::Parameters::parse(node, opset)
                    .ok()
                    .is_some_and(|spec| region::PadKernel::supports(&spec, shapes, dtypes)),
                "ML Drift Pad needs FP32 data and valid padding inputs",
            ))
        } else if is_cast_like(node, opset) {
            // Only the type of the second operand matters. Its dimensions
            // may depend on the prompt even when the source is a scalar.
            let supported = match (shapes, dtypes) {
                ([data, _], [from, to]) => {
                    let dims = [data.iter().map(|d| d.as_static().unwrap_or(1)).collect()];
                    if from == to {
                        WordLayout::Identity.word_count(&dims, *from).is_some()
                    } else {
                        cfg!(target_endian = "little")
                            && cast_supported(*from, *to)
                            && cast_elements_or_empty(&dims).is_some()
                    }
                }
                _ => false,
            };
            Some((
                supported,
                "ML Drift CastLike needs a supported data conversion and type template",
            ))
        } else if let Some(target) = cast_target(node, opset) {
            Some((
                matches!(dtypes, [source] if cast_supported(*source, target))
                    && matches!(shapes, [input] if cast_elements_or_empty(
                        &[input.iter().map(|dim| dim.as_static().unwrap_or(1)).collect()]
                    ).is_some()),
                "ML Drift Cast needs a supported dtype conversion within GPU index capacity",
            ))
        } else if let Some(layout) = WordLayout::for_node(node, opset) {
            Some((
                layout.supports(shapes, dtypes),
                "ML Drift layout needs FP32, INT64 or BOOL data and a rank-one INT64 parameter tensor for parameterized views",
            ))
        } else if let Some(Lowering::Elementwise { inputs, .. }) = opcode(node, opset)
            && shapes
                .iter()
                .flatten()
                .any(|dim| dim.as_static().is_none_or(|size| size == 0))
        {
            Some((
                elementwise::supports(inputs, shapes, dtypes),
                "ML Drift dynamic elementwise requires compatible FP32 input shapes",
            ))
        } else {
            None
        };
        if let Some((supported, reason)) = dynamic_support {
            return if supported {
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        node.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous()],
                }
            } else {
                KernelMatch::unsupported(reason)
            };
        }
        let shapes = shapes
            .iter()
            .enumerate()
            .map(|(index, shape)| {
                if index == 0 {
                    admission_input_shape(node, opset, shapes)
                } else {
                    as_static_shape(shape)
                }
            })
            .collect::<Option<Vec<_>>>();
        let supported = shapes.as_deref().is_some_and(|shapes| {
            let float_inputs = dtypes.len() == node.inputs().len()
                && dtypes.iter().all(|dtype| *dtype == DataType::Float32);
            if region::GatedOperation::parse(node, opset, shapes).is_some() {
                return float_inputs;
            }
            if region::LinearAttentionGate::parse(node, opset, shapes).is_some() {
                return dtypes.len() == node.inputs().len()
                    && dtypes
                        .iter()
                        .zip(node.inputs())
                        .all(|(dtype, slot)| slot.is_none() || *dtype == DataType::Float32);
            }
            if let Some(scatter) = scatter::Scatter::parse(node, opset, shapes) {
                return scatter.supports(dtypes);
            }
            if let Some(compress) = compress::Compress::parse(node, opset, shapes) {
                return compress.supports(dtypes);
            }
            if let Some(dropout) = dropout::Dropout::parse(node, opset, shapes) {
                return dropout.supports(dtypes);
            }
            if range::matches(node, opset, shapes) {
                return range::supports(dtypes);
            }
            if col2im::Col2Im::parse(node, opset, shapes).is_some() {
                return col2im::Col2Im::supports(dtypes);
            }
            if affine_grid::AffineGrid::parse(node, opset, shapes).is_some() {
                return affine_grid::AffineGrid::supports(dtypes);
            }
            if mel_weight_matrix::matches(node, opset, shapes) {
                return mel_weight_matrix::supports(dtypes);
            }
            if window::Window::parse(node, opset, shapes).is_some() {
                return window::Window::supports(dtypes);
            }
            if one_hot::OneHot::parse(node, opset, shapes).is_some() {
                return one_hot::OneHot::supports(dtypes);
            }
            if let Some(eye) = eye_like::EyeLike::parse(node, opset, shapes) {
                return eye.supports(dtypes);
            }
            if let Some(reverse) = reverse_sequence::ReverseSequence::parse(node, opset, shapes) {
                return reverse.supports(dtypes);
            }
            if let Some(bit_cast) = bit_cast::BitCast::parse(node, opset, shapes) {
                return bit_cast.supports(dtypes);
            }
            if let Some(bitwise) = bitwise::Bitwise::parse(node, opset, shapes) {
                return bitwise.supports(dtypes);
            }
            if let Some(trilu) = Trilu::for_node(node, opset) {
                return trilu.accepts_dtypes(dtypes)
                    && trilu.geometry(shapes).zip(dtypes.first()).is_some_and(
                        |(geometry, dtype)| trilu.storage_bytes(geometry, *dtype).is_some(),
                    );
            }
            if node.op_type == "GroupQueryAttention" {
                return group_query_attention::GroupQueryAttention::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "RotaryEmbedding" {
                return rotary::Rotary::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "GatherBlockQuantized" {
                return gather_block_quantized::Gather::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == block_fp_matmul::OP {
                return block_fp_matmul::Spec::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "MatMulNBits" {
                return matmul_nbits::MatMulNBits::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if matches!(node.op_type.as_str(), "MatMulInteger" | "QLinearMatMul") {
                return matmul_integer::MatMulInteger::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if matches!(node.op_type.as_str(), "ConvInteger" | "QLinearConv") {
                return quantized_conv::QuantizedConv::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "DynamicQuantizeLinear" {
                return dtypes == [DataType::Float32]
                    && affine_quantization::DynamicQuantize::parse(node, opset, shapes).is_some();
            }
            if matches!(node.op_type.as_str(), "DequantizeLinear" | "QuantizeLinear") {
                return affine_quantization::AffineQuantization::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "BiasGelu" {
                return float_inputs && region::BiasGelu::new(node, opset, shapes).is_some();
            }
            if matches!(node.op_type.as_str(), "Sum" | "Mean" | "Max" | "Min") {
                return float_inputs && region::Variadic::new(node, opset, shapes).is_some();
            }
            if let Some(skip) = region::SkipNormalization::parse(node, opset, shapes) {
                return skip.supports(dtypes);
            }
            if matches!(
                node.op_type.as_str(),
                "LayerNormalization"
                    | "RMSNormalization"
                    | "SimplifiedLayerNormalization"
                    | "BatchNormalization"
                    | "InstanceNormalization"
                    | "GroupNormalization"
            ) {
                return float_inputs && region::Normalization::new(node, opset, shapes).is_some();
            }
            if matches!(
                node.op_type.as_str(),
                "SwiGLU"
                    | "HardSigmoid"
                    | "LeakyRelu"
                    | "PRelu"
                    | "Elu"
                    | "Celu"
                    | "ThresholdedRelu"
                    | "Selu"
            ) {
                return float_inputs && region::Activation::new(node, opset, shapes).is_some();
            }
            if node.op_type == "Conv" {
                return float_inputs
                    && (region::Conv2d::new(node, opset, shapes).is_some()
                        || region::Conv3d::new(node, opset, shapes).is_some());
            }
            if matches!(node.op_type.as_str(), "DepthToSpace" | "SpaceToDepth") {
                return transpose::FlatTranspose::space_depth(node, opset, shapes)
                    .is_some_and(|spec| spec.admits(dtypes));
            }
            if matches!(node.op_type.as_str(), "AveragePool" | "MaxPool" | "LpPool") {
                return float_inputs && region::WindowPool::new(node, opset, shapes).is_some();
            }
            if node.op_type == "CenterCropPad" {
                return dtypes == [DataType::Float32, DataType::Int64]
                    && region::CenterCropPad::parse(node, opset, shapes).is_some();
            }
            if node.op_type == "ConvTranspose" {
                return float_inputs && region::Deconvolution::new(node, shapes).is_some();
            }
            match opcode(node, opset) {
                Some(Lowering::Concat) => false,
                Some(Lowering::MatMul) => {
                    (float_inputs && matmul_shape(shapes).is_some())
                        || matmul::admits_empty_output(shapes, dtypes)
                }
                Some(Lowering::Layout(op)) => {
                    float_inputs && layout_shape(op, node, opset, shapes).is_some()
                }
                Some(Lowering::Elementwise { inputs: 2, .. }) => {
                    float_inputs && broadcast_shape(shapes).is_some()
                }
                Some(Lowering::Elementwise { .. }) => float_inputs && drift_shape(shapes).is_some(),
                None => false,
            }
        });
        if !supported {
            return KernelMatch::unsupported(
                "ML Drift needs a supported dtype and representable static input shapes",
            );
        }
        KernelMatch::Supported {
            workspace_planning: WorkspacePlanning::Metadata,
            cost: nxrt_ep_api::Cost::ZERO,
            required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
            output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
        }
    }

    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if !direct_port_conversion(node, opset)
            && let Some(kernel) = route(
                node,
                opset,
                self.name(),
                |node, opset| self.get_kernel(node, shapes, opset),
                |reason| Err(EpError::KernelFailed(reason)),
            )
        {
            return kernel;
        }
        if let Some(arithmetic) = bitwise::word_arithmetic(node, opset) {
            return Ok(elementwise::prepare_word_arithmetic(
                Arc::clone(&self.backend),
                node.op_type.clone(),
                arithmetic,
            ));
        }
        if constant_bytes(node, opset).is_some() {
            return nxrt_ep_ops::constant::ConstantFactory.create(node, shapes);
        }
        if let Some(query) = TensorMetadataQuery::for_node(node, opset) {
            return Ok(Box::new(query));
        }
        if let Some(entry) = registry::MetadataOp::resolve(node, opset) {
            return entry.prepare(shapes, &self.backend);
        }
        if let Some(value) = constant_fill(node, opset) {
            return Ok(Box::new(FillKernel {
                backend: Arc::clone(&self.backend),
                value,
                compiled: Mutex::new(None),
            }));
        }
        if scatter::is_indexed_scatter(node, opset)
            && shapes.iter().flatten().any(|&extent| extent == 0)
        {
            return Ok(scatter::prepare_indexed(
                node,
                opset,
                Arc::clone(&self.backend),
            ));
        }
        if let Some(scatter) = scatter::Scatter::parse(node, opset, shapes) {
            return Ok(scatter.prepare(Arc::clone(&self.backend)));
        }
        if let Some(compress) = compress::Compress::parse(node, opset, shapes) {
            return Ok(compress.prepare(Arc::clone(&self.backend)));
        }
        if batch_specializable(node, opset)
            && (shapes
                .first()
                .is_none_or(|s| s.is_empty() || s.contains(&0))
                || (node.op_type == "Gemm"
                    && shapes.iter().any(|s| s.contains(&0) || s.is_empty())))
        {
            let node = node.clone();
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare(
                "batched operator",
                move |shapes| {
                    if let Some(dropout) = dropout::Dropout::parse(&node, opset, shapes) {
                        return Ok(dropout.prepare(Arc::clone(&backend)));
                    }
                    if let Some(gemm) = region::Gemm::new(&node, opset, shapes) {
                        return gemm.compile(&backend, shapes);
                    }
                    if node.op_type == "ConvTranspose"
                        && let Some(deconv) = region::Deconvolution::new(&node, shapes)
                    {
                        return deconv.compile(&backend, shapes);
                    }
                    if let Some(norm) = region::Normalization::new(&node, opset, shapes) {
                        return norm.compile(&backend, shapes);
                    }
                    if let Some(pool) = region::WindowPool::new(&node, opset, shapes) {
                        return pool.compile(&backend, shapes);
                    }
                    Err(EpError::KernelFailed(format!(
                        "ML Drift {} cannot bind shapes {shapes:?}",
                        node.op_type
                    )))
                },
            ));
        }
        if let Some(dropout) = dropout::Dropout::parse(node, opset, shapes) {
            return Ok(dropout.prepare(Arc::clone(&self.backend)));
        }
        if range::matches(node, opset, shapes) {
            return Ok(range::prepare(Arc::clone(&self.backend)));
        }
        let gguf_get_rows = nxrt_ep_ops::gguf::specialize_packed_get_rows(node);
        let gather_node = gguf_get_rows.as_ref().unwrap_or(node);
        let gather_opset = if gguf_get_rows.is_some() { 1 } else { opset };
        if packed_codecs::is_dequantize_gather(gather_node, gather_opset) {
            return packed_codecs::prepare_dequantize_gather(
                gather_node,
                Arc::clone(&self.backend),
            );
        }
        if packed_codecs::is_gather(node, opset) {
            return packed_codecs::prepare_gather(node, Arc::clone(&self.backend));
        }
        let gguf_dequant = nxrt_ep_ops::gguf::specialize_packed_dequantize(node);
        let dequant_node = gguf_dequant.as_ref().unwrap_or(node);
        let dequant_opset = if gguf_dequant.is_some() { 29 } else { opset };
        if packed_codecs::is_dequantize(dequant_node, dequant_opset) {
            return packed_codecs::prepare_dequantize(dequant_node, Arc::clone(&self.backend));
        }
        if axis_math::matches_scan(node) {
            return axis_math::prepare_scan(
                node,
                opset,
                shapes.first().map_or(0, Vec::len),
                Arc::clone(&self.backend),
            );
        }
        if let Some(op) = stable_unary::operation(node, opset) {
            return Ok(stable_unary::prepare(op, Arc::clone(&self.backend)));
        }
        if let Some(spec) = matrix_ops::Spec::resolve(node, opset)? {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(config) = attention_vjp::config(node, opset) {
            return Ok(attention_vjp::prepare(
                config,
                node,
                Arc::clone(&self.backend),
            ));
        }
        if node.is_default_domain() && node.op_type == "Det" && opset >= 11 {
            return Ok(det::prepare(
                Arc::clone(&self.backend),
                node.version.unwrap_or(11),
            ));
        }
        if node.is_default_domain() && node.op_type == "DFT" {
            let spec = dft::Dft::parse(node, opset, shapes.first().map_or(0, Vec::len))
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift DFT needs valid attributes and signal rank".into(),
                    )
                })?;
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "Unique" {
            return unique::prepare(node, opset, Arc::clone(&self.backend));
        }
        if let Some(center) = non_max_suppression::parse(node, opset) {
            return Ok(non_max_suppression::prepare(
                center,
                Arc::clone(&self.backend),
            ));
        }
        if node.is_default_domain() && node.op_type == "MaxUnpool" {
            return max_unpool::prepare(
                node,
                opset,
                shapes.first().map_or(0, Vec::len),
                Arc::clone(&self.backend),
            );
        }
        if node.is_default_domain() && node.op_type == "MaxRoiPool" {
            let attrs =
                nxrt_ir::max_roi_pool::Attributes::parse(node).map_err(EpError::KernelFailed)?;
            return Ok(max_roi_pool::prepare(attrs, Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "RoiAlign" {
            let spec =
                nxrt_ir::roi_align::RoiAlign::parse(node, opset).map_err(EpError::KernelFailed)?;
            return Ok(roi_align::prepare(spec, Arc::clone(&self.backend)));
        }
        if resize::is_sampling(node) {
            let plan = shapes
                .first()
                .and_then(|shape| resize::parse(node, opset, shape.len()))
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift Resize/Upsample needs supported attributes and rank 1–4".into(),
                    )
                })?;
            return Ok(resize::prepare(plan, Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "GridSample" {
            let ranks: Vec<_> = shapes.iter().map(Vec::len).collect();
            let grid = grid_sample::GridSample::parse(node, opset, &ranks).ok_or_else(|| {
                EpError::KernelFailed("ML Drift GridSample requires supported sampling attributes and matching 2-D or 3-D tensors".into())
            })?;
            return Ok(grid.prepare(Arc::clone(&self.backend)));
        }
        if let Some(col2im) = col2im::Col2Im::parse(node, opset, shapes) {
            return Ok(col2im.prepare(Arc::clone(&self.backend)));
        }
        if let Some(grid) = affine_grid::AffineGrid::parse(node, opset, shapes) {
            return Ok(grid.prepare(Arc::clone(&self.backend)));
        }
        if mel_weight_matrix::matches(node, opset, shapes) {
            return Ok(mel_weight_matrix::prepare(Arc::clone(&self.backend)));
        }
        if let Some(window) = window::Window::parse(node, opset, shapes) {
            return Ok(window.prepare(Arc::clone(&self.backend)));
        }
        if let Some(one_hot) = one_hot::OneHot::parse(node, opset, shapes) {
            return Ok(one_hot.prepare(Arc::clone(&self.backend)));
        }
        if let Some(eye) = eye_like::EyeLike::parse(node, opset, shapes) {
            return Ok(eye.prepare(Arc::clone(&self.backend)));
        }
        if let Some(reverse) = reverse_sequence::ReverseSequence::parse(node, opset, shapes) {
            return Ok(reverse.prepare(Arc::clone(&self.backend)));
        }
        if let Some(bit_cast) = bit_cast::BitCast::parse(node, opset, shapes) {
            return bit_cast.compile(&self.backend);
        }
        if bitwise::Bitwise::opcode(node, opset).is_some() {
            let backend = Arc::clone(&self.backend);
            let node = node.clone();
            return Ok(runtime_geometry::prepare("bitwise or Mod", move |shapes| {
                let spec = bitwise::Bitwise::parse(&node, opset, shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "ML Drift {} cannot broadcast input shapes {shapes:?}",
                        node.op_type
                    ))
                })?;
                Ok(spec.prepare(Arc::clone(&backend)))
            }));
        }
        if let Some(select) = SelectOp::for_node(node, opset) {
            return Ok(select::prepare(select, Arc::clone(&self.backend)));
        }
        if let Some(trilu) = Trilu::for_node(node, opset) {
            let [matrices, rows, columns] = trilu.geometry(shapes).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift Trilu needs a static matrix and optional scalar k within backend limits, got {shapes:?}"
                ))
            })?;
            let graph = if matrices == 0 {
                None
            } else {
                Some(DeviceGraph {
                    handle: trilu_shader::compile(
                        &self.backend.builder_api,
                        [matrices, rows, columns],
                        4,
                        trilu.upper,
                    )?,
                    backend: Arc::clone(&self.backend),
                })
            };
            return Ok(Box::new(TriluKernel {
                graph,
                packed_graph: Mutex::new(None),
                spec: trilu,
                shape: shapes[0].clone(),
                matrices,
                rows,
                columns,
            }));
        }
        if slice::is_slice(node, opset) {
            return Ok(Box::new(slice::SliceKernel::new(Arc::clone(&self.backend))));
        }
        if is_expand(node, opset) || is_tile(node, opset) {
            return Ok(Box::new(RepeatKernel {
                tile: is_tile(node, opset),
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
            }));
        }
        if is_cast_like(node, opset) {
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("CastLike", move |shapes| {
                let [data, _] = shapes else {
                    return Err(EpError::KernelFailed(
                        "ML Drift CastLike requires two input shapes".into(),
                    ));
                };
                Ok(Box::new(CastLikeKernel {
                    input_shape: data.clone(),
                    copy: WordLayoutKernel {
                        backend: Arc::clone(&backend),
                        compiled: Mutex::new(None),
                        layout: WordLayout::Identity,
                    },
                    convert: Mutex::new(None),
                }))
            }));
        }
        if matches!(node.op_type.as_str(), "ArgMax" | "ArgMin") {
            return Ok(arg_reduce::prepare(node, opset, Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "Split" {
            let spec = nxrt_ir::split::Split::parse(node, opset)
                .map_err(|reason| EpError::KernelFailed(reason.into()))?;
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Split", move |shapes| {
                region::SplitKernel::prepare(Arc::clone(&backend), spec.clone(), shapes)
            }));
        }
        if let Some(target) = cast_target(node, opset) {
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Cast", move |shapes| {
                cast::prepare_conversion(Arc::clone(&backend), target, shapes)
            }));
        }
        if let Some(layout) = WordLayout::for_node(node, opset) {
            return Ok(Box::new(WordLayoutKernel {
                layout,
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
            }));
        }
        if let Some(gate) = region::GatedOperation::parse(node, opset, shapes) {
            return gate.compile(&self.backend, shapes);
        }
        if let Some(gate) = region::LinearAttentionGate::parse(node, opset, shapes) {
            return gate.compile(&self.backend, shapes);
        }
        if let Some(reduction) = reduction::Reduction::for_node(node, opset) {
            return reduction.compile(Arc::clone(&self.backend), shapes);
        }
        if let Some(spec) = group_query_attention::GroupQueryAttention::parse(node, opset, shapes) {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(spec) = attention::AttentionSpec::parse(node, opset) {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(spec) = rotary::Rotary::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = gather_block_quantized::Gather::parse(node, opset, shapes) {
            return spec.compile(&self.backend);
        }
        if let Some(spec) = block_fp_matmul::Spec::parse(node, opset, shapes) {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(spec) = matmul_nbits::MatMulNBits::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = matmul_integer::MatMulInteger::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = quantized_conv::QuantizedConv::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = affine_quantization::DynamicQuantize::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = affine_quantization::AffineQuantization::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(top_k) = shapes
            .first()
            .and_then(|shape| top_k::TopK::parse(node, opset, shape.len()))
        {
            return Ok(top_k.prepare(Arc::clone(&self.backend)));
        }
        if let Some(bias_gelu) = region::BiasGelu::new(node, opset, shapes) {
            return bias_gelu.compile(&self.backend, shapes);
        }
        if let Some(gemm) = region::Gemm::new(node, opset, shapes) {
            return gemm.compile(&self.backend, shapes);
        }
        if let Some(variadic) = region::Variadic::new(node, opset, shapes) {
            return variadic.compile(&self.backend, shapes);
        }
        if let Some(skip) = region::SkipNormalization::parse(node, opset, shapes) {
            return skip.compile(&self.backend);
        }
        if node.is_default_domain()
            && node.op_type == "RMSNormalization"
            && let Some(spec) = shapes
                .first()
                .and_then(|shape| layer_normalization::Spec::rms(node, opset, shape.len()))
        {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(normalization) = region::Normalization::new(node, opset, shapes) {
            return normalization.compile(&self.backend, shapes);
        }
        if node.is_default_domain() && node.op_type == "Clip" {
            let node = node.clone();
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Clip", move |shapes| {
                region::Clip::new(&node, opset, shapes)
                    .ok_or_else(|| {
                        EpError::KernelFailed(format!(
                            "ML Drift Clip cannot bind shapes {shapes:?}"
                        ))
                    })?
                    .compile(&backend)
            }));
        }
        if let Some(alpha) = elementwise::swish_alpha(node, opset) {
            return Ok(elementwise::prepare_swish(Arc::clone(&self.backend), alpha));
        }
        if let Some(activation) = region::Activation::new(node, opset, shapes) {
            return activation.compile(&self.backend, shapes);
        }
        if let Some(convolution) = region::Conv2d::new(node, opset, shapes) {
            return convolution.compile(&self.backend, shapes);
        }
        if let Some(convolution) = region::Conv3d::new(node, opset, shapes) {
            return convolution.compile(&self.backend, shapes);
        }
        if node.is_default_domain() && node.op_type == "Conv" {
            let backend = Arc::clone(&self.backend);
            let node = node.clone();
            let mapped: &'static [usize] =
                if backend.supports_mapped_run() && backend.builder_api.supports_subgroup() {
                    &[1]
                } else {
                    &[]
                };
            return Ok(runtime_geometry::prepare_mapped(
                "Conv",
                mapped,
                move |shapes| {
                    if let Some(convolution) = region::Conv2d::new(&node, opset, shapes) {
                        return convolution.compile(&backend, shapes);
                    }
                    if let Some(convolution) = region::Conv3d::new(&node, opset, shapes) {
                        return convolution.compile(&backend, shapes);
                    }
                    Err(EpError::KernelFailed(format!(
                        "ML Drift Conv does not support concrete shapes {shapes:?} and attributes {:?}",
                        node.attributes
                    )))
                },
            ));
        }
        if let Some(permutation) = transpose::FlatTranspose::space_depth(node, opset, shapes) {
            return Ok(permutation.prepare(Arc::clone(&self.backend)));
        }
        if gather_elements::is_gather_elements(node, opset) {
            return gather_elements::prepare(node, shapes, Arc::clone(&self.backend));
        }
        if let Some(pool) = region::WindowPool::new(node, opset, shapes) {
            return pool.compile(&self.backend, shapes);
        }
        if node.is_default_domain() && node.op_type == "GatherND" {
            let node = node.clone();
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("GatherND", move |shapes| {
                GatherNd::new(&node, opset, shapes)
                    .ok_or_else(|| {
                        EpError::KernelFailed(format!(
                            "ML Drift GatherND cannot bind shapes {shapes:?}"
                        ))
                    })?
                    .compile(&backend, shapes)
            }));
        }
        if let Some(crop) = region::CenterCropPad::parse(node, opset, shapes) {
            return Ok(crop.prepare(Arc::clone(&self.backend)));
        }
        if node.op_type == "Pad" {
            let spec = nxrt_ir::pad::Parameters::parse(node, opset)
                .map_err(|reason| EpError::KernelFailed(reason.into()))?;
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Pad", move |shapes| {
                region::PadKernel::prepare(Arc::clone(&backend), spec.clone(), shapes)
            }));
        }
        if let Some(transposed) = region::Deconvolution::new(node, shapes) {
            return transposed.compile(&self.backend, shapes);
        }
        if !shapes.iter().flatten().any(|&extent| extent == 0)
            && let Some(shape) = GatherShape::parse(node, opset, shapes)
        {
            // A small integer vector (such as Shape output) already lives in
            // host memory. Copying at most 64 words there avoids a synchronous
            // device round trip for a metadata-sized operation.
            let host_lookup = matches!(shapes[0].as_slice(), [0..=64]) && shape.indices <= 64;
            return Ok(Box::new(GatherKernel {
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
                shape,
                input_shapes: shapes.to_vec(),
                immutable_table: false,
                host_lookup,
            }));
        }
        if node.is_default_domain() && node.op_type == "Gather" {
            let node = node.clone();
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Gather", move |shapes| {
                let shape = GatherShape::parse(&node, opset, shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!("ML Drift Gather cannot bind shapes {shapes:?}"))
                })?;
                Ok(Box::new(GatherKernel {
                    backend: Arc::clone(&backend),
                    compiled: Mutex::new(None),
                    shape,
                    input_shapes: shapes.to_vec(),
                    immutable_table: false,
                    host_lookup: false,
                }))
            }));
        }
        let lowering = opcode(node, opset).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift cannot compile {} at opset {opset}",
                node.op_type
            ))
        })?;
        if matches!(lowering, Lowering::Concat) {
            return concat::prepare(node, Arc::clone(&self.backend));
        }
        if node.is_default_domain() && node.op_type == "Transpose" {
            let backend = Arc::clone(&self.backend);
            let node = node.clone();
            return Ok(runtime_geometry::prepare("Transpose", move |shapes| {
                let transpose =
                    transpose::FlatTranspose::parse(&node, opset, shapes).ok_or_else(|| {
                        EpError::KernelFailed(format!(
                            "ML Drift Transpose cannot bind permutation to shapes {shapes:?}"
                        ))
                    })?;
                Ok(transpose.prepare(Arc::clone(&backend)))
            }));
        }
        if matches!(lowering, Lowering::Layout(LayoutOp::Softmax)) {
            return Ok(elementwise::prepare_softmax(Arc::clone(&self.backend)));
        }
        if let Lowering::Layout(op) = lowering {
            let shape = layout_shape(op, node, opset, shapes).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift cannot lower {} with these attributes and input shapes {shapes:?}",
                    node.op_type
                ))
            })?;
            use region::builder::LayoutPrimitive;
            let primitive = match shape.native_op {
                LayoutOp::Transpose => LayoutPrimitive::Transpose(shape.permutation),
                LayoutOp::Softmax => LayoutPrimitive::Softmax,
                LayoutOp::Mean => LayoutPrimitive::ChannelMean,
                LayoutOp::Shrink => {
                    LayoutPrimitive::Shrink(shrink::Threshold::from_geometry(shape.permutation))
                }
                op => LayoutPrimitive::Axis(op, shape.permutation),
            };
            let handle =
                region::builder::layout(&self.backend.builder_api, shape.input, primitive)?;
            return Ok(Box::new(DriftKernel {
                handle,
                output_shapes: vec![Some(shape.output)],
                input_shapes: shapes.to_vec(),
            }));
        }
        let Lowering::Elementwise { code, inputs } = lowering else {
            if let [left, right] = shapes
                && (left.contains(&0) || right.contains(&0))
            {
                return Ok(Box::new(DynamicMatMul {
                    backend: Arc::clone(&self.backend),
                    compiled: std::sync::Mutex::new(None),
                }));
            }
            return Ok(Box::new(compile_matmul(&self.backend, shapes)?));
        };
        // Empty dimensions can denote a scalar or an unresolved rank in
        // a dynamic partition. Bind the actual broadcast shape at execution.
        if shapes
            .iter()
            .any(|shape| shape.is_empty() || shape.contains(&0))
        {
            return Ok(elementwise::prepare(
                Arc::clone(&self.backend),
                node.op_type.clone(),
                code,
                inputs,
            ));
        }
        Ok(Box::new(elementwise::compile(
            &self.backend,
            &node.op_type,
            code,
            inputs,
            shapes,
        )?))
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        // SAFETY: Both Drift instances and the row leaf share this backing.
        // Raw handles return to it with their original allocation layout.
        unsafe {
            nxrt_ep_api::host_buffer::allocate(
                self.host_backing.as_ref(),
                self.device_id(),
                size,
                alignment,
            )
        }
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        if buffer.is_bound() && buffer.device() != self.device_id() {
            return Err(EpError::KernelFailed(format!(
                "cannot release bound {:?} storage through the Drift Host allocator; return it to its owning provider",
                buffer.device()
            )));
        }
        let buffer = match buffer.into_bound_ownership() {
            Ok(ownership) => return nxrt_ep_api::host_buffer::release_bound(ownership),
            Err(buffer) => buffer,
        };
        // SAFETY: the Host leaf shares the allocating context, and Drift
        // completes execution synchronously before a buffer is retired.
        unsafe {
            nxrt_ep_api::host_buffer::release_raw(&self.host_backing, self.device_id(), buffer)
        }
    }
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        // SAFETY: Drift's public buffers are Host storage and its kernels
        // complete before returning. Device-private buffers do not enter here.
        unsafe { dst.copy_from_host_buffer(self.device_id(), src, size) }
    }
    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        self.copy(src, dst, size)?;
        Ok(Fence::default())
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}
