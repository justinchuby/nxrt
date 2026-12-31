use std::ffi::{CStr, c_void};
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use nxrt_ep_api::{
    Cost, DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, GraphKernelRequest,
    GraphKernelScope, Kernel, KernelMatch, NodeRunState, Result, WorkspacePlanning,
};
use nxrt_ep_ops::current_node::route;
use nxrt_ep_ops::gather::device as gather_spec;
use nxrt_ep_ops::ml_features::device as ml_features;
use nxrt_ep_ops::ml_linear::device as linear_spec;
use nxrt_ep_ops::one_hot_encoder::device as one_hot_spec;
use nxrt_ir::{
    DataType, DeviceId, DeviceType, Graph, GraphView, Node, NodeId, NodeIndex, Shape, TensorLayout,
};

use crate::argmax;
use crate::attention::{self, Attention};
use crate::cache_attention;
use crate::fp32_pair::{self, Fp32Pair};
use crate::gather;
use crate::group_normalization;
use crate::hip::{CopyKind, HipDevice, HipKernel};
use crate::hiprtc::HipRtc;
use crate::label_encoder;
use crate::matmul::{self, MatMul};
use crate::migraphx::Migraphx;
use crate::ml_feature_extractor;
use crate::ml_feature_vectorizer;
use crate::ml_linear;
use crate::ml_one_hot;
use crate::ml_preprocess;
use crate::pointwise;
use crate::residual_rms::{self, ResidualRms};
use crate::rms_norm::{self, RmsNorm};
use crate::rotary_embedding::{self, RotaryEmbedding};
use crate::rotary_phase::{self, RotaryPhase};
use crate::softmax;
use crate::swiglu;
use crate::tree_ensemble;
use crate::{
    PackedGeometry,
    packed_get_rows::GetRows,
    packed_projection::{Encoding, Projection},
};

/// Linux AMD GPU provider using the HIP and MIGraphX C libraries.
pub struct AmdGpuExecutionProvider {
    #[cfg(feature = "fusion-ablation")]
    ablation: nxrt_optimizer::ablation::Ablation,
    device: DeviceId,
    hip: Arc<HipDevice>,
    governed: Option<crate::memory::GovernedMemory>,
    migraphx: Arc<Migraphx>,
    hiprtc: Result<HipRtc>,
    swish_mul_module: OnceLock<Result<Arc<HipKernel>>>,
    q8_module: OnceLock<Result<Arc<HipKernel>>>,
    q5_module: OnceLock<Result<Arc<HipKernel>>>,
    q5_four_rows_module: OnceLock<Option<Arc<HipKernel>>>,
    q5_retained_tiles_module: OnceLock<Option<Arc<HipKernel>>>,
    q4_k_module: OnceLock<Result<Arc<HipKernel>>>,
    q6_k_module: OnceLock<Result<Arc<HipKernel>>>,
    q6_four_rows_module: OnceLock<Option<Arc<HipKernel>>>,
    q6_retained_tiles_module: OnceLock<Option<Arc<HipKernel>>>,
    packed_rows_module: OnceLock<Result<Arc<HipKernel>>>,
    q4_k_sealed_rows_module: OnceLock<Result<Arc<HipKernel>>>,
    attention_module: OnceLock<Result<Arc<HipKernel>>>,
    cache_attention_module: OnceLock<Result<Arc<HipKernel>>>,
    masked_flash_module: OnceLock<Result<Arc<HipKernel>>>,
    flash_mask_conversion_module: OnceLock<Result<Arc<HipKernel>>>,
    masked_flash_graph: bool,
    masked_flash_aggregate: bool,
    cache_attention_wave64_module: OnceLock<Option<Arc<HipKernel>>>,
    rms_norm_module: OnceLock<Result<Arc<HipKernel>>>,
    group_normalization_module: OnceLock<Result<Arc<HipKernel>>>,
    gather_module: OnceLock<Result<Arc<HipKernel>>>,
    retained_gather_module: OnceLock<Result<Arc<HipKernel>>>,
    label_lookup_module: OnceLock<Result<Arc<HipKernel>>>,
    one_hot_module: OnceLock<Result<Arc<HipKernel>>>,
    feature_extractor_module: OnceLock<Result<Arc<HipKernel>>>,
    feature_vectorizer_module: OnceLock<Result<Arc<HipKernel>>>,
    ml_linear_module: OnceLock<Result<Arc<HipKernel>>>,
    ml_preprocess_module: OnceLock<Result<Arc<HipKernel>>>,
    residual_rms_module: OnceLock<Result<Arc<HipKernel>>>,
    recurrent_conv_module: OnceLock<Result<Arc<HipKernel>>>,
    recurrent_delta_module: OnceLock<Result<Arc<HipKernel>>>,
    paired_recurrent_materialize_module: OnceLock<Result<Arc<HipKernel>>>,
    rotary_embedding_module: OnceLock<Result<Arc<HipKernel>>>,
    rotary_phase_module: OnceLock<Result<Arc<HipKernel>>>,
    tree_module: OnceLock<Result<Arc<HipKernel>>>,
    tree_double_module: OnceLock<Result<Arc<HipKernel>>>,
    tree_half_module: OnceLock<Result<Arc<HipKernel>>>,
    pointwise_module: OnceLock<Result<Arc<HipKernel>>>,
    pointwise_math_module: OnceLock<Result<Arc<HipKernel>>>,
    softmax_module: OnceLock<Result<Arc<HipKernel>>>,
    argmax_module: OnceLock<Result<Arc<HipKernel>>>,
}

impl AmdGpuExecutionProvider {
    #[cfg(feature = "fusion-ablation")]
    pub fn with_ablation(mut self, policy: nxrt_optimizer::ablation::Ablation) -> Self {
        self.ablation = policy.with_registry(crate::fusion::Rules::RULES);
        self
    }

    pub(crate) fn with_governed_memory(
        mut self,
        governor: nxrt_ep_api::abi::ForeignDeviceGovernor,
    ) -> Result<Self> {
        self.governed = Some(crate::memory::GovernedMemory::new(
            self.hip.clone(),
            self.device,
            governor,
        )?);
        Ok(self)
    }

    fn check_governed_leaf(&self, node: &Node) -> Result<()> {
        if self.governed.is_some() && !pointwise::matches(node) && !crate::unsqueeze::matches(node)
        {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU governed allocation cannot admit '{}'; use supported pointwise kernels or a proven shape operation",
                node.op_type,
            )));
        }
        Ok(())
    }

    /// Opt in to the masked Flash-only region profile.
    ///
    /// # Safety
    /// Only wire this into Native strict Device execution. The caller must
    /// retain all bound tensor storage for the process lifetime if completion
    /// is unconfirmed, as the strict Device invocation does. Do not expose
    /// the opt-in provider through the standard ORT factory or direct executor.
    #[doc(hidden)]
    pub unsafe fn with_masked_flash_graph(mut self, aggregate: bool) -> Self {
        self.masked_flash_graph = true;
        self.masked_flash_aggregate = aggregate;
        self
    }

    /// Open a visible GPU ordinal using a trusted ROCm installation's `lib` directory.
    pub fn load(library_dir: &Path, ordinal: u32) -> Result<Self> {
        if !library_dir.is_absolute() {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU library directory '{}' is not absolute; supply the trusted ROCm installation's lib directory",
                library_dir.display()
            )));
        }
        let hip = HipDevice::load(&library_dir.join("libamdhip64.so"), ordinal)?;
        let migraphx = Migraphx::load(&library_dir.join("libmigraphx_c.so"))?;
        let hiprtc = HipRtc::load(&library_dir.join("libhiprtc.so"));
        Ok(Self {
            device: DeviceId::new(DeviceType::Rocm, ordinal),
            hip,
            governed: None,
            migraphx,
            hiprtc,
            swish_mul_module: OnceLock::new(),
            q8_module: OnceLock::new(),
            q5_module: OnceLock::new(),
            q5_four_rows_module: OnceLock::new(),
            q5_retained_tiles_module: OnceLock::new(),
            q4_k_module: OnceLock::new(),
            q6_k_module: OnceLock::new(),
            q6_four_rows_module: OnceLock::new(),
            q6_retained_tiles_module: OnceLock::new(),
            packed_rows_module: OnceLock::new(),
            q4_k_sealed_rows_module: OnceLock::new(),
            attention_module: OnceLock::new(),
            cache_attention_module: OnceLock::new(),
            masked_flash_module: OnceLock::new(),
            flash_mask_conversion_module: OnceLock::new(),
            masked_flash_graph: false,
            #[cfg(feature = "fusion-ablation")]
            ablation: Default::default(),
            masked_flash_aggregate: false,
            cache_attention_wave64_module: OnceLock::new(),
            rms_norm_module: OnceLock::new(),
            group_normalization_module: OnceLock::new(),
            gather_module: OnceLock::new(),
            retained_gather_module: OnceLock::new(),
            label_lookup_module: OnceLock::new(),
            one_hot_module: OnceLock::new(),
            feature_extractor_module: OnceLock::new(),
            feature_vectorizer_module: OnceLock::new(),
            ml_linear_module: OnceLock::new(),
            ml_preprocess_module: OnceLock::new(),
            residual_rms_module: OnceLock::new(),
            recurrent_conv_module: OnceLock::new(),
            recurrent_delta_module: OnceLock::new(),
            paired_recurrent_materialize_module: OnceLock::new(),
            rotary_embedding_module: OnceLock::new(),
            rotary_phase_module: OnceLock::new(),
            tree_module: OnceLock::new(),
            tree_double_module: OnceLock::new(),
            tree_half_module: OnceLock::new(),
            pointwise_module: OnceLock::new(),
            pointwise_math_module: OnceLock::new(),
            softmax_module: OnceLock::new(),
            argmax_module: OnceLock::new(),
        })
    }

    fn hip_kernel(
        &self,
        module: &OnceLock<Result<Arc<HipKernel>>>,
        source: &str,
        name: &CStr,
    ) -> Result<Arc<HipKernel>> {
        module
            .get_or_init(|| self.compile_hip_kernel(source, name))
            .as_ref()
            .map(Arc::clone)
            .map_err(|error| EpError::KernelFailed(error.to_string()))
    }

    fn compile_hip_kernel(&self, source: &str, name: &CStr) -> Result<Arc<HipKernel>> {
        let compiler = self.hiprtc.as_ref().map_err(|error| {
            EpError::KernelFailed(format!(
                "cannot initialize AMD GPU kernel {name:?}: {error}"
            ))
        })?;
        let source = CStr::from_bytes_with_nul(source.as_bytes())
            .expect("built-in HIP source contains no NUL");
        let code = {
            let _guard = self.hip.select()?;
            compiler.compile_for_selected_device(source, name)?
        };
        HipKernel::load(self.hip.clone(), &code, name).map(Arc::new)
    }

    fn cache_attention_wave64_kernel(&self) -> Option<Arc<HipKernel>> {
        self.cache_attention_wave64_module.get_or_init(|| {
            let wave_width = match self.hip.wave_width() {
                Ok(width) => width,
                Err(error) => {
                    tracing::warn!(%error, "AMD FP16 cache Attention is using the general kernel because wave width could not be queried");
                    return None;
                }
            };
            if wave_width != attention::WAVE64_LANES as u32 {
                return None;
            }
            match self.compile_hip_kernel(
                concat!(
                    "#define NXRT_F16_CACHE\n",
                    "#define NXRT_F16_CACHE_WAVE64\n",
                    include_str!("attention.hip"),
                    "\0",
                ),
                c"causal_attention_f16_cache_wave64",
            ) {
                Ok(kernel) => Some(kernel),
                Err(error) => {
                    tracing::warn!(%error, "AMD FP16 cache Attention is using the general kernel because the optional wave64 kernel could not be compiled or loaded");
                    None
                }
            }
        }).clone()
    }

    fn packed_projection_kernel(&self, encoding: Encoding) -> Result<Arc<HipKernel>> {
        macro_rules! source {
            ($define:literal) => {
                concat!(
                    $define,
                    include_str!("packed_block32.hip"),
                    include_str!("packed_k_block.hip"),
                    include_str!("packed_projection.hip"),
                    "\0"
                )
            };
        }
        let (module, source) = match encoding {
            Encoding::Q8 => (&self.q8_module, source!("")),
            Encoding::Q5 => (&self.q5_module, crate::packed_projection::Q5_SOURCE),
            Encoding::Q4K => (&self.q4_k_module, source!("#define NXRT_PACKED_Q4_K\n")),
            Encoding::Q6K => (&self.q6_k_module, source!("#define NXRT_PACKED_Q6_K\n")),
        };
        self.hip_kernel(module, source, c"packed_projection")
    }

    fn packed_four_rows_kernel(
        &self,
        encoding: Encoding,
        retained: bool,
    ) -> Option<Arc<HipKernel>> {
        let (module, source, entry) = match (encoding, retained) {
            (Encoding::Q5, false) => (
                &self.q5_four_rows_module,
                crate::packed_projection::Q5_FOUR_ROWS_SOURCE,
                c"packed_projection_four_rows",
            ),
            (Encoding::Q6K, false) => (
                &self.q6_four_rows_module,
                crate::packed_projection::Q6_FOUR_ROWS_SOURCE,
                c"packed_projection_four_rows_q6",
            ),
            (Encoding::Q5, true) => (
                &self.q5_retained_tiles_module,
                crate::packed_projection::Q5_RETAINED_SOURCE,
                c"retained_packed_projection_q5",
            ),
            (Encoding::Q6K, true) => (
                &self.q6_retained_tiles_module,
                crate::packed_projection::Q6_RETAINED_SOURCE,
                c"retained_packed_projection_q6",
            ),
            (Encoding::Q8 | Encoding::Q4K, _) => return None,
        };
        module
            .get_or_init(|| {
                match self.hip.wave_width() {
                    Ok(64) => {}
                    Ok(_) => return None,
                    Err(error) => {
                        tracing::warn!(?entry, %error, "AMD packed projection is using the stock kernel because HIP wave width could not be queried");
                        return None;
                    }
                }
                match self.compile_hip_kernel(source, entry) {
                    Ok(kernel) => Some(kernel),
                    Err(error) => {
                        tracing::warn!(?entry, %error, "AMD packed projection is using the stock kernel because the optional gfx942 four-row module is unavailable");
                        None
                    }
                }
            })
            .clone()
    }

    /// Opaque HIP stream handle borrowed for the lifetime of this provider.
    #[doc(hidden)]
    pub fn native_stream_handle(&self) -> *mut c_void {
        self.hip.stream()
    }

    fn check_device(&self, buffer: &DeviceBuffer) -> Result<()> {
        if buffer.device() != self.device {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU {:?} cannot access buffer on {:?}; pass storage from the selected ROCm GPU",
                self.device,
                buffer.device()
            )));
        }
        Ok(())
    }

    fn check_destination(dst: &DeviceBuffer, offset: usize, bytes: usize) -> Result<()> {
        if bytes != 0 && dst.readable_alias_len().is_some() {
            return Err(EpError::KernelFailed(
                "AMD GPU copy destination is a read-only alias; bind writable storage".into(),
            ));
        }
        if offset.checked_add(bytes).is_none_or(|end| end > dst.len()) {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU copy cannot write {bytes} bytes at offset {offset} into a {}-byte destination; reduce the transfer or allocate a larger buffer",
                dst.len()
            )));
        }
        Ok(())
    }

    fn download(&self, src: &DeviceBuffer, dst: *mut c_void, bytes: usize) -> Result<()> {
        self.check_device(src)?;
        if bytes > src.len() {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU download requests {bytes} bytes from a {}-byte source; reduce the transfer or provide a larger source",
                src.len()
            )));
        }
        // SAFETY: Callers supply a writable host slice of exactly `bytes` bytes.
        unsafe {
            self.hip
                .copy(src.as_ptr(), dst, bytes, CopyKind::DeviceToHost)
        }
    }

    fn accounts_arithmetic_region_work(&self, graph: &Graph) -> bool {
        self.governed.is_some()
            && !self.masked_flash_aggregate
            && graph.initializers().is_empty()
            && !graph.nodes().is_empty()
    }
}

fn dense_output_match(outputs: usize) -> KernelMatch {
    KernelMatch::Supported {
        workspace_planning: WorkspacePlanning::None,
        cost: Cost::ZERO,
        required_input_layouts: None,
        output_layouts: vec![TensorLayout::contiguous(); outputs],
    }
}

impl ExecutionProvider for AmdGpuExecutionProvider {
    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        Some(nxrt_ep_api::source_region::IndependentRegions::from_kernel_registry(self))
    }

    fn lower_closed_region(&self, source: &Graph) -> nxrt_ir::graph_rewrite::Result<Option<Graph>> {
        use nxrt_ir::graph_rewrite::OptimizerError;
        if self.governed.is_none() {
            return Ok(None);
        }
        let current = nxrt_ep_ops::optimize::current_opset_with_ml(source, self.name())?;
        let mut graph = match current.into_graph() {
            std::borrow::Cow::Owned(graph) => graph,
            std::borrow::Cow::Borrowed(graph) => {
                // Use the same privately validated recipe for discovery and
                // Compile. Leave other current-opset sources on their existing path.
                let uses_owned_axes = graph.nodes().values().any(|node| {
                    crate::unsqueeze::matches(node)
                        && node.inputs().get(1).copied().flatten().is_some_and(|id| {
                            matches!(
                                graph.initializers().get(&id),
                                Some(nxrt_ir::WeightRef::Inline(_))
                            )
                        })
                });
                let reportable = self.accounts_arithmetic_region_work(graph)
                    && graph
                        .nodes()
                        .values()
                        .all(|node| pointwise::lowered_arithmetic_work(graph, node).is_some());
                if !uses_owned_axes {
                    return Ok(reportable.then(|| graph.clone()));
                }
                graph.clone()
            }
        };
        let proofs = graph
            .nodes()
            .values()
            .filter(|node| crate::unsqueeze::matches(node))
            .map(|node| {
                crate::unsqueeze::AxesProof::from_graph(&graph, node)
                    .map(|proof| (node.id(), Arc::new(proof)))
                    .map_err(|error| OptimizerError::Fusion(error.to_string()))
            })
            .collect::<nxrt_ir::graph_rewrite::Result<Vec<_>>>()?;
        for (node, proof) in proofs {
            graph.node_mut(node).set_runtime_artifact(proof);
        }
        Ok(Some(graph))
    }

    fn lowered_device_region_work(
        &self,
        lowered: &Graph,
    ) -> Option<Vec<nxrt_ep_api::KernelStructure>> {
        if !self.accounts_arithmetic_region_work(lowered) {
            return None;
        }
        lowered
            .topological_order()
            .ok()?
            .into_iter()
            .map(|id| pointwise::lowered_arithmetic_work(lowered, lowered.node(id)))
            .collect()
    }

    fn optimize_graph(
        &self,
        graph: &mut nxrt_ir::Graph,
        ctx: &nxrt_ir::graph_rewrite::PassContext,
        _: Option<&std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
        _: nxrt_ep_api::GraphPreparationScope,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        #[cfg(feature = "fusion-ablation")]
        return nxrt_ep_ops::optimize::fold_and_fuse_with_rules(graph, ctx, |r| {
            r.with_ablation(self.ablation.clone())
        });
        #[cfg(not(feature = "fusion-ablation"))]
        nxrt_ep_ops::optimize::fold_and_fuse(graph, ctx)
    }

    fn prepare_weights(
        &self,
        _ctx: &nxrt_ir::graph_rewrite::PassContext,
        fold: &mut nxrt_ep_api::provider::WeightFolder<'_>,
    ) {
        if self.governed.is_none() {
            fold(nxrt_ep_api::provider::WeightFoldScope::EntireCandidate);
        }
    }

    fn name(&self) -> &str {
        "amdgpu_ep"
    }

    fn device_type(&self) -> DeviceType {
        self.device.device_type
    }

    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn memory_vendor_id(&self) -> u32 {
        0x1002
    }

    fn initialize(&mut self, config: &EpConfig) -> Result<()> {
        if config.options.is_empty() {
            Ok(())
        } else {
            Err(EpError::KernelFailed(format!(
                "AMD GPU provider does not accept session options {:?}; configure the ROCm library directory and ordinal at creation",
                config.options.keys().collect::<Vec<_>>()
            )))
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        self.sync()
    }

    fn custom_passes(&self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        let passes: Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> =
            if self.governed.is_some() {
                Vec::new()
            } else if self.masked_flash_aggregate {
                vec![
                    Box::new(rotary_phase::Fuse),
                    Box::new(cache_attention::MaskedFuse),
                    Box::new(residual_rms::Fuse),
                    Box::new(swiglu::Fuse),
                    Box::new(crate::recurrent_region::paired_q8::Fuse),
                    Box::new(crate::recurrent_region::Fuse),
                ]
            } else if self.masked_flash_graph {
                vec![Box::new(cache_attention::MaskedFuse)]
            } else if self.hiprtc.is_ok() {
                vec![
                    Box::new(rotary_phase::Fuse),
                    Box::new(swiglu::Fuse),
                    Box::new(residual_rms::Fuse),
                    Box::new(cache_attention::Fuse),
                ]
            } else {
                Vec::new()
            };
        #[cfg(feature = "fusion-ablation")]
        let passes = {
            let mut list = passes;
            self.ablation.register(&mut list);
            list
        };
        passes
    }

    fn claim_graph(&self, graph: &Graph) -> Result<Vec<NodeId>> {
        if self.governed.is_some() {
            return Ok(Vec::new());
        }
        let mut claims = Vec::new();
        for node in graph.nodes().values() {
            let opset = graph.effective_opset(node).unwrap_or(0);
            if self.masked_flash_aggregate && crate::recurrent_region::paired_q8::matches(node) {
                crate::recurrent_region::paired_q8::check(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && crate::recurrent_region::matches(node) {
                crate::recurrent_region::spec(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && crate::packed_projection::replay_family(node) {
                crate::packed_projection::replay_geometry(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && rms_norm::matches(node) {
                corridor_ingress(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && gather::matches(node) {
                gather::replay_spec(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && pointwise::is_retained_add_family(node) {
                pointwise::replay_add(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && rotary_phase::matches(node) {
                rotary_phase::replay_width(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && rotary_embedding::matches(node) {
                rotary_embedding::replay_spec(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && residual_rms::matches(node) {
                corridor_residual(graph, node, opset)?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate && swiglu::replay_family(node) {
                swiglu::replay_width(graph, node, opset)
                    .map_err(|why| fp32_pair::unsupported(swiglu::OP, why))?;
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_aggregate
                && crate::packed_get_rows::replay_geometry(graph, node, opset).is_ok()
            {
                claims.push(node.id());
                continue;
            }
            if self.masked_flash_graph && !cache_attention::is_masked(node) {
                continue;
            }
            if self.masked_flash_graph && cache_attention::is_mask_conversion(node) {
                cache_attention::check_conversion(graph, node, opset)?;
                claims.push(node.id());
            } else if rotary_phase::matches(node) {
                rotary_phase::check_node(graph, node, opset)?;
                claims.push(node.id());
            } else if swiglu::matches(node) {
                swiglu::check_node(graph, node, opset)
                    .map_err(|why| fp32_pair::unsupported(swiglu::OP, why))?;
                claims.push(node.id());
            } else if residual_rms::matches(node) {
                residual_rms::check_node(graph, node, opset)?;
                claims.push(node.id());
            } else if cache_attention::matches(node) {
                cache_attention::check_node(graph, node, opset)?;
                if self.masked_flash_aggregate {
                    cache_attention::retained_context_width(graph, node)?;
                }
                claims.push(node.id());
            }
        }
        Ok(claims)
    }

    fn get_graph_kernel(
        &self,
        request: GraphKernelRequest<'_>,
        _shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if self.governed.is_some() {
            return Err(EpError::KernelFailed(
                "AMD GPU governed allocation does not yet support graph-backed kernels; use a pointwise region or the standard ROCm profile".into(),
            ));
        }
        if request.scope != GraphKernelScope::Unscoped {
            return Err(EpError::KernelFailed(
                "AMD GPU closed rewrites are available only through the strict dynamic Device plugin; load the plugin and compile the original closed ONNX region".into(),
            ));
        }
        if request.inputs != request.node.inputs() {
            return Err(EpError::KernelFailed(
                "AMD GPU closed rewrite requires the ordered operands certified by its proof; recompile the original ONNX region".into(),
            ));
        }
        if self.masked_flash_aggregate && crate::recurrent_region::paired_q8::matches(request.node)
        {
            return Ok(Box::new(crate::recurrent_region::paired_q8::Compiled::new(
                request.graph,
                request.node,
                opset,
                |geometries, [conv, readout], conv_shape, route| {
                    use crate::recurrent_region::{SOURCE, Spec, Writer, paired_recording};
                    let writer = |spec: Spec, inputs| -> Result<Writer> {
                        let cache = match spec {
                            Spec::Conv { .. } => &self.recurrent_conv_module,
                            Spec::Readout { .. } => &self.recurrent_delta_module,
                        };
                        let kernel = self.hip_kernel(cache, SOURCE, spec.entry())?;
                        let rms_kernel = spec
                            .rms()
                            .map(|_| {
                                self.hip_kernel(
                                    &self.rms_norm_module,
                                    rms_norm::SOURCE,
                                    c"rms_norm",
                                )
                            })
                            .transpose()?;
                        Ok(Writer {
                            spec,
                            api: kernel.graph_api()?,
                            kernel,
                            rms_kernel,
                            device: self.device,
                            inputs,
                            shape_operands: Vec::new(),
                        })
                    };
                    let q8 = self.packed_projection_kernel(Encoding::Q8)?;
                    let [qkvz, ba, output] = geometries.map(|geometry| {
                        crate::packed_projection::Projection::retained(
                            geometry,
                            q8.clone(),
                            self.device,
                            None,
                            || None,
                        )
                    });
                    Ok(paired_recording::Recorder {
                        projections: [qkvz?, ba?, output?],
                        conv: writer(conv, 5)?,
                        readout: writer(readout, 7)?,
                        materialize: self.hip_kernel(
                            &self.paired_recurrent_materialize_module,
                            paired_recording::SOURCE,
                            c"paired_materialize",
                        )?,
                        gate: self.hip_kernel(
                            &self.swish_mul_module,
                            swiglu::SOURCE,
                            c"swish_mul",
                        )?,
                        conv_shape,
                        route,
                    })
                },
            )?));
        }
        if self.masked_flash_aggregate && crate::recurrent_region::matches(request.node) {
            use crate::recurrent_region::{SOURCE, Spec, Writer};
            let (spec, shape_operands) =
                crate::recurrent_region::spec(request.graph, request.node, opset)?;
            let cache = match spec {
                Spec::Conv { .. } => &self.recurrent_conv_module,
                Spec::Readout { .. } => &self.recurrent_delta_module,
            };
            let kernel = self.hip_kernel(cache, SOURCE, spec.entry())?;
            let rms_kernel = spec
                .rms()
                .map(|_| self.hip_kernel(&self.rms_norm_module, rms_norm::SOURCE, c"rms_norm"))
                .transpose()?;
            return Ok(Box::new(Writer {
                spec,
                api: kernel.graph_api()?,
                kernel,
                rms_kernel,
                device: self.device,
                inputs: request.inputs.len(),
                shape_operands,
            }));
        }
        if self.masked_flash_aggregate
            && let Ok((geometry, index_dtype)) =
                crate::packed_get_rows::replay_geometry(request.graph, request.node, opset)
        {
            let (module, source) = if geometry.is_q4_k() {
                (
                    &self.q4_k_sealed_rows_module,
                    crate::packed_get_rows::Q4_K_SEALED_SOURCE,
                )
            } else {
                (
                    &self.packed_rows_module,
                    crate::packed_get_rows::SEALED_SOURCE,
                )
            };
            return Ok(Box::new(GetRows::sealed(
                geometry,
                self.hip_kernel(module, source, c"packed_get_rows")?,
                self.device,
                index_dtype,
            )?));
        }
        if self.masked_flash_aggregate && crate::packed_projection::replay_family(request.node) {
            let (geometry, terminal) =
                crate::packed_projection::replay_geometry(request.graph, request.node, opset)?;
            return Ok(Box::new(Projection::retained(
                geometry,
                self.packed_projection_kernel(geometry.encoding)?,
                self.device,
                terminal,
                || self.packed_four_rows_kernel(geometry.encoding, true),
            )?));
        }
        if self.masked_flash_aggregate && rms_norm::matches(request.node) {
            let spec = corridor_ingress(request.graph, request.node, opset)?;
            let kernel = self.hip_kernel(&self.rms_norm_module, rms_norm::SOURCE, c"rms_norm")?;
            return Ok(Box::new(RmsNorm {
                spec,
                graph_api: Some(kernel.graph_api()?),
                kernel,
                device: self.device,
            }));
        }
        if self.masked_flash_aggregate && gather::matches(request.node) {
            let (spec, width) = gather::replay_spec(request.graph, request.node, opset)?;
            let kernel = self.hip_kernel(
                &self.retained_gather_module,
                &gather::RETAINED_SOURCE,
                c"gather_sealed_axis1",
            )?;
            return Ok(Box::new(gather::RetainedGather {
                spec,
                width,
                graph_api: kernel.graph_api()?,
                kernel,
                device: self.device,
            }));
        }
        if self.masked_flash_aggregate && pointwise::is_retained_add_family(request.node) {
            let spec = pointwise::replay_add(request.graph, request.node, opset)?;
            let module = pointwise::Module::Arithmetic;
            return Ok(Box::new(pointwise::Pointwise::retained_add(
                spec,
                self.hip_kernel(&self.pointwise_module, module.source(), module.entrypoint())?,
                self.device,
            )?));
        }
        if self.masked_flash_aggregate && rotary_phase::matches(request.node) {
            let width = rotary_phase::replay_width(request.graph, request.node, opset)?;
            let kernel = self.hip_kernel(
                &self.rotary_phase_module,
                rotary_phase::SOURCE,
                c"rotary_phase",
            )?;
            return Ok(Box::new(RotaryPhase {
                retained: Some((kernel.graph_api()?, width)),
                kernel,
                device: self.device,
            }));
        }
        if self.masked_flash_aggregate && rotary_embedding::matches(request.node) {
            let (spec, widths) = rotary_embedding::replay_spec(request.graph, request.node, opset)?;
            let kernel = self.hip_kernel(
                &self.rotary_embedding_module,
                rotary_embedding::SOURCE,
                c"rotary_embedding",
            )?;
            return Ok(Box::new(RotaryEmbedding {
                spec,
                retained: Some((kernel.graph_api()?, widths)),
                kernel,
                device: self.device,
            }));
        }
        if self.masked_flash_aggregate && residual_rms::matches(request.node) {
            let (spec, width) = corridor_residual(request.graph, request.node, opset)?;
            let kernel = self.hip_kernel(
                &self.residual_rms_module,
                residual_rms::SOURCE,
                c"residual_rms",
            )?;
            return Ok(Box::new(ResidualRms {
                spec,
                retained: Some((kernel.graph_api()?, width)),
                kernel,
                device: self.device,
            }));
        }
        if self.masked_flash_aggregate && swiglu::replay_family(request.node)
            || !self.masked_flash_graph && swiglu::matches(request.node)
        {
            let width = if self.masked_flash_aggregate {
                Some(
                    swiglu::bind_replay(request.graph, request.node, opset, request.inputs)
                        .map_err(|why| fp32_pair::unsupported(swiglu::OP, why))?,
                )
            } else {
                swiglu::check_node(request.graph, request.node, opset)
                    .map_err(|why| fp32_pair::unsupported(swiglu::OP, why))?;
                None
            };
            let kernel = self.hip_kernel(&self.swish_mul_module, swiglu::SOURCE, c"swish_mul")?;
            let retained = match width {
                Some(width) => Some((kernel.graph_api()?, width)),
                None => None,
            };
            return Ok(Box::new(Fp32Pair {
                op: swiglu::OP,
                kernel,
                device: self.device,
                retained,
            }));
        }
        if self.masked_flash_graph != cache_attention::is_masked(request.node) {
            return Err(EpError::KernelFailed(
                "AMD masked Flash requires its graph-only Device factory; other operators cannot run eagerly in that factory".into(),
            ));
        }
        if cache_attention::is_mask_conversion(request.node) {
            cache_attention::check_conversion(request.graph, request.node, opset)?;
            let kernel = self.hip_kernel(
                &self.flash_mask_conversion_module,
                concat!(include_str!("masked_flash.hip"), "\0"),
                c"nxrt_flash_mask_cast_i64_bool",
            )?;
            let graph_api = kernel.graph_api()?;
            return Ok(Box::new(cache_attention::MaskConversion {
                kernel,
                graph_api,
                device: self.device,
                aggregate: self.masked_flash_aggregate,
            }));
        }
        if residual_rms::matches(request.node) {
            return Ok(Box::new(ResidualRms {
                spec: residual_rms::check_node(request.graph, request.node, opset)?,
                kernel: self.hip_kernel(
                    &self.residual_rms_module,
                    residual_rms::SOURCE,
                    c"residual_rms",
                )?,
                device: self.device,
                retained: None,
            }));
        }
        if cache_attention::matches(request.node) {
            let spec = cache_attention::check_node(request.graph, request.node, opset)?;
            if let Some(binding) = cache_attention::mask_binding(request.node) {
                if self.masked_flash_aggregate && binding != attention::MaskBinding::Converted {
                    return Err(EpError::KernelFailed(
                        "AMD aggregate Flash requires closed Flash regions with a shared converted mask; use amdgpu.masked_flash_graph=1 for exclusive mask regions".into(),
                    ));
                }
                let context_width = if self.masked_flash_aggregate {
                    cache_attention::retained_context_width(request.graph, request.node)?
                } else {
                    None
                };
                let kernel = self.hip_kernel(
                    &self.masked_flash_module,
                    concat!(include_str!("masked_flash.hip"), "\0"),
                    c"nxrt_flash_f16_cache_tile16_gqa64_bool",
                )?;
                let graph_api = kernel.graph_api()?;
                return Ok(Box::new(Attention {
                    spec,
                    kernel,
                    device: self.device,
                    cache: attention::Cache::Float16,
                    wave64_decode: None,
                    masked_graph: Some(attention::MaskedGraph {
                        api: graph_api,
                        binding,
                        aggregate: self.masked_flash_aggregate,
                        context_width,
                    }),
                }));
            }
            return Ok(Box::new(Attention {
                spec,
                kernel: self.hip_kernel(
                    &self.cache_attention_module,
                    concat!(
                        "#define NXRT_F16_CACHE\n",
                        include_str!("attention.hip"),
                        "\0"
                    ),
                    c"causal_attention_f16_cache",
                )?,
                device: self.device,
                cache: attention::Cache::Float16,
                wave64_decode: self.cache_attention_wave64_kernel(),
                masked_graph: None,
            }));
        }
        rotary_phase::check_node(request.graph, request.node, opset)?;
        Ok(Box::new(RotaryPhase {
            kernel: self.hip_kernel(
                &self.rotary_phase_module,
                rotary_phase::SOURCE,
                c"rotary_phase",
            )?,
            device: self.device,
            retained: None,
        }))
    }

    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if let Err(error) = self.check_governed_leaf(node) {
            return KernelMatch::unsupported(error.to_string());
        }
        if self.masked_flash_graph {
            return KernelMatch::unsupported(
                "AMD masked Flash graph-only factory admits only closed masked FP16-cache Attention regions",
            );
        }
        if let Some(matched) = route(
            node,
            opset,
            self.name(),
            |node, opset| self.supports_op(node, opset, shapes, input_dtypes, layouts),
            KernelMatch::unsupported,
        ) {
            return matched;
        }
        if linear_spec::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU {} compiler is unavailable: {error}",
                    node.op_type
                ));
            }
            return match linear_spec::LinearProgram::parse(node, opset)
                .and_then(|program| program.geometry()?.admit(shapes, input_dtypes))
                .and_then(|()| linear_spec::LinearGeometry::check_layouts(node, shapes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if ml_features::matches_vectorizer(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU FeatureVectorizer compiler is unavailable: {error}"
                ));
            }
            return match ml_features::read_vectorizer(node, opset)
                .and_then(|widths| widths.admit(shapes, input_dtypes))
                .and_then(|()| ml_features::check_dense_vectorizer_layouts(shapes, layouts))
            {
                Ok(()) => dense_output_match(node.inputs().len()),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if ml_features::matches_extractor(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU ArrayFeatureExtractor compiler is unavailable: {error}"
                ));
            }
            return match ml_features::admit_device_extractor(node, opset, shapes, input_dtypes)
                .and_then(|()| ml_features::check_dense_layouts(shapes, layouts))
            {
                Ok(()) => dense_output_match(2),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if one_hot_spec::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU OneHotEncoder compiler is unavailable: {error}"
                ));
            }
            return match one_hot_spec::NumericSpec::parse(node, opset)
                .and_then(|_| ml_one_hot::admit(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if nxrt_ep_ops::ml_preprocess::matches(node, opset) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU {} compiler is unavailable: {error}",
                    node.op_type
                ));
            }
            return match nxrt_ep_ops::ml_preprocess::Operation::parse(node)
                .and_then(|op| ml_preprocess::admit(&op, shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if pointwise::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU {} compiler is unavailable: {error}",
                    node.op_type,
                ));
            }
            return match pointwise::Op::parse(node, opset)
                .and_then(|op| op.admit(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if softmax::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU Softmax compiler is unavailable: {error}"
                ));
            }
            return match softmax::Spec::parse(node, opset)
                .and_then(|spec| spec.admit(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if argmax::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU ArgMax compiler is unavailable: {error}"
                ));
            }
            return match argmax::Spec::parse(node, opset)
                .and_then(|spec| spec.admit(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if attention::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU Attention compiler is unavailable: {error}"
                ));
            }
            return match attention::Spec::parse(node, opset)
                .and_then(|spec| spec.supports_inputs(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(3),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if gather_spec::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU Gather compiler is unavailable: {error}"
                ));
            }
            return match gather_spec::Spec::parse(node, opset)
                .and_then(|spec| spec.admit(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(2),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if group_normalization::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU GroupNormalization compiler is unavailable: {error}"
                ));
            }
            return match group_normalization::Spec::parse(node, opset)
                .and_then(|spec| spec.admit(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(3),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if rms_norm::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU RMSNormalization compiler is unavailable: {error}"
                ));
            }
            return match rms_norm::Spec::parse(node, opset)
                .and_then(|spec| spec.check_inputs(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if rotary_embedding::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU RotaryEmbedding compiler is unavailable: {error}"
                ));
            }
            return match rotary_embedding::Spec::parse(node, opset)
                .and_then(|spec| spec.check_inputs(shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if tree_ensemble::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU TreeEnsemble compiler is unavailable: {error}"
                ));
            }
            if let ([shape], [layout]) = (shapes, layouts)
                && layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape).is_some_and(|s| layout.is_contiguous(&s))
            {
                return KernelMatch::unsupported(
                    "AMD GPU TreeEnsemble requires dense row-major inputs; materialize noncontiguous input before binding",
                );
            }
            return match tree_ensemble::parse(node, opset)
                .and_then(|forest| forest.geometry().admit(shapes, input_dtypes))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if label_encoder::matches(node) {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU LabelEncoder compiler is unavailable: {error}"
                ));
            }
            return match label_encoder::parse(node, opset)
                .and_then(|table| label_encoder::admit(&table, shapes, input_dtypes, layouts))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if node.domain() == nxrt_ir::gguf_functions::DOMAIN {
            if let Err(error) = &self.hiprtc {
                return KernelMatch::unsupported(format!(
                    "AMD GPU packed kernel compiler is unavailable: {error}"
                ));
            }
            if let Err(error) =
                PackedGeometry::from_node(node, opset).and_then(|geometry| match geometry {
                    PackedGeometry::Projection(geometry) => {
                        geometry.check_inputs(shapes, input_dtypes, layouts)
                    }
                    PackedGeometry::GetRows(geometry) => {
                        geometry.check_inputs(shapes, input_dtypes, layouts)
                    }
                })
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return dense_output_match(1);
        }
        if let Err(error) = matmul::check_operator(node, opset) {
            return KernelMatch::unsupported(error.to_string());
        }
        if input_dtypes != [DataType::Float32; 2] {
            return KernelMatch::unsupported(format!(
                "AMD GPU MatMul requires two FP32 inputs, got {input_dtypes:?}; use FP32 inputs or a provider that supports these dtypes"
            ));
        }
        let (Some(shapes), [lhs_layout, rhs_layout]) = (
            shapes
                .iter()
                .map(|shape| {
                    shape
                        .iter()
                        .map(|d| d.as_static())
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>(),
            layouts,
        ) else {
            return KernelMatch::unsupported(
                "AMD GPU MatMul requires currently resolved input shapes and layouts; specialize this partition or use a dynamic provider",
            );
        };
        let [lhs, rhs] = shapes.as_slice() else {
            return KernelMatch::unsupported("AMD GPU MatMul needs shapes for both inputs");
        };
        if let Err(error) = matmul::geometry(lhs, rhs) {
            return KernelMatch::unsupported(error.to_string());
        }
        if !lhs_layout.is_contiguous(lhs) || !rhs_layout.is_contiguous(rhs) {
            return KernelMatch::unsupported(
                "AMD GPU MatMul requires contiguous row-major inputs; materialize both operands as dense matrices",
            );
        }
        dense_output_match(1)
    }

    fn can_lower_with_owned_shape_operand(&self, node: &Node, opset: u64) -> bool {
        self.governed.is_some()
            && crate::unsqueeze::matches(node)
            && opset == crate::ONNX_OPSET
            && node.attributes.is_empty()
            && node.overload.is_empty()
            && matches!(node.inputs(), [Some(_), Some(_)])
            && matches!(node.outputs(), [Some(_)])
    }

    fn supports_node(&self, view: &GraphView<'_>, index: NodeIndex, opset: u64) -> KernelMatch {
        let node = view.node(index);
        if self.governed.is_some() && crate::unsqueeze::matches(node) {
            return match crate::unsqueeze::AxesProof::for_node(node, opset)
                .and_then(|proof| proof.check(view.graph(), node))
            {
                Ok(()) => dense_output_match(1),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        if node.domain() == nxrt_ir::gguf_functions::DOMAIN
            && view.graph().opset_import("") != Some(crate::ONNX_OPSET)
        {
            return KernelMatch::unsupported(
                "AMD GPU packed operators require an ONNX opset-29 model; use the standard conversion policy",
            );
        }
        let inputs = view.node_inputs(index);
        self.supports_op(
            node,
            opset,
            &inputs
                .iter()
                .map(|slot| {
                    slot.map(|id| view.value(id).shape().to_vec())
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>(),
            &inputs
                .iter()
                .map(|slot| slot.map_or(DataType::Undefined, |id| view.value(id).dtype()))
                .collect::<Vec<_>>(),
            &inputs
                .iter()
                .map(|slot| {
                    slot.map(|id| view.value(id).layout.clone())
                        .unwrap_or_else(TensorLayout::contiguous)
                })
                .collect::<Vec<_>>(),
        )
    }

    fn create_node_run_state(
        &self,
        node: &Node,
        opset: u64,
    ) -> Result<Option<Box<dyn NodeRunState>>> {
        self.check_governed_leaf(node)?;
        if let Some(state) = route(
            node,
            opset,
            self.name(),
            |node, opset| self.create_node_run_state(node, opset),
            |reason| Err(EpError::KernelFailed(reason)),
        ) {
            return state;
        }
        if self.governed.is_some() && crate::unsqueeze::matches(node) {
            crate::unsqueeze::AxesProof::for_node(node, opset)?;
        } else if attention::matches(node) {
            attention::Spec::parse(node, opset)?;
        } else if rms_norm::matches(node) {
            rms_norm::Spec::parse(node, opset)?;
        } else if rotary_embedding::matches(node) {
            rotary_embedding::Spec::parse(node, opset)?;
        } else if group_normalization::matches(node) {
            group_normalization::Spec::parse(node, opset)?;
        } else if gather_spec::matches(node) {
            gather_spec::Spec::parse(node, opset)?;
        } else if label_encoder::matches(node) {
            label_encoder::parse(node, opset)?;
        } else if one_hot_spec::matches(node) {
            one_hot_spec::NumericSpec::parse(node, opset)?;
        } else if ml_features::matches_extractor(node) {
            ml_features::check_extractor(node, opset)?;
        } else if ml_features::matches_vectorizer(node) {
            ml_features::read_vectorizer(node, opset)?;
        } else if linear_spec::matches(node) {
            linear_spec::LinearProgram::parse(node, opset)?.geometry()?;
        } else if tree_ensemble::matches(node) {
            tree_ensemble::parse(node, opset)?;
        } else if nxrt_ep_ops::ml_preprocess::matches(node, opset) {
            nxrt_ep_ops::ml_preprocess::Operation::parse(node)?;
        } else if pointwise::matches(node) {
            pointwise::Op::parse(node, opset)?;
        } else if softmax::matches(node) {
            softmax::Spec::parse(node, opset)?;
        } else if argmax::matches(node) {
            argmax::Spec::parse(node, opset)?;
        } else if node.domain() == nxrt_ir::gguf_functions::DOMAIN {
            PackedGeometry::from_node(node, opset)?;
        } else {
            matmul::check_operator(node, opset)?;
        }
        Ok(None)
    }

    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        self.check_governed_leaf(node)?;
        if self.masked_flash_graph {
            return Err(EpError::KernelFailed("AMD masked Flash graph-only factory must compile a closed masked FP16-cache Attention region; it never creates eager kernels".into()));
        }
        if let Some(kernel) = route(
            node,
            opset,
            self.name(),
            |node, opset| self.get_kernel(node, shapes, opset),
            |reason| Err(EpError::KernelFailed(reason)),
        ) {
            return kernel;
        }
        if self.governed.is_some() && crate::unsqueeze::matches(node) {
            return Ok(crate::unsqueeze::AxesProof::for_node(node, opset)?
                .compile(self.hip.clone(), self.device));
        }
        if gather_spec::matches(node) {
            return Ok(Box::new(gather::Gather::new(
                gather_spec::Spec::parse(node, opset)?,
                self.hip_kernel(&self.gather_module, &gather::SOURCE, c"gather_dense")?,
                self.hip.clone(),
                self.device,
            )?));
        }
        if linear_spec::matches(node) {
            return Ok(Box::new(ml_linear::Linear::new(
                linear_spec::LinearProgram::parse(node, opset)?,
                self.hip_kernel(&self.ml_linear_module, &ml_linear::SOURCE, c"ml_linear")?,
                self.hip.clone(),
                self.device,
            )?));
        }
        if ml_features::matches_vectorizer(node) {
            return Ok(Box::new(ml_feature_vectorizer::Vectorize {
                widths: ml_features::read_vectorizer(node, opset)?,
                kernel: self.hip_kernel(
                    &self.feature_vectorizer_module,
                    &ml_feature_vectorizer::SOURCE,
                    c"ml_vectorize_features",
                )?,
                device: self.device,
            }));
        }
        if ml_features::matches_extractor(node) {
            ml_features::check_extractor(node, opset)?;
            return Ok(Box::new(ml_feature_extractor::Extract::new(
                self.hip_kernel(
                    &self.feature_extractor_module,
                    &ml_feature_extractor::SOURCE,
                    c"ml_extract_features",
                )?,
                self.hip.clone(),
                self.device,
            )?));
        }
        if one_hot_spec::matches(node) {
            return Ok(Box::new(ml_one_hot::OneHot::new(
                one_hot_spec::NumericSpec::parse(node, opset)?,
                self.hip_kernel(&self.one_hot_module, &ml_one_hot::SOURCE, c"ml_one_hot")?,
                self.hip.clone(),
                self.device,
            )?));
        }
        if nxrt_ep_ops::ml_preprocess::matches(node, opset) {
            return Ok(Box::new(ml_preprocess::Preprocess::new(
                nxrt_ep_ops::ml_preprocess::Operation::parse(node)?,
                self.hip_kernel(
                    &self.ml_preprocess_module,
                    &ml_preprocess::SOURCE,
                    c"ml_preprocess",
                )?,
                self.hip.clone(),
                self.device,
            )?));
        }
        if pointwise::matches(node) {
            let op = pointwise::Op::parse(node, opset)?;
            let module = op.module();
            let cache = match module {
                pointwise::Module::Arithmetic => &self.pointwise_module,
                pointwise::Module::DeviceMath => &self.pointwise_math_module,
            };
            return Ok(Box::new(pointwise::Pointwise::new(
                op,
                self.hip_kernel(cache, module.source(), module.entrypoint())?,
                self.device,
            )));
        }
        if softmax::matches(node) {
            return Ok(Box::new(softmax::Softmax {
                spec: softmax::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(&self.softmax_module, softmax::SOURCE, c"softmax")?,
                device: self.device,
            }));
        }
        if argmax::matches(node) {
            return Ok(Box::new(argmax::ArgMax {
                spec: argmax::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(&self.argmax_module, argmax::SOURCE, c"argmax")?,
                device: self.device,
            }));
        }
        if attention::matches(node) {
            return Ok(Box::new(Attention {
                spec: attention::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(
                    &self.attention_module,
                    concat!(include_str!("attention.hip"), "\0"),
                    c"causal_attention",
                )?,
                device: self.device,
                cache: attention::Cache::Float32,
                masked_graph: None,
                wave64_decode: None,
            }));
        }
        if rms_norm::matches(node) {
            return Ok(Box::new(RmsNorm {
                spec: rms_norm::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(&self.rms_norm_module, rms_norm::SOURCE, c"rms_norm")?,
                device: self.device,
                graph_api: None,
            }));
        }
        if rotary_embedding::matches(node) {
            return Ok(Box::new(RotaryEmbedding {
                spec: rotary_embedding::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(
                    &self.rotary_embedding_module,
                    rotary_embedding::SOURCE,
                    c"rotary_embedding",
                )?,
                device: self.device,
                retained: None,
            }));
        }
        if group_normalization::matches(node) {
            return Ok(Box::new(group_normalization::GroupNorm {
                spec: group_normalization::Spec::parse(node, opset)?,
                kernel: self.hip_kernel(
                    &self.group_normalization_module,
                    nxrt_ep_ops::group_normalization::HIP_SOURCE,
                    c"group_normalization",
                )?,
                device: self.device,
            }));
        }
        if label_encoder::matches(node) {
            return Ok(Box::new(label_encoder::Lookup::new(
                label_encoder::parse(node, opset)?,
                self.hip_kernel(
                    &self.label_lookup_module,
                    &label_encoder::SOURCE,
                    c"label_encoder",
                )?,
                self.hip.clone(),
                self.device,
            )?));
        }
        if tree_ensemble::matches(node) {
            let forest = tree_ensemble::parse(node, opset)?;
            let (module, source) = match forest.geometry().dtype() {
                DataType::Float16 => (&self.tree_half_module, &tree_ensemble::HALF_SOURCE),
                DataType::Float32 => (&self.tree_module, &tree_ensemble::FLOAT_SOURCE),
                DataType::Float64 => (&self.tree_double_module, &tree_ensemble::DOUBLE_SOURCE),
                dtype => {
                    return Err(EpError::KernelFailed(format!(
                        "AMD GPU TreeEnsemble cannot launch for {dtype:?}; use Float16, Float32, or Float64"
                    )));
                }
            };
            return Ok(Box::new(tree_ensemble::Traversal::new(
                forest,
                self.hip_kernel(module, source, c"tree_ensemble")?,
                self.hip.clone(),
                self.device,
            )?));
        }
        if node.domain() == nxrt_ir::gguf_functions::DOMAIN {
            return match PackedGeometry::from_node(node, opset)? {
                PackedGeometry::Projection(geometry) => Ok(Box::new(Projection::new(
                    geometry,
                    self.packed_projection_kernel(geometry.encoding)?,
                    self.device,
                    shapes,
                    || self.packed_four_rows_kernel(geometry.encoding, false),
                )?)),
                PackedGeometry::GetRows(geometry) => Ok(Box::new(GetRows::new(
                    geometry,
                    self.hip_kernel(
                        &self.packed_rows_module,
                        crate::packed_get_rows::SOURCE,
                        c"packed_get_rows",
                    )?,
                    self.hip.clone(),
                    self.device,
                )?)),
            };
        }
        matmul::check_operator(node, opset)?;
        let [lhs, rhs] = shapes else {
            return Err(EpError::KernelFailed(
                "AMD GPU MatMul compilation requires two concrete input shapes; specialize both operands".into(),
            ));
        };
        let shapes = matmul::geometry(lhs, rhs)?;
        Ok(Box::new(MatMul::new(
            self.device,
            shapes,
            self.migraphx.clone(),
            self.hip.clone(),
        )?))
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        if let Some(memory) = &self.governed {
            return memory.allocate(size, alignment, nxrt_memory_api::MemoryRole::Activation);
        }
        if !alignment.is_power_of_two() {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU allocation alignment {alignment} is invalid; request a nonzero power of two"
            )));
        }
        let ptr = self.hip.allocate(size)?;
        if !ptr.as_ptr().addr().is_multiple_of(alignment) {
            // SAFETY: The newly allocated address has not escaped.
            unsafe { self.hip.free(ptr.as_ptr()) }?;
            return Err(EpError::KernelFailed(format!(
                "AMD GPU could not satisfy {alignment}-byte alignment for {size} bytes; use the standard tensor alignment"
            )));
        }
        // SAFETY: HIP allocated at least `size` bytes, the alignment was checked,
        // and this transfers the only owner to the native provider contract.
        Ok(unsafe { DeviceBuffer::from_raw_parts(ptr.as_ptr(), self.device, size, alignment) })
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        self.check_device(&buffer)?;
        if buffer.is_borrowed() {
            return Ok(());
        }
        if let Some(memory) = &self.governed {
            if !buffer.bound_owner().is_some_and(|owner| {
                owner.identity().binding().provider_context() == memory.context()
            }) {
                return Err(EpError::KernelFailed(
                    "AMD GPU cannot release allocation from another binding; return it to its owning ROCm provider".into(),
                ));
            }
            if let Ok(nxrt_ep_api::BoundBufferOwnership::Managed(owner)) =
                buffer.into_bound_ownership()
            {
                return crate::memory::release_managed(*owner);
            }
            return Err(EpError::KernelFailed(
                "AMD GPU governed release received an allocation without a managed owner; use storage allocated by the governed profile".into(),
            ));
        }
        if buffer.is_bound() {
            return Err(EpError::KernelFailed(
                "AMD GPU cannot free a bound allocation; retire it through the allocator that supplied it".into(),
            ));
        }
        // SAFETY: The native EP's DeviceBuffer contract requires returning the sole
        // owner to the same provider; borrowed and externally bound storage is excluded.
        unsafe { self.hip.free(buffer.into_raw()) }
    }

    fn provider_context_identity(&self) -> Option<nxrt_memory_api::ProviderContextIdentity> {
        self.governed
            .as_ref()
            .map(crate::memory::GovernedMemory::context)
    }

    fn upload_sealed_constant_parts(
        &self,
        size: usize,
        alignment: usize,
        parts: &[(usize, &[u8])],
    ) -> Result<Arc<dyn nxrt_ep_api::SealedDeviceAllocation>> {
        self.governed
            .as_ref()
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "AMD GPU sealed initializers require the host-governed Device profile".into(),
                )
            })?
            .seal(size, alignment, parts)
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<nxrt_ep_api::WorkspaceAllocation> {
        let size = usize::try_from(capacity.minimum()).map_err(|_| {
            EpError::KernelFailed(format!(
                "AMD GPU workspace minimum {} cannot fit usize; reduce tensor dimensions",
                capacity.minimum(),
            ))
        })?;
        let buffer = match &self.governed {
            Some(memory) => memory.allocate(size, alignment, role),
            None => self.allocate(size, alignment),
        }?;
        Ok(nxrt_ep_api::WorkspaceAllocation::new(buffer))
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, bytes: usize) -> Result<()> {
        Self::check_destination(dst, 0, bytes)?;
        let (from, to) = (src.device(), dst.device());
        let kind = match (from, to) {
            (from, to) if from == self.device && to == self.device => {
                if src.as_ptr().addr().abs_diff(dst.as_ptr().addr()) < bytes {
                    return Err(EpError::KernelFailed(
                        "AMD GPU device copy ranges overlap; use disjoint storage".into(),
                    ));
                }
                CopyKind::DeviceToDevice
            }
            (from, to) if from.device_type == DeviceType::Cpu && to == self.device => {
                CopyKind::HostToDevice
            }
            (from, to) if from == self.device && to.device_type == DeviceType::Cpu => {
                CopyKind::DeviceToHost
            }
            _ => {
                return Err(EpError::KernelFailed(format!(
                    "AMD GPU {:?} cannot copy {from:?} to {to:?}; use host staging for transfers between different GPU ordinals or providers",
                    self.device
                )));
            }
        };
        if bytes > src.len() {
            return Err(EpError::KernelFailed(format!(
                "AMD GPU copy requests {bytes} bytes from a {}-byte source; reduce the transfer or provide a larger source",
                src.len()
            )));
        }
        // SAFETY: Device kinds, bounds, and writable destination have been checked.
        unsafe { self.hip.copy(src.as_ptr(), dst.as_mut_ptr(), bytes, kind) }
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        bytes: usize,
    ) -> Result<Fence> {
        self.copy(src, dst, bytes)?;
        Ok(Fence::signalled())
    }

    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> Result<()> {
        self.copy_from_host_at(src, dst, 0)
    }

    fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
        byte_offset: usize,
    ) -> Result<()> {
        self.check_device(dst)?;
        Self::check_destination(dst, byte_offset, src.len())?;
        let dst = dst.as_mut_ptr().cast::<u8>().wrapping_add(byte_offset);
        // SAFETY: The host slice is readable, and the device destination and bounds were checked.
        unsafe {
            self.hip.copy(
                src.as_ptr().cast(),
                dst.cast(),
                src.len(),
                CopyKind::HostToDevice,
            )
        }
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        self.download(src, dst.as_mut_ptr().cast(), dst.len())
    }

    fn copy_to_host_uninit(&self, src: &DeviceBuffer, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        self.download(src, dst.as_mut_ptr().cast(), dst.len())
    }

    fn sync(&self) -> Result<()> {
        let _guard = self.hip.select()?;
        self.hip.synchronize_selected()
    }
}

fn corridor_ingress(graph: &Graph, node: &Node, opset: u64) -> Result<rms_norm::Spec> {
    if let Some(proof) = crate::recurrent_region::paired_q8::corridor(graph)
        && let Some(spec) = proof.ingress_spec(graph, node)?
    {
        return Ok(spec);
    }
    rms_norm::replay_spec(graph, node, opset)
}

fn corridor_residual(graph: &Graph, node: &Node, opset: u64) -> Result<(rms_norm::Spec, usize)> {
    if let Some(proof) = crate::recurrent_region::paired_q8::corridor(graph)
        && let Some(spec) = proof.residual_spec(graph, node, opset)?
    {
        return Ok(spec);
    }
    residual_rms::replay_spec(graph, node, opset)
}
