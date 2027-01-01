//! ORT-style plugin callbacks backed by a bundled or explicitly selected ML Drift library.

#[cfg(feature = "fusion-ablation")]
pub mod fusion;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, GraphKernelCompiler,
    GraphKernelScope, Kernel, KernelFactory, KernelMatch, Result, TensorMut, TensorView,
    WorkspacePlanning, resources::ExecutionResources,
};
use nxrt_ep_ops::current_node::route;
use nxrt_ep_ops::tensor_metadata::TensorMetadataQuery;
use nxrt_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout, as_static_shape};
use nxrt_memory_api::DeviceAllocator;

// Stitch static shader fragments before format! estimates capacity. Explicit
// bindings let rustc check placeholders across the entire concatenated source.
macro_rules! shader_template {
    ($($binding:ident),*; $($part:expr),+ $(,)?) => {
        format!(concat!($($part),+), $($binding = $binding),*)
    };
}

#[path = "operators/affine_grid.rs"]
mod affine_grid;
#[path = "operators/affine_quantization.rs"]
mod affine_quantization;
#[path = "operators/arg_reduce.rs"]
mod arg_reduce;
#[path = "operators/array_feature_extractor.rs"]
mod array_feature_extractor;
#[path = "operators/attention/mod.rs"]
mod attention;
#[path = "operators/attention_vjp.rs"]
mod attention_vjp;
#[path = "operators/axis_math.rs"]
mod axis_math;
mod binary_shader;
#[path = "operators/bit_cast.rs"]
mod bit_cast;
#[path = "operators/bitwise.rs"]
mod bitwise;
#[path = "operators/block_fp4_matmul.rs"]
mod block_fp4_matmul;
#[path = "operators/block_fp_matmul.rs"]
mod block_fp_matmul;
#[path = "operators/causal_conv/mod.rs"]
mod causal_conv;
#[path = "operators/col2im.rs"]
mod col2im;
#[path = "operators/compress.rs"]
mod compress;
#[path = "operators/concat.rs"]
mod concat;
#[path = "operators/deform_conv.rs"]
mod deform_conv;
#[path = "operators/det.rs"]
mod det;
#[path = "operators/dft.rs"]
mod dft;
// The primitive ABI is shared by the native and browser backends.
#[allow(dead_code)]
mod drift;
#[path = "operators/dropout.rs"]
mod dropout;
#[path = "operators/einsum.rs"]
mod einsum;
#[path = "operators/elementary_contrib.rs"]
mod elementary_contrib;
#[path = "operators/elementwise.rs"]
mod elementwise;
#[path = "operators/eye_like.rs"]
mod eye_like;
#[path = "operators/feature_vectorizer.rs"]
mod feature_vectorizer;
#[path = "operators/fourier.rs"]
mod fourier;
#[path = "operators/fused_matmul.rs"]
mod fused_matmul;
#[path = "operators/gather_block_quantized.rs"]
mod gather_block_quantized;
#[path = "operators/gather_elements.rs"]
mod gather_elements;
#[path = "operators/gather_rows.rs"]
mod gather_rows;
#[path = "operators/grid_sample.rs"]
mod grid_sample;
#[path = "operators/group_query_attention.rs"]
mod group_query_attention;
#[path = "operators/grouped_matmul.rs"]
mod grouped_matmul;
#[cfg(feature = "image-decoder")]
#[path = "operators/image_decoder.rs"]
mod image_decoder;
#[path = "operators/label_encoder.rs"]
mod label_encoder;
#[path = "operators/layer_normalization.rs"]
mod layer_normalization;
#[path = "operators/linear_attention/mod.rs"]
mod linear_attention;
#[path = "operators/loss.rs"]
mod loss;
mod lowering_binary;
#[path = "operators/matmul_integer.rs"]
mod matmul_integer;
#[path = "operators/matmul_nbits.rs"]
mod matmul_nbits;
#[path = "operators/matrix_ops.rs"]
mod matrix_ops;
#[path = "operators/max_roi_pool.rs"]
mod max_roi_pool;
#[path = "operators/max_unpool.rs"]
mod max_unpool;
#[path = "operators/mel_weight_matrix.rs"]
mod mel_weight_matrix;
#[path = "operators/ml_linear.rs"]
mod ml_linear;
#[path = "operators/ml_preprocess.rs"]
mod ml_preprocess;
#[path = "operators/multi_head_attention.rs"]
mod multi_head_attention;
#[path = "operators/non_max_suppression.rs"]
mod non_max_suppression;
#[path = "operators/nonzero.rs"]
mod nonzero;
mod numeric_lookup;
#[path = "operators/one_hot.rs"]
mod one_hot;
#[path = "operators/one_hot_encoder.rs"]
mod one_hot_encoder;
#[path = "operators/packed_attention.rs"]
mod packed_attention;
#[path = "operators/packed_codecs.rs"]
mod packed_codecs;
#[path = "operators/packed_grouped/mod.rs"]
mod packed_grouped;
#[path = "operators/packed_matmul.rs"]
mod packed_matmul;
#[path = "operators/packed_rows.rs"]
mod packed_rows;
mod packed_shader;
#[path = "operators/packed_ssm.rs"]
mod packed_ssm;
#[path = "operators/paged_attention.rs"]
mod paged_attention;
#[path = "operators/pairwise_distance.rs"]
mod pairwise_distance;
#[path = "operators/qmoe.rs"]
mod qmoe;
#[path = "operators/quantized_conv.rs"]
mod quantized_conv;
#[path = "operators/random.rs"]
mod random;
#[path = "operators/range.rs"]
mod range;
#[path = "operators/recurrent.rs"]
mod recurrent;
#[path = "operators/reduction/mod.rs"]
mod reduction;
mod region;
mod registry;
#[path = "operators/resize.rs"]
mod resize;
#[path = "operators/reverse_sequence.rs"]
mod reverse_sequence;
#[path = "operators/roi_align.rs"]
mod roi_align;
#[path = "operators/rotary.rs"]
mod rotary;
#[path = "operators/sample_logits.rs"]
mod sample_logits;
#[path = "operators/sampler.rs"]
mod sampler;
#[path = "operators/scatter.rs"]
mod scatter;
mod score_shader;
mod select_shader;
mod semantic_state;
#[path = "operators/slice.rs"]
mod slice;
#[path = "operators/stable_unary.rs"]
mod stable_unary;
#[path = "operators/stft.rs"]
mod stft;
#[path = "operators/sum_to_shape.rs"]
mod sum_to_shape;
#[path = "operators/tfidf.rs"]
mod tfidf;
#[path = "operators/top_k.rs"]
mod top_k;
#[path = "operators/transpose.rs"]
mod transpose;
#[path = "operators/tree_ensemble.rs"]
mod tree_ensemble;
mod trilu_shader;
mod unary_shader;
#[path = "operators/unique.rs"]
mod unique;
#[path = "operators/window.rs"]
mod window;
mod word_buffer;
#[path = "operators/word_gather.rs"]
mod word_gather;

#[path = "operators/runtime_geometry.rs"]
mod runtime_geometry;
pub mod shared_tensor;
#[path = "operators/shrink.rs"]
mod shrink;

#[path = "operators/cast.rs"]
mod cast;
#[path = "operators/constant_of_shape.rs"]
mod constant_of_shape;
#[path = "operators/gather.rs"]
mod gather;
#[path = "operators/matmul.rs"]
mod matmul;
#[path = "operators/repeat.rs"]
mod repeat;
#[path = "operators/select.rs"]
mod select;
#[path = "operators/trilu.rs"]
mod trilu;
#[path = "operators/word_layout.rs"]
mod word_layout;

use cast::*;
use constant_of_shape::*;
use gather::*;
use matmul::*;
use repeat::*;
use select::*;
use trilu::*;
use word_layout::*;

fn whole_partition_enabled() -> bool {
    std::env::var_os("NXRT_DRIFT_COMPILE_PARTITION").as_deref() != Some(std::ffi::OsStr::new("0"))
}

fn whole_partition_strict() -> bool {
    std::env::var_os("NXRT_DRIFT_COMPILE_PARTITION").as_deref() == Some(std::ffi::OsStr::new("1"))
}

pub(crate) fn allow_dynamic_kv() -> bool {
    std::env::var_os("NXRT_DRIFT_ALLOW_DYNAMIC_KV").as_deref() == Some(std::ffi::OsStr::new("1"))
}

const BACKEND_PATH: &str = "NXRT_ML_DRIFT_BACKEND_LIBRARY";
const MAX_HOST_LAYOUT_BYTES: usize = 32 * 1024;

#[derive(Clone, Copy)]
#[repr(C)]
struct DriftNode {
    op: u32,
    left: u32,
    right: u32,
}

use mldrift_sys::v5::NxrtDriftInputMapping as InputMapping;

#[derive(Clone)]
struct Backend {
    primitive_api: drift::Api,
    name: String,
    builder_api: region::builder::Api,
    whole_graph_supported: std::sync::OnceLock<bool>,
}

impl Backend {
    fn supports_mapped_run(&self) -> bool {
        self.primitive_api.table().run_host_mapped.is_some()
    }

    fn supports_filled_run(&self) -> bool {
        self.primitive_api.table().run_host_filled.is_some()
    }

    fn supports_whole_graph(&self) -> bool {
        *self
            .whole_graph_supported
            .get_or_init(|| drift::graph::backend_supports_whole_graph(&self.primitive_api))
    }

    fn load(path: &Path) -> Result<Self> {
        // SAFETY: a plugin library explicitly supplied by the caller must honor
        // the ABI in mldrift.h. The owned library outlives every symbol.
        unsafe {
            let library =
                libloading::Library::new(path).map_err(|error| EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: format!(
                        "select a built ML Drift backend using {BACKEND_PATH}: {error}"
                    ),
                })?;
            let library = Arc::new(library);
            let primitive_api = drift::Api::query(Arc::clone(&library), path)?
                .ok_or_else(|| EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: "backend does not export nxrt_drift_api_v5; rebuild the matching plugin and ML Drift backend".into(),
                })?;
            let missing = |entry| EpError::EpLoadFailed {
                path: path.to_path_buf(),
                reason: format!("ML Drift v5 omits {entry}; rebuild the matching backend"),
            };
            let table = primitive_api.table();
            let name = table.backend_name.ok_or_else(|| missing("backend_name"))?();
            if name.is_null() {
                return Err(missing("a backend name"));
            }
            let name = CStr::from_ptr(name).to_string_lossy().into_owned();
            table.run_host.ok_or_else(|| missing("run_host"))?;
            let builder_api =
                region::builder::Api::new(primitive_api.clone(), &name).map_err(|error| {
                    EpError::EpLoadFailed {
                        path: path.to_path_buf(),
                        reason: format!("query ML Drift v5 builder capabilities: {error}"),
                    }
                })?;
            Ok(Self {
                primitive_api,
                name,
                builder_api,
                whole_graph_supported: std::sync::OnceLock::new(),
            })
        }
    }
}

fn native_detail(error: &[c_char]) -> std::borrow::Cow<'_, str> {
    // SAFETY: c_char and u8 are one-byte types with identical valid bit patterns.
    // Keep the byte view bounded by the supplied buffer, even without a terminator.
    let bytes = unsafe { std::slice::from_raw_parts(error.as_ptr().cast(), error.len()) };
    let length = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    if length == 0 {
        "backend supplied no diagnostic".into()
    } else {
        String::from_utf8_lossy(&bytes[..length])
    }
}

fn diagnostic(action: &str, error: &[c_char]) -> EpError {
    EpError::KernelFailed(format!("ML Drift {action}: {}", native_detail(error)))
}

#[derive(Clone, Copy)]
enum Lowering {
    Elementwise { code: u32, inputs: usize },
    MatMul,
    Concat,
    Layout(LayoutOp),
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum LayoutOp {
    Transpose = 0,
    Softmax = 1,
    Mean = 2,
    LogSoftmax = 16,
    Hardmax = 17,
    LpNormalization = 21,
    LrnHeight = 22,
    LrnWidth = 23,
    LrnChannels = 24,
    MeanVarianceNormalization = 26,
    Shrink = 27,
}

#[cfg(test)]
impl Lowering {
    fn code(self) -> Option<u32> {
        match self {
            Self::Elementwise { code, .. } => Some(code),
            Self::MatMul | Self::Concat | Self::Layout(_) => None,
        }
    }
}

const ADD_CODE: u32 = 0;
const MUL_CODE: u32 = 1;
const SUB_CODE: u32 = 29;

mod shape_inference;
use shape_inference::*;

/// Adapter tensors at the plugin ABI are host allocations. GPU computation and
/// internal tensors are owned by the selected ML Drift library.
struct DriftProvider {
    #[cfg(feature = "fusion-ablation")]
    diagnostic: Option<nxrt_optimizer::ablation::Registration>,
    backend: Arc<Backend>,
    host_backing: Arc<dyn DeviceAllocator>,
    row_host: Arc<dyn ExecutionProvider>,
    graph_compiler: Option<Arc<dyn GraphKernelCompiler>>,
}

mod admission;
use admission::*;

impl DriftProvider {
    /// Whole-partition admission for a partition already at the current
    /// standard ONNX revision.
    fn admits_current_partition(&self, graph: &nxrt_ir::Graph) -> bool {
        let trace = std::env::var_os("NXRT_DRIFT_METAL_TIMING").is_some();
        if !whole_partition_enabled() {
            return false;
        }
        if !drift::graph::admits_source_on_target(
            graph,
            || self.backend.supports_whole_graph(),
            |node| {
                registry::MetadataOp::resolve(node, graph.effective_opset(node).unwrap_or_default())
                    .is_some_and(|entry| {
                        entry
                            .check(registry::Target::from(self.backend.as_ref()), None)
                            .is_ok()
                    })
            },
        ) {
            if trace && graph.nodes().len() > 20 {
                eprintln!(
                    "drift-admits-whole-rejected stage=admits_source nodes={} detail={}",
                    graph.nodes().len(),
                    drift::graph::diagnose_source_rejection(graph)
                );
            }
            return false;
        }
        if whole_partition_strict() {
            return true;
        }
        if !self.backend.supports_whole_graph() {
            if trace && graph.nodes().len() > 20 {
                eprintln!(
                    "drift-admits-whole-rejected stage=backend_supports_whole_graph nodes={}",
                    graph.nodes().len()
                );
            }
            return false;
        }
        if !drift::graph::admits_default_whole_partition(
            graph,
            self.backend.builder_api.supports_subgroup(),
        ) {
            if trace && graph.nodes().len() > 20 {
                eprintln!(
                    "drift-admits-whole-rejected stage=admits_default_whole_partition nodes={} detail={}",
                    graph.nodes().len(),
                    drift::graph::diagnose_default_rejection(graph)
                );
            }
            return false;
        }
        true
    }
}

/// Whole-partition and tensor-body compilation implement only the current
/// standard ONNX revision, so each private region is converted first. Per-node
/// admission and kernels convert one node at a time with [`route`].
fn current_opset(graph: &nxrt_ir::Graph) -> Result<std::borrow::Cow<'_, nxrt_ir::Graph>> {
    nxrt_ep_ops::optimize::current_opset_with_ml(graph, "ml_drift")
        .map(nxrt_ep_ops::optimize::CurrentOpset::into_graph)
        .map_err(|e| EpError::KernelFailed(e.to_string()))
}

// Keep the ordered prerequisite passes available to host-only replay tests.
// Device probing and the ablation policy stay with the provider instance.
struct ProjectionPasses {
    metal: bool,
    subgroup: bool,
    whole: bool,
    tensor_ops: bool,
}
impl ProjectionPasses {
    fn build(self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        let mut passes: Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> = Vec::new();
        let is_metal = self.metal;
        passes.push(Box::new(pairwise_distance::PairwiseDistance));
        passes.push(Box::new(packed_rows::PackedRows));
        passes.push(Box::new(
            nxrt_ep_ops::gguf::SpecializeGgufFunctions::selecting_with_dtypes(
                move |node, dtypes| accepts_specialized_gguf(is_metal, node, dtypes),
            ),
        ));
        if is_metal {
            passes.push(Box::new(
                nxrt_optimizer::linear_attention_readout::StreamAttentionFusion,
            ));
        }
        passes.push(Box::new(
            nxrt_optimizer::linear_attention_readout::LinearAttentionReadoutFusion,
        ));
        if is_metal {
            passes.push(Box::new(nxrt_optimizer::standard_fusion::ChannelBiasFusion));
            // Keep sibling projections eligible for one parallel kernel.
            passes.push(Box::new(nxrt_optimizer::packed_matmul::PackedBiasEpilogue(
                packed_matmul::accepts,
            )));
            if self.subgroup && self.whole {
                passes.push(Box::new(drift::graph::FusePacked));
                passes.push(Box::new(drift::graph::FuseSplit));
            }
            passes.push(Box::new(
                nxrt_optimizer::packed_matmul::ParallelPackedMatMulFusion::selecting(
                    packed_matmul::parallel::accepts,
                ),
            ));
            if self.subgroup && self.whole {
                passes.push(Box::new(drift::graph::FuseMixed));
                passes.push(Box::new(drift::graph::FuseQ8Pair));
                passes.push(Box::new(drift::graph::FuseJoint));
            }
            passes.push(Box::new(
                nxrt_optimizer::packed_matmul::PackedMatMulFusion::selecting(
                    packed_matmul::accepts,
                ),
            ));
            passes.push(Box::new(
                nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion::selecting(
                    packed_grouped::accepts,
                ),
            ));
            passes.push(Box::new(
                nxrt_optimizer::quantized_grouped::PackedGroupedSwiGluFusion::selecting(
                    packed_grouped::accepts,
                ),
            ));
        }
        if self.subgroup {
            passes.push(Box::new(region::HalfConvFusion));
            // Keep both sibling products visible until the compound
            // projection has had a chance to claim them.
            if self.whole {
                passes.push(Box::new(drift::graph::FuseProjectionPair));
                if is_metal {
                    passes.push(Box::new(drift::graph::FuseRouter));
                }
                passes.push(Box::new(drift::graph::FuseGatedRms));
                if is_metal && self.tensor_ops {
                    passes.push(Box::new(drift::graph::FuseSplitGlu));
                    passes.push(Box::new(drift::graph::FuseRounded));
                }
                passes.push(Box::new(drift::graph::FuseRotary));
                passes.push(Box::new(drift::graph::FuseElementsPair));
                passes.push(Box::new(drift::graph::FuseTensorPair));
                passes.push(Box::new(drift::graph::FuseDense));
                passes.push(Box::new(drift::graph::FuseIndex));
                passes.push(Box::new(drift::graph::FuseNgram));
                passes.push(Box::new(drift::graph::FuseStreamRms));
                if is_metal {
                    passes.push(Box::new(drift::graph::FuseQ8Gate));
                }
            }
            passes.push(Box::new(drift::transpose_matmul::Fuse));
        }
        passes
    }
}

mod provider;

struct DeviceGraph {
    handle: drift::HostExecutable,
    backend: Arc<Backend>,
}

// SAFETY: backend runs serialize and retain neither input nor output pointers.
unsafe impl Send for DeviceGraph {}
// SAFETY: shared references access the graph only through that serialized API.
unsafe impl Sync for DeviceGraph {}

struct DriftKernel {
    handle: drift::HostExecutable,
    output_shapes: Vec<Option<Vec<usize>>>,
    input_shapes: Vec<Vec<usize>>,
}

// SAFETY: the backend contract serializes concurrent runs on the handle and
// all calls complete before returning. The executable retains its backend library.
unsafe impl Send for DriftKernel {}
// SAFETY: identical to Send, with no Rust mutable state behind shared references.
unsafe impl Sync for DriftKernel {}

fn words_per_element(dtype: DataType) -> Option<i32> {
    if matches!(dtype, DataType::Undefined | DataType::String) {
        return None;
    }
    match dtype.bit_size() {
        32 => Some(1),
        64 => Some(2),
        128 => Some(4),
        _ => None,
    }
}

impl Kernel for DriftKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.input_shapes.len() {
            return Err(EpError::KernelFailed(format!(
                "ML Drift expected {} inputs, got {}",
                self.input_shapes.len(),
                inputs.len()
            )));
        }
        if inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
            input.dtype != DataType::Float32
                || input.shape != shape
                || !input.device.device_type.is_host_accessible()
                || !input.is_contiguous()
                || input.is_absent()
        }) || outputs.len() != self.output_shapes.len()
            || outputs
                .iter()
                .zip(&self.output_shapes)
                .any(|(output, shape)| match shape {
                    None => !output.is_absent(),
                    Some(shape) => {
                        output.dtype != DataType::Float32
                            || output.shape != shape
                            || !output.device.device_type.is_host_accessible()
                            || !output.is_contiguous()
                            || output.is_absent()
                    }
                })
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift expected dense host tensors with input shapes {:?} and FP32 output shapes {:?}",
                self.input_shapes, self.output_shapes
            )));
        }
        let mut source = Vec::<*const c_void>::with_capacity(inputs.len());
        for (input, shape) in inputs.iter().zip(&self.input_shapes) {
            if shape.contains(&0) {
                continue;
            }
            let data = input.data_ptr::<f32>();
            if data.is_null() || !data.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift FP32 input is null or unaligned".into(),
                ));
            }
            source.push(data.cast());
        }
        let mut destination = Vec::<*mut c_void>::with_capacity(outputs.len());
        for (output, shape) in outputs.iter_mut().zip(&self.output_shapes) {
            if shape.is_none() {
                continue;
            }
            let data = output.data_ptr_mut::<f32>();
            if data.is_null() || !data.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift FP32 output is null or unaligned".into(),
                ));
            }
            destination.push(data.cast());
        }
        let mut error = [0; 1024];
        // SAFETY: the checked live contiguous views cover the compiled shape;
        // the backend neither retains these pointers nor writes to the inputs.
        let status = unsafe { self.handle.run(&source, &destination, &mut error) };
        if status != 0 {
            return Err(diagnostic("execute", &error));
        }
        Ok(())
    }
}

use nxrt_ep_plugin::nxrt_api as ort;

mod plugin;
#[cfg(feature = "fusion-ablation")]
pub use plugin::open_provider_with_ablation;
use plugin::*;
pub use plugin::{
    CreateEpFactories, ReleaseEpFactory, nxrt_ep_query_extensions_v1,
    nxrt_plugin_retain_model_function, open_provider,
};

#[cfg(test)]
mod tests;
