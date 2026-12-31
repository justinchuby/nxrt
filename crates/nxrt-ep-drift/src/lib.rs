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

fn opcode(node: &Node, opset: u64) -> Option<Lowering> {
    let (lowering, minimum) = match node.op_type.as_str() {
        "Add" => (
            Lowering::Elementwise {
                code: ADD_CODE,
                inputs: 2,
            },
            7,
        ),
        "Mul" => (
            Lowering::Elementwise {
                code: MUL_CODE,
                inputs: 2,
            },
            7,
        ),
        "Div" => (Lowering::Elementwise { code: 2, inputs: 2 }, 7),
        "Pow" => (Lowering::Elementwise { code: 3, inputs: 2 }, 7),
        "Cos" => (Lowering::Elementwise { code: 4, inputs: 1 }, 7),
        "Sin" => (Lowering::Elementwise { code: 5, inputs: 1 }, 7),
        "Neg" => (Lowering::Elementwise { code: 6, inputs: 1 }, 6),
        "Sigmoid" => (Lowering::Elementwise { code: 7, inputs: 1 }, 6),
        "Sqrt" => (Lowering::Elementwise { code: 8, inputs: 1 }, 6),
        "Abs" => (
            Lowering::Elementwise {
                code: 20,
                inputs: 1,
            },
            6,
        ),
        "Exp" => (
            Lowering::Elementwise {
                code: 21,
                inputs: 1,
            },
            6,
        ),
        "Log" => (
            Lowering::Elementwise {
                code: 22,
                inputs: 1,
            },
            6,
        ),
        "Tanh" => (
            Lowering::Elementwise {
                code: 23,
                inputs: 1,
            },
            6,
        ),
        "Ceil" => (
            Lowering::Elementwise {
                code: 24,
                inputs: 1,
            },
            6,
        ),
        "Floor" => (
            Lowering::Elementwise {
                code: 25,
                inputs: 1,
            },
            6,
        ),
        "Relu" => (
            Lowering::Elementwise {
                code: 26,
                inputs: 1,
            },
            6,
        ),
        "HardSwish" => (
            Lowering::Elementwise {
                code: 27,
                inputs: 1,
            },
            14,
        ),
        "Sign" => (
            Lowering::Elementwise {
                code: 28,
                inputs: 1,
            },
            9,
        ),
        "Mish" => (
            Lowering::Elementwise {
                code: 30,
                inputs: 1,
            },
            18,
        ),
        "Reciprocal" => (
            Lowering::Elementwise {
                code: 31,
                inputs: 1,
            },
            6,
        ),
        "Softsign" => (
            Lowering::Elementwise {
                code: 32,
                inputs: 1,
            },
            1,
        ),
        "Tan" => (
            Lowering::Elementwise {
                code: 33,
                inputs: 1,
            },
            7,
        ),
        "Sinh" => (
            Lowering::Elementwise {
                code: 34,
                inputs: 1,
            },
            9,
        ),
        "Cosh" => (
            Lowering::Elementwise {
                code: 35,
                inputs: 1,
            },
            9,
        ),
        "Atan" => (
            Lowering::Elementwise {
                code: 36,
                inputs: 1,
            },
            7,
        ),
        "Asinh" => (
            Lowering::Elementwise {
                code: 37,
                inputs: 1,
            },
            9,
        ),
        "Asin" => (
            Lowering::Elementwise {
                code: 64,
                inputs: 1,
            },
            7,
        ),
        "Acos" => (
            Lowering::Elementwise {
                code: 65,
                inputs: 1,
            },
            7,
        ),
        "Acosh" => (
            Lowering::Elementwise {
                code: 66,
                inputs: 1,
            },
            9,
        ),
        "Atanh" => (
            Lowering::Elementwise {
                code: 67,
                inputs: 1,
            },
            9,
        ),
        "Erf" => (
            Lowering::Elementwise {
                code: 68,
                inputs: 1,
            },
            9,
        ),
        "Shrink"
            if node.attributes.iter().all(|(name, value)| {
                matches!(name.as_str(), "bias" | "lambd") && value.as_float().is_some()
            }) =>
        {
            (Lowering::Layout(LayoutOp::Shrink), 9)
        }
        "Round" => (
            Lowering::Elementwise {
                code: 50,
                inputs: 1,
            },
            11,
        ),
        "Softplus" => (
            Lowering::Elementwise {
                code: unary_shader::SOFTPLUS_OPCODE,
                inputs: 1,
            },
            1,
        ),
        "Gelu" if node.attributes.keys().all(|key| key == "approximate") => {
            let code = match node.attr("approximate") {
                None => 38,
                Some(value) if value.as_str() == Some("none") => 38,
                Some(value) if value.as_str() == Some("tanh") => 39,
                _ => return None,
            };
            (Lowering::Elementwise { code, inputs: 1 }, 20)
        }
        "Sub" => (
            Lowering::Elementwise {
                code: SUB_CODE,
                inputs: 2,
            },
            7,
        ),
        "Concat"
            if node.attributes.len() == 1
                && node.attr("axis").and_then(|a| a.as_int()).is_some() =>
        {
            (Lowering::Concat, 4)
        }
        "Transpose"
            if node.attributes.iter().all(|(name, value)| {
                name == "perm" && matches!(value, nxrt_ir::Attribute::Ints(_))
            }) =>
        {
            (Lowering::Layout(LayoutOp::Transpose), 1)
        }
        "Softmax" | "LogSoftmax" | "Hardmax"
            if node
                .attributes
                .iter()
                .all(|(name, value)| name == "axis" && value.as_int().is_some()) =>
        {
            let op = match node.op_type.as_str() {
                "LogSoftmax" => LayoutOp::LogSoftmax,
                "Hardmax" => LayoutOp::Hardmax,
                _ => LayoutOp::Softmax,
            };
            let minimum = if node.op_type == "LogSoftmax" { 1 } else { 13 };
            (Lowering::Layout(op), minimum)
        }
        "LRN" => (Lowering::Layout(LayoutOp::LrnHeight), 1),
        "LpNormalization"
            if node
                .attributes
                .iter()
                .all(|(name, value)| match name.as_str() {
                    "axis" => value.as_int().is_some(),
                    "p" => matches!(value.as_int(), Some(1 | 2)),
                    _ => false,
                }) =>
        {
            (Lowering::Layout(LayoutOp::LpNormalization), 1)
        }
        "MeanVarianceNormalization"
            if node
                .attributes
                .keys()
                .all(|name| matches!(name.as_str(), "axes" | "epsilon")) =>
        {
            (Lowering::Layout(LayoutOp::MeanVarianceNormalization), 29)
        }
        "ReduceMean"
            if opset <= 17
                && node
                    .attributes
                    .iter()
                    .all(|(name, value)| match name.as_str() {
                        "axes" => matches!(value, nxrt_ir::Attribute::Ints(_)),
                        "keepdims" => matches!(value.as_int(), Some(0 | 1)),
                        _ => false,
                    }) =>
        {
            (Lowering::Layout(LayoutOp::Mean), 1)
        }
        "MatMul" => (Lowering::MatMul, 1),
        _ => return None,
    };
    let inputs = match lowering {
        Lowering::Elementwise { inputs, .. } => inputs,
        Lowering::MatMul => 2,
        Lowering::Layout(_) => 1,
        Lowering::Concat => node.inputs().len(),
    };
    if !matches!(node.domain(), "" | "ai.onnx")
        || opset < minimum
        || inputs == 0
        || node.inputs().len() != inputs
        || node.inputs().iter().any(Option::is_none)
        || node.outputs().len() != 1
        || (!matches!(lowering, Lowering::Concat | Lowering::Layout(_))
            && node.op_type != "Gelu"
            && !node.attributes.is_empty())
    {
        return None;
    }
    Some(lowering)
}

fn drift_shape(shapes: &[Vec<usize>]) -> Option<Vec<i32>> {
    let (first, rest) = shapes.split_first()?;
    if rest.iter().any(|shape| shape != first) {
        return None;
    }
    checked_dims(first)
}

// A standalone Constant has no activation inputs. Its output still costs
// the full payload size when a graph cannot fold it into a consumer.
fn constant_bytes(node: &Node, opset: u64) -> Option<u64> {
    if !node.is_default_domain()
        || node.op_type != "Constant"
        || opset == 0
        || !node.inputs().is_empty()
        || !matches!(node.outputs(), [Some(_)])
        || node.attributes.len() != 1
    {
        return None;
    }
    if opset < 12 && node.attr("value").is_none() {
        return None;
    }
    let value = nxrt_ep_ops::constant::numeric_value(node)?;
    let bytes = value.checked_expected_bytes()?;
    (value.dtype.byte_size() != 0
        && !value.dtype.is_sub_byte()
        && bytes == value.data.as_slice().len())
    .then_some(bytes as u64)
}

fn checked_dims(shape: &[usize]) -> Option<Vec<i32>> {
    let mut elements = 1usize;
    shape
        .iter()
        .map(|&dim| {
            elements = elements.checked_mul(dim)?;
            (dim > 0 && elements <= (i32::MAX - 3) as usize).then_some(dim as i32)
        })
        .collect()
}

fn bhwc(shape: &[usize]) -> Option<[i32; 4]> {
    let mut padded = [1; 4];
    padded
        .get_mut(4usize.checked_sub(shape.len())?..)?
        .copy_from_slice(&checked_dims(shape)?);
    Some(padded)
}

/// Collapse adjacent dimensions on each side of a dense split or join.
/// The native axis and all strides stay identical across every port.
fn axis_view(shape: &[usize], axis: usize) -> Option<([i32; 4], usize)> {
    let &extent = shape.get(axis)?;
    if shape.len() <= 4 {
        return Some((bhwc(shape)?, 4 - shape.len() + axis));
    }
    let outer = nxrt_ir::checked_numel(&shape[..axis])?;
    let inner = nxrt_ir::checked_numel(&shape[axis + 1..])?;
    Some((bhwc(&[outer, extent, inner])?, 2))
}

#[test]
fn dense_axis_views_preserve_strides() {
    let shape = [2, 3, 4, 5, 6];
    assert_eq!(axis_view(&shape, 0), Some(([1, 1, 2, 360], 2)));
    assert_eq!(axis_view(&shape, 2), Some(([1, 6, 4, 30], 2)));
    assert_eq!(axis_view(&shape, 4), Some(([1, 120, 6, 1], 2)));
    assert_eq!(axis_view(&shape, 5), None);
    assert_eq!(axis_view(&[2, usize::MAX, 1, 1, 1], 3), None);
    assert_eq!(axis_view(&[2, 3, 4], 2), Some(([1, 2, 3, 4], 3)));
}

struct ConcatShape {
    output: Vec<usize>,
    axis: i32,
}

fn concat_shape(node: &Node, shapes: &[Vec<usize>]) -> Option<ConcatShape> {
    let (axis, output) = concat::output_shape(node.attr("axis")?.as_int()?, shapes)?;
    bhwc(&output)?;
    Some(ConcatShape {
        axis: (4 - output.len() + axis) as i32,
        output,
    })
}

struct LayoutShape {
    input: [i32; 4],
    permutation: [i32; 4],
    output: Vec<usize>,
    native_op: LayoutOp,
}

fn layout_shape(
    op: LayoutOp,
    node: &Node,
    opset: u64,
    shapes: &[Vec<usize>],
) -> Option<LayoutShape> {
    use nxrt_ir::Attribute;
    let [shape] = shapes else { return None };
    let input = bhwc(shape)?;
    let rank = shape.len();
    let mut permutation = [0, 1, 2, 3];
    let mut output = shape.clone();
    let mut native_op = op;
    let is_last = |axis: i64| rank != 0 && (axis == -1 || axis == rank as i64 - 1);
    match op {
        LayoutOp::Transpose => {
            let axes = match node.attr("perm") {
                Some(Attribute::Ints(axes)) => axes.clone(),
                None => (0..rank as i64).rev().collect(),
                _ => return None,
            };
            if axes.len() != rank {
                return None;
            }
            let mut seen = [false; 4];
            for (output_axis, axis) in axes.into_iter().enumerate() {
                let axis = usize::try_from(axis).ok()?;
                let dim = *shape.get(axis)?;
                if seen[axis] {
                    return None;
                }
                seen[axis] = true;
                output[output_axis] = dim;
                permutation[4 - rank + output_axis] = (4 - rank + axis) as i32;
            }
        }
        LayoutOp::Softmax => {
            if !is_last(node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1)) {
                return None;
            }
        }
        LayoutOp::LogSoftmax | LayoutOp::Hardmax => {
            let default_axis = if opset < 13 { 1 } else { -1 };
            let raw_axis = node
                .attr("axis")
                .and_then(Attribute::as_int)
                .unwrap_or(default_axis);
            let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank).ok()?[0];
            permutation = if opset < 13 {
                let extent = |dims: &[usize]| {
                    i32::try_from(
                        dims.iter()
                            .try_fold(1_usize, |n, dim| n.checked_mul(*dim))?,
                    )
                    .ok()
                };
                [3, extent(&shape[..axis])?, extent(&shape[axis..])?, 0]
            } else {
                [(4 - rank + axis) as i32, 0, 0, 0]
            };
        }
        LayoutOp::LrnHeight | LayoutOp::LrnWidth | LayoutOp::LrnChannels => {
            native_op = match rank {
                4 => LayoutOp::LrnHeight,
                3 => LayoutOp::LrnWidth,
                2 => LayoutOp::LrnChannels,
                _ => return None,
            };
            let mut size = None;
            let mut alpha = 0.0001_f32;
            let mut beta = 0.75_f32;
            let mut bias = 1.0_f32;
            for (name, attr) in &node.attributes {
                match name.as_str() {
                    "size" => size = i32::try_from(attr.as_int()?).ok().filter(|&n| n > 0),
                    "alpha" => alpha = attr.as_float()?,
                    "beta" => beta = attr.as_float()?,
                    "bias" => bias = attr.as_float()?,
                    _ => return None,
                }
            }
            permutation = [
                size?,
                alpha.to_bits() as i32,
                beta.to_bits() as i32,
                bias.to_bits() as i32,
            ];
        }
        LayoutOp::LpNormalization => {
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1);
            let axis = nxrt_ir::squeeze::normalize_axes(&[axis], rank).ok()?[0];
            let power = node.attr("p").and_then(Attribute::as_int).unwrap_or(2);
            permutation = [(4 - rank + axis) as i32, i32::try_from(power).ok()?, 0, 0];
        }
        LayoutOp::MeanVarianceNormalization => {
            use nxrt_ep_api::mean_variance_normalization::Attributes;
            let attributes = Attributes::parse(node).ok()?;
            let axes = attributes.reduction_mask(rank).ok()?;
            let mut mask = 0;
            for (axis, reduce) in axes.into_iter().enumerate() {
                mask |= i32::from(reduce) << (4 - rank + axis);
            }
            // The scalar's single element is its own reduction group.
            permutation = [mask.max(1), attributes.epsilon.to_bits() as i32, 0, 0];
        }
        LayoutOp::Shrink => {
            let bias = node
                .attr("bias")
                .and_then(Attribute::as_float)
                .unwrap_or(0.0);
            let lambd = node
                .attr("lambd")
                .and_then(Attribute::as_float)
                .unwrap_or(0.5);
            permutation = [bias.to_bits() as i32, lambd.to_bits() as i32, 0, 0];
        }
        LayoutOp::Mean => {
            match node.attr("axes") {
                Some(Attribute::Ints(axes)) if axes.len() == 1 && is_last(axes[0]) => {}
                Some(Attribute::Ints(axes)) if axes.is_empty() && rank == 1 => {}
                None if rank == 1 => {}
                _ => return None,
            }
            output.pop()?;
            if node
                .attr("keepdims")
                .and_then(Attribute::as_int)
                .unwrap_or(1)
                == 1
            {
                output.push(1);
            }
        }
    }
    Some(LayoutShape {
        input,
        permutation,
        output,
        native_op,
    })
}

struct BroadcastShape {
    left: [i32; 4],
    right: [i32; 4],
    output_bhwc: [i32; 4],
    output: Vec<usize>,
}

type BroadcastViews = (Vec<usize>, Vec<[i32; 4]>, [i32; 4]);

// Fold adjacent dense axes only when every operand repeats on both or
// varies on both. Unit output axes are immaterial. Preserve logical shapes
// for validation and metadata, and bind the same buffers without expansion.
fn folded_broadcast(shapes: &[impl AsRef<[usize]>]) -> Option<BroadcastViews> {
    let output = shapes.iter().try_fold(Vec::new(), |out, shape| {
        nxrt_ir::broadcast_shapes(&out, shape.as_ref()).ok()
    })?;
    let dims = checked_dims(&output)?;
    let mut ports = vec![[1; 4]; shapes.len()];
    let mut view = [1; 4];
    let mut slot = 3usize;
    for (offset, &extent) in dims.iter().rev().enumerate() {
        if extent == 1 {
            continue;
        }
        let varies = |shape: &[usize]| shape.iter().rev().nth(offset).is_some_and(|&d| d != 1);
        if view[slot] != 1
            && shapes
                .iter()
                .zip(&ports)
                .any(|(s, p)| varies(s.as_ref()) != (p[slot] != 1))
        {
            slot = slot.checked_sub(1)?;
        }
        view[slot] *= extent;
        for (s, p) in shapes.iter().zip(&mut ports) {
            if varies(s.as_ref()) {
                p[slot] *= extent;
            }
        }
    }
    Some((output, ports, view))
}

// An axis with a single distinct non-unit extent has a known set of
// varying operands, even for a shared symbol. It can disappear when the
// symbol specializes to one. Independent extents get their own slot since
// either operand could become the singleton. Concrete binding always
// rebuilds the views with folded_broadcast.
fn broadcast_fits_wire(shapes: &[impl AsRef<[nxrt_ir::Dim]>]) -> bool {
    use nxrt_ir::Dim;
    if let Some(concrete) = shapes
        .iter()
        .map(|s| as_static_shape(s.as_ref()))
        .collect::<Option<Vec<_>>>()
    {
        return folded_broadcast(&concrete).is_some();
    }
    if shapes.len() > usize::BITS as usize {
        return false;
    }
    let rank = shapes.iter().map(|s| s.as_ref().len()).max().unwrap_or(0);
    let mut slots = 0;
    let mut previous = None;
    let mut minimum = 1usize;
    for axis in 0..rank {
        let mut varying = 0usize;
        let mut known = None;
        let mut first = None;
        let mut uncertain = false;
        for (port, shape) in shapes.iter().enumerate() {
            let Some(&dim) = shape.as_ref().iter().rev().nth(axis) else {
                continue;
            };
            if dim == Dim::Static(1) {
                continue;
            }
            if let Some(n) = dim.as_static()
                && known.replace(n).is_some_and(|old| old != n)
            {
                return false;
            }
            uncertain |= *first.get_or_insert(dim) != dim;
            varying |= 1 << port;
        }
        if varying == 0 {
            continue;
        }
        minimum = minimum.saturating_mul(known.unwrap_or(1));
        if uncertain || previous != Some(varying) {
            slots += 1;
        }
        previous = (!uncertain).then_some(varying);
    }
    slots <= 4 && minimum <= (i32::MAX - 3) as usize
}

#[test]
fn symbolic_broadcast_bounds_each_possible_stride_pattern() {
    use nxrt_ir::{
        Dim::{Static as D, Symbolic},
        SymbolId,
    };
    let b = Symbolic(SymbolId(0));
    let t = Symbolic(SymbolId(1));
    let x = [b, t, D(3), D(4), D(5), D(6)];
    assert!(broadcast_fits_wire(&[&x[..], &[D(6)]]));
    assert!(broadcast_fits_wire(&[
        &x[..],
        &[b, t, D(1), D(1), D(1), D(1)],
        &[D(6)]
    ]));
    assert!(!broadcast_fits_wire(&[&x[..], &[D(7)]]));
    assert!(!broadcast_fits_wire(&[
        &x[..],
        &[b, D(1), D(3), D(1), D(5), D(1)]
    ]));
    // Independent symbols can choose a different singleton on each axis.
    assert!(!broadcast_fits_wire(&[[b; 5], [t; 5]]));
}

#[test]
fn folded_broadcast_respects_each_operand_stride() {
    let x = [2, 3, 4, 5, 8];
    let b = [1, 3, 1, 1, 8];
    let (logical, ports, view) = folded_broadcast(&[x, b]).unwrap();
    assert_eq!(logical, x);
    assert_eq!(view, [2, 3, 20, 8]);
    assert_eq!(ports, [view, [1, 3, 1, 8]]);
    assert!(folded_broadcast(&[x, b, [2, 3, 4, 1, 8]]).is_none());
    assert!(folded_broadcast(&[x, [1, 3, 1, 5, 1]]).is_none());
    assert!(folded_broadcast(&[x, [1, 1, 4, 6, 1]]).is_none());
    assert!(folded_broadcast(&[[65536, 1, 1, 1, 1], [1, 1, 1, 1, 65536]]).is_none());
}

fn broadcast_shape(shapes: &[impl AsRef<[usize]>]) -> Option<BroadcastShape> {
    let [lhs, rhs] = shapes else { return None };
    let (lhs, rhs) = (lhs.as_ref(), rhs.as_ref());
    if lhs == rhs {
        // Preserve the original flat layout for equal-shaped binaries, including
        // ONNX ranks beyond the four-dimensional Drift broadcast geometry.
        let dimensions = checked_dims(lhs)?;
        let flat = [1, 1, 1, dimensions.into_iter().product()];
        return Some(BroadcastShape {
            left: flat,
            right: flat,
            output_bhwc: flat,
            output: lhs.to_vec(),
        });
    }
    let rank = lhs.len().max(rhs.len());
    if rank > 4 {
        let (output, ports, output_bhwc) = folded_broadcast(shapes)?;
        return Some(BroadcastShape {
            left: ports[0],
            right: ports[1],
            output,
            output_bhwc,
        });
    }
    let left = bhwc(lhs)?;
    let right = bhwc(rhs)?;
    let output_bhwc = lowering_binary::broadcast_output(left, right).ok()?;
    let output = output_bhwc
        .into_iter()
        .skip(4 - rank)
        .map(|dim| dim as usize)
        .collect::<Vec<_>>();
    checked_dims(&output)?;
    Some(BroadcastShape {
        left,
        right,
        output_bhwc,
        output,
    })
}

struct MatMulShape {
    batch: i32,
    right_batch: i32,
    rows: i32,
    inner: i32,
    columns: i32,
    output: Vec<usize>,
}

fn matmul_shape(shapes: &[Vec<usize>]) -> Option<MatMulShape> {
    let [left, right] = shapes else { return None };
    let [prefix @ .., rows, inner] = left.as_slice() else {
        return None;
    };
    let [right_prefix @ .., right_inner, columns] = right.as_slice() else {
        return None;
    };
    let right_is_shared =
        right_prefix.len() <= prefix.len() && right_prefix.iter().all(|dim| *dim == 1);
    if inner != right_inner || (!right_is_shared && prefix != right_prefix) {
        return None;
    }
    checked_dims(left)?;
    checked_dims(right)?;
    let mut output = prefix.to_vec();
    output.extend([*rows, *columns]);
    checked_dims(&output)?;
    let batch = i32::try_from(prefix.iter().product::<usize>()).ok()?;
    Some(MatMulShape {
        batch,
        right_batch: if right_is_shared { 1 } else { batch },
        rows: *rows as i32,
        inner: *inner as i32,
        columns: *columns as i32,
        output,
    })
}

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

fn is_control_flow(node: &Node) -> bool {
    node.is_default_domain() && matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
}

impl DriftProvider {
    fn with_native_compiler(backend: Backend) -> Result<Self> {
        Self::new(
            backend,
            Some(Arc::new(nxrt_executor::NativeGraphCompiler::default())),
        )
    }

    fn new(backend: Backend, graph_compiler: Option<Arc<dyn GraphKernelCompiler>>) -> Result<Self> {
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

    fn prepare_graph(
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

    fn control_flow_leaf(&self) -> Self {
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

fn accepts_specialized_gguf(is_metal: bool, specialized: &Node, dtypes: &[DataType]) -> bool {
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
fn direct_port_conversion(node: &Node, opset: u64) -> bool {
    (node.is_default_domain() && node.op_type == "Upsample" && (1..=9).contains(&opset))
        || dropout::Dropout::legacy_identity(node, opset)
}

fn fixed_channel_geometry(node: &Node) -> bool {
    matches!(
        node.op_type.as_str(),
        "BatchNormalization" | "GroupNormalization" | "InstanceNormalization" | "ConvTranspose"
    )
}

fn batch_specializable(node: &Node, opset: u64) -> bool {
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
fn admission_input_shape(node: &Node, opset: u64, shapes: &[Shape]) -> Option<Vec<usize>> {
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

fn region_defaults() -> onnx_std::canonical::Canonicalization {
    onnx_std::canonical::Canonicalization {
        attributes: true,
        ..Default::default()
    }
}

impl DriftProvider {
    /// Whole-partition admission for a partition already at the current
    /// standard ONNX revision.
    fn admits_current_partition(&self, graph: &nxrt_ir::Graph) -> bool {
        let trace = std::env::var_os("NXRT_DRIFT_METAL_TIMING").is_some();
        if !whole_partition_enabled() {
            return false;
        }
        if !drift::graph::admits_source_on_backend(graph, || self.backend.supports_whole_graph()) {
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
            return entry.supports(shapes, dtypes);
        }
        if sample_logits::matches(node) {
            if self.backend.name != "metal" {
                return KernelMatch::unsupported("ML Drift SampleLogits requires Metal");
            }
            return if sample_logits::admit(shapes, dtypes) {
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
                KernelMatch::unsupported(
                    "SampleLogits requires single-row FP32 logits and [6] FP32 params",
                )
            };
        }
        if region::is_half_conv(node, opset) {
            if !self.backend.builder_api.supports_subgroup() {
                return KernelMatch::unsupported(
                    "ML Drift HalfConv requires subgroup Metal support",
                );
            }
            return if region::supports_half_conv(node, opset, shapes, dtypes) {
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
                KernelMatch::unsupported(
                    "ML Drift HalfConv requires rank-5 FP32 activation and word-aligned BF16/FP16 Conv3d weights",
                )
            };
        }
        if packed_matmul::parallel::matches(node) {
            if self.backend.name != "metal" {
                return KernelMatch::unsupported("ML Drift parallel PackedMatMul requires Metal");
            }
            return match packed_matmul::parallel::admit(node, shapes, dtypes) {
                Ok(()) => KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        node.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
                },
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        let gguf_projection = nxrt_ep_ops::gguf::specialize_packed_mul_mat(node);
        let packed_node = gguf_projection.as_ref().unwrap_or(node);
        if packed_matmul::matches_at(packed_node, opset) {
            if self.backend.name != "metal" {
                return KernelMatch::unsupported("ML Drift packed MatMul requires Metal");
            }
            return match packed_matmul::admit(packed_node, shapes, dtypes) {
                Ok(()) => contiguous_matmul(),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        let gguf_mlp = nxrt_ep_ops::gguf::specialize_packed_expert_mlp(node)
            .or_else(|| nxrt_ep_ops::gguf::specialize_packed_routed(node));
        let expert_node = gguf_mlp.as_ref().unwrap_or(node);
        if gguf_mlp.is_some() && shapes.first().is_none_or(|shape| shape.len() != 2) {
            return KernelMatch::unsupported(
                "pkg.gguf canonical expert projection requires rank-two activation",
            );
        }
        if packed_grouped::matches(expert_node) {
            if self.backend.name != "metal" {
                return KernelMatch::unsupported(
                    "ML Drift packed grouped projections require Metal",
                );
            }
            return match packed_grouped::admit(expert_node, shapes, dtypes) {
                Ok(()) => KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![TensorLayout::contiguous(); shapes.len()]),
                    output_layouts: vec![TensorLayout::contiguous()],
                },
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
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
        if sample_logits::matches(node) {
            return sample_logits::prepare(node, Arc::clone(&self.backend));
        }
        if region::is_half_conv(node, opset) {
            let backend = Arc::clone(&self.backend);
            let node = node.clone();
            let mapped: &'static [usize] = if backend.supports_mapped_run() {
                &[1]
            } else {
                &[]
            };
            return Ok(runtime_geometry::prepare_mapped(
                "HalfConv",
                mapped,
                move |shapes| region::compile_half_conv3d(&node, &backend, shapes),
            ));
        }
        if packed_matmul::parallel::matches(node) {
            return packed_matmul::parallel::prepare(node, Arc::clone(&self.backend));
        }
        let gguf_projection = nxrt_ep_ops::gguf::specialize_packed_mul_mat(node);
        let packed_node = gguf_projection.as_ref().unwrap_or(node);
        if packed_matmul::matches_at(packed_node, opset) {
            return packed_matmul::prepare(packed_node, Arc::clone(&self.backend));
        }
        let gguf_mlp = nxrt_ep_ops::gguf::specialize_packed_expert_mlp(node)
            .or_else(|| nxrt_ep_ops::gguf::specialize_packed_routed(node));
        let expert_node = gguf_mlp.as_ref().unwrap_or(node);
        if packed_grouped::matches(expert_node) {
            return packed_grouped::prepare(expert_node, Arc::clone(&self.backend));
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

// The factory can fail before the shared EP helper stores the host API.
unsafe fn factory_error(api_base: *const ort::OrtApiBase, error: &str) -> *mut ort::OrtStatus {
    // SAFETY: a non-null pointer to the API base and its returned table are
    // owned by the calling ORT host for the lifetime of the plugin.
    let create_status = unsafe {
        api_base
            .as_ref()
            .and_then(|base| base.GetApi)
            .and_then(|get| get(ort::ORT_API_VERSION).as_ref())
            .and_then(|api| api.CreateStatus)
    };
    let Some(create_status) = create_status else {
        return std::ptr::null_mut();
    };
    let message = std::ffi::CString::new(error.replace('\0', "")).expect("removed embedded NUL");
    // SAFETY: ORT copies the NUL-terminated diagnostic during the call.
    unsafe { create_status(ort::ORT_FAIL, message.as_ptr()) }
}

#[cfg(feature = "bundle-runtime")]
fn bundled_backend(
    dir: Option<&Path>,
    expected: Option<&[u8]>,
) -> std::result::Result<PathBuf, String> {
    // iOS signs each dynamic library as a separate application framework.
    #[cfg(target_os = "ios")]
    if expected == Some(b"metal") {
        return Ok(PathBuf::from(
            "@executable_path/Frameworks/NXRTMetal.framework/NXRTMetal",
        ));
    }
    // Native libraries mapped directly from an APK have no filesystem
    // sibling to canonicalize. Retain sibling lookup for extracted plugins.
    #[cfg(target_os = "android")]
    if dir.is_none() && expected == Some(b"opengl_es") {
        return Ok(PathBuf::from("libnxrt_drift_opengl_es.so"));
    }
    let dir = dir.ok_or_else(|| {
        format!("Cannot locate the Drift plugin. Register its absolute path or set {BACKEND_PATH}")
    })?;
    // Registration names are supplied by the host. Only fixed filenames may
    // reach the loader, even for malformed or non-UTF-8 registrations.
    let candidates = ["metal", "opencl", "opengl_es", "webgpu"];
    let mut paths = candidates
        .iter()
        .filter(|name| expected.is_none_or(|id| id == name.as_bytes()))
        .map(|name| dir.join(libloading::library_filename(format!("nxrt_drift_{name}"))))
        .filter(|path| path.is_file());
    match (paths.next(), paths.next()) {
        (Some(path), None) => Ok(path),
        (Some(_), Some(_)) => Err(format!(
            "Multiple Drift backends in {}. Register ml_drift:<backend> or set {BACKEND_PATH}",
            dir.display()
        )),
        _ => Err(format!(
            "Missing Drift backend {} beside the plugin in {}. Install the matching runtime or set {BACKEND_PATH}",
            expected.map(String::from_utf8_lossy).unwrap_or_default(),
            dir.display()
        )),
    }
}

fn selected_backend(
    registration: Option<&CStr>,
) -> std::result::Result<(PathBuf, Backend), String> {
    let expected = registration.and_then(|name| name.to_bytes().strip_prefix(b"ml_drift:"));
    let path = match std::env::var_os(BACKEND_PATH) {
        Some(path) => PathBuf::from(path),
        #[cfg(feature = "bundle-runtime")]
        None => bundled_backend(nxrt_ep_plugin::pin::plugin_directory().as_deref(), expected)?,
        #[cfg(not(feature = "bundle-runtime"))]
        None => return Err(format!("Set {BACKEND_PATH} or rebuild with bundle-runtime")),
    };
    let backend = matching_backend(&path, expected).map_err(|error| error.to_string())?;
    Ok((path, backend))
}

fn matching_backend(path: &Path, expected: Option<&[u8]>) -> Result<Backend> {
    let backend = Backend::load(path)?;
    if let Some(expected) = expected
        && expected != backend.name.as_bytes()
    {
        return Err(EpError::EpLoadFailed {
            path: path.to_path_buf(),
            reason: format!(
                "Requested ML Drift backend '{}' but {} provides '{}'; select the matching library",
                String::from_utf8_lossy(expected),
                path.display(),
                backend.name,
            ),
        });
    }
    Ok(backend)
}

/// Explicit in-process provider for Rust callers, including typed state programs.
/// As in the plugin factory, the port device denotes Host memory. The named
/// ML Drift backend owns graph compilation and synchronous accelerator execution.
///
/// # Safety
/// `path` must identify a trusted native library implementing the ML Drift v5
/// ABI, including synchronous completion on failure and serialized handle use.
pub unsafe fn open_provider(
    path: &Path,
    expected_backend: &str,
) -> Result<Box<dyn ExecutionProvider>> {
    let backend = matching_backend(path, Some(expected_backend.as_bytes()))?;
    Ok(Box::new(DriftProvider::with_native_compiler(backend)?))
}

#[cfg(feature = "fusion-ablation")]
/// Open a private test provider with the same policy for graph compilation and passes.
/// # Safety
/// The same trusted runtime and completion requirements as [`open_provider`] apply.
pub unsafe fn open_provider_with_ablation(
    path: &Path,
    expected_backend: &str,
    policy: nxrt_optimizer::ablation::Ablation,
) -> Result<Box<dyn ExecutionProvider>> {
    let mut backend = matching_backend(path, Some(expected_backend.as_bytes()))?;
    backend.primitive_api.ablation = policy.with_registry(crate::fusion::Rules::RULES);
    Ok(Box::new(DriftProvider::with_native_compiler(backend)?))
}

/// # Safety
/// The caller provides a live protobuf buffer of `length` bytes for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_plugin_retain_model_function(
    function: *const u8,
    length: usize,
    opset: u64,
) -> u8 {
    if opset != 1 || function.is_null() || length == 0 || length > 16 * 1024 {
        return 0;
    }
    // SAFETY: the configured host guarantees a live readable protobuf buffer.
    let declaration = unsafe { std::slice::from_raw_parts(function, length) };
    nxrt_ir::onnax::classify_verified_serialized_function(declaration)
}

/// Unified versioned nxrt extension discovery table layered on top of ORT's EP ABI.
///
/// # Safety
/// `out` must point to a writable [`nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1`]
/// whose leading `(struct_size, version)` header is initialized; when `error_buf`
/// is non-null, it must be writable for `error_capacity` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_extensions_v1(
    out: *mut nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1,
    error_buf: *mut c_char,
    error_capacity: usize,
) -> i32 {
    use nxrt_ep_api::abi::extensions::{
        CAP_RETAIN_MODEL_FUNCTION_V1, CAP_SHARED_TENSOR_ALLOCATOR_V1, NxrtEpExtensionsV1,
        respond_extensions_v1,
    };
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_RETAIN_MODEL_FUNCTION_V1 | CAP_SHARED_TENSOR_ALLOCATOR_V1,
        retain_model_function: Some(nxrt_plugin_retain_model_function),
        get_shared_tensor_allocator: Some(shared_tensor::nxrt_get_shared_tensor_allocator),
        ..NxrtEpExtensionsV1::default()
    };
    #[cfg(feature = "fusion-ablation")]
    let table = NxrtEpExtensionsV1 {
        capabilities: table.capabilities | nxrt_ep_api::abi::extensions::CAP_FUSION_DIAGNOSTICS_V1,
        fusion_diagnostics: Some(fusion::query),
        ..table
    };
    // SAFETY: forwarded directly from caller contract.
    unsafe { respond_extensions_v1(out, error_buf, error_capacity, table) }
}

const _: nxrt_ep_api::abi::extensions::QueryEpExtensionsV1 = nxrt_ep_query_extensions_v1;

/// # Safety
/// All arguments must satisfy the ORT plugin C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateEpFactories(
    registration: *const c_char,
    api_base: *const ort::OrtApiBase,
    _logger: *const ort::OrtLogger,
    factories: *mut *mut ort::OrtEpFactory,
    capacity: usize,
    count: *mut usize,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(|| {
        // SAFETY: count and api_base are supplied by the ABI caller.
        if !count.is_null() {
            unsafe { *count = 0 };
        }
        // SAFETY: the ABI caller supplies a null registration or a live C string.
        let registration = unsafe { registration.as_ref().map(|_| CStr::from_ptr(registration)) };
        let provider = selected_backend(registration).and_then(|(_, backend)| {
            DriftProvider::with_native_compiler(backend).map_err(|error| error.to_string())
        });
        match provider {
            // Diagnostic sessions need independent policy and counters. Keep
            // the backend library and host allocator alive across instances.
            #[cfg(feature = "fusion-ablation")]
            Ok(provider) => unsafe {
                nxrt_ep_plugin::factory::create_ep_factories_with_device_support(
                    api_base,
                    factories,
                    capacity,
                    count,
                    move || {
                        Box::new(DriftProvider {
                            backend: Arc::clone(&provider.backend),
                            graph_compiler: provider.graph_compiler.clone(),
                            host_backing: Arc::clone(&provider.host_backing),
                            row_host: Arc::clone(&provider.row_host),
                            diagnostic: None,
                        })
                    },
                    Vec::new(),
                    nxrt_ep_plugin::device::DeviceSupport::cpu_only(),
                )
            },
            #[cfg(not(feature = "fusion-ablation"))]
            Ok(provider) => unsafe {
                nxrt_ep_plugin::factory::create_ep_factories_for_shared_ep(
                    api_base,
                    factories,
                    capacity,
                    count,
                    "ml_drift",
                    Arc::new(std::sync::Mutex::new(Box::new(provider))),
                    Vec::new(),
                    nxrt_ep_plugin::device::DeviceSupport::cpu_only(),
                    std::ptr::null_mut(),
                )
            },
            // SAFETY: api_base belongs to the ABI caller.
            Err(error) => unsafe { factory_error(api_base, &error) },
        }
    });
    // SAFETY: api_base belongs to the ABI caller.
    result.unwrap_or_else(|_| unsafe { factory_error(api_base, "ML Drift factory panicked") })
}

/// # Safety
/// The factory must be a live pointer returned by CreateEpFactories.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReleaseEpFactory(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
    std::panic::catch_unwind(|| unsafe { nxrt_ep_plugin::factory::release_ep_factory(factory) })
        .unwrap_or_else(|_| {
            nxrt_ep_plugin::panic_to_fail_status("ML Drift factory release panicked")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId, ValueId};

    #[test]
    fn constant_admission_checks_payload_and_syntax_revision() {
        let mut node = Node::new(NodeId(0), "Constant", vec![], vec![ValueId(0)]);
        node.attributes
            .insert("value_int".into(), Attribute::Int(2));
        assert_eq!(constant_bytes(&node, 11), None);
        assert_eq!(constant_bytes(&node, 12), Some(8));
        node.attributes.clear();
        node.attributes.insert(
            "value".into(),
            Attribute::Tensor(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                vec![0; 4],
            )),
        );
        assert_eq!(constant_bytes(&node, 29), None);
    }

    #[cfg(feature = "bundle-runtime")]
    #[test]
    fn bundled_backend_selects_only_known_siblings() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = Some(tmp.path());
        let metal = tmp
            .path()
            .join(libloading::library_filename("nxrt_drift_metal"));
        let cl = tmp
            .path()
            .join(libloading::library_filename("nxrt_drift_opencl"));
        assert!(
            bundled_backend(dir, None)
                .unwrap_err()
                .contains(BACKEND_PATH)
        );
        std::fs::write(&metal, []).unwrap();
        assert_eq!(bundled_backend(dir, None).unwrap(), metal);
        assert!(bundled_backend(dir, Some(b"opencl")).is_err());
        assert!(bundled_backend(dir, Some(b"../metal")).is_err());
        std::fs::write(&cl, []).unwrap();
        assert!(bundled_backend(dir, None).unwrap_err().contains("Multiple"));
        assert_eq!(bundled_backend(dir, Some(b"opencl")).unwrap(), cl);
        assert_eq!(bundled_backend(dir, Some(b"metal")).unwrap(), metal);
    }

    #[test]
    fn fixed_channels_specialize_batch_and_spatial_axes_only() {
        use nxrt_ir::{Dim, SymbolId};
        let sym = Dim::Symbolic(SymbolId(0));
        for op in [
            "BatchNormalization",
            "GroupNormalization",
            "InstanceNormalization",
            "ConvTranspose",
        ] {
            let node = Node::new(NodeId(0), op, vec![], vec![]);
            let mut shapes = [vec![sym, Dim::Static(4), sym, Dim::Static(8)]];
            assert_eq!(
                admission_input_shape(&node, 29, &shapes),
                Some(vec![1, 4, 1, 8])
            );
            shapes[0][1] = sym;
            assert_eq!(admission_input_shape(&node, 29, &shapes), None);
        }
    }

    #[test]
    fn symbolic_channel_admission_requires_per_channel_affine() {
        use nxrt_ir::{Dim, SymbolId, ValueId, static_shape};
        let sym = |i| Dim::Symbolic(SymbolId(i));
        let input = vec![sym(0), sym(1), sym(2), sym(3)];
        for op in [
            "GroupNormalization",
            "InstanceNormalization",
            "BatchNormalization",
        ] {
            let mut node = Node::new(
                NodeId(0),
                op,
                vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
                vec![ValueId(3)],
            );
            let mut shapes = vec![input.clone(), static_shape([8]), static_shape([8])];
            if op == "GroupNormalization" {
                node.attributes
                    .insert("num_groups".into(), Attribute::Int(4));
                assert_eq!(admission_input_shape(&node, 20, &shapes), None);
                let accepts = |shape| {
                    region::Normalization::new(&node, 29, &[shape, vec![8], vec![8]]).is_some()
                };
                assert!(accepts(vec![2, 8, 5, 32]));
                assert!(!accepts(vec![2, 4, 5, 32]));
            }
            assert_eq!(
                admission_input_shape(&node, 29, &shapes),
                Some(vec![1, 8, 1, 1])
            );
            shapes[1] = vec![sym(1)];
            assert_eq!(admission_input_shape(&node, 29, &shapes), None);
        }
    }

    #[test]
    fn transposed_convolution_admits_symbolic_lengths_with_cropping() {
        use nxrt_ir::{Dim, SymbolId, ValueId, static_shape};
        let mut node = Node::new(
            NodeId(0),
            "ConvTranspose",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![7, 7]));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![2]));
        let dynamic = Dim::Symbolic(SymbolId(0));
        let shapes = [
            vec![dynamic, Dim::Static(1), dynamic],
            static_shape([1, 1, 8]),
        ];
        let probe = admission_input_shape(&node, 29, &shapes).unwrap();
        let admits = |shape| region::Deconvolution::new(&node, &[shape, vec![1, 1, 8]]).is_some();
        assert!(admits(probe));
        assert!(admits(vec![32, 1, 16]));
        assert!(!admits(vec![32, 1, 1]));
        assert!(!admits(vec![32, 2, 16]));
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![1, 2, 3, 4]));
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![2, 1]));
        let shape = vec![dynamic, Dim::Static(1), Dim::Static(8), dynamic];
        assert_eq!(
            admission_input_shape(&node, 29, &[shape]),
            Some(vec![1, 1, 8, 7])
        );
    }

    #[test]
    fn symbolic_gemm_uses_the_stored_weight_orientation() {
        use nxrt_ir::{Dim, SymbolId, static_shape};
        let mut n = Node::new(
            NodeId(0),
            "Gemm",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        let seq = Dim::Symbolic(SymbolId(0));
        let a = vec![Dim::Static(3), seq, Dim::Static(8)];
        let fits = |node: &Node, v, w: Shape, c: Shape| {
            region::GemmOptions::parse(node, v)
                .unwrap()
                .supports_shapes(&[&a, &w, &c], v)
        };
        assert!(fits(&n, 29, static_shape([8, 16]), static_shape([1, 16])));
        assert!(!fits(&n, 28, static_shape([8, 16]), static_shape([1, 16])));
        assert!(fits(&n, 29, static_shape([8, 16]), static_shape([2, 16])));
        assert!(!fits(&n, 29, static_shape([7, 16]), static_shape([1, 16])));
        n.attributes.insert("transB".into(), Attribute::Int(1));
        assert!(fits(
            &n,
            29,
            static_shape([16, 8]),
            vec![seq, Dim::Static(16)]
        ));
        assert!(!fits(&n, 29, static_shape([8, 16]), static_shape([1, 16])));
        n.attributes.insert("transA".into(), Attribute::Int(1));
        assert!(fits(
            &n,
            29,
            vec![Dim::Static(16), seq],
            static_shape([8, 16])
        ));
        assert!(!fits(&n, 29, static_shape([16, 8]), static_shape([7, 16])));
    }

    #[test]
    fn canonical_cast_round_mode_keeps_half_conversion_available() {
        use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
        for version in [25, 28, 29] {
            let mut g = nxrt_ir::Graph::new();
            g.set_opset_import("", version);
            let x = g.create_value(DataType::BFloat16, nxrt_ir::static_shape([7]));
            let y = g.create_value(DataType::Float32, nxrt_ir::static_shape([7]));
            g.set_inputs(vec![x]);
            g.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
            node.attributes.insert("to".into(), Attribute::Int(1));
            let id = g.insert_node(node);
            region_defaults().run(&mut g, &PassContext::new()).unwrap();
            assert_eq!(
                g.node(id).attr("round_mode").and_then(Attribute::as_str),
                Some("up")
            );
            assert_eq!(cast_target(g.node(id), version), Some(DataType::Float32));
            assert_eq!(cast_target(g.node(id), 23), None);
            g.node_mut(id)
                .attributes_mut()
                .insert("round_mode".into(), Attribute::String(b"invalid".to_vec()));
            assert_eq!(cast_target(g.node(id), version), None);
        }
    }

    #[test]
    fn region_defaults_resolve_version_without_padding_ports() {
        use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
        let mut g = nxrt_ir::Graph::new();
        g.set_opset_import("", 11);
        let x = g.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([2, 2]));
        g.add_input(x);
        let y = g.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([2, 2]));
        g.add_output(y);
        let id = g.insert_node(Node::new(
            NodeId(0),
            "Gemm",
            vec![Some(x), Some(x)],
            vec![y],
        ));
        let mut candidate = g.clone();
        region_defaults()
            .run(&mut candidate, &PassContext::new())
            .unwrap();
        assert_eq!(candidate.opset_import(""), Some(11));
        assert_eq!(candidate.node(id).inputs().len(), 2);
        assert!(matches!(
            candidate.node(id).attr("alpha"),
            Some(Attribute::Float(1.))
        ));
        assert!(g.node(id).attributes.is_empty());
    }

    #[test]
    fn drift_specialized_gguf_gate_rejects_non_fp32_half_matmul_activation_or_output() {
        let make_half = |output_dtype: Option<DataType>| {
            let mut node = Node::new(
                NodeId(0),
                nxrt_ir::packed_matmul::HALF_OP,
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(2)],
            );
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            node.version = Some(1);
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![16, 16]));
            node.attributes.insert(
                "weight_dtype".into(),
                Attribute::Int(i64::from(DataType::Float16.to_onnx())),
            );
            if let Some(out) = output_dtype {
                node.attributes.insert(
                    "output_dtype".into(),
                    Attribute::Int(i64::from(out.to_onnx())),
                );
            }
            node
        };

        // FP32 activation + FP32 output (omitted or explicit) -> accepted on Metal only.
        let fp32_default = make_half(None);
        assert!(accepts_specialized_gguf(
            true,
            &fp32_default,
            &[DataType::Float32, DataType::Float16]
        ));
        assert!(!accepts_specialized_gguf(
            false,
            &fp32_default,
            &[DataType::Float32, DataType::Float16]
        ));

        // Non-FP32 activation dtype -> rejected so portable ONNX lowering runs.
        assert!(!accepts_specialized_gguf(
            true,
            &fp32_default,
            &[DataType::Float16, DataType::Float16]
        ));
        assert!(!accepts_specialized_gguf(
            true,
            &fp32_default,
            &[DataType::BFloat16, DataType::Float16]
        ));

        // Non-FP32 output dtype -> rejected even when activation is FP32.
        let fp16_out = make_half(Some(DataType::Float16));
        assert!(!accepts_specialized_gguf(
            true,
            &fp16_out,
            &[DataType::Float32, DataType::Float16]
        ));
        let bf16_out = make_half(Some(DataType::BFloat16));
        assert!(!accepts_specialized_gguf(
            true,
            &bf16_out,
            &[DataType::Float32, DataType::Float16]
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a built Drift Metal backend and a Metal device"]
    fn mapped_input_rebinds_after_its_file_owner_drops() {
        use nxrt_ir::WeightRef;
        use nxrt_loader::WeightStore;

        let path = PathBuf::from(std::env::var_os(BACKEND_PATH).expect("select the Metal backend"));
        let backend = Arc::new(Backend::load(&path).unwrap());
        assert!(backend.supports_mapped_run());
        let words = 16_384;
        let bytes = words * size_of::<u32>();
        let mut error = [0; 1024];
        let handle = region::builder::copy_words(&backend.builder_api, words as i32).unwrap();
        let graph = DeviceGraph { backend, handle };
        let directory = tempfile::tempdir().unwrap();
        let mut output = vec![0_u32; words];
        let ordinary = vec![0x1234_abcd_u32; words];
        for fill in [7_u8, 129] {
            let file = directory.path().join(format!("weights-{fill}.bin"));
            let offset = 32;
            std::fs::write(&file, vec![fill; 2 * bytes]).unwrap();
            let mut store = WeightStore::new();
            store.map_external(&file).unwrap();
            let weight = WeightRef::External {
                path: file,
                offset,
                length: bytes,
                dtype: DataType::Uint8,
                dims: vec![bytes],
            };
            let (id, _, _) = store.external_mmap_provenance(&weight).unwrap();
            let backing = store.mmap_full_bytes(id).unwrap();
            let mapping = InputMapping {
                input_index: 0,
                base: backing.as_ptr().cast(),
                bytes: backing.len(),
            };
            let input = [backing[offset..offset + bytes].as_ptr().cast()];
            let destination = [output.as_mut_ptr().cast()];
            // SAFETY: the live file map and output cover the complete compiled port.
            let status = unsafe {
                graph
                    .handle
                    .run_mapped(&input, &destination, &mapping, &mut error)
            };
            assert_eq!(status, 0, "{}", diagnostic("bind mapped input", &error));
            assert!(
                output
                    .iter()
                    .all(|&word| word == u32::from_ne_bytes([fill; 4]))
            );
            drop(store);

            // SAFETY: these ordinary buffers cover the compiled ports. The
            // previously borrowed file range has already been unmapped.
            let status = unsafe {
                graph
                    .handle
                    .run(&[ordinary.as_ptr().cast()], &destination, &mut error)
            };
            assert_eq!(status, 0, "{}", diagnostic("rebind ordinary input", &error));
            assert_eq!(output, ordinary);
        }
    }

    #[test]
    fn trilu_admission_checks_dtypes_and_word_capacity() {
        let trilu = Trilu {
            upper: true,
            has_diagonal: true,
        };
        assert!(trilu.accepts_dtypes(&[DataType::Float16, DataType::Int64]));
        assert!(!trilu.accepts_dtypes(&[DataType::Float16, DataType::Float32]));
        assert_eq!(
            trilu.storage_bytes([2, 3, 5], DataType::Int64),
            cfg!(target_endian = "little").then_some(240)
        );
        assert!(trilu.storage_bytes([1, 3, 3], DataType::String).is_none());
        assert!(trilu.storage_bytes([1, 3, 3], DataType::Int4).is_none());
        assert!(
            trilu
                .storage_bytes([1, 3, 3], DataType::Float8E8M0)
                .is_none()
        );
        assert_eq!(trilu.storage_bytes([1, 0, 3], DataType::Float32), Some(0));
        assert_eq!(trilu.geometry(&[vec![0, 5], vec![]]), Some([0, 0, 0]));
        assert!(trilu.geometry(&[vec![0], vec![]]).is_none());
        let mut bytes = [0_u8; 8];
        let pointer = bytes.as_mut_ptr();
        let error = validate_disjoint_buffers("Trilu", pointer, 8, pointer, 8)
            .unwrap_err()
            .to_string();
        assert!(error.contains("Trilu") && error.contains("separate valid buffers"));
        assert!(
            trilu
                .storage_bytes([1, i32::MAX - 3, 1], DataType::Int64)
                .is_none()
        );
    }

    #[test]
    fn numeric_cast_rejects_overlapping_or_overflowing_buffers() {
        let mut bytes = [0_u8; 16];
        let start = bytes.as_mut_ptr();
        assert!(validate_disjoint_buffers("Cast", start, 8, start.wrapping_add(8), 8).is_ok());
        let error = validate_disjoint_buffers("Cast", start, 8, start.wrapping_add(6), 4)
            .unwrap_err()
            .to_string();
        assert!(error.contains("buffers overlap") && error.contains("separate valid buffers"));
        assert!(
            validate_disjoint_buffers("Cast", usize::MAX as *const u8, 2, start, 1)
                .unwrap_err()
                .to_string()
                .contains("overflow")
        );
    }

    #[test]
    fn checked_shape_rejects_broadcast_empty_and_unrepresentable_channels() {
        assert_eq!(drift_shape(&[vec![1, 5], vec![1, 5]]), Some(vec![1, 5]));
        assert_eq!(drift_shape(&[vec![], vec![]]), Some(vec![]));
        assert_eq!(drift_shape(&[vec![2, 5], vec![1, 5]]), None);
        assert_eq!(drift_shape(&[vec![0, 5], vec![0, 5]]), None);
        let oversized = vec![i32::MAX as usize];
        assert_eq!(drift_shape(&[oversized.clone(), oversized]), None);
    }

    #[test]
    fn matmul_admits_matching_batches_or_shared_right_matrices() {
        let shape = matmul_shape(&[vec![2, 5, 3], vec![3, 7]]).unwrap();
        assert_eq!(shape.output, [2, 5, 7]);
        assert_eq!(shape.right_batch, 1);
        let shape = matmul_shape(&[vec![1, 2, 5, 3], vec![1, 2, 3, 7]]).unwrap();
        assert_eq!(shape.output, [1, 2, 5, 7]);
        assert_eq!(shape.right_batch, 2);
        assert!(matmul_shape(&[vec![2, 5, 3], vec![3, 3, 7]]).is_none());
        assert!(matmul_shape(&[vec![2, 5, 3], vec![2, 4, 7]]).is_none());
    }

    #[test]
    fn lowering_requires_the_matching_standard_schema() {
        let mut node = Node::new(
            NodeId(0),
            "Add",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        assert_eq!(opcode(&node, 7).and_then(Lowering::code), Some(0));
        assert!(opcode(&node, 6).is_none());
        node.set_domain("private");
        assert!(opcode(&node, 18).is_none());
        node.set_domain("");
        node.op_type = "Mul".into();
        assert_eq!(opcode(&node, 18).and_then(Lowering::code), Some(1));
        node.attributes
            .insert("legacy_axis".into(), Attribute::Int(0));
        assert!(opcode(&node, 18).is_none());
    }
}
