//! CUDA implementation of `com.microsoft::GroupQueryAttention`.
//!
//! BSH query/key/value inputs are prepared into descriptor-selected KV buffers
//! with NVRTC kernels, including cache append and optional RoPE. Multi-token
//! prefill then uses the shared tiled online-softmax flash kernel when its
//! measured shape gate wins; decode and unsupported/slower shapes retain the
//! existing attention baseline. Declared present shapes remain BNSH-compatible
//! while the native backend may physically store converted paths as BSNH.

use std::alloc::Layout;
use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use cudarc::driver::sys::CUdeviceptr;
use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{
    DevicePtrMut, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceLayout, WorkspaceLifetime, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};

use crate::error::driver_err;
use crate::kernels::kv_stride::{KvCachePath, KvCacheStrides};
use crate::runtime::{CudaRuntime, cuptr};

use super::attention::{
    AttentionDtype, BlasSoftmaxScratch, blas_softmax_scratch_layout, run_attention_blas_softmax,
};
use super::flash_attention;
use super::gqa_decode;
use super::gqa_decode_bf16;
use super::gqa_decode_fp16;

const PREP_SRC: &str = concat!(
    include_str!("exp_cr.cuh"),
    include_str!("group_query_attention/prep.cuh")
);

const PREP_HALF_SRC: &str = include_str!("group_query_attention/prep_half.cuh");

const PREP_MODULE: &str = "group_query_attention_prep_v4";
const PREP_HALF_MODULE: &str = "group_query_attention_prep_half_v4";
const BLOCK: u32 = 256;
/// Device-pointer alignment for the governed GQA session-persistent composite
/// workspace and every sub-buffer carved from it (packed Q/K/V staging,
/// BSH↔BNSH transpose scratch, and the f32 reference score matrix, #736).
const GQA_SCORES_ALIGN: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GqaAttentionRoute {
    Fused,
    DecodeF32,
    DecodeF16,
    DecodeBf16,
    ReferenceF32,
    BlasSoftmax,
}

fn gqa_attention_route(
    selected_backend: GroupQueryAttentionBackend,
    dtype: DataType,
    q_seq: usize,
    head_dim: usize,
) -> GqaAttentionRoute {
    if selected_backend == GroupQueryAttentionBackend::Fused {
        GqaAttentionRoute::Fused
    } else if dtype == DataType::Float32 && gqa_decode::supported(q_seq, head_dim) {
        GqaAttentionRoute::DecodeF32
    } else if dtype == DataType::Float16 && gqa_decode_fp16::supported(q_seq, head_dim) {
        GqaAttentionRoute::DecodeF16
    } else if dtype == DataType::BFloat16 && gqa_decode_bf16::supported(q_seq, head_dim) {
        GqaAttentionRoute::DecodeBf16
    } else if dtype == DataType::Float32 {
        GqaAttentionRoute::ReferenceF32
    } else {
        GqaAttentionRoute::BlasSoftmax
    }
}

fn gqa_selected_backend(
    backend: GroupQueryAttentionBackend,
    compute_major: u32,
    dtype: DataType,
    q_seq: usize,
    valid_sequence_length: usize,
    head_size: usize,
) -> GroupQueryAttentionBackend {
    let fused_supported = flash_attention::supported(q_seq, head_size);
    let measured_fused_win = valid_sequence_length <= 128
        || (dtype == DataType::Float16
            && head_size.is_multiple_of(16)
            && valid_sequence_length <= 512
            && compute_major >= 7);
    if fused_supported
        && (backend == GroupQueryAttentionBackend::Fused
            || (backend == GroupQueryAttentionBackend::Auto && measured_fused_win))
    {
        GroupQueryAttentionBackend::Fused
    } else {
        GroupQueryAttentionBackend::NoFlashPrefill
    }
}

#[derive(Clone, Copy, Debug)]
enum GqaAttentionScratch {
    None,
    Reference { stride: usize },
    BlasSoftmax { layout: WorkspaceLayout<2> },
    Decode { layout: WorkspaceLayout<1> },
}

/// Plan every route reachable with this input-derived length bound. For fixed
/// geometry the Auto fused gate is monotonic in valid length: if the upper
/// bound is fused, shorter valid rows are fused too. Otherwise reserve the
/// fallback's complete scratch. Decode remains free of matrix/BLAS scratch.
#[allow(clippy::too_many_arguments)]
fn gqa_attention_scratch(
    backend: GroupQueryAttentionBackend,
    compute_major: u32,
    dtype: DataType,
    batch: usize,
    heads: usize,
    q_seq: usize,
    head_dim: usize,
    logical_capacity: usize,
    head_sink: bool,
) -> Result<GqaAttentionScratch> {
    let selected = if head_sink {
        GroupQueryAttentionBackend::NoFlashPrefill
    } else {
        gqa_selected_backend(
            backend,
            compute_major,
            dtype,
            q_seq,
            logical_capacity,
            head_dim,
        )
    };
    Ok(
        match gqa_attention_route(selected, dtype, q_seq, head_dim) {
            GqaAttentionRoute::ReferenceF32 => GqaAttentionScratch::Reference {
                stride: logical_capacity,
            },
            GqaAttentionRoute::DecodeF32
            | GqaAttentionRoute::DecodeF16
            | GqaAttentionRoute::DecodeBf16 => GqaAttentionScratch::Decode {
                layout: gqa_decode::scratch_layout(batch, heads, q_seq, head_dim)?,
            },
            GqaAttentionRoute::BlasSoftmax => {
                let dtype = AttentionDtype::from_onnx(dtype).map_err(|_| {
                EpError::KernelFailed(format!("cuda_ep GroupQueryAttention: cannot plan attention scratch for unsupported dtype {dtype:?}; use Float32, Float16 or BFloat16"))
            })?;
                GqaAttentionScratch::BlasSoftmax {
                    layout: blas_softmax_scratch_layout(
                        dtype,
                        batch,
                        heads,
                        q_seq,
                        logical_capacity,
                    )?,
                }
            }
            _ => GqaAttentionScratch::None,
        },
    )
}

/// Device and host metadata validation both require effective past length to
/// fit the input past cache. Consequently every valid row has at most this
/// many scores, regardless of padding in the external present-cache outputs.
fn gqa_score_stride(past_capacity: usize, current_key_length: usize) -> Result<usize> {
    past_capacity.checked_add(current_key_length).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "cuda_ep GroupQueryAttention: past cache capacity {past_capacity} plus current key length {current_key_length} overflows the score workspace bound; reduce the cache extent or key sequence"
        ))
    })
}

/// Byte size of the governed GQA reference score buffer for one concrete
/// geometry. Prepare-only planning (`Kernel::workspace_requirement`) and
/// execution (the reference branch of `run`) both size the reservation through
/// this identical helper so the reserved and consumed byte counts cannot drift.
/// The buffer holds `batch·num_heads·q_seq·score_stride` f32 scores, matching the
/// reference kernel's `score_count · sizeof(f32)` indexing (a degenerate
/// geometry still reserves one element, as the kernel's `score_count.max(1)`
/// did).
fn gqa_reference_scores_bytes(
    batch: usize,
    num_heads: usize,
    q_seq: usize,
    score_stride: usize,
) -> Result<usize> {
    let rows = batch
        .checked_mul(num_heads)
        .and_then(|value| value.checked_mul(q_seq))
        .ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: attention row count overflow".into(),
            )
        })?;
    let elements = rows.checked_mul(score_stride).ok_or_else(|| {
        EpError::KernelFailed("cuda_ep GroupQueryAttention: score scratch size overflow".into())
    })?;
    elements
        .max(1)
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: score scratch byte count overflow".into(),
            )
        })
}

/// Round `bytes` up to the next multiple of `align` (a power of two), erroring
/// on overflow rather than wrapping. Used to place each governed workspace
/// sub-buffer on a `GQA_SCORES_ALIGN`-aligned device offset.
fn gqa_align_up(bytes: usize, align: usize) -> Result<usize> {
    debug_assert!(align.is_power_of_two());
    bytes
        .checked_add(align - 1)
        .map(|value| value & !(align - 1))
        .ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: workspace offset alignment overflow".into(),
            )
        })
}

/// Byte size of one packed-QKV projection-staging buffer
/// (`batch·seq·hidden·element_size`). The unfused prep path splits an
/// interleaved `[B, S, (H + 2·Hkv)·D]` query tensor into these Q/K/V scratch
/// buffers before the BSH->BNSH transpose and cache append. Prepare-only
/// planning (`Kernel::workspace_requirement`) and execution (the split branch of
/// `run`) size the reservation through this identical helper so the reserved and
/// consumed byte counts cannot drift.
fn gqa_packed_staging_bytes(
    batch: usize,
    seq: usize,
    hidden: usize,
    element_size: usize,
) -> Result<usize> {
    batch
        .checked_mul(seq)
        .and_then(|value| value.checked_mul(hidden))
        .and_then(|value| value.checked_mul(element_size))
        .ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: packed QKV staging byte count overflow".into(),
            )
        })
}

/// Byte layout of the governed GQA session-persistent composite workspace. The
/// packed Q/K/V projection-staging buffers come first, followed by route-required
/// Q/output BNSH scratch and complete attention scratch, then hidden KV outputs
/// and the sequence metadata group.
/// Attention uses the input-derived logical bound; hidden KV uses the actual
/// visible sibling capacity, or that logical bound when both are omitted. Packed `Sq==1` overlays its Q
/// staging and Q-BNSH roles because fused extraction and unfused splitting are
/// mutually exclusive. Any region a route does not populate is zero-length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GqaWorkspaceLayout {
    packed_q_offset: usize,
    packed_q_bytes: usize,
    packed_k_offset: usize,
    packed_k_bytes: usize,
    packed_v_offset: usize,
    packed_v_bytes: usize,
    q_bnsh_offset: usize,
    q_bnsh_bytes: usize,
    out_bnsh_offset: usize,
    out_bnsh_bytes: usize,
    scores_offset: usize,
    scores_bytes: usize,
    blas_softmax_offset: usize,
    blas_softmax_bytes: usize,
    decode_offset: usize,
    decode_bytes: usize,
    present_k_offset: usize,
    present_k_bytes: usize,
    present_v_offset: usize,
    present_v_bytes: usize,
    total_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GqaTransposeScratch {
    query: bool,
    output: bool,
}

/// Identify which BSH↔BNSH staging buffers a route actually populates.
///
/// For `Sq == 1`, BSH and BNSH have identical indexing. An unpacked query with
/// no RoPE can therefore be read directly by attention, while packed input
/// still needs extraction and RoPE still needs a writable transformed copy.
/// The output transpose is always unnecessary for `Sq == 1`.
fn gqa_transpose_scratch(packed_qkv: bool, do_rotary: bool, q_seq: usize) -> GqaTransposeScratch {
    GqaTransposeScratch {
        query: q_seq != 1 || packed_qkv || do_rotary,
        output: q_seq > 1,
    }
}

/// Compute the composite workspace layout for one concrete GQA geometry.
///
/// `want_staging` is true exactly when the dispatch splits a packed QKV tensor
/// (both key/value inputs absent); `attention_scratch` describes the complete
/// reference or general-half fallback bound. For a packed tensor
/// the key/value sequence length equals the query length, so the K/V staging
/// buffers are sized on `q_seq` and `k_hidden = kv_num_heads·head_dim`.
///
/// These governed classes are folded into one session-persistent requirement
/// because the executor reserves one slot per lifetime class and hands the
/// kernel one view. Reference prefill needs Q, output, scores, and (for packed
/// input) split staging live in the same dispatch, so non-exclusive regions
/// occupy disjoint ranges.
#[allow(clippy::too_many_arguments)]
fn gqa_workspace_layout(
    batch: usize,
    num_heads: usize,
    q_seq: usize,
    q_hidden: usize,
    k_hidden: usize,
    element_size: usize,
    want_staging: bool,
    want_q_bnsh: bool,
    want_out_bnsh: bool,
    attention_scratch: GqaAttentionScratch,
) -> Result<GqaWorkspaceLayout> {
    let mut layout = GqaWorkspaceLayout::default();
    let mut offset = 0usize;
    if want_staging {
        let q_bytes = gqa_packed_staging_bytes(batch, q_seq, q_hidden, element_size)?;
        let kv_bytes = gqa_packed_staging_bytes(batch, q_seq, k_hidden, element_size)?;
        layout.packed_q_offset = offset;
        layout.packed_q_bytes = q_bytes;
        offset = offset
            .checked_add(gqa_align_up(q_bytes, GQA_SCORES_ALIGN)?)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: workspace layout overflow".into(),
                )
            })?;
        layout.packed_k_offset = offset;
        layout.packed_k_bytes = kv_bytes;
        offset = offset
            .checked_add(gqa_align_up(kv_bytes, GQA_SCORES_ALIGN)?)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: workspace layout overflow".into(),
                )
            })?;
        layout.packed_v_offset = offset;
        layout.packed_v_bytes = kv_bytes;
        offset = offset
            .checked_add(gqa_align_up(kv_bytes, GQA_SCORES_ALIGN)?)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: workspace layout overflow".into(),
                )
            })?;
    }
    if want_q_bnsh {
        let q_bytes = gqa_packed_staging_bytes(batch, q_seq, q_hidden, element_size)?;
        if want_staging && q_seq == 1 {
            // Packed single-token routes are mutually exclusive:
            // - fused prep extracts Q directly into q_bnsh and does not split;
            // - unfused prep splits Q into packed_q, whose Sq==1 layout is
            //   already BNSH and can be consumed/rotated in place.
            // Overlay the two roles so planning reserves their peak, not their
            // impossible sum.
            layout.q_bnsh_offset = layout.packed_q_offset;
            layout.q_bnsh_bytes = q_bytes;
        } else {
            layout.q_bnsh_offset = offset;
            layout.q_bnsh_bytes = q_bytes;
            offset = offset
                .checked_add(gqa_align_up(q_bytes, GQA_SCORES_ALIGN)?)
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: workspace layout overflow".into(),
                    )
                })?;
        }
    }
    if want_out_bnsh {
        let out_bytes = gqa_packed_staging_bytes(batch, q_seq, q_hidden, element_size)?;
        layout.out_bnsh_offset = offset;
        layout.out_bnsh_bytes = out_bytes;
        offset = offset
            .checked_add(gqa_align_up(out_bytes, GQA_SCORES_ALIGN)?)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: workspace layout overflow".into(),
                )
            })?;
    }
    // The score matrix is last and left unpadded: `offset` is already a multiple
    // of `GQA_SCORES_ALIGN` (a sum of aligned staging regions, or zero), so the
    // scores buffer starts aligned and the composite total equals exactly the
    // reference score bytes when no staging is present.
    if let GqaAttentionScratch::Reference { stride } = attention_scratch {
        let scores_bytes = gqa_reference_scores_bytes(batch, num_heads, q_seq, stride)?;
        layout.scores_offset = offset;
        layout.scores_bytes = scores_bytes;
        offset = offset.checked_add(scores_bytes).ok_or_else(|| {
            EpError::KernelFailed("cuda_ep GroupQueryAttention: workspace layout overflow".into())
        })?;
    }
    if let GqaAttentionScratch::BlasSoftmax {
        layout: blas_softmax,
    } = attention_scratch
    {
        offset = gqa_align_up(offset, blas_softmax.alignment())?;
        layout.blas_softmax_offset = offset;
        layout.blas_softmax_bytes = blas_softmax.bytes();
        offset = offset.checked_add(blas_softmax.bytes()).ok_or_else(|| {
            EpError::KernelFailed("cuda_ep GroupQueryAttention: cuBLASLt/softmax composite workspace size overflow; reduce the prepared geometry".into())
        })?;
    }
    if let GqaAttentionScratch::Decode { layout: decode } = attention_scratch {
        offset = gqa_align_up(offset, GQA_SCORES_ALIGN)?;
        layout.decode_offset = offset;
        layout.decode_bytes = decode.bytes();
        offset = offset.checked_add(decode.bytes()).ok_or_else(|| EpError::KernelFailed(
            "cuda_ep GroupQueryAttention: split-K composite size overflow; reduce the decode geometry".into()
        ))?;
    }
    layout.total_bytes = offset;
    Ok(layout)
}

/// Both cache destinations share one physical stride, even when one output is
/// omitted. Size the hidden sibling from the actual visible output capacity.
#[derive(Debug)]
struct GqaPresentScratch {
    capacity: usize,
    key_bytes: usize,
    value_bytes: usize,
}

fn gqa_present_scratch(
    outputs: &[OutputMetadata<'_>],
    dtype: DataType,
    batch: usize,
    kv_heads: usize,
    dim: usize,
    logical_capacity: usize,
) -> Result<GqaPresentScratch> {
    let absent = |index| {
        outputs
            .get(index)
            .is_none_or(|output| matches!(output, OutputMetadata::Absent))
    };
    let needs_hidden = absent(1) || absent(2);
    let mut capacity = None;
    for (index, name) in [(1, "present_key"), (2, "present_value")] {
        match outputs.get(index) {
            None | Some(OutputMetadata::Absent) => {}
            Some(OutputMetadata::Unresolved { .. }) if needs_hidden => {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: {name} output capacity is unresolved; resolve its shape or bind an exact output extent before workspace preparation"
                )));
            }
            Some(OutputMetadata::Unresolved { .. }) => {}
            Some(OutputMetadata::Tensor {
                dtype: output_dtype,
                shape,
            }) => {
                if *output_dtype != dtype
                    || shape.len() != 4
                    || shape[0] != batch
                    || shape[1] != kv_heads
                    || shape[3] != dim
                {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep GroupQueryAttention: {name} must be {dtype:?} BNSH [{batch}, {kv_heads}, capacity, {dim}], got {output_dtype:?} {shape:?}"
                    )));
                }
                if capacity.is_some_and(|capacity| capacity != shape[2]) {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep GroupQueryAttention: present_key and present_value must share one cache capacity, got {capacity:?} and {}; bind matching physical output extents",
                        shape[2]
                    )));
                }
                capacity = Some(shape[2]);
            }
        }
    }
    let capacity = capacity.unwrap_or(logical_capacity);
    let bytes = if needs_hidden {
        gqa_packed_staging_bytes(
            batch,
            capacity,
            kv_heads.checked_mul(dim).ok_or_else(|| {
                EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: KV hidden width overflow; reduce the cache geometry"
                    .into(),
            )
            })?,
            dtype.byte_size(),
        )?
    } else {
        0
    };
    Ok(GqaPresentScratch {
        capacity,
        key_bytes: if absent(1) { bytes } else { 0 },
        value_bytes: if absent(2) { bytes } else { 0 },
    })
}

impl GqaWorkspaceLayout {
    fn with_present_scratch(mut self, scratch: &GqaPresentScratch) -> Result<Self> {
        for (offset, bytes) in [
            (&mut self.present_k_offset, scratch.key_bytes),
            (&mut self.present_v_offset, scratch.value_bytes),
        ] {
            if bytes == 0 {
                continue;
            }
            *offset = gqa_align_up(self.total_bytes, GQA_SCORES_ALIGN)?;
            self.total_bytes = offset.checked_add(bytes).ok_or_else(|| EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: hidden KV workspace overflow; reduce the prepared cache geometry".into()
            ))?;
        }
        self.present_k_bytes = scratch.key_bytes;
        self.present_v_bytes = scratch.value_bytes;
        Ok(self)
    }

    fn checked_layout(self) -> Result<Layout> {
        Layout::from_size_align(self.total_bytes, GQA_SCORES_ALIGN).map_err(|_| EpError::KernelFailed(
            "cuda_ep GroupQueryAttention: complete workspace exceeds addressable capacity; reduce the prepared geometry".into()
        ))
    }

    fn with_metadata(mut self, batch: usize) -> Result<Self> {
        let bytes = gqa_metadata_layout(batch)?.bytes().max(1);
        self.total_bytes = gqa_align_up(self.total_bytes, GQA_SCORES_ALIGN)?
            .checked_add(bytes).ok_or_else(|| EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: metadata composite size overflow; reduce the batch size or prepared geometry".into()
            ))?;
        self.checked_layout()?;
        Ok(self)
    }

    fn bind(self, prepared: Option<WorkspaceView>) -> Result<WorkspaceView> {
        let range = self.checked_layout()?;
        let [view] = WorkspaceLayout::new([range])?.bind(prepared).map_err(|error| EpError::KernelFailed(format!(
            "cuda_ep GroupQueryAttention: cannot bind complete prepared workspace: {error}; call workspace_requirement with the actual output geometry and execute_in_context"
        )))?;
        Ok(view)
    }
}

/// Carve a `CUdeviceptr` for the `[offset, offset + bytes)` sub-range of an
/// executor-prepared composite workspace. A view that cannot cover the range is
/// a deterministic error (the governed-slot shortfall contract, #736) rather
/// than a silent under-allocation.
fn gqa_carve(view: WorkspaceView, offset: usize, bytes: usize, what: &str) -> Result<CUdeviceptr> {
    let end = offset.checked_add(bytes).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "cuda_ep GroupQueryAttention: workspace sub-range overflow carving {what}"
        ))
    })?;
    if end > view.bytes() {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep GroupQueryAttention: prepared workspace {} bytes is smaller than the {end} \
             bytes required to carve {what}",
            view.bytes()
        )));
    }
    let range = Layout::from_size_align(end, GQA_SCORES_ALIGN).map_err(|_| {
        EpError::KernelFailed(format!("cuda_ep GroupQueryAttention: workspace range for {what} exceeds addressable capacity; reduce the prepared geometry"))
    })?;
    if !offset.is_multiple_of(GQA_SCORES_ALIGN) {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep GroupQueryAttention: workspace offset {offset} for {what} is not aligned to {GQA_SCORES_ALIGN}; reprepare the composite layout"
        )));
    }
    let [checked] = WorkspaceLayout::new([range])?
        .bind(Some(view))
        .map_err(|error| {
            EpError::KernelFailed(format!(
                "cuda_ep GroupQueryAttention: cannot carve {what}: {error}"
            ))
        })?;
    // The common binder proved the complete range is aligned and addressable.
    let base = checked.ptr().0.cast::<u8>();
    Ok(cuptr(base.wrapping_add(offset).cast_const().cast()))
}

fn bind_gqa_blas_softmax_scratch(
    scratch: GqaAttentionScratch,
    composite: &GqaWorkspaceLayout,
    prepared: Option<WorkspaceView>,
) -> Result<BlasSoftmaxScratch> {
    let GqaAttentionScratch::BlasSoftmax { layout } = scratch else {
        return Err(EpError::KernelFailed("cuda_ep GroupQueryAttention: cuBLASLt/softmax dispatch exceeds its planned attention scratch; reprepare this input geometry".into()));
    };
    let view = prepared.ok_or_else(|| EpError::KernelFailed(
        "cuda_ep GroupQueryAttention: general half/bf16 attention requires executor-prepared scores/cuBLASLt workspace; call workspace_requirement and execute_in_context".into()
    ))?;
    let pointer = gqa_carve(
        view,
        composite.blas_softmax_offset,
        composite.blas_softmax_bytes,
        "cuBLASLt/softmax scratch",
    )?;
    BlasSoftmaxScratch::bind(
        &layout,
        Some(WorkspaceView::new(
            DevicePtrMut(pointer as *mut c_void),
            composite.blas_softmax_bytes,
        )),
    )
}

/// Bit flags a captured GQA prep kernel `atomicOr`s into the runtime's latching
/// capture-error word when a decode-metadata invariant is violated during graph
/// replay. Exposed so hosts (and tests) can identify which bound was breached.
pub const GQA_CAPTURE_ERROR_TOTAL_OVERFLOW: u32 = 1;
pub const GQA_CAPTURE_ERROR_PAST_NEGATIVE: u32 = 2;
pub const GQA_CAPTURE_ERROR_QUERY_NEGATIVE: u32 = 4;
pub const GQA_CAPTURE_ERROR_PAST_CAPACITY: u32 = 8;
pub const GQA_CAPTURE_ERROR_PRESENT_CAPACITY: u32 = 16;
pub const GQA_CAPTURE_ERROR_POSITION: u32 = 32;

pub struct GroupQueryAttentionFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for GroupQueryAttentionFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let required_heads = |name: &str| -> Result<usize> {
            let value = node.attr(name).and_then(|a| a.as_int()).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: missing required `{name}` attribute"
                ))
            })?;
            usize::try_from(value)
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "cuda_ep GroupQueryAttention: `{name}` must be > 0"
                    ))
                })
        };
        let num_heads = required_heads("num_heads")?;
        let kv_num_heads = required_heads("kv_num_heads")?;
        if !num_heads.is_multiple_of(kv_num_heads) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep GroupQueryAttention: num_heads {num_heads} must be a multiple of kv_num_heads {kv_num_heads}"
            )));
        }
        for name in ["k_quant_type", "v_quant_type"] {
            if let Some(value) = node.attr(name)
                && value.as_str() != Some("NONE")
            {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: `{name}` other than NONE is not supported"
                )));
            }
        }
        for (name, message) in [
            ("kv_cache_bit_width", "quantized KV cache"),
            ("qk_output", "qk_output"),
            ("smooth_softmax", "smooth_softmax"),
        ] {
            if node.attr(name).and_then(|a| a.as_int()).unwrap_or(0) != 0 {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: {message} is not supported"
                )));
            }
        }
        let softcap = node
            .attr("softcap")
            .and_then(|a| a.as_float())
            .unwrap_or(0.0);
        if softcap < 0.0 {
            return Err(EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: softcap must be non-negative".into(),
            ));
        }
        let kv_layout = node.attr("kv_layout").and_then(|a| a.as_int()).unwrap_or(0);
        // Build the KV stride descriptor the native backend's `kv_layout`
        // attribute selects. `from_attribute` rejects any value other than
        // 0 (head-major BNSH) or 1 (seq-major BSNH) — the wire attribute carries
        // only the two named layouts.
        let kv_strides = KvCacheStrides::from_attribute(kv_layout)?;
        Ok(Box::new(
            GroupQueryAttentionKernel::new(
                self.runtime.clone(),
                num_heads,
                kv_num_heads,
                node.attr("scale").and_then(|a| a.as_float()),
                node.attr("do_rotary").and_then(|a| a.as_int()).unwrap_or(0) != 0,
                node.attr("rotary_interleaved")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0)
                    != 0,
                node.attr("local_window_size")
                    .and_then(|a| a.as_int())
                    .unwrap_or(-1),
                softcap,
            )?
            .with_kv_strides(kv_strides),
        ))
    }
}

/// Claim-time capability gate for `com.microsoft::GroupQueryAttention`.
///
/// Mirrors the attribute-based rejections in
/// [`GroupQueryAttentionFactory::create`] so the EP declines nodes it cannot
/// execute *before* ORT commits them to a fused partition. Without this,
/// `create` would reject an unsupported attribute (e.g. `smooth_softmax`) only
/// at kernel-construction time, which sinks the entire fused partition instead
/// of letting ORT route the offending node to another EP. Only
/// attribute-derivable conditions are checked here; shape- and runtime-derived
/// conditions remain enforced in `create`.
pub(crate) fn unsupported_reason(node: &Node) -> Option<Cow<'static, str>> {
    let required_head = |name: &str| -> core::result::Result<usize, Cow<'static, str>> {
        let value = node.attr(name).and_then(|a| a.as_int()).ok_or_else(|| {
            Cow::Owned(format!(
                "cuda_ep GroupQueryAttention: missing required `{name}` attribute"
            ))
        })?;
        usize::try_from(value)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| Cow::Owned(format!("cuda_ep GroupQueryAttention: `{name}` must be > 0")))
    };
    let num_heads = match required_head("num_heads") {
        Ok(value) => value,
        Err(reason) => return Some(reason),
    };
    let kv_num_heads = match required_head("kv_num_heads") {
        Ok(value) => value,
        Err(reason) => return Some(reason),
    };
    if !num_heads.is_multiple_of(kv_num_heads) {
        return Some(Cow::Owned(format!(
            "cuda_ep GroupQueryAttention: num_heads {num_heads} must be a multiple of kv_num_heads {kv_num_heads}"
        )));
    }
    for name in ["k_quant_type", "v_quant_type"] {
        if let Some(value) = node.attr(name)
            && value.as_str() != Some("NONE")
        {
            return Some(Cow::Owned(format!(
                "cuda_ep GroupQueryAttention: `{name}` other than NONE is not supported"
            )));
        }
    }
    for (name, message) in [
        ("kv_cache_bit_width", "quantized KV cache"),
        ("qk_output", "qk_output"),
        ("smooth_softmax", "smooth_softmax"),
    ] {
        if node.attr(name).and_then(|a| a.as_int()).unwrap_or(0) != 0 {
            return Some(Cow::Owned(format!(
                "cuda_ep GroupQueryAttention: {message} is not supported"
            )));
        }
    }
    let softcap = node
        .attr("softcap")
        .and_then(|a| a.as_float())
        .unwrap_or(0.0);
    if softcap < 0.0 {
        return Some(Cow::Borrowed(
            "cuda_ep GroupQueryAttention: softcap must be non-negative",
        ));
    }
    let kv_layout = node.attr("kv_layout").and_then(|a| a.as_int()).unwrap_or(0);
    if !matches!(kv_layout, 0 | 1) {
        return Some(Cow::Owned(format!(
            "cuda_ep GroupQueryAttention: kv_layout {kv_layout} is not supported (expected 0 or 1)"
        )));
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupQueryAttentionBackend {
    Auto,
    Fused,
    /// Bypass flash prefill. Geometry and dtype still select among split-K
    /// decode, f32 reference attention, and the cuBLASLt/softmax path.
    NoFlashPrefill,
}

#[derive(Debug)]
pub struct GroupQueryAttentionKernel {
    runtime: Arc<CudaRuntime>,
    num_heads: usize,
    kv_num_heads: usize,
    scale: Option<f32>,
    do_rotary: bool,
    rotary_interleaved: bool,
    local_window_size: i64,
    softcap: f32,
    backend: GroupQueryAttentionBackend,
    prep_fusion_disabled: bool,
    /// KV cache physical layout as a stride descriptor. The default is
    /// head-major BNSH (ORT-compatible), which every reader and writer honors.
    /// The native backend sets this to seq-major BSNH on GQA nodes whose KV it
    /// exclusively owns. Converted flash-prefill and fp16 decode kernels
    /// generate their index arithmetic from this descriptor at NVRTC
    /// module-build time; every unconverted path rejects it.
    kv_strides: KvCacheStrides,
    capture_signature: Mutex<Option<GqaCaptureSignature>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GqaCaptureSignature {
    dtype: DataType,
    batch: usize,
    query_sequence_length: usize,
    key_sequence_length: usize,
    q_hidden: usize,
    k_hidden: usize,
    dim: usize,
    past_capacity: usize,
    present_capacity: usize,
    packed_qkv: bool,
    explicit_positions: bool,
    cache_rows: usize,
    input_shapes: Vec<Option<Vec<usize>>>,
    output_shapes: Vec<Vec<usize>>,
    backend: GroupQueryAttentionBackend,
}

/// All three metadata arrays are live together and have one capture lifetime.
/// Their checked regions share the caller-owned prepared composite.
fn gqa_metadata_layout(batch: usize) -> Result<WorkspaceLayout<3>> {
    let row = Layout::array::<i32>(batch).map_err(|_| EpError::KernelFailed(format!(
        "cuda_ep GroupQueryAttention: metadata for batch_size {batch} exceeds addressable capacity; reduce the batch size"
    )))?;
    WorkspaceLayout::new([row; 3]).map_err(|error| EpError::KernelFailed(format!(
        "cuda_ep GroupQueryAttention: cannot lay out totals, past lengths and query starts for batch_size {batch}: {error}"
    )))
}

/// Metadata is the final checked region of this invocation's complete layout.
/// The caller retains the actual workspace owner through queued work/capture.
fn bind_gqa_metadata(
    batch: usize,
    composite_bytes: usize,
    prepared: WorkspaceView,
) -> Result<[WorkspaceView; 3]> {
    let layout = gqa_metadata_layout(batch)?;
    let bytes = layout.bytes().max(1);
    let offset = composite_bytes.checked_sub(bytes).ok_or_else(|| EpError::KernelFailed(
        "cuda_ep GroupQueryAttention: metadata exceeds its composite layout; reprepare the exact invocation requirement".into()
    ))?;
    let address = gqa_carve(prepared, offset, bytes, "sequence metadata")?;
    layout.bind(Some(WorkspaceView::new(
        DevicePtrMut(address as *mut c_void),
        bytes,
    )))
}

fn checked_i32(value: usize, name: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        EpError::KernelFailed(format!(
            "cuda_ep GroupQueryAttention: {name} {value} exceeds i32"
        ))
    })
}

fn require_matching_capture_signature(
    runtime: &CudaRuntime,
    warmed: Option<&GqaCaptureSignature>,
    current: Option<&GqaCaptureSignature>,
) -> Result<()> {
    if runtime.is_capturing()? && (current.is_none() || warmed != current) {
        return Err(EpError::KernelFailed(
            "cuda_ep GroupQueryAttention: dtype, decode mode, or shape changed during CUDA graph capture; warm the exact one-token fixed device-KV signature before capture".into(),
        ));
    }
    Ok(())
}

/// Human-readable description of the invariant(s) a captured GQA decode step
/// latched into the runtime capture-error word, given its raw bitmask. Returns
/// `None` for a zero (un-poisoned) mask.
pub fn gqa_capture_error_description(error: u32) -> Option<String> {
    if error == 0 {
        return None;
    }
    let mut violations = Vec::new();
    if error & GQA_CAPTURE_ERROR_TOTAL_OVERFLOW != 0 {
        violations.push("seqlens_k + 1 overflows int32");
    }
    if error & GQA_CAPTURE_ERROR_PAST_NEGATIVE != 0 {
        violations.push("seqlens_k + 1 is shorter than current key sequence");
    }
    if error & GQA_CAPTURE_ERROR_QUERY_NEGATIVE != 0 {
        violations.push("seqlens_k + 1 is shorter than current query sequence");
    }
    if error & GQA_CAPTURE_ERROR_PAST_CAPACITY != 0 {
        violations.push("effective past length exceeds past cache extent");
    }
    if error & GQA_CAPTURE_ERROR_PRESENT_CAPACITY != 0 {
        violations.push("valid sequence length exceeds present cache capacity");
    }
    if error & GQA_CAPTURE_ERROR_POSITION != 0 {
        violations.push("position_ids or implicit rotary position exceeds cache rows");
    }
    if violations.is_empty() {
        violations.push("unrecognized capture-safety violation");
    }
    Some(violations.join("; "))
}

fn require_dense(view: &TensorView, name: &str, dtype: DataType) -> Result<()> {
    if view.dtype != dtype {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep GroupQueryAttention: {name} must have dtype {dtype:?}, got {:?}",
            view.dtype
        )));
    }
    if !view.is_contiguous() {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep GroupQueryAttention: non-contiguous {name} is not supported; materialise it first"
        )));
    }
    Ok(())
}

fn validate_sequence_lengths_shape(shape: &[usize], numel: usize, batch: usize) -> Result<()> {
    if shape == [batch] || shape == [batch, 1] {
        return Ok(());
    }

    let scalar = shape.is_empty() && numel == 1;
    if scalar {
        return if batch == 1 {
            Ok(())
        } else {
            Err(EpError::KernelFailed(format!(
                "cuda_ep GroupQueryAttention: scalar seqlens_k can only be promoted to [1] when batch_size is 1, got batch_size {batch}; provide contiguous int32 [batch_size] or [batch_size, 1] values for every row"
            )))
        };
    }

    Err(EpError::KernelFailed(format!(
        "cuda_ep GroupQueryAttention: seqlens_k must be non-negative contiguous int32 with shape [batch_size], [batch_size, 1], or a scalar for batch_size 1 (for batch_size {batch}: [{batch}] or [{batch}, 1]), got shape {shape:?}"
    )))
}

fn read_i32(runtime: &CudaRuntime, view: &TensorView, name: &str) -> Result<Vec<i32>> {
    require_dense(view, name, DataType::Int32)?;
    let mut bytes = vec![0u8; view.numel() * 4];
    // SAFETY: the source tensor has exactly `bytes.len()` bytes.
    unsafe {
        runtime.dtoh(&mut bytes, cuptr(view.data_ptr::<u8>() as *const c_void))?;
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|x| i32::from_ne_bytes([x[0], x[1], x[2], x[3]]))
        .collect())
}

fn read_i64(runtime: &CudaRuntime, view: &TensorView, name: &str) -> Result<Vec<i64>> {
    require_dense(view, name, DataType::Int64)?;
    let mut bytes = vec![0u8; view.numel() * 8];
    // SAFETY: the source tensor has exactly `bytes.len()` bytes.
    unsafe {
        runtime.dtoh(&mut bytes, cuptr(view.data_ptr::<u8>() as *const c_void))?;
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|x| i64::from_ne_bytes([x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]]))
        .collect())
}

macro_rules! launch_1d {
    ($runtime:expr, $module:expr, $source:expr, $entry:expr, $count:expr, $builder:ident, $args:block) => {{
        let launch_count: usize = $count;
        if launch_count != 0 {
            let function = $runtime.nvrtc_function($module, $source, $entry)?;
            let grid =
                u32::try_from(launch_count.div_ceil(BLOCK as usize)).map_err(|_| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: launch grid exceeds u32".into(),
                    )
                })?;
            let mut $builder = $runtime.stream().launch_builder(&function);
            $args
            // SAFETY: each invocation supplies the argument ABI for its entry point;
            // input/output buffers outlive execution, and workspace buffers remain
            // owned by the kernel while stream-ordered work is pending.
            unsafe {
                $builder.launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_err(&format!("launch {}", $entry), e))?;
        }
    }};
}

impl GroupQueryAttentionKernel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        runtime: Arc<CudaRuntime>,
        num_heads: usize,
        kv_num_heads: usize,
        scale: Option<f32>,
        do_rotary: bool,
        rotary_interleaved: bool,
        local_window_size: i64,
        softcap: f32,
    ) -> Result<Self> {
        if num_heads == 0
            || kv_num_heads == 0
            || !num_heads.is_multiple_of(kv_num_heads)
            || local_window_size == 0
            || local_window_size < -1
            || softcap < 0.0
        {
            return Err(EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: invalid heads, local window, or softcap".into(),
            ));
        }
        Ok(Self {
            capture_signature: Mutex::new(None),
            runtime,
            num_heads,
            kv_num_heads,
            scale,
            do_rotary,
            rotary_interleaved,
            local_window_size,
            softcap,
            backend: GroupQueryAttentionBackend::Auto,
            prep_fusion_disabled: false,
            kv_strides: KvCacheStrides::head_major_bnsh(),
        })
    }

    pub fn with_backend(mut self, backend: GroupQueryAttentionBackend) -> Self {
        self.backend = backend;
        self
    }

    /// Select the KV cache stride descriptor. The native backend sets a
    /// non-default (seq-major) descriptor on GQA nodes whose KV it exclusively
    /// owns; converted paths are selected and hard-gated in [`Self::run`].
    pub(crate) fn with_kv_strides(mut self, kv_strides: KvCacheStrides) -> Self {
        self.kv_strides = kv_strides;
        self
    }

    /// Select the KV cache layout by its wire attribute value (0 = head-major
    /// BNSH, 1 = seq-major BSNH). A thin adapter over [`Self::with_kv_strides`]
    /// for callers that only have the integer attribute.
    pub fn with_kv_layout(self, kv_layout: i32) -> Self {
        let kv_strides = KvCacheStrides::from_attribute(i64::from(kv_layout))
            .unwrap_or_else(|_| KvCacheStrides::head_major_bnsh());
        self.with_kv_strides(kv_strides)
    }

    /// Forces the unfused per-op decode prep chain (split, transpose, append,
    /// RoPE, output transpose) instead of the single fused decode-prep launch.
    /// Exposed so tests can prove the fused kernel is bit-identical to the
    /// unfused reference path on the same inputs.
    pub fn with_prep_fusion_disabled(mut self, disabled: bool) -> Self {
        self.prep_fusion_disabled = disabled;
        self
    }

    /// Reads metadata from the caller-retained workspace for GPU parity tests.
    /// `requirement` must describe the exact invocation, even when the physical
    /// allocation is a larger retained peak. Borrowing its owner keeps readback live.
    #[doc(hidden)]
    pub fn read_prepared_metadata_for_test(
        &self,
        batch: usize,
        workspace: &nxrt_ep_api::WorkspaceAllocation,
        requirement: WorkspaceRequirement,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>)> {
        let bytes = usize::try_from(requirement.capacity.minimum()).map_err(|_| EpError::KernelFailed(
            "cuda_ep GroupQueryAttention: metadata requirement exceeds addressable capacity; reprepare the invocation".into()
        ))?;
        let view = WorkspaceView::new(
            DevicePtrMut(workspace.as_ptr() as *mut c_void),
            workspace.len(),
        );
        let [totals, past, starts] = bind_gqa_metadata(batch, bytes, view)?;
        let read_region = |view: WorkspaceView| -> Result<Vec<i32>> {
            let mut bytes = vec![0u8; view.bytes()];
            if !bytes.is_empty() {
                // SAFETY: the caller retains the invocation workspace and the
                // checked metadata region covers this exact destination extent.
                unsafe {
                    self.runtime
                        .dtoh(&mut bytes, cuptr(view.ptr().0.cast_const()))?;
                }
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|x| i32::from_ne_bytes([x[0], x[1], x[2], x[3]]))
                .collect())
        };
        Ok((
            read_region(totals)?,
            read_region(past)?,
            read_region(starts)?,
        ))
    }

    /// Resolves the configured backend using the same shape gate as execution.
    pub fn selected_backend_for_shape(
        &self,
        dtype: DataType,
        query_sequence_length: usize,
        valid_sequence_length: usize,
        head_size: usize,
    ) -> GroupQueryAttentionBackend {
        gqa_selected_backend(
            self.backend,
            self.runtime.capabilities().compute_capability().0,
            dtype,
            query_sequence_length,
            valid_sequence_length,
            head_size,
        )
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        prepared: Option<WorkspaceView>,
    ) -> Result<()> {
        let mut warm_signature = self.capture_signature.lock().map_err(|_| {
            EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: capture-signature lock poisoned".into(),
            )
        })?;
        let warmed_signature = warm_signature.clone();
        let capturing = self.runtime.is_capturing()?;
        if !(7..=14).contains(&inputs.len()) || !(1..=3).contains(&outputs.len()) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep GroupQueryAttention: expected 7..14 inputs and 1..3 outputs, got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        let packed_qkv = inputs[1].is_absent() && inputs[2].is_absent();
        if inputs[1].is_absent() != inputs[2].is_absent() {
            return Err(EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: key and value must both be present for unpacked Q/K/V or both absent for packed QKV".into(),
            ));
        }
        for (index, feature) in [
            (10, "attention_bias"),
            (12, "quantized-cache k_scale"),
            (13, "quantized-cache v_scale"),
        ] {
            if inputs.get(index).is_some_and(|v| !v.is_absent()) {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: {feature} is not supported"
                )));
            }
        }
        // Optional learned attention sink (input 11): a per-query-head logit
        // vector (`[num_heads]`, f32) that joins the softmax denominator with no
        // value contribution (gpt-oss family). Supported only on the f32
        // reference and f32 split-K decode paths, which is where every f32
        // decoder with sinks lands once fused flash is disabled below. Any other
        // dtype/path with a sink present is rejected rather than silently
        // dropping the sink term.
        let head_sink = match inputs.get(11) {
            Some(v) if !v.is_absent() => {
                if v.dtype != DataType::Float32 {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep GroupQueryAttention: head_sink dtype {:?} is not supported; expected Float32",
                        v.dtype
                    )));
                }
                require_dense(v, "head_sink", v.dtype)?;
                Some(cuptr(v.data_ptr::<u8>() as *const c_void))
            }
            _ => None,
        };
        if head_sink.is_some() && inputs[0].dtype != DataType::Float32 {
            return Err(EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: head_sink is only supported for Float32 query \
                 (reference and split-K decode paths)"
                    .into(),
            ));
        }
        if self.local_window_size == 0 || self.local_window_size < -1 {
            return Err(EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: local_window_size must be -1 or a positive integer"
                    .into(),
            ));
        }

        let q = &inputs[0];
        let dtype = AttentionDtype::from_onnx(q.dtype).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep GroupQueryAttention: query dtype {:?} is not supported; expected Float32, Float16, or BFloat16",
                q.dtype
            ))
        })?;
        require_dense(q, "query", q.dtype)?;
        if q.dtype != DataType::Float32 {
            self.runtime
                .require_nvrtc_half_headers("GroupQueryAttention")?;
        }
        let element_size = dtype.element_size() as usize;
        let (
            base_prep_module,
            base_prep_src,
            split_entry,
            transpose_in_entry,
            build_entry,
            append_entry,
            rope_entry,
            transpose_out_entry,
            fuse_entry,
        ) = match q.dtype {
            DataType::Float32 => (
                PREP_MODULE,
                PREP_SRC,
                "gqa_split_packed_qkv",
                "gqa_transpose_bsh_to_bnsh",
                "gqa_build_cache",
                "gqa_append_cache",
                "gqa_rope_bnsh",
                "gqa_transpose_bnsh_to_bsh",
                "gqa_fuse_decode_prep",
            ),
            DataType::Float16 => (
                PREP_HALF_MODULE,
                PREP_HALF_SRC,
                "gqa_split_packed_qkv_f16",
                "gqa_transpose_bsh_to_bnsh_f16",
                "gqa_build_cache_f16",
                "gqa_append_cache_f16",
                "gqa_rope_bnsh_f16",
                "gqa_transpose_bnsh_to_bsh_f16",
                "gqa_fuse_decode_prep_f16",
            ),
            DataType::BFloat16 => (
                PREP_HALF_MODULE,
                PREP_HALF_SRC,
                "gqa_split_packed_qkv_bf16",
                "gqa_transpose_bsh_to_bnsh_bf16",
                "gqa_build_cache_bf16",
                "gqa_append_cache_bf16",
                "gqa_rope_bnsh_bf16",
                "gqa_transpose_bnsh_to_bsh_bf16",
                "gqa_fuse_decode_prep_bf16",
            ),
            _ => unreachable!(),
        };
        if q.shape.len() != 3 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep GroupQueryAttention: query must be rank 3 [B,S,H], got {:?}",
                q.shape
            )));
        }
        let (batch, q_seq, input_hidden) = (q.shape[0], q.shape[1], q.shape[2]);
        let (q_hidden, k_seq, k_hidden, dim) = if packed_qkv {
            let packed_heads = self.num_heads + 2 * self.kv_num_heads;
            if batch == 0
                || q_seq == 0
                || input_hidden == 0
                || !input_hidden.is_multiple_of(packed_heads)
            {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: packed query must be [B,S,(num_heads + 2*kv_num_heads)*head_size], got {:?}",
                    q.shape
                )));
            }
            let dim = input_hidden / packed_heads;
            (self.num_heads * dim, q_seq, self.kv_num_heads * dim, dim)
        } else {
            let (k, v) = (&inputs[1], &inputs[2]);
            for (view, name) in [(k, "key"), (v, "value")] {
                require_dense(view, name, q.dtype)?;
                if view.shape.len() != 3 {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep GroupQueryAttention: unpacked {name} must be rank 3 [B,S,H*D], got {:?}",
                        view.shape
                    )));
                }
            }
            let (k_batch, k_seq, k_hidden) = (k.shape[0], k.shape[1], k.shape[2]);
            if batch == 0
                || q_seq == 0
                || input_hidden == 0
                || k_hidden == 0
                || !input_hidden.is_multiple_of(self.num_heads)
                || !k_hidden.is_multiple_of(self.kv_num_heads)
                || v.shape != [batch, k_seq, k_hidden]
                || k_batch != batch
            {
                return Err(EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: incompatible query/key/value batch, sequence, or hidden dimensions".into(),
                ));
            }
            let dim = input_hidden / self.num_heads;
            if k_hidden / self.kv_num_heads != dim {
                return Err(EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: query and key/value head sizes must match".into(),
                ));
            }
            (input_hidden, k_seq, k_hidden, dim)
        };
        if outputs[0].dtype != q.dtype
            || outputs[0].shape != [batch, q_seq, q_hidden]
            || !outputs[0].is_contiguous()
        {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep GroupQueryAttention: output must be contiguous {:?} [B,S,H*D] = [{batch},{q_seq},{q_hidden}], got {:?}",
                q.dtype, outputs[0].shape
            )));
        }

        let has_past_key = !inputs[3].is_absent();
        let has_past_value = !inputs[4].is_absent();
        if has_past_key != has_past_value {
            return Err(EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: past_key and past_value must be provided together"
                    .into(),
            ));
        }
        let past_capacity = if has_past_key {
            for (view, name) in [(&inputs[3], "past_key"), (&inputs[4], "past_value")] {
                require_dense(view, name, q.dtype)?;
                if view.shape.len() != 4
                    || view.shape[0] != batch
                    || view.shape[1] != self.kv_num_heads
                    || view.shape[3] != dim
                {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep GroupQueryAttention: {name} must be BNSH [{batch},{},{},{}], got {:?}",
                        self.kv_num_heads, view.shape[2], dim, view.shape
                    )));
                }
            }
            if inputs[3].shape != inputs[4].shape {
                return Err(EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: past_key and past_value shapes must match".into(),
                ));
            }
            inputs[3].shape[2]
        } else {
            0
        };

        if inputs[5].dtype == DataType::Int32 && !inputs[5].is_contiguous() {
            return Err(EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: non-contiguous seqlens_k was provided; expected non-negative contiguous int32 with shape [batch_size] or [batch_size, 1]"
                    .into(),
            ));
        }
        require_dense(&inputs[5], "seqlens_k", DataType::Int32)?;
        validate_sequence_lengths_shape(inputs[5].shape, inputs[5].numel(), batch)?;
        require_dense(&inputs[6], "total_sequence_length", DataType::Int32)?;
        if inputs[6].numel() != 1 {
            return Err(EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: total_sequence_length must be one non-negative int32 scalar".into(),
            ));
        }
        let current_key_length = checked_i32(k_seq, "key sequence length")?;
        let query_length = checked_i32(q_seq, "query sequence length")?;
        let output_metadata: [OutputMetadata<'_>; 3] = std::array::from_fn(|index| {
            outputs
                .get(index)
                .map_or(OutputMetadata::Absent, OutputMetadata::from_view)
        });
        let present_scratch = gqa_present_scratch(
            &output_metadata,
            q.dtype,
            batch,
            self.kv_num_heads,
            dim,
            gqa_score_stride(past_capacity, k_seq)?,
        )?;
        let requested_present_capacity = output_metadata[1..]
            .iter()
            .any(|output| matches!(output, OutputMetadata::Tensor { .. }))
            .then_some(present_scratch.capacity);

        let explicit_positions = inputs.get(9).filter(|view| !view.is_absent());
        let (
            cos_ptr,
            sin_ptr,
            positions_ptr,
            cache_rows,
            cache_rows_usize,
            rotary_dim,
            rotary_dim_usize,
            rope_cache_is_half,
        ) = if self.do_rotary {
            if k_seq != 0 && q_seq != k_seq {
                return Err(EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: do_rotary requires equal query/key sequence lengths unless current key/value are empty".into(),
                    ));
            }
            let cos = inputs
                .get(7)
                .filter(|view| !view.is_absent())
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: do_rotary=1 requires cos_cache".into(),
                    )
                })?;
            let sin = inputs
                .get(8)
                .filter(|view| !view.is_absent())
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: do_rotary=1 requires sin_cache".into(),
                    )
                })?;
            require_dense(cos, "cos_cache", DataType::Float32)
                .or_else(|_| require_dense(cos, "cos_cache", DataType::Float16))
                .or_else(|_| require_dense(cos, "cos_cache", DataType::BFloat16))?;
            let cache_dtype = cos.dtype;
            // Tri-state cache-dtype tag consumed by `gqa_load_cache`:
            // 0 = Float32, 1 = Float16, 2 = BFloat16. Half/bf16 caches are only
            // valid alongside half-precision (Float16/BFloat16) queries.
            let cache_is_half = match cache_dtype {
                DataType::Float32 => 0i32,
                DataType::Float16 if matches!(q.dtype, DataType::Float16 | DataType::BFloat16) => {
                    1i32
                }
                DataType::BFloat16 if matches!(q.dtype, DataType::Float16 | DataType::BFloat16) => {
                    2i32
                }
                other => {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep GroupQueryAttention: cos_cache/sin_cache dtype {other:?} unsupported for query dtype {:?}; expected Float32, or Float16/BFloat16 with half-precision queries",
                        q.dtype
                    )));
                }
            };
            require_dense(sin, "sin_cache", cache_dtype)?;
            if cos.shape.len() != 2 {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: cos_cache must be rank 2 [max_sequence_length, rotary_dim/2], got shape {:?}",
                    cos.shape
                )));
            }
            if sin.shape != cos.shape {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: sin_cache shape {:?} must exactly match cos_cache shape {:?} so both caches describe the same rotary_dim",
                    sin.shape, cos.shape
                )));
            }
            let rotary_dim_usize = cos.shape[1].checked_mul(2).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "cuda_ep GroupQueryAttention: rotary_dim derived from cos_cache width {} overflows; use a finite cache width with 1 <= width <= head_size/2",
                        cos.shape[1]
                    ))
                })?;
            if rotary_dim_usize < 2
                || !rotary_dim_usize.is_multiple_of(2)
                || rotary_dim_usize > dim
                || cos.shape[1] != rotary_dim_usize / 2
            {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: rotary_dim derived from cos_cache width {} is {}; it must be even and satisfy 2 <= rotary_dim <= head_size={} (cache width must equal rotary_dim/2)",
                    cos.shape[1], rotary_dim_usize, dim
                )));
            }
            let position_ptr = if let Some(position_ids) = explicit_positions {
                require_dense(position_ids, "position_ids", DataType::Int64)?;
                if position_ids.shape != [batch, q_seq] {
                    return Err(EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: position_ids must be valid non-negative int64 [batch_size, sequence_length]".into(),
                    ));
                }
                cuptr(position_ids.data_ptr::<u8>() as *const c_void)
            } else {
                0
            };
            (
                cuptr(cos.data_ptr::<u8>() as *const c_void),
                cuptr(sin.data_ptr::<u8>() as *const c_void),
                position_ptr,
                checked_i32(cos.shape[0], "rotary cache rows")?,
                cos.shape[0],
                checked_i32(rotary_dim_usize, "rotary dimension")?,
                rotary_dim_usize,
                cache_is_half,
            )
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0)
        };

        let structurally_valid_outputs = requested_present_capacity.is_some_and(|capacity| {
            let expected = [batch, self.kv_num_heads, capacity, dim];
            outputs.len() == 3
                && !outputs[1].is_absent()
                && !outputs[2].is_absent()
                && outputs[1].dtype == q.dtype
                && outputs[1].shape == expected
                && outputs[1].is_contiguous()
                && outputs[2].dtype == q.dtype
                && outputs[2].shape == expected
                && outputs[2].is_contiguous()
        });
        let aliased_device_kv = structurally_valid_outputs
            && (outputs[1].data.0 as *mut u8)
                .wrapping_add(outputs[1].byte_offset)
                .cast_const()
                == inputs[3].data_ptr::<u8>()
            && (outputs[2].data.0 as *mut u8)
                .wrapping_add(outputs[2].byte_offset)
                .cast_const()
                == inputs[4].data_ptr::<u8>();
        let capture_candidate = requested_present_capacity
            .and_then(|present_capacity| {
                // Structural preconditions shared by every capture-safe GQA
                // signature: an in-place, fixed-capacity, aliased device-KV cache
                // whose past and present extents match, so the prep append and
                // attention read replay against stable addresses.
                let structural = has_past_key
                    && present_capacity >= 1
                    && past_capacity == present_capacity
                    && aliased_device_kv;
                if !structural {
                    return None;
                }
                // Resolve the backend against the fixed `present_capacity` (never
                // the runtime valid length), so the warm and captured runs agree
                // on the dispatch and the signature stays stable.
                let backend =
                    self.selected_backend_for_shape(q.dtype, q_seq, present_capacity, dim);
                let eligible = match backend {
                    // Single-token device-KV split-K decode reads the valid
                    // length on-device.
                    GroupQueryAttentionBackend::NoFlashPrefill => {
                        (q.dtype == DataType::Float32
                            || (q.dtype == DataType::Float16
                                && gqa_decode_fp16::supported(q_seq, dim))
                            || (q.dtype == DataType::BFloat16
                                && gqa_decode_bf16::supported(q_seq, dim)))
                            && q_seq == 1
                            && k_seq <= 1
                    }
                    // Batched query-width > 1 (speculative-verify / prefill M=K):
                    // the fused flash kernel is capture-safe by construction
                    // (static grid, device `total_lengths`/`past_lengths`, no
                    // host read-back, no mid-launch sync). It handles the fp16/bf16
                    // shapes flash supports; f32 M>1 would take the reference-scores
                    // path (host-sized) and is left on the eager fallback.
                    GroupQueryAttentionBackend::Fused => {
                        matches!(q.dtype, DataType::Float16 | DataType::BFloat16)
                            && flash_attention::supported(q_seq, dim)
                            && q_seq > 1
                            && k_seq == q_seq
                    }
                    GroupQueryAttentionBackend::Auto => false,
                };
                eligible.then_some((present_capacity, backend))
            })
            .map(|(present_capacity, backend)| GqaCaptureSignature {
                dtype: q.dtype,
                batch,
                query_sequence_length: q_seq,
                key_sequence_length: k_seq,
                q_hidden,
                k_hidden,
                dim,
                past_capacity,
                present_capacity,
                packed_qkv,
                explicit_positions: explicit_positions.is_some(),
                cache_rows: cache_rows_usize,
                input_shapes: inputs
                    .iter()
                    .enumerate()
                    .map(|(index, input)| {
                        (!input.is_absent()).then(|| {
                            if index == 5 {
                                vec![batch]
                            } else {
                                input.shape.to_vec()
                            }
                        })
                    })
                    .collect(),
                output_shapes: outputs.iter().map(|output| output.shape.to_vec()).collect(),
                backend,
            });
        require_matching_capture_signature(
            &self.runtime,
            warmed_signature.as_ref(),
            capture_candidate.as_ref(),
        )?;
        let capture_safe_decode = capture_candidate
            .as_ref()
            .is_some_and(|candidate| warmed_signature.as_ref() == Some(candidate));

        let mut valid_sequence_length = None;
        let mut validated_query_starts = None;
        let total_sequence_length = if capture_safe_decode {
            None
        } else {
            let seqlens = read_i32(&self.runtime, &inputs[5], "seqlens_k")?;
            if seqlens.iter().any(|&length| length < 0) {
                return Err(EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: seqlens_k must be non-negative int32 [batch_size]"
                        .into(),
                ));
            }
            let total_scalar = read_i32(&self.runtime, &inputs[6], "total_sequence_length")?;
            if total_scalar[0] < 0 {
                return Err(EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: total_sequence_length must be one non-negative int32 scalar".into(),
                ));
            }
            let total_sequence_length = total_scalar[0] as usize;
            let totals: Vec<i32> = seqlens
                .iter()
                .map(|&length| length.checked_add(1))
                .collect::<Option<_>>()
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: seqlens_k + 1 overflows int32".into(),
                    )
                })?;
            let maximum = totals.iter().copied().max().unwrap_or(0) as usize;
            if maximum > total_sequence_length {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: valid sequence length {maximum} exceeds physical total_sequence_length capacity {total_sequence_length}"
                )));
            }
            let mut query_starts = Vec::with_capacity(batch);
            for &total in &totals {
                let past = total.checked_sub(current_key_length).ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: seqlens_k + 1 is shorter than current key sequence"
                            .into(),
                    )
                })?;
                let query_start = total.checked_sub(query_length).ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: seqlens_k + 1 is shorter than current query sequence"
                            .into(),
                    )
                })?;
                if past as usize > past_capacity {
                    return Err(EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: effective past length exceeds past cache extent"
                            .into(),
                    ));
                }
                query_starts.push(query_start);
            }
            valid_sequence_length = Some(maximum);
            validated_query_starts = Some(query_starts);
            Some(total_sequence_length)
        };

        if !capture_safe_decode && self.do_rotary {
            if let Some(position_ids) = explicit_positions {
                let ids = read_i64(&self.runtime, position_ids, "position_ids")?;
                let cache_rows_i64 = i64::from(cache_rows);
                if ids
                    .iter()
                    .any(|&position| position < 0 || position >= cache_rows_i64)
                {
                    return Err(EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: position_ids must be valid non-negative int64 [batch_size, sequence_length]".into(),
                    ));
                }
            } else if validated_query_starts.as_ref().is_some_and(|starts| {
                starts
                    .iter()
                    .any(|&start| start as usize + q_seq > cache_rows_usize)
            }) {
                return Err(EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: rotary position exceeds cache rows".into(),
                ));
            }
        }

        // The scalar describes external physical capacity. Fully internal KV
        // needs only the input-derived valid-length bound, not that padded extent.
        let minimum_present_capacity = if requested_present_capacity.is_some() {
            past_capacity.max(total_sequence_length.unwrap_or(past_capacity))
        } else {
            past_capacity
        };
        let present_capacity = present_scratch.capacity;
        if present_capacity < minimum_present_capacity {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep GroupQueryAttention: present cache capacity {present_capacity} is smaller than required {minimum_present_capacity}"
            )));
        }
        let expected_cache_shape = [batch, self.kv_num_heads, present_capacity, dim];
        for (index, name) in [(1, "present_key"), (2, "present_value")] {
            if let Some(output) = outputs.get(index).filter(|output| !output.is_absent())
                && (output.dtype != q.dtype
                    || output.shape != expected_cache_shape
                    || !output.is_contiguous())
            {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep GroupQueryAttention: {name} must be contiguous {:?} BNSH {:?}, got {:?}",
                    q.dtype, expected_cache_shape, output.shape
                )));
            }
        }

        // Single-token decode lets the trailing BNSH->BSH output transpose
        // collapse into the attention write (identical layouts when Sq==1), and
        // when the KV cache is appended in place (aliased device-KV, matching
        // past/present capacity) the whole split+transpose+append+RoPE prep
        // chain fuses into one launch. Prefill/growing-cache/non-aliased shapes
        // keep the unfused kernels.
        let single_token = q_seq == 1;
        let fuse_prep = single_token
            && k_seq == 1
            && dim.is_multiple_of(2)
            && has_past_key
            && aliased_device_kv
            && past_capacity == present_capacity
            && !self.prep_fusion_disabled;
        let fuse_metadata = fuse_prep && batch == 1;

        let attention_sequence_length = valid_sequence_length.unwrap_or(present_capacity);
        let mut selected_backend =
            self.selected_backend_for_shape(q.dtype, q_seq, attention_sequence_length, dim);
        // A learned attention sink is implemented only on the f32 reference and
        // f32 split-K decode paths (the fused-flash and cuBLASLt/softmax kernels have no
        // sink term). Route around fused flash whenever a sink is present so the
        // sink is never silently dropped; f32 decode/prefill then land on the
        // sink-aware kernels below.
        if head_sink.is_some() && selected_backend == GroupQueryAttentionBackend::Fused {
            selected_backend = GroupQueryAttentionBackend::NoFlashPrefill;
        }
        let use_fused = selected_backend == GroupQueryAttentionBackend::Fused;
        let head_sink_ptr = head_sink.unwrap_or(0);
        let prep_path = if fuse_prep && q.dtype == DataType::Float16 {
            KvCachePath::FusedDecodePrep
        } else if q_seq > 1 && use_fused {
            KvCachePath::FlashPrefillPrep
        } else {
            KvCachePath::UnfusedDecodePrep
        };
        self.kv_strides.require_converted_path_support(prep_path)?;
        let prep_src_owned;
        let (prep_module, prep_src): (&str, &str) = if self.kv_strides.is_head_major() {
            (base_prep_module, base_prep_src)
        } else {
            prep_src_owned = format!("{}{}", self.kv_strides.prep_prelude(), base_prep_src);
            let module = match q.dtype {
                DataType::Float32 => self.kv_strides.prep_f32_module_key()?,
                DataType::Float16 | DataType::BFloat16 => self.kv_strides.prep_half_module_key()?,
                _ => unreachable!(),
            };
            (module, prep_src_owned.as_str())
        };
        // Governed session-persistent composite workspace layout (#736). Planning
        // (`workspace_requirement`) and execution size packed Q/K/V staging,
        // BSH↔BNSH transpose scratch, and the f32 reference score matrix through
        // this identical helper, using the same route flags, so their offsets
        // and byte counts cannot drift.
        // `want_staging` mirrors planning (any packed-QKV dispatch) rather than
        // the exact `packed_qkv && !fuse_prep` split condition, so a fused decode
        // that happens not to split still carves stable offsets — it simply
        // leaves the (tiny, `q_seq==1`) staging region untouched.
        let transpose_scratch = gqa_transpose_scratch(packed_qkv, self.do_rotary, q_seq);
        let logical_capacity = gqa_score_stride(past_capacity, k_seq)?;
        let attention_scratch = gqa_attention_scratch(
            self.backend,
            self.runtime.capabilities().compute_capability().0,
            q.dtype,
            batch,
            self.num_heads,
            q_seq,
            dim,
            logical_capacity,
            head_sink.is_some(),
        )?;
        let score_stride = match attention_scratch {
            GqaAttentionScratch::Reference { stride } => stride,
            _ => 0,
        };
        let composite_layout = gqa_workspace_layout(
            batch,
            self.num_heads,
            q_seq,
            q_hidden,
            k_hidden,
            element_size,
            packed_qkv,
            transpose_scratch.query,
            transpose_scratch.output,
            attention_scratch,
        )?
        .with_present_scratch(&present_scratch)?
        .with_metadata(batch)?;
        let prepared_view = composite_layout.bind(prepared)?;
        let attention_route = gqa_attention_route(selected_backend, q.dtype, q_seq, dim);
        let blas_softmax_scratch = if attention_route == GqaAttentionRoute::BlasSoftmax {
            Some(bind_gqa_blas_softmax_scratch(
                attention_scratch,
                &composite_layout,
                prepared,
            )?)
        } else {
            None
        };
        let decode_workspace = if matches!(attention_scratch, GqaAttentionScratch::Decode { .. }) {
            Some(WorkspaceView::new(
                DevicePtrMut(gqa_carve(
                    prepared_view,
                    composite_layout.decode_offset,
                    composite_layout.decode_bytes,
                    "split-K partial states",
                )? as *mut c_void),
                composite_layout.decode_bytes,
            ))
        } else {
            None
        };
        let input_q_ptr = cuptr(q.data_ptr::<u8>() as *const c_void);
        if capturing {
            self.runtime.require_registered_workspace_capture(
                prepared_view,
                "GroupQueryAttention prepared workspace",
            )?;
        }
        let [totals_gpu, past_lengths_gpu, query_starts_gpu] =
            bind_gqa_metadata(batch, composite_layout.total_bytes, prepared_view)?
                .map(|view| cuptr(view.ptr().0.cast_const()));
        let metadata_error_gpu = if capture_candidate.is_some() {
            // Capture-safe decode steps latch any bounds violation into the
            // runtime-shared word so every captured GQA layer poisons the same
            // flag, and the host detects it once per step at the logits sync.
            self.runtime.capture_error_ptr()
        } else {
            0
        };
        // Every large temporary region belongs to the one admitted composite.
        // Capture retains the caller's real workspace pin; the kernel has no
        // private allocation or metadata owner.
        let stage_packed = packed_qkv && !fuse_prep;
        let (packed_q, packed_k, packed_v) = if stage_packed {
            (
                Some(gqa_carve(
                    prepared_view,
                    composite_layout.packed_q_offset,
                    composite_layout.packed_q_bytes,
                    "packed query staging",
                )?),
                Some(gqa_carve(
                    prepared_view,
                    composite_layout.packed_k_offset,
                    composite_layout.packed_k_bytes,
                    "packed key staging",
                )?),
                Some(gqa_carve(
                    prepared_view,
                    composite_layout.packed_v_offset,
                    composite_layout.packed_v_bytes,
                    "packed value staging",
                )?),
            )
        } else {
            (None, None, None)
        };
        let q_bnsh = if !transpose_scratch.query {
            input_q_ptr
        } else if single_token && stage_packed {
            packed_q.ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: packed single-token query staging missing".into(),
                )
            })?
        } else {
            gqa_carve(
                prepared_view,
                composite_layout.q_bnsh_offset,
                composite_layout.q_bnsh_bytes,
                "query BNSH transpose scratch",
            )?
        };
        let out_bnsh = transpose_scratch
            .output
            .then(|| {
                gqa_carve(
                    prepared_view,
                    composite_layout.out_bnsh_offset,
                    composite_layout.out_bnsh_bytes,
                    "output BNSH transpose scratch",
                )
            })
            .transpose()?;
        let owned_present_k = matches!(output_metadata[1], OutputMetadata::Absent)
            .then(|| {
                gqa_carve(
                    prepared_view,
                    composite_layout.present_k_offset,
                    composite_layout.present_k_bytes,
                    "hidden present key",
                )
            })
            .transpose()?;
        let owned_present_v = matches!(output_metadata[2], OutputMetadata::Absent)
            .then(|| {
                gqa_carve(
                    prepared_view,
                    composite_layout.present_v_offset,
                    composite_layout.present_v_bytes,
                    "hidden present value",
                )
            })
            .transpose()?;
        let present_k_ptr = if let Some(output) =
            outputs.get_mut(1).filter(|output| !output.is_absent())
        {
            cuptr(output.data_ptr_mut::<u8>() as *const c_void)
        } else {
            *owned_present_k.as_ref().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: internal present-key allocation missing".into(),
                )
            })?
        };
        let present_v_ptr = if let Some(output) =
            outputs.get_mut(2).filter(|output| !output.is_absent())
        {
            cuptr(output.data_ptr_mut::<u8>() as *const c_void)
        } else {
            *owned_present_v.as_ref().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: internal present-value allocation missing".into(),
                )
            })?
        };
        let output_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        // Sq==1 makes BNSH and BSH layouts identical, so attention writes into
        // the real output tensor directly and the trailing transpose is skipped.
        let attention_out = if single_token {
            output_ptr
        } else {
            *out_bnsh.as_ref().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: internal BNSH output allocation missing".into(),
                )
            })?
        };

        let batch_i = checked_i32(batch, "batch")?;
        let q_seq_i = checked_i32(q_seq, "query sequence length")?;
        let k_seq_i = checked_i32(k_seq, "key sequence length")?;
        let heads_i = checked_i32(self.num_heads, "num_heads")?;
        let kv_heads_i = checked_i32(self.kv_num_heads, "kv_num_heads")?;
        let dim_i = checked_i32(dim, "head_size")?;
        let past_capacity_i = checked_i32(past_capacity, "past capacity")?;
        let present_capacity_i = checked_i32(present_capacity, "present capacity")?;
        let local_window_i = i32::try_from(self.local_window_size.max(0)).map_err(|_| {
            EpError::KernelFailed(
                "cuda_ep GroupQueryAttention: local_window_size exceeds i32".into(),
            )
        })?;
        let seqlens_ptr = cuptr(inputs[5].data_ptr::<u8>() as *const c_void);
        let validate_positions_i: i32 = self.do_rotary.into();
        if fuse_metadata {
            nxrt_ep_api::record_kernel_variant_stage!(
                "metadata",
                "gqa_prep_fused_with_metadata",
                "batch-1 fixed-capacity single-token decode derives past/total/query-start \
                 metadata inside fused prep with device-side bounds and sticky error latching"
            );
        } else {
            nxrt_ep_api::record_kernel_variant_stage!(
                "metadata",
                "metadata_separate",
                "metadata remains a separate launch: batch={}, prep_fused={}; folding requires \
                 batch==1 and the eligible fixed-capacity single-token fused prep path",
                batch,
                fuse_prep
            );
            launch_1d!(
                self.runtime,
                PREP_MODULE,
                PREP_SRC,
                "gqa_prepare_metadata",
                batch,
                builder,
                {
                    builder
                        .arg(&seqlens_ptr)
                        .arg(&totals_gpu)
                        .arg(&past_lengths_gpu)
                        .arg(&query_starts_gpu)
                        .arg(&batch_i)
                        .arg(&current_key_length)
                        .arg(&query_length)
                        .arg(&past_capacity_i)
                        .arg(&present_capacity_i)
                        .arg(&positions_ptr)
                        .arg(&validate_positions_i)
                        .arg(&cache_rows)
                        .arg(&metadata_error_gpu);
                }
            );
        }
        if fuse_prep {
            let prep_variant = if fuse_metadata {
                "gqa_prep_fused_with_metadata"
            } else {
                "gqa_prep_fused"
            };
            nxrt_ep_api::record_kernel_variant_stage!(
                "prep",
                prep_variant,
                "decode prep fused into one launch: Sq==1, k_seq==1, even head_dim={}, \
                 aliased device-KV, past_capacity==present_capacity={}, metadata_fused={}",
                dim,
                present_capacity,
                fuse_metadata
            );
            // Fused single-token decode prep. One launch subsumes the packed
            // split, BSH->BNSH query transpose, in-place K/V cache append, and
            // Q/present-K RoPE that the branch below performs separately. Batch
            // 1 also derives metadata per CTA, with block 0 writing the arrays;
            // larger batches consume the stream-ordered separate metadata.
            let (q_src, k_src, v_src, packed_flag) = if packed_qkv {
                (input_q_ptr, input_q_ptr, input_q_ptr, 1i32)
            } else {
                (
                    input_q_ptr,
                    cuptr(inputs[1].data_ptr::<u8>() as *const c_void),
                    cuptr(inputs[2].data_ptr::<u8>() as *const c_void),
                    0i32,
                )
            };
            let interleaved_i: i32 = self.rotary_interleaved.into();
            let do_rotary_i: i32 = self.do_rotary.into();
            let derive_metadata_i: i32 = fuse_metadata.into();
            // Unpacked non-RoPE Sq==1 attention reads Q directly. Passing a null
            // destination makes the fused prep's Q region a no-op while its K/V
            // append and metadata work remain fused.
            let fused_q_dst = if transpose_scratch.query { q_bnsh } else { 0 };
            let fused_count = batch * (self.num_heads + 2 * self.kv_num_heads) * (dim / 2);
            launch_1d!(
                self.runtime,
                prep_module,
                prep_src,
                fuse_entry,
                fused_count,
                builder,
                {
                    builder
                        .arg(&q_src)
                        .arg(&k_src)
                        .arg(&v_src)
                        .arg(&packed_flag)
                        .arg(&fused_q_dst)
                        .arg(&present_k_ptr)
                        .arg(&present_v_ptr)
                        .arg(&seqlens_ptr)
                        .arg(&totals_gpu)
                        .arg(&past_lengths_gpu)
                        .arg(&query_starts_gpu)
                        .arg(&past_capacity_i)
                        .arg(&metadata_error_gpu)
                        .arg(&derive_metadata_i)
                        .arg(&cos_ptr)
                        .arg(&sin_ptr)
                        .arg(&positions_ptr)
                        .arg(&batch_i)
                        .arg(&heads_i)
                        .arg(&kv_heads_i)
                        .arg(&dim_i)
                        .arg(&rotary_dim)
                        .arg(&present_capacity_i)
                        .arg(&cache_rows)
                        .arg(&do_rotary_i)
                        .arg(&interleaved_i)
                        .arg(&rope_cache_is_half);
                }
            );
        } else {
            nxrt_ep_api::record_kernel_variant_stage!(
                "prep",
                "gqa_prep_unfused",
                "decode prep unfused (split/transpose/append/rope as separate launches): \
                 single_token={}, k_seq={}, even_head_dim={}, has_past_key={}, \
                 aliased_device_kv={}, past==present_capacity={}, prep_fusion_disabled={}",
                single_token,
                k_seq,
                dim.is_multiple_of(2),
                has_past_key,
                aliased_device_kv,
                past_capacity == present_capacity,
                self.prep_fusion_disabled
            );
            let (q_ptr, k_ptr, v_ptr) = if packed_qkv {
                let q_scratch = packed_q.as_ref().ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: internal packed-query allocation missing"
                            .into(),
                    )
                })?;
                let k_scratch = packed_k.as_ref().ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: internal packed-key allocation missing"
                            .into(),
                    )
                })?;
                let v_scratch = packed_v.as_ref().ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: internal packed-value allocation missing"
                            .into(),
                    )
                })?;
                let packed_count = q.numel();
                launch_1d!(
                    self.runtime,
                    prep_module,
                    prep_src,
                    split_entry,
                    packed_count,
                    builder,
                    {
                        builder
                            .arg(&input_q_ptr)
                            .arg(q_scratch)
                            .arg(k_scratch)
                            .arg(v_scratch)
                            .arg(&batch_i)
                            .arg(&q_seq_i)
                            .arg(&heads_i)
                            .arg(&kv_heads_i)
                            .arg(&dim_i);
                    }
                );
                (*q_scratch, *k_scratch, *v_scratch)
            } else {
                (
                    input_q_ptr,
                    cuptr(inputs[1].data_ptr::<u8>() as *const c_void),
                    cuptr(inputs[2].data_ptr::<u8>() as *const c_void),
                )
            };
            if q_ptr != q_bnsh {
                launch_1d!(
                    self.runtime,
                    prep_module,
                    prep_src,
                    transpose_in_entry,
                    batch * q_seq * q_hidden,
                    builder,
                    {
                        builder
                            .arg(&q_ptr)
                            .arg(&q_bnsh)
                            .arg(&batch_i)
                            .arg(&q_seq_i)
                            .arg(&heads_i)
                            .arg(&dim_i);
                    }
                );
            }

            let past_k_ptr = if has_past_key {
                cuptr(inputs[3].data_ptr::<u8>() as *const c_void)
            } else {
                0
            };
            let past_v_ptr = if has_past_value {
                cuptr(inputs[4].data_ptr::<u8>() as *const c_void)
            } else {
                0
            };
            for (current, past, present) in [
                (k_ptr, past_k_ptr, present_k_ptr),
                (v_ptr, past_v_ptr, present_v_ptr),
            ] {
                if past != 0 && past == present && past_capacity == present_capacity {
                    launch_1d!(
                        self.runtime,
                        prep_module,
                        prep_src,
                        append_entry,
                        batch * self.kv_num_heads * k_seq * dim,
                        builder,
                        {
                            builder
                                .arg(&current)
                                .arg(&present)
                                .arg(&past_lengths_gpu)
                                .arg(&batch_i)
                                .arg(&k_seq_i)
                                .arg(&kv_heads_i)
                                .arg(&dim_i)
                                .arg(&present_capacity_i);
                        }
                    );
                } else {
                    launch_1d!(
                        self.runtime,
                        prep_module,
                        prep_src,
                        build_entry,
                        expected_cache_shape.iter().product::<usize>(),
                        builder,
                        {
                            builder
                                .arg(&current)
                                .arg(&past)
                                .arg(&present)
                                .arg(&past_lengths_gpu)
                                .arg(&batch_i)
                                .arg(&k_seq_i)
                                .arg(&kv_heads_i)
                                .arg(&dim_i)
                                .arg(&past_capacity_i)
                                .arg(&present_capacity_i);
                        }
                    );
                }
            }

            if self.do_rotary {
                let interleaved_i: i32 = self.rotary_interleaved.into();
                for (tensor, positions, seq_i, heads, capacity, current_offset) in [
                    (q_bnsh, query_starts_gpu, q_seq_i, heads_i, q_seq_i, 0i32),
                    (
                        present_k_ptr,
                        past_lengths_gpu,
                        k_seq_i,
                        kv_heads_i,
                        present_capacity_i,
                        1i32,
                    ),
                ] {
                    let count =
                        batch * (heads as usize) * (seq_i as usize) * (rotary_dim_usize / 2);
                    launch_1d!(
                        self.runtime,
                        prep_module,
                        prep_src,
                        rope_entry,
                        count,
                        builder,
                        {
                            builder
                                .arg(&tensor)
                                .arg(&cos_ptr)
                                .arg(&sin_ptr)
                                .arg(&positions_ptr)
                                .arg(&positions)
                                .arg(&batch_i)
                                .arg(&seq_i)
                                .arg(&heads)
                                .arg(&dim_i)
                                .arg(&rotary_dim)
                                .arg(&capacity)
                                .arg(&current_offset)
                                .arg(&cache_rows)
                                .arg(&interleaved_i)
                                .arg(&rope_cache_is_half);
                        }
                    );
                }
            }
        }

        let scale = self
            .scale
            .filter(|&scale| scale != 0.0)
            .unwrap_or_else(|| 1.0 / (dim as f32).sqrt());
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let score_elements = (batch as u64)
                .saturating_mul(self.num_heads as u64)
                .saturating_mul(q_seq as u64)
                .saturating_mul(attention_sequence_length as u64);
            let qk_flops = score_elements.saturating_mul(dim as u64).saturating_mul(2);
            let pv_flops = score_elements.saturating_mul(dim as u64).saturating_mul(2);
            let softmax_flops = score_elements.saturating_mul(4).saturating_add(
                (batch as u64)
                    .saturating_mul(self.num_heads as u64)
                    .saturating_mul(q_seq as u64),
            );
            qk_flops
                .saturating_add(pv_flops)
                .saturating_add(softmax_flops)
        });
        let read_path = match attention_route {
            GqaAttentionRoute::Fused => KvCachePath::FlashPrefillRead,
            GqaAttentionRoute::DecodeF32 => KvCachePath::F32DecodeRead,
            GqaAttentionRoute::DecodeF16 => KvCachePath::Fp16DecodeRead,
            GqaAttentionRoute::DecodeBf16 => KvCachePath::Bf16DecodeRead,
            GqaAttentionRoute::ReferenceF32 => KvCachePath::ReferenceRead,
            GqaAttentionRoute::BlasSoftmax => KvCachePath::BlasSoftmaxRead,
        };
        self.kv_strides.require_converted_path_support(read_path)?;
        if attention_route == GqaAttentionRoute::Fused {
            nxrt_ep_api::record_kernel_variant!(
                "attention_flash_fused",
                "fused flash attention: backend={:?}, dtype={:?}, q_seq={}, \
                 valid_seq_len={}, head_dim={} passed the fused-support + measured-win gates",
                self.backend,
                q.dtype,
                q_seq,
                attention_sequence_length,
                dim
            );
            flash_attention::run(
                &self.runtime,
                q.dtype,
                self.num_heads,
                self.kv_num_heads,
                true,
                batch,
                q_seq,
                attention_sequence_length,
                present_capacity,
                dim,
                self.num_heads / self.kv_num_heads,
                scale,
                q_bnsh,
                present_k_ptr,
                present_v_ptr,
                attention_out,
                0,
                0,
                totals_gpu,
                query_starts_gpu,
                local_window_i,
                self.softcap,
                &self.kv_strides,
            )?;
        } else if attention_route == GqaAttentionRoute::DecodeF32 {
            nxrt_ep_api::record_kernel_variant!(
                "attention_gqa_decode_f32_splitk",
                "capture-safe f32 split-K single-token decode: q_seq={}, head_dim={}; \
                 active split count (1/2/4/8/16, max {}) is chosen on-device; \
                 flash backend={:?} not selected",
                q_seq,
                dim,
                gqa_decode::MAX_SPLITS,
                selected_backend
            );
            // Capture-safe split-K single-token GQA decode. Reads the valid
            // length on-device and borrows prepared partial states, so both
            // partial and merge launches record/replay inside a CUDA graph.
            gqa_decode::run(
                &self.runtime,
                batch,
                self.num_heads,
                self.kv_num_heads,
                q_seq,
                dim,
                present_capacity,
                self.num_heads / self.kv_num_heads,
                scale,
                q_bnsh,
                present_k_ptr,
                present_v_ptr,
                attention_out,
                totals_gpu,
                local_window_i,
                self.softcap,
                head_sink_ptr,
                decode_workspace,
            )?;
        } else if attention_route == GqaAttentionRoute::DecodeF16 {
            nxrt_ep_api::record_kernel_variant!(
                "attention_gqa_decode_fp16_splitk",
                "capture-safe fp16 split-K flash-decode: q_seq={}, even head_dim={} (<=512); \
                 active split count (up to {}) chosen on-device from the valid length \
                 and a host occupancy target that fills the multiprocessors",
                q_seq,
                dim,
                gqa_decode::MAX_SPLITS
            );
            // Capture-safe fp16 flash-decode sibling of the f32 `gqa_decode`
            // branch above. Same launcher signature/units; passes the fp16
            // device pointers for query/present-K/present-V/output. Reads the
            // valid length on-device from `totals_gpu` and allocates only
            // fixed-size dynamic shared memory, so it records/replays inside a
            // CUDA graph. Without flash prefill, unsupported split-K shapes
            // use cuBLASLt/softmax.
            gqa_decode_fp16::run(
                &self.runtime,
                batch,
                self.num_heads,
                self.kv_num_heads,
                q_seq,
                dim,
                present_capacity,
                self.num_heads / self.kv_num_heads,
                scale,
                q_bnsh,
                present_k_ptr,
                present_v_ptr,
                attention_out,
                totals_gpu,
                local_window_i,
                self.softcap,
                &self.kv_strides,
                decode_workspace,
            )?;
        } else if attention_route == GqaAttentionRoute::DecodeBf16 {
            nxrt_ep_api::record_kernel_variant!(
                "attention_gqa_decode_bf16_splitk",
                "capture-safe bf16 split-K flash-decode: q_seq={}, even head_dim={} (<=512); \
                 active split count (up to {}) chosen on-device from the valid length \
                 and a host occupancy target that fills the multiprocessors",
                q_seq,
                dim,
                gqa_decode::MAX_SPLITS
            );
            // Capture-safe bf16 flash-decode sibling of the fp16 branch above.
            // Same launcher signature/units and capture-safety contract; passes
            // the bf16 device pointers for query/present-K/present-V/output.
            // Reads the valid length on-device from `totals_gpu` and allocates
            // only fixed-size dynamic shared memory, so it records/replays inside
            // a CUDA graph.
            gqa_decode_bf16::run(
                &self.runtime,
                batch,
                self.num_heads,
                self.kv_num_heads,
                q_seq,
                dim,
                present_capacity,
                self.num_heads / self.kv_num_heads,
                scale,
                q_bnsh,
                present_k_ptr,
                present_v_ptr,
                attention_out,
                totals_gpu,
                local_window_i,
                self.softcap,
                &self.kv_strides,
                decode_workspace,
            )?;
        } else if attention_route == GqaAttentionRoute::ReferenceF32 {
            nxrt_ep_api::record_kernel_variant!(
                "attention_reference_f32",
                "f32 reference attention: flash backend={:?} for q_seq={}, valid_seq_len={}, \
                 head_dim={}; capture-safe gqa_decode does not support this shape",
                selected_backend,
                q_seq,
                attention_sequence_length,
                dim
            );
            let attention_rows = batch
                .checked_mul(self.num_heads)
                .and_then(|rows| rows.checked_mul(q_seq))
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: attention row count overflow".into(),
                    )
                })?;
            // Scores use an input-derived logical bound, independently of the
            // physical KV output stride. Metadata validation guarantees every
            // row's total fits this bound, including during captured replay.
            let scores_bytes =
                gqa_reference_scores_bytes(batch, self.num_heads, q_seq, score_stride)?;
            let score_stride_u64 = u64::try_from(score_stride).map_err(|_| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: score workspace stride exceeds uint64".into(),
                )
            })?;
            let score_scratch = gqa_carve(
                prepared_view,
                composite_layout.scores_offset,
                scores_bytes,
                "reference score matrix",
            )?;
            let attention_rows_u32 = u32::try_from(attention_rows).map_err(|_| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: attention row count exceeds u32".into(),
                )
            })?;
            let kv_heads_i = checked_i32(self.kv_num_heads, "KV head count")?;
            let group_i = checked_i32(
                self.num_heads / self.kv_num_heads,
                "query-to-KV head group size",
            )?;
            let func = self.runtime.nvrtc_function(
                PREP_MODULE,
                PREP_SRC,
                "gqa_attention_reference_f32",
            )?;
            let mut builder = self.runtime.stream().launch_builder(&func);
            builder
                .arg(&q_bnsh)
                .arg(&present_k_ptr)
                .arg(&present_v_ptr)
                .arg(&attention_out)
                .arg(&score_scratch)
                .arg(&totals_gpu)
                .arg(&batch_i)
                .arg(&heads_i)
                .arg(&kv_heads_i)
                .arg(&q_seq_i)
                .arg(&dim_i)
                .arg(&present_capacity_i)
                .arg(&score_stride_u64)
                .arg(&group_i)
                .arg(&scale)
                .arg(&local_window_i)
                .arg(&self.softcap)
                .arg(&head_sink_ptr);
            // SAFETY: the scratch and BNSH buffers are sized above, and the scalar
            // ABI matches `gqa_attention_reference_f32`.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (attention_rows_u32, 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|error| driver_err("launch GQA reference attention", error))?;
        } else {
            // Keep the emitted variant ID stable for existing kernel traces.
            nxrt_ep_api::record_kernel_variant!(
                "attention_phase2a",
                "cuBLASLt/softmax attention: dtype={:?}, q_seq={}, valid_seq_len={}, head_dim={}; \
                 did not select flash prefill or a capture-safe split-K decode kernel",
                q.dtype,
                q_seq,
                attention_sequence_length,
                dim
            );
            run_attention_blas_softmax(
                &self.runtime,
                dtype,
                self.num_heads,
                self.kv_num_heads,
                true,
                batch,
                q_seq,
                attention_sequence_length,
                dim,
                present_capacity,
                self.num_heads / self.kv_num_heads,
                scale,
                q_bnsh,
                present_k_ptr,
                present_v_ptr,
                attention_out,
                0,
                0,
                totals_gpu,
                query_starts_gpu,
                local_window_i,
                self.softcap,
                blas_softmax_scratch.ok_or_else(|| EpError::KernelFailed("cuda_ep GroupQueryAttention: cuBLASLt/softmax route has no checked caller scratch; reprepare the composite workspace for the selected attention geometry".into()))?,
            )?;
        }

        // For Sq==1 attention already wrote the BSH output in place, so the
        // BNSH->BSH transpose is skipped. Sq>1 still materialises via `out_bnsh`.
        if !single_token {
            let out_bnsh_ptr = out_bnsh.ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep GroupQueryAttention: internal BNSH output allocation missing".into(),
                )
            })?;
            launch_1d!(
                self.runtime,
                prep_module,
                prep_src,
                transpose_out_entry,
                outputs[0].numel(),
                builder,
                {
                    builder
                        .arg(&out_bnsh_ptr)
                        .arg(&output_ptr)
                        .arg(&batch_i)
                        .arg(&q_seq_i)
                        .arg(&heads_i)
                        .arg(&dim_i);
                }
            );
        }
        if !capturing {
            *warm_signature = capture_candidate;
        }
        Ok(())
    }

    /// Prepare-only planning (#747, #736): report the governed session-persistent
    /// composite workspace — packed Q/K/V projection staging, BSH↔BNSH
    /// transpose scratch, complete reference/general-half attention scratch, and
    /// omitted KV destinations — so the executor reserves it before request admission. Auto planning
    /// covers every valid length allowed by the input geometry; a shorter
    /// invocation may select fused while the common bound funds its fallback:
    ///
    /// - **Packed QKV staging** is reserved only when the query arrives packed
    ///   (both key/value inputs absent). When Q/K/V arrive already unpacked the
    ///   split scratch is never used, so it charges **zero**. The fp16/bf16 fused
    ///   single-token decode also skips the split, but planning cannot observe
    ///   its device-KV aliasing, so it conservatively reserves the (tiny,
    ///   `q_seq==1`) staging; every packed *prefill* genuinely splits.
    /// - **Attention scratch** covers every route reachable under the logical
    ///   length bound. Reference f32 reserves scores; general half/bf16 BlasSoftmax
    ///   reserves its scores and cuBLASLt workspace. Guaranteed fused and
    ///   dedicated decode routes reserve neither matrix nor BLAS scratch.
    /// - **BNSH transpose scratch** reserves Q for multi-token transpose, packed
    ///   extraction, or writable RoPE, and reserves output only for `q_seq > 1`.
    ///   Unpacked non-RoPE `q_seq == 1` reads Q and writes output directly, so
    ///   both transpose regions charge zero. Seq-major BSNH changes KV strides,
    ///   not the Q/output orientation, and therefore does not change this split.
    ///
    /// - **Hidden KV outputs** share the physical stride of any visible sibling.
    ///   When both are omitted, the input-derived logical bound funds both.
    ///
    /// Runtime remains responsible for complete input validation. The composite
    /// retains SessionPersistent capacity because deferred device-binding runs
    /// can return before completion: retiring a step lane there could add fresh
    /// admission to every token. Contents are temporary; retained backing avoids
    /// that churn without adding synchronization. The executor shares the peak
    /// across serial dispatches and admits growth against the same authority.
    fn composite_workspace_requirement(
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
        num_heads: usize,
        kv_num_heads: usize,
        do_rotary: bool,
        backend: GroupQueryAttentionBackend,
        compute_major: u32,
    ) -> Result<WorkspaceRequirement> {
        let Some(q) = inputs.first() else {
            return Ok(WorkspaceRequirement::NONE);
        };
        if q.shape.len() != 3 {
            return Ok(WorkspaceRequirement::NONE);
        }
        let (batch, q_seq, input_hidden) = (q.shape[0], q.shape[1], q.shape[2]);
        // Packed QKV is signalled by absent key/value inputs, mirroring `run`.
        let packed_qkv =
            inputs.get(1).is_none_or(|k| !k.present) && inputs.get(2).is_none_or(|v| !v.present);
        let head_dim = if packed_qkv {
            let packed_heads = num_heads + 2 * kv_num_heads;
            if packed_heads == 0 || input_hidden == 0 || input_hidden % packed_heads != 0 {
                return Ok(WorkspaceRequirement::NONE);
            }
            input_hidden / packed_heads
        } else {
            if num_heads == 0 || input_hidden == 0 || input_hidden % num_heads != 0 {
                return Ok(WorkspaceRequirement::NONE);
            }
            input_hidden / num_heads
        };
        if head_dim == 0 {
            return Ok(WorkspaceRequirement::NONE);
        }
        // Staging is charged only for packed QKV inputs, and only for dtypes this
        // kernel actually splits/stages (f32/f16/bf16). Its Q/K/V byte counts are
        // shape-derived and identical in `run`, so the layout offsets match.
        let element_size = q.dtype.byte_size();
        let want_staging = packed_qkv
            && element_size != 0
            && matches!(
                q.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            );
        let transpose_scratch = gqa_transpose_scratch(packed_qkv, do_rotary, q_seq);
        if AttentionDtype::from_onnx(q.dtype).is_err() {
            return Ok(WorkspaceRequirement::NONE);
        }
        let past_capacity = inputs
            .get(3)
            .filter(|past| past.present && past.shape.len() == 4)
            .map(|past| past.shape[2])
            .unwrap_or(0);
        let key_length = if packed_qkv {
            q_seq
        } else {
            inputs
                .get(1)
                .filter(|key| key.shape.len() == 3)
                .map(|key| key.shape[1])
                .unwrap_or(0)
        };
        let attention_scratch = gqa_attention_scratch(
            backend,
            compute_major,
            q.dtype,
            batch,
            num_heads,
            q_seq,
            head_dim,
            gqa_score_stride(past_capacity, key_length)?,
            inputs.get(11).is_some_and(|sink| sink.present),
        )?;
        let present_scratch = gqa_present_scratch(
            outputs,
            q.dtype,
            batch,
            kv_num_heads,
            head_dim,
            gqa_score_stride(past_capacity, key_length)?,
        )?;
        let layout = gqa_workspace_layout(
            batch,
            num_heads,
            q_seq,
            num_heads * head_dim,
            kv_num_heads * head_dim,
            element_size,
            want_staging,
            transpose_scratch.query,
            transpose_scratch.output,
            attention_scratch,
        )?
        .with_present_scratch(&present_scratch)?
        .with_metadata(batch)?;
        if layout.total_bytes == 0 {
            return Ok(WorkspaceRequirement::NONE);
        }
        Ok(WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(
                u64::try_from(layout.total_bytes).map_err(|_| {
                    EpError::KernelFailed(
                        "cuda_ep GroupQueryAttention: composite workspace does not fit u64".into(),
                    )
                })?,
            ),
            alignment: GQA_SCORES_ALIGN,
            lifetime: WorkspaceLifetime::SessionPersistent,
        })
    }
}

impl Kernel for GroupQueryAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        Self::composite_workspace_requirement(
            inputs,
            outputs,
            self.num_heads,
            self.kv_num_heads,
            self.do_rotary,
            self.backend,
            self.runtime.capabilities().compute_capability().0,
        )
        .map(nxrt_ep_api::WorkspacePreparation::Ready)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        // Eligibility is tied to the exact one-token, fixed-capacity, in-place
        // device-KV decode signature warmed by the most recent successful call.
        match self.capture_signature.lock() {
            Ok(signature) if signature.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "requires a warmed fixed-capacity aliased device-KV signature: either f32/fp16/bf16 q_seq==1 (split-K decode) or fp16/bf16 q_seq>1 (fused flash verify/prefill); the current signature was not warmed as capture-safe",
            ),
            Err(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "GroupQueryAttention capture signature is unavailable because its state lock was poisoned",
            ),
        }
    }
}

#[cfg(test)]
mod tests;

/// Static migration guard; actual sizing and binding behavior is tested above.
#[cfg(test)]
mod raw_allocation_guard {
    #[test]
    fn large_scratch_cannot_regain_private_allocation_slots() {
        let source = include_str!("group_query_attention.rs");
        let production = source.split("#[cfg(test)]\nmod tests").next().unwrap();
        for removed in [
            "NativeDeviceAllocation",
            "GqaMetadataWorkspace",
            "alloc_raw",
            "fn device_graph_resources",
        ] {
            assert!(
                !production.contains(removed),
                "GQA must not regain private allocation ownership: {removed}"
            );
        }
        for removed in [
            "PACKED_Q",
            "PACKED_K",
            "PACKED_V",
            "Q_BNSH",
            "OUT_BNSH",
            "PRESENT_K",
            "PRESENT_V",
            "SCORES",
        ] {
            let slot = format!("WS_{removed}");
            assert!(
                !production.contains(&slot),
                "large temporary slot {slot} must remain in prepared workspace"
            );
        }
    }
}
