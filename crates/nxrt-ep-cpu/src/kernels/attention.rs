//! Standard `ai.onnx::Attention` (opset 23–26): scaled dot-product attention
//! (SDPA) with multi-head / grouped-query head sharing, an optional additive or
//! boolean attention mask, causal masking, and an in-op KV cache
//! (`past_key`/`past_value` → `present_key`/`present_value`).
//!
//! This is the *standard* ONNX operator, distinct from the private
//! `pkg.nxrt._private::FusedAttention` fusion node (see [`super::fused_attention`]),
//! which only reproduces the plain `MatMul → scale → [+mask] → Softmax →
//! MatMul` core the optimizer fuses. Standard `Attention` is a richer op: it
//! reshapes 3D `(batch, seq, hidden)` inputs into heads, supports GQA/MQA head
//! sharing, concatenates a past KV cache, offset-aware causal masking, softcap,
//! and emits up to four outputs (`Y`, `present_key`, `present_value`,
//! `qk_matmul_output`).
//!
//! ## Semantics (per the spec's applied pattern)
//!
//! ```text
//! scores = (Q·√scale) · (K·√scale)ᵀ      # √scale folded into each operand so
//!                                        # extreme magnitudes don't overflow;
//!                                        # scale defaults to 1/sqrt(head_size)
//! scores = softcap · tanh(scores/softcap)  # only when softcap != 0
//! scores = scores + attn_bias            # attn_mask (add/-inf) and causal mask
//! probs  = softmax(scores, axis=-1)      # numerically stable; fully-masked → 0
//! Y      = probs · V
//! ```
//!
//! ## Versioning
//!
//! `Attention` was added at opset 23 and revised at opsets 24 and 25:
//!
//! * `nonpad_kv_seqlen` (7th input) — an external-cache per-batch valid-token
//!   count — is honored for v24+ and rejected for v23 (it did not exist there).
//! * Inclusive left/right sliding windows are supported from v25.
//!
//! `qk_matmul_output_mode` has the same meaning in each revision: `0` = raw QK, `1` = after
//! softcap (before mask), `2` = after mask+softcap, `3` = after softmax.
//!
//! ## Supported vs. unimplemented
//!
//! * Arithmetic/softmax use f32. The private storage-aware lowering retains
//!   Float32 Q/Y and independently typed Float32/Float16/BFloat16 K/V without
//!   changing the standard operator's type contract.
//! * `qk_matmul_output_mode`: modes **0, 1, 2, 3** implemented per spec; any
//!   other value errors.

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
    attention_window::{AttentionWindow, validate_attention_head_attributes},
};
use nxrt_ir::storage_attention::Metadata as StorageMetadata;
use nxrt_ir::{DataType, Node};
use std::borrow::Cow;

use super::check_arity;
use super::sdpa::{
    AttnBias, DenseOutput, NoBias, NoMask, QkCapture, QkCaptureStage, ScaleMode, SdpaConfig,
    SdpaTensors, StoragePlan, StorageTensors, can_use_f16_direct_bshd_avx512,
    can_use_f16_gqa_outer_avx512, sdpa_f32_into, sdpa_f32_windowed, sdpa_storage_uninit,
};
use crate::dtype::{to_dense_f32_widen, write_dense_f32_narrow};

pub(super) mod storage;
#[cfg(test)]
mod storage_tests;

/// f32 standard-`Attention` kernel carrying the resolved attributes.
pub struct AttentionKernel {
    /// Explicit score scale; `None` → default `1/sqrt(head_size)`.
    scale: Option<f32>,
    is_causal: bool,
    window: AttentionWindow,
    q_num_heads: Option<usize>,
    kv_num_heads: Option<usize>,
    capture: QkCaptureStage,
    /// Softcap value; `0.0` disables it.
    softcap: f32,
    /// The registered schema revision this kernel serves (23, 24 or 25).
    /// Controls `nonpad_kv_seqlen` acceptance (opset 24+ only).
    since_version: u32,
    storage: Option<StorageMetadata>,
}

/// Factory for [`AttentionKernel`], reading the standard-`Attention` attributes.
/// `since_version` selects the opset semantics.
pub struct AttentionFactory {
    pub since_version: u32,
}

/// Why this kernel cannot run a given `ai.onnx::Attention` node, if it cannot.
///
/// Answered at *claim* time: a rejection raised in the factory instead arrives
/// after ORT has compiled the node onto this EP and is a hard session failure
/// that no fallback recovers from. Implemented by running the factory's own
/// attribute parse, so the two cannot disagree.
fn unsupported_reason(node: &Node, opset: u64, q_rank: Option<usize>) -> Option<String> {
    attributes_from_node(node, opset as u32, q_rank)
        .err()
        .map(|e| e.to_string())
}

fn attributes_from_node(
    node: &Node,
    since_version: u32,
    q_rank: Option<usize>,
) -> Result<AttentionKernel> {
    nxrt_ir::storage_attention::validate_f32_softmax(node).map_err(EpError::KernelFailed)?;
    validate_attention_head_attributes(
        u64::from(since_version),
        q_rank,
        node.attr("q_num_heads").is_some(),
        node.attr("kv_num_heads").is_some(),
    )?;
    // Defensive, not load-bearing: ORT does not stamp this attribute (a
    // real session was instrumented to confirm it arrives absent). But both
    // ORT's kernels and ours read an explicit `scale = 0` as "use
    // 1/sqrt(head_size)" rather than literally, so a zero taken at face
    // value would zero every score silently. `> 0` is deliberately broader
    // than ORT's `== 0`, since a negative scale is meaningless.
    let scale = node
        .attr("scale")
        .and_then(|a| a.as_float())
        .filter(|s| *s > 0.0);
    let is_causal = node.attr("is_causal").and_then(|a| a.as_int()).unwrap_or(0) != 0;
    let q_num_heads = node
        .attr("q_num_heads")
        .and_then(|a| a.as_int())
        .map(|v| v as usize);
    let kv_num_heads = node
        .attr("kv_num_heads")
        .and_then(|a| a.as_int())
        .map(|v| v as usize);
    let qk_matmul_output_mode = node
        .attr("qk_matmul_output_mode")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    let softcap = node
        .attr("softcap")
        .and_then(|a| a.as_float())
        .unwrap_or(0.0);
    let capture = if node.domain() == nxrt_ir::RUNTIME_DOMAIN
        && node.op_type == nxrt_ir::storage_attention::WITH_LOG_NORMALIZER
    {
        if !matches!(node.outputs(), [Some(_), Some(_)])
            || node.attr("qk_matmul_output_mode").is_some()
        {
            return Err(EpError::KernelFailed(
                "AttentionWithLogNormalizer requires Y and log Z only, remove any qk_matmul_output_mode and bind both outputs".into(),
            ));
        }
        QkCaptureStage::LogNormalizer
    } else {
        QkCaptureStage::from_mode(qk_matmul_output_mode)?
    };
    Ok(AttentionKernel {
        scale,
        is_causal,
        window: AttentionWindow::from_node(node, u64::from(since_version))?,
        q_num_heads,
        kv_num_heads,
        capture,
        softcap,
        since_version,
        storage: None,
    })
}

impl QkCaptureStage {
    fn from_mode(mode: i64) -> Result<Self> {
        match mode {
            0 => Ok(Self::PostScale),
            1 => Ok(Self::PostSoftcap),
            2 => Ok(Self::PreSoftmax),
            3 => Ok(Self::PostSoftmax),
            _ => Err(EpError::KernelFailed(format!(
                "Attention: qk_matmul_output_mode {mode} is not supported (only 0, 1, 2, 3 are implemented)"
            ))),
        }
    }
}

pub struct StorageAttentionFactory;

impl KernelFactory for StorageAttentionFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        shapes: &[nxrt_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        let metadata = match StorageMetadata::from_node(node) {
            Ok(metadata) => metadata,
            Err(reason) => return Some(reason),
        };
        if let Some(reason) = unsupported_reason(
            node,
            u64::from(metadata.source_opset),
            shapes.first().map(Vec::len),
        ) {
            return Some(reason);
        }
        nxrt_ir::storage_attention::validate_input_types(node, |index| {
            input_dtypes.get(index).copied()
        })
        .err()
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let metadata = StorageMetadata::from_node(node).map_err(EpError::KernelFailed)?;
        let mut kernel = attributes_from_node(
            node,
            metadata.source_opset,
            input_shapes.first().map(Vec::len),
        )?;
        kernel.storage = Some(metadata);
        Ok(Box::new(kernel))
    }
}

impl KernelFactory for AttentionFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        shapes: &[nxrt_ir::Shape],
        _input_dtypes: &[nxrt_ir::DataType],
    ) -> Option<String> {
        unsupported_reason(
            node,
            u64::from(self.since_version),
            shapes.first().map(Vec::len),
        )
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(attributes_from_node(
            node,
            self.since_version,
            input_shapes.first().map(Vec::len),
        )?))
    }
}

#[cfg(test)]
#[test]
fn softmax_precision_agrees_at_claim_and_creation() {
    let mut node = Node::new(nxrt_ir::NodeId(0), "Attention", vec![], vec![]);
    for precision in [0, 1, 10, 11, 16] {
        node.attributes.insert(
            "softmax_precision".into(),
            nxrt_ir::Attribute::Int(precision),
        );
        for since_version in [23, 24, 25] {
            let factory = AttentionFactory { since_version };
            let denial = factory.unsupported_reason(&node, since_version.into(), &[], &[]);
            assert_eq!(denial.is_none(), precision == 1);
            if let Some(reason) = denial {
                assert!(reason.contains("softmax_precision"), "{reason}");
            }
            assert_eq!(factory.create(&node, &[]).is_ok(), precision == 1);
        }
    }
}

#[cfg(test)]
#[test]
fn attention25_rejects_head_attributes_for_rank_four() {
    let mut node = Node::new(nxrt_ir::NodeId(0), "Attention", vec![], vec![]);
    let shapes = [vec![1, 1, 1, 1]];
    for attr in ["q_num_heads", "kv_num_heads"] {
        node.attributes
            .insert(attr.into(), nxrt_ir::Attribute::Int(1));
        assert!(
            AttentionFactory { since_version: 24 }
                .create(&node, &shapes)
                .is_ok()
        );
        assert!(
            AttentionFactory { since_version: 25 }
                .create(&node, &shapes)
                .is_err()
        );
        assert!(
            unsupported_reason(&node, 25, Some(4))
                .unwrap()
                .contains("not valid for 4D Q")
        );
        assert!(unsupported_reason(&node, 25, Some(3)).is_none());
        node.attributes.clear();
    }
}

/// `[batch, heads, seq, dim]` dense f32 buffer with its resolved dims.
struct Bhsd<'a> {
    data: Cow<'a, [f32]>,
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
}

#[allow(
    clippy::large_enum_variant,
    reason = "Keep borrowed KV views on the stack, avoiding a decode-path allocation"
)]
enum AttentionKv<'a> {
    Dense {
        key: Bhsd<'a>,
        value: Bhsd<'a>,
    },
    Storage {
        key: storage::Cache<'a>,
        value: storage::Cache<'a>,
        compute: nxrt_ir::storage_attention::KvComputePrecision,
    },
}

impl<'a> AttentionKv<'a> {
    fn new(
        key: &'a TensorView<'_>,
        value: &'a TensorView<'_>,
        past: Option<(&'a TensorView<'_>, &'a TensorView<'_>)>,
        heads: Option<usize>,
        metadata: Option<StorageMetadata>,
        present: Option<[&'a mut [std::mem::MaybeUninit<f32>]; 2]>,
    ) -> Result<(Self, usize)> {
        if let Some(metadata) = metadata {
            let key = storage::Cache::new(key, past.map(|pair| pair.0), "K", heads)?;
            let value = storage::Cache::new(value, past.map(|pair| pair.1), "V", heads)?;
            let past_seq = key.past_seq();
            if past_seq != value.past_seq() {
                return Err(EpError::KernelFailed(
                    "StorageAttention: past K/V sequence lengths differ; bind paired histories from the same conversation step".into(),
                ));
            }
            return Ok((
                Self::Storage {
                    key,
                    value,
                    compute: metadata.compute,
                },
                past_seq,
            ));
        }
        let key = to_bhsd(key, "K", heads)?;
        let value = to_bhsd(value, "V", heads)?;
        let past_key = past
            .map(|pair| to_bhsd(pair.0, "past_key", heads))
            .transpose()?;
        let past_value = past
            .map(|pair| to_bhsd(pair.1, "past_value", heads))
            .transpose()?;
        let past_seq = past_key.as_ref().map_or(0, |past| past.seq);
        let mut destinations = present.into_iter().flatten();
        Ok((
            Self::Dense {
                key: concat_cache(past_key.as_ref(), key, "key", destinations.next())?,
                value: concat_cache(past_value.as_ref(), value, "value", destinations.next())?,
            },
            past_seq,
        ))
    }

    fn shapes(&self) -> ([usize; 4], [usize; 4]) {
        match self {
            Self::Dense { key, value } => (
                [key.batch, key.heads, key.seq, key.dim],
                [value.batch, value.heads, value.seq, value.dim],
            ),
            Self::Storage { key, value, .. } => (key.shape(), value.shape()),
        }
    }

    fn write_present(self, outputs: &mut [TensorMut<'_>]) -> Result<()> {
        match self {
            Self::Dense { key, value } => {
                if outputs.len() >= 2 {
                    // A present output may overlap either input. Snapshot both
                    // live sources before the first write. Joined buffers move.
                    let key = key.data.into_owned();
                    let value = (outputs.len() >= 3).then(|| value.data.into_owned());
                    write_dense_f32_narrow("Attention", &mut outputs[1], &key)?;
                    if let Some(value) = value {
                        write_dense_f32_narrow("Attention", &mut outputs[2], &value)?;
                    }
                }
            }
            Self::Storage { key, value, .. } => {
                if outputs.len() >= 2 {
                    key.write_present(&mut outputs[1])?;
                }
                if outputs.len() >= 3 {
                    value.write_present(&mut outputs[2])?;
                }
            }
        }
        Ok(())
    }
}

struct QView<'a> {
    data: std::borrow::Cow<'a, [f32]>,
    /// True when `data` is still in rank-3 BSHD `[batch, seq, heads, dim]`
    /// layout (only possible for rank-3 inputs with `seq > 1`).
    bshd: bool,
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
}

/// Zero-copy borrowed (for contiguous rank-4 or rank-3 Host Float32) view for Q.
/// For rank-3 `seq == 1`, `[batch, 1, heads * dim]` is already layout-identical
/// to `[batch, heads, 1, dim]`; for rank-3 `seq > 1`, `bshd` is set to `true`
/// so callers that natively consume BSHD avoid a 4 MB per-layer allocation and
/// transpose, while BHSD-only callers transpose lazily via [`transpose_bshd_to_bhsd`].
fn q_to_view<'a>(view: &'a TensorView<'_>, num_heads: Option<usize>) -> Result<QView<'a>> {
    let shape = view.shape;
    match shape.len() {
        4 => {
            let (batch, heads, seq, dim) = (shape[0], shape[1], shape[2], shape[3]);
            let data = to_dense_f32_widen("Attention", view)?;
            Ok(QView {
                data,
                bshd: false,
                batch,
                heads,
                seq,
                dim,
            })
        }
        3 => {
            let heads = num_heads.ok_or_else(|| {
                EpError::KernelFailed(
                    "Attention: 3D Q input requires the corresponding q_num_heads attribute".into(),
                )
            })?;
            if heads == 0 {
                return Err(EpError::KernelFailed(
                    "Attention: Q num_heads must be > 0".into(),
                ));
            }
            let (batch, seq, hidden) = (shape[0], shape[1], shape[2]);
            if hidden % heads != 0 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: 3D Q hidden size {hidden} is not divisible by num_heads {heads}"
                )));
            }
            let dim = hidden / heads;
            let data = to_dense_f32_widen("Attention", view)?;
            Ok(QView {
                data,
                bshd: seq > 1 && heads > 1,
                batch,
                heads,
                seq,
                dim,
            })
        }
        other => Err(EpError::KernelFailed(format!(
            "Attention: Q must be rank 3 or 4, got rank {other}"
        ))),
    }
}

fn transpose_bshd_to_bhsd(
    src: &[f32],
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
) -> Vec<f32> {
    let mut data = vec![0.0f32; batch * heads * seq * dim];
    for b in 0..batch {
        for s in 0..seq {
            let src_row = (b * seq + s) * heads * dim;
            for h in 0..heads {
                let dst_off = ((b * heads + h) * seq + s) * dim;
                data[dst_off..dst_off + dim]
                    .copy_from_slice(&src[src_row + h * dim..src_row + (h + 1) * dim]);
            }
        }
    }
    data
}

/// Borrow or materialize a K/V input as a dense `[batch, heads, seq, dim]` f32 buffer.
///
/// A 4D input `(batch, heads, seq, dim)` is read as-is. A 3D input
/// `(batch, seq, heads·dim)` is reshaped to `(batch, seq, heads, dim)` and
/// transposed to `(batch, heads, seq, dim)`; `num_heads` (from the
/// `q_num_heads`/`kv_num_heads` attributes) is required and must divide the
/// hidden size.
fn to_bhsd<'a>(view: &'a TensorView, name: &str, num_heads: Option<usize>) -> Result<Bhsd<'a>> {
    let shape = view.shape;
    match shape.len() {
        4 => {
            let (batch, heads, seq, dim) = (shape[0], shape[1], shape[2], shape[3]);
            let data = to_dense_f32_widen("Attention", view)?;
            Ok(Bhsd {
                data,
                batch,
                heads,
                seq,
                dim,
            })
        }
        3 => {
            let heads = num_heads.ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Attention: 3D {name} input requires the corresponding \
                     q_num_heads/kv_num_heads attribute"
                ))
            })?;
            if heads == 0 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: {name} num_heads must be > 0"
                )));
            }
            let (batch, seq, hidden) = (shape[0], shape[1], shape[2]);
            if hidden % heads != 0 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: 3D {name} hidden size {hidden} is not divisible by num_heads \
                     {heads}"
                )));
            }
            let dim = hidden / heads;
            let src = to_dense_f32_widen("Attention", view)?;
            let data = if seq > 1 && heads > 1 {
                Cow::Owned(transpose_bshd_to_bhsd(&src, batch, heads, seq, dim))
            } else {
                src
            };
            Ok(Bhsd {
                data,
                batch,
                heads,
                seq,
                dim,
            })
        }
        other => Err(EpError::KernelFailed(format!(
            "Attention: {name} must be rank 3 or 4, got rank {other}"
        ))),
    }
}

// Only lend unpublished output buffers to the dense computation when no
// live input (including mask and history) or other output can alias them.
fn direct_present(inputs: &[TensorView], outputs: &[TensorMut]) -> bool {
    let [y, k, v] = outputs else { return false };
    !super::outputs_may_overlap(k, v)
        && [k, v].into_iter().all(|out| {
            out.shape.len() == 4
                && out
                    .validate()
                    .is_ok_and(|len| crate::dtype::output_direct_write_eligible(out, len, &[]))
                && !super::outputs_may_overlap(out, y)
                && inputs
                    .iter()
                    .all(|i| i.is_absent() || !super::view_may_overlap_output(i, out))
        })
}

/// Concatenate an optional past cache `[batch, heads, past_seq, dim]` in front
/// of `cur` `[batch, heads, cur_seq, dim]` along the sequence axis, returning
/// the present cache `[batch, heads, past_seq+cur_seq, dim]`.
fn concat_cache<'a>(
    past: Option<&Bhsd<'_>>,
    cur: Bhsd<'a>,
    name: &str,
    destination: Option<&'a mut [std::mem::MaybeUninit<f32>]>,
) -> Result<Bhsd<'a>> {
    let Some(past) = past else {
        return Ok(cur);
    };
    if past.batch != cur.batch || past.heads != cur.heads || past.dim != cur.dim {
        return Err(EpError::KernelFailed(format!(
            "Attention: past_{name} dims (b={},h={},d={}) incompatible with current \
             (b={},h={},d={})",
            past.batch, past.heads, past.dim, cur.batch, cur.heads, cur.dim
        )));
    }
    let (batch, heads, dim) = (cur.batch, cur.heads, cur.dim);
    let overflow = || {
        EpError::KernelFailed(format!(
            "Attention: present_{name} size overflows, reduce the cache extent"
        ))
    };
    let total = past.seq.checked_add(cur.seq).ok_or_else(overflow)?;
    let plane = total.checked_mul(dim).ok_or_else(overflow)?;
    let len = batch
        .checked_mul(heads)
        .and_then(|n| n.checked_mul(plane))
        .ok_or_else(overflow)?;
    let fill = |dst: &mut [std::mem::MaybeUninit<f32>]| {
        if len != 0 {
            let past_plane = past.seq * dim;
            let cur_plane = cur.seq * dim;
            for (bh, out) in dst.chunks_exact_mut(plane).enumerate() {
                let (head, tail) = out.split_at_mut(past_plane);
                head.write_copy_of_slice(&past.data[bh * past_plane..bh * past_plane + past_plane]);
                tail.write_copy_of_slice(&cur.data[bh * cur_plane..bh * cur_plane + cur_plane]);
            }
        }
    };
    let data = if let Some(dst) = destination {
        if dst.len() != len {
            return Err(EpError::KernelFailed(format!(
                "Attention: present_{name} has {} elements, bind {len} for shape {:?}",
                dst.len(),
                [batch, heads, total, dim]
            )));
        }
        fill(dst);
        // SAFETY: each plane is fully written, including when one side is empty.
        Cow::Borrowed(unsafe { dst.assume_init_ref() })
    } else {
        let mut scratch = Vec::with_capacity(len);
        fill(&mut scratch.spare_capacity_mut()[..len]);
        // SAFETY: the same complete write initialized exactly len elements.
        unsafe { scratch.set_len(len) };
        Cow::Owned(scratch)
    };
    Ok(Bhsd {
        data,
        batch,
        heads,
        seq: total,
        dim,
    })
}

/// Keep the declared key extent separately for short-mask padding.
#[derive(Default)]
struct MaskLayout(crate::strided::BroadcastLayout);

impl MaskLayout {
    fn compact<'a>(
        &'a mut self,
        view: TensorView<'a>,
        outer: [usize; 3],
    ) -> Result<(TensorView<'a>, usize)> {
        let rank = view.shape.len();
        let keys = view.shape.last().copied().unwrap_or(usize::MAX);
        if rank > 4
            || view
                .shape
                .iter()
                .rev()
                .skip(1)
                .zip(outer.iter().rev())
                .any(|(&n, &needed)| n != 1 && n < needed)
        {
            return Err(EpError::KernelFailed(format!(
                "Attention: mask shape {:?} cannot cover batch, heads and queries {outer:?}, supply a scalar or up to four trailing axes with singleton broadcasts",
                view.shape
            )));
        }
        Ok((self.0.compact(view)?, keys))
    }
}

/// A compact mask and the number of logical keys it can address.
enum Mask<'a> {
    None,
    Float {
        data: Cow<'a, [f32]>,
        shape: &'a [usize],
        keys: usize,
    },
    Bool {
        data: Cow<'a, [u8]>,
        shape: &'a [usize],
        keys: usize,
    },
}

impl<'a> Mask<'a> {
    fn read((view, keys): &'a (TensorView<'_>, usize)) -> Result<Self> {
        let shape = view.shape;
        match view.dtype {
            DataType::Bool => Ok(Self::Bool {
                data: crate::dtype::borrow_dense_bool("Attention", view)?,
                shape,
                keys: *keys,
            }),
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float64 => {
                Ok(Self::Float {
                    data: to_dense_f32_widen("Attention", view)?,
                    shape,
                    keys: *keys,
                })
            }
            other => Err(EpError::KernelFailed(format!(
                "Attention: attn_mask dtype {other:?} not supported (expected bool or floating-point)"
            ))),
        }
    }

    fn bias(&self, b: usize, h: usize, i: usize, j: usize) -> f32 {
        match self {
            Mask::None => 0.0,
            Mask::Float { keys, .. } | Mask::Bool { keys, .. } if j >= *keys => f32::NEG_INFINITY,
            Mask::Float { data, shape, .. } => data[Self::offset(shape, b, h, i, j)],
            Mask::Bool { data, shape, .. } => {
                if data[Self::offset(shape, b, h, i, j)] != 0 {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            }
        }
    }

    /// Restrict one batch of storage bounds in place. Removed keys are
    /// provably hidden, even if a later row still needs the bias callback.
    fn tighten_boolean(
        data: &[u8],
        shape: &[usize],
        b: usize,
        limit: usize,
        rows: &mut [(usize, usize)],
    ) -> bool {
        if shape
            .iter()
            .rev()
            .nth(1)
            .is_none_or(|&queries| queries == 1)
        {
            // Causal and window endpoints are monotone within a batch.
            // Prove the broadcast padding run once over their union.
            let lo = rows[0].0;
            let hi = rows[rows.len() - 1].1.min(limit);
            if lo >= hi {
                rows.fill((0, 0));
                return true;
            }
            if let Some((start, end)) = Self::boolean_run(data, shape, b, 0, lo, hi) {
                for (lo, hi) in rows {
                    *lo = (*lo).clamp(start, end);
                    *hi = (*hi).clamp(start, end);
                }
                return true;
            }
            // With a common start the final row sees the hole. Sliding
            // windows may still each contain a single visible run.
            if rows[rows.len() - 1].0 == lo {
                return false;
            }
        }
        for (i, range) in rows.iter_mut().enumerate() {
            let (lo, hi) = *range;
            let hi = hi.min(limit);
            if lo >= hi {
                *range = (0, 0);
            } else if let Some(run) = Self::boolean_run(data, shape, b, i, lo, hi) {
                *range = run;
            } else {
                return false;
            }
        }
        true
    }

    /// Resolve the broadcast axes once per row. A hole requires the full
    /// bias hook. The caller has already clipped to the logical key extent.
    fn boolean_run(
        data: &[u8],
        shape: &[usize],
        b: usize,
        i: usize,
        lo: usize,
        hi: usize,
    ) -> Option<(usize, usize)> {
        let base = Self::offset(shape, b, 0, i, 0);
        if shape.last().is_none_or(|&n| n == 1) {
            return Some(if data[base] == 0 { (0, 0) } else { (lo, hi) });
        }
        boolean_span(&data[base..], lo, hi)
    }

    /// Row-major offset into a mask broadcastable to `[b, h, i, j]`. The mask
    /// may have rank 1..=4; missing leading dims broadcast, and any size-1 dim
    /// broadcasts.
    fn offset(shape: &[usize], b: usize, h: usize, i: usize, j: usize) -> usize {
        let full = [b, h, i, j];
        let rank = shape.len();
        let mut off = 0usize;
        for (k, &dim) in shape.iter().enumerate() {
            // Align the mask's trailing axes with [b, h, i, j].
            let logical = full[4 - rank + k];
            let idx = if dim == 1 { 0 } else { logical };
            off = off * dim + idx;
        }
        off
    }
}

/// Prove a single contiguous run, including an empty one. A hole
/// inside the run needs an explicit mask.
pub(crate) fn boolean_span(row: &[u8], lo: usize, hi: usize) -> Option<(usize, usize)> {
    let row = &row[lo..hi];
    let Some(end) = nonzero_end(row) else {
        return Some((lo, lo));
    };
    let start = row[..end].iter().position(|&x| x != 0)?;
    (!row[start..end].contains(&0)).then_some((lo + start, lo + end))
}

/// Skip fixed-capacity padding in cache-line chunks.
fn nonzero_end(mut row: &[u8]) -> Option<usize> {
    while let Some((rest, chunk)) = row.split_last_chunk::<64>()
        && *chunk == [0; 64]
    {
        row = rest;
    }
    row.iter().rposition(|&x| x != 0).map(|last| last + 1)
}

/// All lanes either share a complete cache or use external valid lengths.
/// Only the latter aligns queries against the end of each valid prefix.
enum KeyExtent<'a> {
    Full {
        past: usize,
    },
    External {
        lengths: Cow<'a, [i64]>,
        queries: i64,
        longest_lane: usize,
    },
}

impl<'a> KeyExtent<'a> {
    fn external(
        view: &'a TensorView<'_>,
        batch: usize,
        queries: usize,
        keys: usize,
        storage: Option<StorageMetadata>,
    ) -> Result<Self> {
        // Only the private storage operator admits narrow controls.
        let narrow = storage.is_some() && view.dtype == DataType::Int32;
        if (!narrow && view.dtype != DataType::Int64) || view.shape != [batch] {
            let dtype = if storage.is_some() {
                "INT32 or INT64"
            } else {
                "INT64"
            };
            return Err(EpError::KernelFailed(format!(
                "Attention: nonpad_kv_seqlen must be {dtype} [{batch}], one length per batch lane, got {:?} {:?}",
                view.dtype, view.shape
            )));
        }
        let lengths = if narrow {
            Cow::Owned(super::to_dense_i64(view)?)
        } else {
            crate::dtype::to_dense_borrowed::<i64>("Attention: nonpad_kv_seqlen", view)?
        };
        let mut longest_lane = 0;
        for (lane, &length) in lengths.iter().enumerate() {
            if length < 0 || length as u64 > keys as u64 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: nonpad_kv_seqlen[{lane}]={length} must be in 0..={keys}, supply a valid prefix of the current K/V tensors"
                )));
            }
            if length > lengths[longest_lane] {
                longest_lane = lane;
            }
        }
        let queries = i64::try_from(queries).map_err(|_| EpError::KernelFailed(format!(
            "Attention: query length {queries} exceeds INT64 positions, use a smaller query block"
        )))?;
        Ok(Self::External {
            lengths,
            queries,
            longest_lane,
        })
    }

    /// Valid key count and first query position. An external position can
    /// be negative even though the valid key count cannot.
    #[inline]
    fn lane(&self, b: usize, total: usize) -> (usize, i64) {
        match self {
            Self::Full { past } => (total, *past as i64),
            Self::External {
                lengths, queries, ..
            } => {
                let length = lengths[b];
                (length as usize, length - queries)
            }
        }
    }
}

struct AttnMaskBias<'a> {
    mask: &'a Mask<'a>,
    is_causal: bool,
    total_seq: usize,
    extent: KeyExtent<'a>,
}

impl AttnMaskBias<'_> {
    /// Exclusive end before any mask holes.
    fn row_end(&self, b: usize, i: usize, capacity: usize) -> usize {
        let (valid, offset) = self.extent.lane(b, self.total_seq);
        let mut end = capacity.min(valid);
        if self.is_causal {
            let frontier = offset.saturating_add(i as i64).saturating_add(1);
            end = end.min(usize::try_from(frontier.max(0)).unwrap_or(usize::MAX));
        }
        match self.mask {
            Mask::None => end,
            Mask::Float { keys, .. } | Mask::Bool { keys, .. } => end.min(*keys),
        }
    }
}

impl AttnBias for AttnMaskBias<'_> {
    #[inline]
    fn at(&self, b: usize, head: usize, i: usize, j: usize) -> f32 {
        let (valid, offset) = self.extent.lane(b, self.total_seq);
        if j >= valid || (self.is_causal && j as i64 > offset.saturating_add(i as i64)) {
            return f32::NEG_INFINITY;
        }
        self.mask.bias(b, head, i, j)
    }

    fn key_prefix(&self, capacity: usize, queries: std::ops::Range<usize>) -> usize {
        debug_assert!(capacity <= self.total_seq);
        if queries.is_empty() {
            return 0;
        }
        // Both padding and the causal frontier grow monotonically with
        // valid length. The last query of the longest lane bounds the block.
        let lane = match &self.extent {
            KeyExtent::Full { .. } => 0,
            KeyExtent::External {
                lengths,
                longest_lane,
                ..
            } => {
                if lengths.is_empty() {
                    return 0;
                }
                *longest_lane
            }
        };
        let capacity = self.row_end(lane, queries.end - 1, capacity);
        let Mask::Bool { data, shape, keys } = self.mask else {
            return capacity;
        };
        let Some(&width) = shape.last() else {
            return capacity;
        };
        if width == 0 {
            return 0;
        }
        // Broadcast repeats entire rows. Scan each stored row just once
        // and retain holes for the regular bias epilogue. A causal mask
        // usually has the widest visible prefix in the final row.
        let limit = width.min(capacity);
        let mut end = 0;
        let height = shape.iter().rev().nth(1).copied().unwrap_or(1);
        if height == 0 || (height != 1 && queries.end > height) {
            return capacity;
        }
        let range = if height == 1 { 0..1 } else { queries };
        for row in data.chunks_exact(height * width).flat_map(|plane| {
            plane[range.start * width..range.end * width]
                .chunks_exact(width)
                .rev()
        }) {
            if let Some(last) = nonzero_end(&row[end..limit]) {
                end += last;
                if end == limit {
                    break;
                }
            }
        }
        if width == 1 && end == 1 {
            capacity.min(*keys)
        } else {
            end
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    fn add_row(&self, b: usize, head: usize, i: usize, row: &mut [f32]) {
        debug_assert!(row.len() <= self.total_seq);
        let end = self.row_end(b, i, row.len());
        let shape = match self.mask {
            Mask::None => &[][..],
            Mask::Float { shape, .. } | Mask::Bool { shape, .. } => *shape,
        };
        let (active, padded) = row.split_at_mut(end);
        for score in padded {
            *score += f32::NEG_INFINITY;
        }
        if active.is_empty() {
            return;
        }
        let base = Mask::offset(shape, b, head, i, 0);
        match self.mask {
            Mask::None => {
                for score in active {
                    *score += 0.0;
                }
            }
            _ if shape.last().is_none_or(|&n| n == 1) => {
                let offset = self.mask.bias(b, head, i, 0);
                for score in active {
                    *score += offset;
                }
            }
            Mask::Float { data, .. } => {
                for (score, &offset) in active.iter_mut().zip(&data[base..base + end]) {
                    *score += offset;
                }
            }
            Mask::Bool { data, .. } => {
                for (score, &keep) in active.iter_mut().zip(&data[base..base + end]) {
                    *score += if keep != 0 { 0.0 } else { f32::NEG_INFINITY };
                }
            }
        }
    }
}

struct WindowMaskBias<'a> {
    mask: &'a Mask<'a>,
    q_seq: usize,
    bounds: &'a [(usize, usize)],
}

impl AttnBias for WindowMaskBias<'_> {
    #[inline]
    fn at(&self, b: usize, head: usize, i: usize, j: usize) -> f32 {
        let (start, end) = self.bounds[b * self.q_seq + i];
        if j >= start && j < end {
            self.mask.bias(b, head, i, j)
        } else {
            f32::NEG_INFINITY
        }
    }
}

impl AttentionKernel {
    fn storage_plan(&self, inputs: &[TensorMetadata<'_>], capture: bool) -> Result<StoragePlan> {
        if inputs.len() < 3 || inputs[..3].iter().any(|input| !input.present) {
            return Err(EpError::KernelFailed(
                "StorageAttention: workspace preparation requires present Q, K and V metadata; bind all three operands before preparing the operation".into()
            ));
        }
        validate_attention_head_attributes(
            u64::from(self.since_version),
            Some(inputs[0].shape.len()),
            self.q_num_heads.is_some(),
            self.kv_num_heads.is_some(),
        )?;
        let q = storage::tensor_shape(inputs[0].shape, "Q", self.q_num_heads)?.0;
        let has_key = inputs.get(4).is_some_and(|input| input.present);
        let has_value = inputs.get(5).is_some_and(|input| input.present);
        if has_key != has_value {
            return Err(EpError::KernelFailed(
                "StorageAttention: past_key/past_value metadata must be paired; bind both caches or omit both before workspace preparation".into()
            ));
        }
        let cache_shape = |slot: usize, past: usize, name: &str| {
            let current = storage::tensor_shape(inputs[slot].shape, name, self.kv_num_heads)?.0;
            let previous = if has_key {
                if inputs[slot].dtype != inputs[past].dtype {
                    return Err(EpError::KernelFailed(format!(
                        "StorageAttention: {name} and past cache dtypes {:?}/{:?} differ; retain the configured history dtype before workspace preparation",
                        inputs[slot].dtype, inputs[past].dtype
                    )));
                }
                Some(storage::tensor_shape(inputs[past].shape, name, self.kv_num_heads)?.0)
            } else {
                None
            };
            storage::joined_shape(current, previous, name)
        };
        StoragePlan::new(q, cache_shape(1, 4, "K")?, cache_shape(2, 5, "V")?, capture)
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        check_arity("Attention", inputs, outputs, 3, 7, 1)?;
        let reduced = self.capture == QkCaptureStage::LogNormalizer;
        if reduced && (outputs.len() != 2 || outputs.iter().any(|o| o.dtype != DataType::Float32)) {
            return Err(EpError::KernelFailed(
                "AttentionWithLogNormalizer requires two FP32 outputs, bind Y and log Z".into(),
            ));
        }
        if self.storage.is_some()
            && (inputs[0].dtype != DataType::Float32 || outputs[0].dtype != DataType::Float32)
        {
            return Err(EpError::KernelFailed(format!(
                "StorageAttention: Q/Y must remain Float32, got {:?}/{:?}; narrow K/V storage without narrowing query arithmetic",
                inputs[0].dtype, outputs[0].dtype
            )));
        }

        let q_rank = inputs[0].shape.len();
        validate_attention_head_attributes(
            u64::from(self.since_version),
            Some(q_rank),
            self.q_num_heads.is_some(),
            self.kv_num_heads.is_some(),
        )?;
        let QView {
            data: mut q_data,
            bshd: mut q_is_bshd,
            batch: q_batch,
            heads: q_heads,
            seq: q_seq,
            dim: head_size,
        } = q_to_view(&inputs[0], self.q_num_heads)?;

        // Optional past KV cache (inputs 4 and 5). They must be used together.
        // Presence is decided by input-slot binding (a null "absent" view for an
        // omitted optional input), NOT by an empty shape — a genuinely present
        // rank-0 tensor also has an empty shape but must not be treated as
        // absent.
        let has_past_key = inputs.len() > 4 && !inputs[4].is_absent();
        let has_past_value = inputs.len() > 5 && !inputs[5].is_absent();
        if has_past_key != has_past_value {
            return Err(EpError::KernelFailed(
                "Attention: past_key and past_value must be provided together".into(),
            ));
        }

        // `nonpad_kv_seqlen` (7th input, opset 24+): per-batch count of valid
        // (non-padding) KV tokens, used when the KV cache lives outside the op.
        // It shifts the causal frontier by `nonpad_kv_seqlen[b] - q_seq` and is
        // mutually exclusive with an in-op past cache.
        let has_nonpad = inputs.len() > 6 && !inputs[6].is_absent();
        if has_nonpad && self.since_version < 24 {
            return Err(EpError::KernelFailed(
                "Attention: the optional `nonpad_kv_seqlen` input was added in opset 24 and is \
                 not valid for opset 23"
                    .into(),
            ));
        }
        if has_nonpad && (has_past_key || has_past_value) {
            return Err(EpError::KernelFailed(
                "Attention: `nonpad_kv_seqlen` must not be used together with past_key/past_value \
                 (external vs. in-op KV cache)"
                    .into(),
            ));
        }
        // Standard `ai.onnx::Attention` on host Float32 with a persistent
        // fixed-stride / in-place BHSD KV cache binding can run directly on the
        // zero-copy storage path instead of allocating and copying the entire
        // growing KV history into `AttentionKv::Dense` on every decode token.
        // Guard both present outputs' BHSD stride layout and disjointness from
        // current K/V so exotic strided outputs or current-aliasing outputs
        // stay on the general `AttentionKv::Dense` path.
        let is_bhsd_kv_out = |out: &TensorMut<'_>| {
            out.dtype == DataType::Float32
                && out.device.is_host_accessible()
                && out.shape.len() == 4
                && out.strides.len() == 4
                && out.strides[3] == 1
                && out.strides[2] == out.shape[3] as i64
        };
        let in_place_f32_kv = self.storage.is_none()
            && has_past_key
            && inputs[0].dtype == DataType::Float32
            && inputs[1].dtype == DataType::Float32
            && inputs[2].dtype == DataType::Float32
            && inputs[4].dtype == DataType::Float32
            && inputs[5].dtype == DataType::Float32
            && outputs[0].dtype == DataType::Float32
            && outputs.len() >= 3
            && inputs[4].device.is_host_accessible()
            && inputs[5].device.is_host_accessible()
            && is_bhsd_kv_out(&outputs[1])
            && is_bhsd_kv_out(&outputs[2])
            && !super::view_may_overlap_output(&inputs[1], &outputs[1])
            && !super::view_may_overlap_output(&inputs[2], &outputs[1])
            && !super::view_may_overlap_output(&inputs[1], &outputs[2])
            && !super::view_may_overlap_output(&inputs[2], &outputs[2])
            && (!inputs[4].is_contiguous()
                || !outputs[1].is_contiguous()
                || std::ptr::eq(outputs[1].data_ptr_mut::<u8>(), inputs[4].data_ptr::<u8>()));
        let effective_storage = self.storage.or_else(|| {
            in_place_f32_kv.then_some(StorageMetadata {
                source_opset: self.since_version,
                compute: nxrt_ir::storage_attention::KvComputePrecision::Storage,
            })
        });
        let direct = effective_storage.is_none() && has_past_key && direct_present(inputs, outputs);
        let all_outputs = outputs;
        let (outputs, present) = if direct {
            let (y, pair) = all_outputs.split_at_mut(1);
            let [k, v] = pair else {
                unreachable!("checked output arity")
            };
            // SAFETY: direct_present proved both contiguous Host FP32 regions
            // aligned and disjoint from one another, Y and all inputs. Keep
            // them uninitialized until concat_cache fills every plane.
            let buffers = [k, v].map(|out| unsafe {
                std::slice::from_raw_parts_mut(
                    out.data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                    out.numel(),
                )
            });
            (y, Some(buffers))
        } else {
            (&mut *all_outputs, None)
        };
        let (operands, past_seq) = AttentionKv::new(
            &inputs[1],
            &inputs[2],
            has_past_key.then(|| (&inputs[4], &inputs[5])),
            self.kv_num_heads,
            effective_storage,
            present,
        )?;
        let (
            [key_batch, kv_heads, total_seq, key_dim],
            [value_batch, value_heads, value_seq, v_head_size],
        ) = operands.shapes();

        let batch = q_batch;

        if key_dim != head_size {
            return Err(EpError::KernelFailed(format!(
                "Attention: Q head_size {head_size} != K head_size {key_dim}"
            )));
        }
        if value_seq != total_seq {
            return Err(EpError::KernelFailed(format!(
                "Attention: present_key seq {total_seq} != present_value seq {value_seq}"
            )));
        }
        if key_batch != batch || value_batch != batch {
            return Err(EpError::KernelFailed(
                "Attention: Q, K, V must share the batch dimension".into(),
            ));
        }
        if value_heads != kv_heads {
            return Err(EpError::KernelFailed(format!(
                "Attention: K/V head counts differ ({kv_heads}/{value_heads}); bind the same KV-head geometry for both operands"
            )));
        }
        if kv_heads == 0 || q_heads % kv_heads != 0 {
            return Err(EpError::KernelFailed(format!(
                "Attention: q_num_heads {q_heads} must be a positive multiple of kv_num_heads \
                 {kv_heads} (MHA/GQA/MQA)"
            )));
        }
        let extent = if has_nonpad {
            KeyExtent::external(&inputs[6], batch, q_seq, total_seq, self.storage)?
        } else {
            KeyExtent::Full { past: past_seq }
        };
        let record = |outputs: &[TensorMut]| {
            crate::trace::record_kernel_metrics(inputs, outputs, || {
                // Dominant SDPA work: QKᵀ and probability·V MACs (two FLOPs each),
                // plus the standalone softmax estimate over every score.
                let score_elements = (batch as u64)
                    .saturating_mul(q_heads as u64)
                    .saturating_mul(q_seq as u64)
                    .saturating_mul(total_seq as u64);
                let qk_flops = score_elements
                    .saturating_mul(head_size as u64)
                    .saturating_mul(2);
                let pv_flops = score_elements
                    .saturating_mul(v_head_size as u64)
                    .saturating_mul(2);
                let softmax_flops = score_elements.saturating_mul(4).saturating_add(
                    (batch as u64)
                        .saturating_mul(q_heads as u64)
                        .saturating_mul(q_seq as u64),
                );
                qk_flops
                    .saturating_add(pv_flops)
                    .saturating_add(softmax_flops)
            })
        };

        let scale = self
            .scale
            .unwrap_or_else(|| 1.0 / (head_size as f32).sqrt());

        // Resolve the attention mask (input 3), if present. Presence is decided
        // by input-slot binding, so a rank-0 (scalar) mask is honored rather
        // than mistaken for an omitted input.
        let mut layout = MaskLayout::default();
        let compact;
        let mask = if inputs.len() > 3 && !inputs[3].is_absent() {
            compact = layout.compact(inputs[3], [batch, q_heads, q_seq])?;
            Mask::read(&compact)?
        } else {
            Mask::None
        };

        let bias = AttnMaskBias {
            mask: &mask,
            is_causal: self.is_causal,
            total_seq,
            extent,
        };
        let mut bounds = Vec::new();
        let mut storage_bounds_exact = false;
        if self.window.is_active()
            || (matches!(operands, AttentionKv::Storage { .. })
                && (self.is_causal || has_nonpad || matches!(mask, Mask::Bool { .. })))
        {
            bounds.reserve(batch * q_seq);
            for b in 0..batch {
                let (valid, offset) = bias.extent.lane(b, total_seq);
                for i in 0..q_seq {
                    bounds.push(self.window.key_range(
                        offset.saturating_add(i as i64),
                        valid,
                        self.is_causal,
                    ));
                }
            }
        }
        if matches!(operands, AttentionKv::Storage { .. }) && !bounds.is_empty() {
            storage_bounds_exact = match &mask {
                Mask::None => true,
                Mask::Bool { data, shape, keys }
                    if shape.len() < 3 || shape[shape.len() - 3] == 1 =>
                {
                    bounds
                        .chunks_exact_mut(q_seq)
                        .enumerate()
                        .all(|(b, rows)| Mask::tighten_boolean(data, shape, b, *keys, rows))
                }
                _ => false,
            };
        }
        let window_bias = WindowMaskBias {
            mask: &mask,
            q_seq,
            bounds: &bounds,
        };

        let cfg = SdpaConfig {
            // √scale folded into each operand (overflow-safe), matching the
            // spec's `Q*sqrt(scale)`, `K*sqrt(scale)` pattern.
            scale: ScaleMode::SplitSqrt(scale),
            softcap: (self.softcap != 0.0).then_some(self.softcap),
            // Causal + padding masking is expressed through `bias` above, so the
            // core's own causal path stays off.
            causal: false,
            past_seq: 0,
            causal_fill: f32::NEG_INFINITY,
        };
        let y_len = batch * q_heads * q_seq * v_head_size;
        let want_qk = reduced || outputs.len() >= 4;
        let storage_native_bshd = matches!(
            &operands,
            AttentionKv::Storage { key, value, compute }
                if can_use_f16_gqa_outer_avx512(q_seq, q_heads, key, value, *compute, want_qk)
                    || can_use_f16_direct_bshd_avx512(key, value, *compute, want_qk)
        );
        if q_is_bshd && !storage_native_bshd {
            q_data = std::borrow::Cow::Owned(transpose_bshd_to_bhsd(
                &q_data, batch, q_heads, q_seq, head_size,
            ));
            q_is_bshd = false;
        }
        outputs[0].validate()?;
        let direct_layout_ok =
            q_rank == 4 || (q_rank == 3 && (q_seq == 1 || q_heads == 1 || storage_native_bshd));
        let contiguous = outputs[0].is_contiguous();
        let token_major = cfg!(all(any(target_os = "macos", target_os = "ios"), not(miri)))
            && q_seq > 1
            && q_heads > 1
            && !want_qk
            && !self.window.is_active()
            && matches!(operands, AttentionKv::Dense { .. })
            && match q_rank {
                3 => contiguous,
                4 => {
                    let hidden = q_heads * v_head_size;
                    outputs[0].shape == [batch, q_heads, q_seq, v_head_size]
                        && outputs[0].strides
                            == [
                                (q_seq * hidden) as i64,
                                v_head_size as i64,
                                hidden as i64,
                                1,
                            ]
                }
                _ => false,
            };
        let writable = ((direct_layout_ok && contiguous) || token_major)
            && outputs[0].dtype == DataType::Float32
            && outputs[0].device.is_host_accessible()
            && outputs[0].numel() == y_len
            && (y_len == 0
                || (!outputs[0].data_ptr_mut::<f32>().is_null()
                    && outputs[0].data_ptr_mut::<f32>().is_aligned()))
            && {
                let out_start = outputs[0].data_ptr_mut::<u8>() as usize;
                let out_end = y_len
                    .checked_mul(size_of::<f32>())
                    .and_then(|bytes| out_start.checked_add(bytes));
                let disjoint_range = |start: usize, bytes: usize| {
                    let (Some(out_end), Some(end)) = (out_end, start.checked_add(bytes)) else {
                        return false;
                    };
                    out_end <= start || end <= out_start
                };
                let input_disjoint = |v: &TensorView<'_>| {
                    if v.is_absent() || v.numel() == 0 || !v.device.is_host_accessible() {
                        return true;
                    }
                    if v.shape.len() != v.strides.len() {
                        return false;
                    }
                    let mut last_elem = 0usize;
                    for (&dim, &stride) in v.shape.iter().zip(v.strides.iter()) {
                        let Ok(s) = usize::try_from(stride) else {
                            return false;
                        };
                        let Some(term) = (dim - 1).checked_mul(s) else {
                            return false;
                        };
                        let Some(next) = last_elem.checked_add(term) else {
                            return false;
                        };
                        last_elem = next;
                    }
                    let Some(span_bytes) = last_elem
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(v.dtype.byte_size()))
                    else {
                        return false;
                    };
                    disjoint_range(v.data_ptr::<u8>() as usize, span_bytes)
                };
                disjoint_range(
                    q_data.as_ptr() as usize,
                    q_data.len().saturating_mul(size_of::<f32>()),
                ) && inputs.iter().skip(1).all(input_disjoint)
            };
        let dense_tensors = |k, v| SdpaTensors {
            q: &q_data,
            k,
            v,
            batch,
            num_heads: q_heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq: total_seq,
            head_size,
            v_head_size,
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
        if writable
            && token_major
            && y_len > 0
            && let AttentionKv::Dense { key, value } = &operands
        {
            let tensors = dense_tensors(key.data.as_ref(), value.data.as_ref());
            // SAFETY: writable proves aligned, disjoint host storage. Both
            // accepted layouts cover exactly y_len densely packed BSHD slots.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    outputs[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                    y_len,
                )
            };
            if super::sdpa::try_sdpa_bshd(&tensors, &cfg, &bias, dst) {
                operands.write_present(outputs)?;
                record(all_outputs);
                return Ok(());
            }
        }
        let direct_out = writable && contiguous && direct_layout_ok;
        let y_is_bshd = direct_out && q_rank == 3 && q_seq > 1 && q_heads > 1;
        let mut y_owned = if direct_out {
            Vec::new()
        } else {
            vec![0.0f32; y_len]
        };
        // Keep capture private until every borrowed input has been consumed.
        let mut qk_out = if want_qk {
            let width = if reduced { 1 } else { total_seq };
            vec![0.0f32; batch * q_heads * q_seq * width]
        } else {
            Vec::new()
        };
        let qk_cap = want_qk.then_some(QkCapture {
            scores: &mut qk_out,
            stage: self.capture,
        });

        {
            let y_uninit: &mut [std::mem::MaybeUninit<f32>] = if direct_out {
                if y_len == 0 {
                    &mut []
                } else {
                    // SAFETY: validated aligned, non-null, contiguous, Host Float32
                    // output buffer disjoint from `q_data` and all inputs.
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                            y_len,
                        )
                    }
                }
            } else {
                // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`.
                let len = y_owned.len();
                unsafe {
                    std::slice::from_raw_parts_mut(
                        y_owned.as_mut_ptr().cast::<std::mem::MaybeUninit<f32>>(),
                        len,
                    )
                }
            };
            match &operands {
                AttentionKv::Dense { key, value } => {
                    let y = if direct_out {
                        DenseOutput::Fresh(y_uninit)
                    } else {
                        DenseOutput::Initialized(&mut y_owned)
                    };
                    let tensors = dense_tensors(key.data.as_ref(), value.data.as_ref());
                    if self.window.is_active() {
                        sdpa_f32_windowed(
                            &tensors,
                            &cfg,
                            &window_bias,
                            y.initialized(),
                            qk_cap,
                            &bounds,
                        );
                    } else {
                        sdpa_f32_into(&tensors, &cfg, &bias, &NoMask, y, qk_cap);
                    }
                }
                AttentionKv::Storage {
                    key,
                    value,
                    compute,
                } => {
                    let tensors = StorageTensors {
                        q: &q_data,
                        q_bshd: q_is_bshd,
                        y_bshd: y_is_bshd,
                        num_heads: q_heads,
                        q_seq,
                        k: key,
                        v: value,
                        compute_precision: *compute,
                    };
                    let bias: &dyn AttnBias = if storage_bounds_exact && !want_qk {
                        &NoBias
                    } else if self.window.is_active() {
                        &window_bias
                    } else {
                        &bias
                    };
                    let mut local_ws_buf: Vec<u64>;
                    let effective_ws = if workspace.is_some() || self.storage.is_some() {
                        workspace
                    } else {
                        let plan = StoragePlan::new(
                            [batch, q_heads, q_seq, head_size],
                            key.shape(),
                            value.shape(),
                            want_qk,
                        )?;
                        let req = plan.requirement();
                        let need = req.capacity.minimum() as usize;
                        if need == 0 {
                            None
                        } else {
                            let align = req.alignment.max(8);
                            local_ws_buf = vec![0u64; (need + align).div_ceil(8)];
                            let raw = local_ws_buf.as_mut_ptr().cast::<u8>();
                            let offset = raw.align_offset(align);
                            // SAFETY: `local_ws_buf` allocates at least `need + align` bytes and
                            // `offset < align`, preserving pointer provenance over `need` bytes.
                            let aligned = unsafe { raw.add(offset) };
                            Some(WorkspaceView::new(
                                nxrt_ep_api::DevicePtrMut(aligned.cast()),
                                need,
                            ))
                        }
                    };
                    sdpa_storage_uninit(
                        &tensors,
                        &cfg,
                        bias,
                        y_uninit,
                        qk_cap,
                        &bounds,
                        effective_ws,
                    )?;
                }
            }
        }

        // Publish present KV before writing staged `y_owned` into `outputs[0]`:
        // Both paths can retain borrowed references into `past_key`/
        // `past_value`/`k`/`v`, which could alias `outputs[0]` when `!direct_out`.
        // (`direct_out` already proved `outputs[0]` is disjoint from every input.)
        if !reduced {
            operands.write_present(outputs)?;
        }

        // Write Y, reshaping back to the rank of Q.
        if direct_out {
            // Already written directly into `outputs[0]`.
        } else if q_rank == 3 {
            // (batch, q_heads, q_seq, v_head_size) → (batch, q_seq, q_heads·v)
            let hidden = q_heads * v_head_size;
            let total_elems = batch * q_seq * hidden;
            if total_elems != 0
                && outputs[0].dtype == DataType::Float32
                && outputs[0].is_contiguous()
                && outputs[0].device.is_host_accessible()
                && outputs[0].numel() == total_elems
                && !outputs[0].data_ptr_mut::<f32>().is_null()
                && outputs[0].data_ptr_mut::<f32>().is_aligned()
            {
                // SAFETY: validated aligned contiguous Host Float32 output buffer.
                // Writing via raw `copy_nonoverlapping` into `&mut [MaybeUninit<f32>]`
                // stays sound on uninitialized `HostAllocator` outputs.
                let out_uninit = unsafe {
                    std::slice::from_raw_parts_mut(
                        outputs[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                        total_elems,
                    )
                };
                for b in 0..batch {
                    for s in 0..q_seq {
                        let dst_row = &mut out_uninit[(b * q_seq + s) * hidden..][..hidden];
                        for h in 0..q_heads {
                            let src = ((b * q_heads + h) * q_seq + s) * v_head_size;
                            // SAFETY: `y_owned` is distinct from `outputs[0]` (`direct_out == false`)
                            // and every head slice covers `v_head_size` aligned writable `f32`s.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    y_owned[src..src + v_head_size].as_ptr(),
                                    dst_row[h * v_head_size..].as_mut_ptr().cast::<f32>(),
                                    v_head_size,
                                );
                            }
                        }
                    }
                }
            } else {
                let mut y3 = vec![0.0f32; total_elems];
                for b in 0..batch {
                    for s in 0..q_seq {
                        let dst_row = &mut y3[(b * q_seq + s) * hidden..][..hidden];
                        for h in 0..q_heads {
                            let src = ((b * q_heads + h) * q_seq + s) * v_head_size;
                            dst_row[h * v_head_size..(h + 1) * v_head_size]
                                .copy_from_slice(&y_owned[src..src + v_head_size]);
                        }
                    }
                }
                write_dense_f32_narrow("Attention", &mut outputs[0], &y3)?;
            }
        } else {
            write_dense_f32_narrow("Attention", &mut outputs[0], &y_owned)?;
        }

        if want_qk {
            write_dense_f32_narrow(
                "Attention",
                &mut outputs[if reduced { 1 } else { 3 }],
                &qk_out,
            )?;
        }
        record(all_outputs);
        Ok(())
    }
}

impl Kernel for AttentionKernel {
    fn uses_workspace(&self) -> bool {
        self.storage.is_some()
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let requirement = if self.storage.is_some() {
            self.storage_plan(inputs, outputs.len() >= 4)?.requirement()
        } else {
            WorkspaceRequirement::NONE
        };
        Ok(WorkspacePreparation::Ready(requirement))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.run(inputs, outputs, context.workspace())
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests;
