//! Fused block-quantized CPU operators (`pkg.nxrt._private`, `since_version = 1`):
//!
//! 1. [`BlockQuantizedMultiMatMul`] (`OP_MULTI`): fuses `2..=8` sibling packed
//!    projections sharing one activation `x` (such as Q/K/V, Q/K/V + attention
//!    output gate, and mixed `Q4_K`/`Q6_K`/`Q8_0` banks) into a single
//!    `shard_limit`-bounded Rayon dispatch with 16-column-aligned L1/L2 tile reuse.
//! 2. [`BlockQuantizedSwiGLU`] (`OP_SWIGLU`): fuses packed `gate` + `up` +
//!    `SiLU(gate) * up` (+ optional packed `down` projection) using L1-resident
//!    `16 x 64` stack strips and reusable `WorkspaceLayout` hidden storage,
//!    eliminating 3–4 intermediate `[rows, N_ff]` tensor materializations per FFN.
//! 3. [`BlockQuantizedShortConv`] (`OP_SHORTCONV`): fuses packed `[B|C|X]` input
//!    projection, slice/split pre-gating (`B * X`), transpose `[B, S, H] -> [B, H, S]`,
//!    stateful causal depthwise 1-D convolution (`CausalConvWithState`), inverse
//!    transpose, post-gating (`C * conv`), and optional packed `out_proj` into
//!    reusable `WorkspaceLayout` buffers with 0-ULP bit parity.
//!
//! ## Canonical Arithmetic Contract
//!
//! Every node carries canonical `activation_arithmetic` / `block_layout_version`
//! metadata (`nxrt_ir::packed_arithmetic::ActivationArithmetic`), plus
//! optional per-bank `bank_arithmetics: Strings` so composite integer policies
//! (`q8_k` on `Q4_K`/`Q6_K`, `q8_0` on `Q8_0`) share the exact same operator
//! schemas. Both `unsupported_reason` and `create` fail closed whenever any bank
//! specifies non-`float32` arithmetic until its matching integer executor arm is
//! wired in.

use std::alloc::Layout;
use std::borrow::Cow;

use nxrt_ep_api::{
    CapacityRange, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceLayout, WorkspacePreparation, WorkspaceRequirement,
    WorkspaceView,
};
use nxrt_ir::causal_conv_with_state::Dilation;
use nxrt_ir::packed_arithmetic::ActivationArithmetic;
use nxrt_ir::{Attribute, DataType, Node};

use super::activations::silu_f32_chunk;
use super::block_quantized_matmul::Rows8Bank;
use super::block_quantized_matmul::{
    BlockFormat, PackedProjectionRows, choose_fused_col_chunk, optional_int_attr,
    project_col_strip_serial, required_positive_attr, run_bounded_fused_tiles,
};
use super::check_arity;
use super::decoded_projection::DecodedProjectionPlan;
use super::packed_projection::IntegerRowDot;
use crate::dtype::{
    output_direct_write_eligible, slice_byte_range, to_dense, to_dense_f32_widen,
    write_dense_f32_narrow,
};

pub const OP_MULTI: &str = "BlockQuantizedMultiMatMul";
pub const OP_SWIGLU: &str = "BlockQuantizedSwiGLU";
pub const OP_SHORTCONV: &str = "BlockQuantizedShortConv";

/// Maximum number of sibling banks supported by `BlockQuantizedMultiMatMul`.
pub const MAX_MULTI_BANKS: usize = 8;

/// Optional per-bank arithmetic override attribute (`Strings`), aligned 1-to-1
/// with `formats`. Defaults to `[ActivationArithmetic::from_node(node); formats.len()]`.
pub const BANK_ARITHMETICS_ATTR: &str = "bank_arithmetics";

/// Per-bank activation arithmetic mode parsed from canonical node attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedBankArithmetic {
    Float32,
    Q8_0,
    Q8K,
}

impl FusedBankArithmetic {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Q8_0 => "q8_0",
            Self::Q8K => "q8_k",
        }
    }

    fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw {
            "float32" => Ok(Self::Float32),
            "q8_0" => Ok(Self::Q8_0),
            "q8_k" => Ok(Self::Q8K),
            other => Err(format!(
                "unsupported bank arithmetic {other:?}; expected 'float32', 'q8_0', or 'q8_k'"
            )),
        }
    }
}

/// A bank's governed persistent rows8 repack, held for one execution.
type Rows8Weight = std::sync::Arc<super::weight_cache::GrantedWeight<Vec<u8>>>;

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: Every parallel tile writes exclusively to disjoint column/channel strips
// (`COL_ALIGN = 16` floats = 64-byte cache lines) within caller-validated buffers.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

fn op_err(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {detail}"))
}

fn parse_formats_attr(op: &str, node: &Node, expected_len: usize) -> Result<Vec<BlockFormat>> {
    let attr = node
        .attr("formats")
        .ok_or_else(|| op_err(op, "missing required strings attribute 'formats'"))?;
    let Attribute::Strings(raw_list) = attr else {
        return Err(op_err(op, "attribute 'formats' must be a list of strings"));
    };
    if raw_list.len() != expected_len {
        return Err(op_err(
            op,
            format!(
                "attribute 'formats' must have length {expected_len}, got {}",
                raw_list.len()
            ),
        ));
    }
    let mut formats = Vec::with_capacity(expected_len);
    for (idx, bytes) in raw_list.iter().enumerate() {
        let s = std::str::from_utf8(bytes).map_err(|_| {
            op_err(
                op,
                format!("attribute 'formats[{idx}]' must be valid UTF-8"),
            )
        })?;
        let fmt = BlockFormat::parse_projection(s)
            .map_err(|e| op_err(op, format!("invalid formats[{idx}]={s:?}: {e}")))?;
        formats.push(fmt);
    }
    Ok(formats)
}

/// Parse canonical node-level `ActivationArithmetic` plus optional `bank_arithmetics`.
fn parse_bank_arithmetics(
    op: &str,
    node: &Node,
    expected_banks: usize,
) -> Result<(ActivationArithmetic, Vec<FusedBankArithmetic>)> {
    let base = ActivationArithmetic::from_node(node).map_err(|detail| op_err(op, detail))?;
    let base_bank = match base {
        ActivationArithmetic::Float32 => FusedBankArithmetic::Float32,
        ActivationArithmetic::Q8_0 => FusedBankArithmetic::Q8_0,
        ActivationArithmetic::Q8K => FusedBankArithmetic::Q8K,
    };
    let arithmetics = match node.attr(BANK_ARITHMETICS_ATTR) {
        None => vec![base_bank; expected_banks],
        Some(Attribute::Strings(items)) => {
            if items.len() != expected_banks {
                return Err(op_err(
                    op,
                    format!(
                        "attribute '{BANK_ARITHMETICS_ATTR}' must have length {expected_banks}, got {}",
                        items.len()
                    ),
                ));
            }
            let mut parsed = Vec::with_capacity(expected_banks);
            for (idx, raw) in items.iter().enumerate() {
                let text = std::str::from_utf8(raw).map_err(|_| {
                    op_err(
                        op,
                        format!("attribute '{BANK_ARITHMETICS_ATTR}[{idx}]' must be valid UTF-8"),
                    )
                })?;
                parsed.push(FusedBankArithmetic::parse(text).map_err(|d| op_err(op, d))?);
            }
            parsed
        }
        Some(_) => {
            return Err(op_err(
                op,
                format!("attribute '{BANK_ARITHMETICS_ATTR}' must be a list of strings"),
            ));
        }
    };
    Ok((base, arithmetics))
}

fn activation_arithmetic(mode: FusedBankArithmetic) -> ActivationArithmetic {
    match mode {
        FusedBankArithmetic::Float32 => ActivationArithmetic::Float32,
        FusedBankArithmetic::Q8_0 => ActivationArithmetic::Q8_0,
        FusedBankArithmetic::Q8K => ActivationArithmetic::Q8K,
    }
}

/// Whether a fused bank may carry `arithmetic` for weight `format`; the same
/// admission [`bank_integer_dots`] enforces when a fused kernel is created.
pub(crate) fn bank_arithmetic_supported(
    arithmetic: ActivationArithmetic,
    format: BlockFormat,
) -> bool {
    IntegerRowDot::new(arithmetic, format).is_ok()
}

/// Per-bank integer executors (`None` = float32 bank). Every integer bank must
/// pair its arithmetic with a weight format that arithmetic implements
/// (`q8_k`: Q4_K/Q6_K, `q8_0`: Q4_0/Q8_0), otherwise admission fails closed.
fn bank_integer_dots(
    op: &str,
    arithmetics: &[FusedBankArithmetic],
    formats: &[BlockFormat],
) -> Result<Vec<Option<IntegerRowDot>>> {
    arithmetics
        .iter()
        .zip(formats)
        .enumerate()
        .map(|(idx, (&mode, &format))| {
            IntegerRowDot::new(activation_arithmetic(mode), format).map_err(|e| {
                op_err(
                    op,
                    format!(
                        "bank {idx} weight format {format:?} cannot use '{}' activation arithmetic ({e}); \
                         set {BANK_ARITHMETICS_ATTR}[{idx}] to an arithmetic that implements this format or 'float32'",
                        mode.as_str()
                    ),
                )
            })
        })
        .collect()
}

/// Distinct integer activation arithmetics in one operator (`q8_0`, `q8_k`).
const MAX_DISTINCT_ARITHMETICS: usize = 2;

/// Per-row stride and total bytes of `rows` activation rows of depth `k`
/// quantized under `dot`'s arithmetic.
fn quantized_geometry(
    op: &str,
    dot: IntegerRowDot,
    rows: usize,
    k: usize,
) -> Result<(usize, usize)> {
    let overflow = || {
        op_err(
            op,
            format!(
                "{} quantized activation storage for rows={rows}, K={k} overflows usize; reduce the batch or sequence length",
                dot.arithmetic().name()
            ),
        )
    };
    let stride = dot.activation_bytes(k).ok_or_else(overflow)?;
    Ok((stride, stride.checked_mul(rows).ok_or_else(overflow)?))
}

/// Declared quantized-activation workspace bytes for the integer banks in
/// `dots` consuming one `[rows, k]` input: one buffer per distinct arithmetic.
fn quantized_bytes(
    op: &str,
    dots: &[Option<IntegerRowDot>],
    rows: usize,
    k: usize,
) -> Result<usize> {
    let mut seen: [Option<ActivationArithmetic>; MAX_DISTINCT_ARITHMETICS] =
        [None; MAX_DISTINCT_ARITHMETICS];
    let mut total = 0usize;
    for dot in dots.iter().flatten() {
        if seen.contains(&Some(dot.arithmetic())) {
            continue;
        }
        let slot = seen.iter_mut().find(|slot| slot.is_none()).ok_or_else(|| {
            op_err(op, "more distinct integer activation arithmetics than q8_0 and q8_k; declare at most those two")
        })?;
        *slot = Some(dot.arithmetic());
        total = total
            .checked_add(quantized_geometry(op, *dot, rows, k)?.1)
            .ok_or_else(|| op_err(op, format!("quantized activation storage for rows={rows}, K={k} overflows usize; reduce the batch or sequence length")))?;
    }
    Ok(total)
}

/// One quantized copy of the activation rows per distinct integer arithmetic,
/// shared by every bank using it (quantize once per operator, not per bank),
/// carved from the operator's declared quantized-activation workspace.
struct QuantizedActivations<'a> {
    entries: [Option<(ActivationArithmetic, usize, &'a [u8])>; MAX_DISTINCT_ARITHMETICS],
}

impl<'a> QuantizedActivations<'a> {
    /// `storage` must hold at least [`quantized_bytes`] for the same `dots`,
    /// `rows` and `k`; every used byte is overwritten.
    fn new(
        op: &str,
        dots: &[Option<IntegerRowDot>],
        x: &[f32],
        rows: usize,
        k: usize,
        storage: &'a mut [u8],
    ) -> Result<Self> {
        let mut entries: [Option<(ActivationArithmetic, usize, &'a [u8])>;
            MAX_DISTINCT_ARITHMETICS] = [None; MAX_DISTINCT_ARITHMETICS];
        let mut rest = storage;
        for dot in dots.iter().flatten() {
            if entries
                .iter()
                .flatten()
                .any(|entry| entry.0 == dot.arithmetic())
            {
                continue;
            }
            let (stride, bytes) = quantized_geometry(op, *dot, rows, k)?;
            if rest.len() < bytes {
                return Err(op_err(
                    op,
                    format!(
                        "quantized activation workspace has {} bytes left but {} rows of K={k} need {bytes}; bind the workspace declared by workspace_requirement",
                        rest.len(),
                        dot.arithmetic().name()
                    ),
                ));
            }
            let (target, tail) = std::mem::take(&mut rest).split_at_mut(bytes);
            rest = tail;
            quantize_rows_into(*dot, x, rows, k, stride, target)?;
            let target: &'a [u8] = target;
            let slot = entries.iter_mut().find(|slot| slot.is_none()).ok_or_else(|| {
                op_err(op, "more distinct integer activation arithmetics than q8_0 and q8_k; declare at most those two")
            })?;
            *slot = Some((dot.arithmetic(), stride, target));
        }
        Ok(Self { entries })
    }

    fn rows(&self, arithmetic: ActivationArithmetic) -> (&'a [u8], usize) {
        let entry = self
            .entries
            .iter()
            .flatten()
            .find(|entry| entry.0 == arithmetic)
            .expect("every integer bank arithmetic is quantized before projection");
        (entry.2, entry.1)
    }
}

/// Quantize `rows` activation rows of depth `k` under `dot`'s arithmetic into
/// exactly `rows * stride` bytes of `target`. Runs in parallel across workers
/// during multi-row prefill while preserving deterministic error reporting.
fn quantize_rows_into(
    dot: IntegerRowDot,
    x: &[f32],
    rows: usize,
    k: usize,
    stride: usize,
    target: &mut [u8],
) -> Result<()> {
    if stride == 0 || rows == 0 {
        return Ok(());
    }
    let shard_limit = current_shard_limit();
    if rows >= 8 && rows.saturating_mul(k) >= 32 * 1024 && shard_limit > 1 {
        let rows_per_tile = rows.div_ceil(shard_limit).max(4);
        let num_tiles = rows.div_ceil(rows_per_tile);
        let target_base = target.as_mut_ptr() as usize;
        let first_err = std::sync::Mutex::new(None::<(usize, EpError)>);
        run_bounded_fused_tiles(shard_limit, num_tiles, |tile_idx| {
            let r_start = tile_idx * rows_per_tile;
            let r_end = (r_start + rows_per_tile).min(rows);
            for row in r_start..r_end {
                let values = &x[row * k..(row + 1) * k];
                // SAFETY: tiles partition `0..rows` into strictly disjoint `stride`-byte spans.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (target_base as *mut u8).add(row * stride),
                        stride,
                    )
                };
                if let Err(e) = dot.quantize(row, values, dst) {
                    let mut guard = first_err.lock().unwrap();
                    if guard.as_ref().is_none_or(|(prev, _)| row < *prev) {
                        *guard = Some((row, e));
                    }
                    break;
                }
            }
        });
        if let Some((_, e)) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        return Ok(());
    }
    for (row, (values, target)) in x
        .chunks_exact(k)
        .zip(target.chunks_exact_mut(stride))
        .take(rows)
        .enumerate()
    {
        dot.quantize(row, values, target)?;
    }
    Ok(())
}

/// Integer executor plus optional persistent rows8 repack for one bank.
#[derive(Clone, Copy)]
struct IntegerBankWeights<'w> {
    dot: IntegerRowDot,
    packed: &'w [u8],
    rows8: Option<&'w [u8]>,
    row_bytes: usize,
    /// Total output features of the bank (rows8 group geometry).
    n: usize,
}

impl<'w> IntegerBankWeights<'w> {
    fn new(
        dot: IntegerRowDot,
        format: BlockFormat,
        packed: &'w [u8],
        rows8: Option<&'w [u8]>,
        k: usize,
        n: usize,
    ) -> Self {
        Self {
            dot,
            packed,
            rows8,
            row_bytes: k.div_ceil(format.qk()) * format.block_bytes(),
            n,
        }
    }
}

/// Per-bank governed rows8 slots: `Some` only for explicit q8_k banks on
/// Q4_K weights whose `[n, k]` admits the rows8 repack.
type Rows8Banks = std::sync::Arc<Vec<Option<Rows8Bank>>>;

fn rows8_banks(
    memory: &crate::DerivedWeightMemory,
    integer: &[Option<IntegerRowDot>],
    formats: &[BlockFormat],
    dims: &[(usize, usize)],
) -> Rows8Banks {
    integer
        .iter()
        .zip(formats)
        .zip(dims)
        .map(|((dot, &format), &(k, n))| {
            dot.and_then(|dot| Rows8Bank::new(memory.clone(), dot.arithmetic(), format, k, n))
        })
        .collect::<Vec<_>>()
        .into()
}

fn share_rows8(banks: &Rows8Banks) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
    if banks.iter().any(Option::is_some) {
        Some(banks.clone())
    } else {
        None
    }
}

fn adopt_rows8(
    banks: &mut Rows8Banks,
    state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
) -> Result<bool> {
    let Ok(shared) = state.downcast::<Vec<Option<Rows8Bank>>>() else {
        return Ok(false);
    };
    if banks.len() != shared.len() {
        return Ok(false);
    }
    for (current, candidate) in banks.iter().zip(shared.iter()) {
        match (current, candidate) {
            (Some(current), Some(candidate)) if current.can_share_with(candidate)? => {}
            (None, None) => {}
            _ => return Ok(false),
        }
    }
    *banks = shared;
    Ok(true)
}

/// The persistent rows8 repack for a constant bank weight; `None` for
/// non-constant weights, ineligible banks, or a declined governed grant (the
/// bank then uses original-layout tiled dots with identical bits).
fn resolve_rows8(
    op: &'static str,
    bank: Option<&Rows8Bank>,
    constant: bool,
    view: &TensorView,
    packed: &[u8],
) -> Result<Option<Rows8Weight>> {
    match bank {
        Some(bank) if constant => bank.weight(op, view, packed),
        _ => Ok(None),
    }
}

fn constant_slot(constant_inputs: &[bool], slot: usize) -> bool {
    constant_inputs.get(slot).copied().unwrap_or(false)
}

/// Byte workspace region, declared in `f32` units like the other regions.
fn layout_bytes(op: &str, label: &str, bytes: usize) -> Result<Layout> {
    layout_f32(op, label, bytes.div_ceil(4))
}

/// Run `strip(col_start, col_len)` over `0..n` in bounded parallel column tiles
/// (or one serial strip), returning the first error.
fn run_col_strips(
    n: usize,
    rows: usize,
    k: usize,
    shard_limit: usize,
    scratch: &mut [f32],
    width: usize,
    strip: impl Fn(usize, usize, &mut [f32]) -> Result<()> + Sync,
) -> Result<()> {
    let Some(chunk_cols) = choose_fused_col_chunk(n, rows, k, shard_limit) else {
        return strip(0, n, scratch);
    };
    let count = scratch
        .len()
        .checked_div(width)
        .unwrap_or(0)
        .min(shard_limit);
    let slots =
        crate::scoped_scratch::ScratchSlots::new("packed projection", scratch, width, count)?;
    let failure = crate::scoped_scratch::DispatchFailure::new();
    super::block_quantized_matmul::run_indexed_tiles(
        shard_limit,
        n.div_ceil(chunk_cols),
        |shard, idx| {
            let start = idx * chunk_cols;
            let project = |buf: &mut [f32]| strip(start, (n - start).min(chunk_cols), buf);
            let result = if shard < count {
                // SAFETY: each logical shard drains strips sequentially and
                // all callbacks join before this workspace can be reused.
                unsafe { slots.with_slot(shard, project) }
            } else {
                project(&mut [])
            };
            failure.record(result);
        },
    );
    failure.finish()
}

/// Integer projection of a freshly produced `input [rows, k]` into
/// `dst [rows, n]`: quantizes `input` once into `storage` (after its producer
/// finished), then every output equals standalone integer `dot + bias`.
#[allow(clippy::too_many_arguments)]
fn project_integer_bank(
    op: &str,
    bank: IntegerBankWeights<'_>,
    input: &[f32],
    rows: usize,
    k: usize,
    bias: Option<&[f32]>,
    storage: &mut [u8],
    dst: SendMutPtr,
    shard_limit: usize,
) -> Result<()> {
    let dots = [Some(bank.dot)];
    let quantized = QuantizedActivations::new(op, &dots, input, rows, k, storage)?;
    let (activations, stride) = quantized.rows(bank.dot.arithmetic());
    let n = bank.n;
    run_col_strips(
        n,
        rows,
        k,
        shard_limit,
        &mut [],
        0,
        |col_start, col_len, _| {
            let ptr = dst;
            // SAFETY: column strips are disjoint and `dst` owns `rows * n` floats.
            unsafe {
                integer_col_strip(
                    bank,
                    activations,
                    stride,
                    rows,
                    bias,
                    col_start,
                    col_len,
                    n,
                    col_start,
                    ptr.0,
                )
            }
        },
    )
}

/// Integer counterpart of `project_col_strip_serial`: each output equals the
/// standalone BlockQuantizedMatMul integer result (`dot + bias`) bit for bit,
/// through the bank's persistent rows8 GEMM tiles when admitted.
///
/// # Safety
/// `dst_ptr` must be valid for exclusive writes at
/// `row * dst_stride + dst_col_offset + (0..col_len)` for every `row < rows`.
#[allow(clippy::too_many_arguments)]
unsafe fn integer_col_strip(
    bank: IntegerBankWeights<'_>,
    activations: &[u8],
    activation_stride: usize,
    rows: usize,
    bias: Option<&[f32]>,
    col_start: usize,
    col_len: usize,
    dst_stride: usize,
    dst_col_offset: usize,
    dst_ptr: *mut f32,
) -> Result<()> {
    let features = col_start..col_start + col_len;
    let emit = |row: usize, feature: usize, value: f32| {
        let value = value + bias.map_or(0., |bias| bias[feature]);
        // SAFETY: the caller owns this row/column strip exclusively.
        unsafe { *dst_ptr.add(row * dst_stride + dst_col_offset + feature - col_start) = value };
    };
    match bank.rows8 {
        Some(rows8) => bank.dot.strip_rows8(
            bank.packed,
            rows8,
            bank.row_bytes,
            bank.n,
            activations,
            activation_stride,
            rows,
            features,
            emit,
        ),
        None => bank.dot.strip(
            bank.packed,
            bank.row_bytes,
            activations,
            activation_stride,
            rows,
            features,
            emit,
        ),
    }
}

fn require_compute_dtype(op: &str, name: &str, got: DataType) -> Result<()> {
    if matches!(
        got,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        Ok(())
    } else {
        Err(op_err(
            op,
            format!(
                "{name} has unsupported dtype {got:?}; requires Float32, Float16, or BFloat16 activation storage"
            ),
        ))
    }
}

fn require_packed_weight<'a>(
    op: &str,
    name: &str,
    view: &'a TensorView<'a>,
    n: usize,
    k: usize,
    format: BlockFormat,
) -> Result<Cow<'a, [u8]>> {
    if view.dtype != DataType::Uint8 {
        return Err(op_err(
            op,
            format!("{name} must have dtype Uint8, got {:?}", view.dtype),
        ));
    }
    let expected_shape = [n, k.div_ceil(format.qk()), format.block_bytes()];
    if view.shape != expected_shape {
        return Err(op_err(
            op,
            format!(
                "{name} must have shape {expected_shape:?} for format {format:?}, got {:?}",
                view.shape
            ),
        ));
    }
    if view.is_contiguous() {
        let geom = crate::strided::validate_host_storage::<u8>(op, name, view)?;
        let elements = geom.elements();
        if elements == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        // SAFETY: `view.is_contiguous()` and `validate_host_storage::<u8>`
        // verify Host-accessible `Uint8` descriptor geometry and representable
        // byte span (`elements`); allocation bounds, initialization, and
        // lifetime for `'a` remain obligations of the owning EP's `TensorView`
        // backing contract, and `read_ranges` guards direct-write output aliasing.
        let slice = unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), elements) };
        return Ok(Cow::Borrowed(slice));
    }
    to_dense::<u8>(view).map(Cow::Owned)
}

fn read_optional_bias<'a>(
    op: &str,
    name: &str,
    inputs: &'a [TensorView<'a>],
    slot: usize,
    expected_dtype: DataType,
    expected_len: usize,
) -> Result<Option<Cow<'a, [f32]>>> {
    let Some(view) = inputs.get(slot).filter(|v| !v.is_absent()) else {
        return Ok(None);
    };
    require_compute_dtype(op, name, view.dtype)?;
    if view.dtype != expected_dtype {
        return Err(op_err(
            op,
            format!(
                "{name} dtype {:?} must match activation dtype {expected_dtype:?}",
                view.dtype
            ),
        ));
    }
    if view.shape != [expected_len] {
        return Err(op_err(
            op,
            format!(
                "{name} must have shape [{expected_len}], got {:?}",
                view.shape
            ),
        ));
    }
    Ok(Some(to_dense_f32_widen(op, view)?))
}

fn checked_prefix_rows(op: &str, shape: &[usize], expected_k: usize) -> Result<usize> {
    if shape.is_empty() || shape.last() != Some(&expected_k) {
        return Err(op_err(
            op,
            format!("activation shape {shape:?} must have rank >= 1 and last dim K={expected_k}"),
        ));
    }
    let prefix = &shape[..shape.len() - 1];
    if prefix.contains(&0) {
        return Ok(0);
    }
    prefix
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            op_err(
                op,
                format!("activation shape {shape:?} overflows row count"),
            )
        })
}

fn layout_f32(op: &str, label: &str, elements: usize) -> Result<Layout> {
    Layout::array::<f32>(elements).map_err(|_| {
        op_err(
            op,
            format!("{label} workspace of {elements} f32 elements exceeds addressable memory"),
        )
    })
}

fn requirement_from_layout<const R: usize>(
    layout: &WorkspaceLayout<R>,
) -> Result<WorkspaceRequirement> {
    let bytes = layout.bytes() as u64;
    Ok(WorkspaceRequirement {
        capacity: CapacityRange::exact(bytes),
        alignment: layout.alignment(),
        ..WorkspaceRequirement::NONE
    })
}

/// Initialize `len` zeroed `f32`s inside an exclusive bound `WorkspaceView`.
///
/// # Safety
/// `view` must be exclusively owned for `'s` and hold at least `len * 4` aligned bytes.
#[inline]
unsafe fn init_workspace_f32<'s>(view: WorkspaceView, len: usize) -> &'s mut [f32] {
    if len == 0 {
        return &mut [];
    }
    let ptr = view.ptr().0.cast::<f32>();
    // SAFETY: `WorkspaceLayout::bind` verified alignment and `>= len * 4` byte capacity.
    unsafe {
        std::ptr::write_bytes(ptr, 0, len);
        std::slice::from_raw_parts_mut(ptr, len)
    }
}

/// Initialize `len` zeroed bytes inside an exclusive bound `WorkspaceView`.
///
/// # Safety
/// `view` must be exclusively owned for `'s` and hold at least `len` bytes.
#[inline]
unsafe fn init_workspace_bytes<'s>(view: WorkspaceView, len: usize) -> &'s mut [u8] {
    if len == 0 {
        return &mut [];
    }
    let ptr = view.ptr().0.cast::<u8>();
    // SAFETY: `WorkspaceLayout::bind` verified `>= len` byte capacity.
    unsafe {
        if len >= 131_072 && !crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            let base = ptr as usize;
            const CHUNK: usize = 65_536;
            let num_chunks = len.div_ceil(CHUNK);
            crate::task_runtime::for_each_range(num_chunks, 1, |start, end| {
                let byte_start = start * CHUNK;
                let byte_end = (end * CHUNK).min(len);
                std::ptr::write_bytes((base as *mut u8).add(byte_start), 0, byte_end - byte_start);
            });
        } else {
            std::ptr::write_bytes(ptr, 0, len);
        }
        std::slice::from_raw_parts_mut(ptr, len)
    }
}

fn current_shard_limit() -> usize {
    DecodedProjectionPlan::for_current_pool(std::num::NonZeroUsize::new(1).unwrap()).shard_limit()
}

mod multi;
pub use multi::*;

mod swiglu;
pub use swiglu::*;

mod shortconv;
pub use shortconv::*;

mod gated;
use gated::GatedConv;
pub use gated::{GatedConvFactory, OP_GATED};

#[cfg(test)]
mod tests;
