//! Optional graph-only recording of an already compiled, routed Device plan.

use std::{any::Any, num::NonZeroUsize};

use crate::{EpError, Result, TensorMut, TensorView};

/// Native-private identity of a single retained recording attempt.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplaySubmission {
    pub stream: usize,
    pub plan: usize,
    pub slot: u64,
    pub generation: u64,
}

/// One compiled read-only past port and its writable present result.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReplayStatePair {
    pub past: usize,
    pub present: usize,
}

/// Physical storage for a retained, private fixed-capacity replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedReplayStorage {
    /// Record alternating, disjoint predecessors and successors.
    Separate,
    /// Require the exact compiled writer to certify bounded append access.
    Append,
}

/// Optional Native symbol `nxrt_query_device_append_v1`. Only 1 authorizes
/// the entire ordered set of (past, present) pairs on this exact ComputeInfo.
/// Positions and axis use compiled input order and the logical tensor axes.
/// The host seals contiguous INT64 positions starting at the committed length,
/// supplies identical private allocations for each pair, and retains them
/// exclusively through the fence. Other operands and pairs are disjoint.
/// The past descriptor is identity only. Use the output for all cache access.
/// Every execution path, including failures, may write only the corresponding
/// rows in each slab. Success must replace all those rows. Readers may see
/// only the committed prefix and newly initialized rows, never the stale tail.
/// No access may outlive completion. The query cannot execute or retain args.
#[cfg(feature = "ort-bridge")]
pub type QueryDeviceAppendV1 = unsafe extern "C" fn(
    *const nxrt_api::OrtNodeComputeInfo,
    *const ReplayStatePair,
    usize,
    usize,
    u32,
) -> u8;

/// Exact two-writer route returned only by the optional recurrent Replace v1 query.
#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentReplaceRouteV1 {
    pub convolution: ReplayStatePair,
    pub recurrent: ReplayStatePair,
    pub context_output: usize,
    pub convolution_scratch: ReplayScratchSpec,
    pub convolution_geometry: [usize; 2],
    pub recurrent_geometry: [usize; 3],
}

/// Exact one-entry retained paired-projection recurrent route. The version
/// fixes activation/result to port 0 and history/matrix pairs to ports 1/2.
#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PairedRecurrentRouteV1 {
    pub hidden: usize,
    pub channels: usize,
    pub heads: usize,
    pub head_width: usize,
    pub history: usize,
}

/// Fixed optional certificate for the enclosing four-egress grouped recording.
/// Only the exact recorded paired entry plus the surrounding FFN can issue it.
#[doc(hidden)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecurrentFfnRouteV1 {
    pub paired: PairedRecurrentRouteV1,
    pub ffn_width: usize,
}

impl RecurrentFfnRouteV1 {
    pub const ROUTED: usize = 8;
    pub const PAIRED_ENTRY: usize = 1;
    pub const LOAN_OFFSET: usize = 2;

    pub fn routed_widths(self) -> Option<[usize; Self::ROUTED]> {
        let h = self.paired.hidden;
        let f = self.ffn_width;
        (self.paired.workspace(1).is_some() && f > 0 && f.is_multiple_of(32))
            .then_some([h, h, h, h, f, f, f, h])
    }

    pub fn ordinary_slot(slot: usize) -> usize {
        if slot < Self::LOAN_OFFSET {
            slot
        } else {
            slot + PairedRecurrentRouteV1::RANGES
        }
    }
}

impl PairedRecurrentRouteV1 {
    pub const RANGES: usize = 8;
    pub const ALIGNMENT: usize = 64;

    /// Ordered dense FP32 destinations, retaining their true logical layout.
    pub fn workspace(self, rows: usize) -> Option<[Vec<usize>; Self::RANGES]> {
        let Self {
            hidden,
            channels,
            heads,
            head_width,
            ..
        } = self;
        let values = heads.checked_mul(head_width)?;
        if rows == 0
            || hidden == 0
            || values == 0
            || channels != values.checked_mul(3)?
            || !hidden.is_multiple_of(32)
            || !values.is_multiple_of(32)
        {
            return None;
        }
        let shapes = [
            vec![1, rows, channels.checked_add(values)?],
            vec![1, rows, heads.checked_mul(2)?],
            vec![1, channels, rows],
            vec![1, rows, heads, head_width],
            vec![1, rows, heads],
            vec![1, rows, heads],
            vec![1, channels, rows],
            vec![1, rows, heads, head_width],
        ];
        if shapes.iter().any(|shape| {
            nxrt_ir::checked_expected_bytes(nxrt_ir::DataType::Float32, shape)
                .is_none_or(|bytes| bytes > isize::MAX as usize)
        }) {
            return None;
        }
        Some(shapes)
    }
}

/// One private, ordered Device loan. This is passed only within the Rust
/// adapter and is not an ORT output or a plugin wire descriptor.
#[doc(hidden)]
pub struct PairedRecurrentLoan<'a> {
    pub slot: usize,
    pub submission: ReplaySubmission,
    pub tensor: TensorMut<'a>,
}

/// Physical capacity derives from a compiled boundary input's element count
/// and the actual typed intermediate. The slot is the compiled buffer sink.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayScratchSpec {
    pub slot: usize,
    pub source_input: usize,
    pub onnx_dtype: i32,
    /// Zero for a shape-preserving byte count, otherwise append this width.
    pub trailing_width: usize,
}

/// A signed Host input and its concrete bound for this submission.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayIndexSeal {
    pub input: usize,
    pub onnx_dtype: i32,
    pub rows: i64,
}

/// Native-private v4 query limit, independent of scratch and carry counts.
pub const REPLAY_INDEX_LIMIT: usize = 2;

/// A compiled Host index endpoint and the source of its valid range.
/// Private wire fields are validated before any allocation or staging.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayIndexSpec {
    pub input: usize,
    pub onnx_dtype: i32,
    bound: u32,
    rows: i64,
    output: usize,
    axis: usize,
}

impl ReplayIndexSpec {
    pub fn fixed(seal: ReplayIndexSeal) -> Self {
        Self {
            input: seal.input,
            onnx_dtype: seal.onnx_dtype,
            bound: 1,
            rows: seal.rows,
            ..Self::default()
        }
    }

    pub fn logical_output(input: usize, onnx_dtype: i32, output: usize, axis: usize) -> Self {
        Self {
            input,
            onnx_dtype,
            bound: 2,
            output,
            axis,
            ..Self::default()
        }
    }

    pub fn fixed_seal(self) -> Option<ReplayIndexSeal> {
        (self.bound == 1 && self.rows > 0 && self.output == 0 && self.axis == 0).then_some(
            ReplayIndexSeal {
                input: self.input,
                onnx_dtype: self.onnx_dtype,
                rows: self.rows,
            },
        )
    }

    pub fn output_axis(self) -> Option<(usize, usize)> {
        (self.bound == 2 && self.rows == 0).then_some((self.output, self.axis))
    }
}

/// Kernel-relative read of a previously produced public Device output.
#[derive(Clone, Copy, Debug)]
pub struct ReplayIndexAxis {
    pub data: usize,
    pub indices: usize,
    pub axis: usize,
    pub onnx_dtype: i32,
}

/// Unsubmitted or pending recording. Its owner retains the graph, loaded
/// command code and private resources until the issuing submission completes.
pub trait DeviceRecording: Any + Send {
    /// Resume validation and parameter recording on this slot, after the
    /// preceding attempt has been fenced by the Native host.
    ///
    /// # Safety
    /// The identity must come from the current retained submission. All
    /// backing used by the previous executable remains owned by that slot.
    unsafe fn begin_replay(&mut self, _submission: ReplaySubmission) -> Result<()> {
        Err(EpError::KernelFailed(
            "this graph recording cannot be reused; select an explicitly supported retained Device plan".into(),
        ))
    }

    /// # Safety
    /// Call once per certified attempt, after every entry has been recorded.
    /// An invocation-local recording is one-shot. A retained recording must
    /// be fenced on its exact stream and enter `begin_replay` for a new
    /// generation before another enqueue. Keep this object and every operand
    /// alive until the fence or quarantine them, including on error.
    unsafe fn enqueue(&mut self) -> Result<()>;
}

/// One graph-local recording requirement, not a Device wire descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedI64Shape {
    pub input: usize,
    pub value: nxrt_ir::ValueId,
    pub expected: Vec<i64>,
}

/// Bound the number and length of rank-one expectations at Compile.
pub const OWNED_I64_SHAPE_OPERAND_LIMIT: usize = 16;
pub const OWNED_I64_SHAPE_ELEMENT_LIMIT: usize = 5;

/// This kernel can record into a partition graph without eager execution or
/// reading device payloads. Only the exact private paired route admits loans.
pub trait DeviceRecordingKernel {
    #[doc(hidden)]
    fn paired_recurrent_route(&self) -> Option<PairedRecurrentRouteV1> {
        None
    }

    #[doc(hidden)]
    fn recurrent_ffn_route(&self) -> Option<RecurrentFfnRouteV1> {
        None
    }

    /// Append the exact paired recurrent region using all eight prepared loans.
    ///
    /// # Safety
    /// Views belong to the exact active retained submission; their Native
    /// owners are pinned through its fence or quarantine. Do not retain views
    /// or enqueue here.
    #[doc(hidden)]
    unsafe fn record_paired_recurrent(
        &self,
        _recording: &mut dyn DeviceRecording,
        _submission: ReplaySubmission,
        _inputs: &[TensorView<'_>],
        _outputs: &mut [TensorMut<'_>],
        _workspace: &mut [PairedRecurrentLoan<'_>; PairedRecurrentRouteV1::RANGES],
    ) -> Result<()> {
        Err(EpError::KernelFailed(
            "recorder has no certified paired recurrent workspace; compile the exact private route"
                .into(),
        ))
    }

    /// Kernel-relative input requiring an immutable rank-zero INT64 zero in
    /// the compiled Weight route. The adapter verifies its exact borrowed
    /// initializer before publishing the recording; no value is exposed here.
    fn owned_i64_zero_input(&self) -> Option<usize> {
        None
    }

    /// Exact bounded shape operands required by a structurally nominated
    /// strict Device rewrite. The adapter verifies the recorded value ID,
    /// rank-one INT64 payload and compiled Weight slot before publication.
    fn owned_i64_shape_inputs(&self) -> &[OwnedI64Shape] {
        &[]
    }

    /// A positional operand that must be certified by the Native host before
    /// any recording in this partition. `input` is relative to this kernel.
    fn index_seal(&self) -> Option<ReplayIndexSeal> {
        None
    }

    /// An alternative to the fixed-table seal for a logical output extent.
    fn index_output_axis(&self) -> Option<ReplayIndexAxis> {
        None
    }

    /// Start an empty graph on exactly the supplied active Device stream or
    /// reject it. No device computation may be enqueued here.
    fn begin_recording(&self, stream: NonZeroUsize) -> Result<Box<dyn DeviceRecording>>;

    /// Append this exact checked entry to the same graph, in routed order.
    /// Do not enqueue computation or retain the temporary Rust views.
    ///
    /// # Safety
    /// All views are from the active, certified submission. Backing may
    /// only be used when that submission enqueues and fences this graph.
    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()>;
}
