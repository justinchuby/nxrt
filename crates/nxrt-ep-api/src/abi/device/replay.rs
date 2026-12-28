use super::{super::device_submission::ActiveIndexSeal, *};
use crate::device_recording::{
    FixedReplayStorage, PairedRecurrentRouteV1, QueryDeviceAppendV1, REPLAY_INDEX_LIMIT,
    RecurrentFfnRouteV1, RecurrentReplaceRouteV1, ReplayIndexSeal, ReplayIndexSpec,
    ReplayScratchSpec, ReplayStatePair, ReplaySubmission,
};
use std::{
    cell::Cell,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_SLOT: AtomicU64 = AtomicU64::new(1);

// The lowered ComputeInfo is opaque to Native. Bound its descriptor exchange
// to 16 KiB on 64-bit hosts, independently of KV carries. Only the certified
// prefix is used to size Device backing from the plan's checked shape ceilings.
const MAX_SCRATCH_DESCRIPTORS: usize = 16 * 1024 / size_of::<ReplayScratchSpec>();

type QueryRetainedV3 = unsafe extern "C" fn(
    *const ort::OrtNodeComputeInfo,
    *const ReplayStatePair,
    usize,
    *mut ReplayScratchSpec,
    *mut usize,
    *mut ReplayIndexSeal,
) -> u8;

type QueryRetainedV4 = unsafe extern "C" fn(
    *const ort::OrtNodeComputeInfo,
    *const ReplayStatePair,
    usize,
    *mut ReplayScratchSpec,
    *mut usize,
    *mut ReplayIndexSpec,
    *mut usize,
) -> u8;

// Successful certification means a closed paired append and its prefix-bounded
// reader, with no adapter scratch. K/V carries are supplied in kernel order.
// The provider never writes the sealed positions or reads either uninitialized
// tail. It must not publish the K/V as anything other than these private carries.
type QueryFixedPairV1 = unsafe extern "C" fn(
    *const ort::OrtNodeComputeInfo,
    *const ReplayStatePair,
    usize,
    *mut FixedPairRoute,
) -> u8;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct FixedPairRoute {
    pub(super) key_update: usize,
    pub(super) value_update: usize,
    pub(super) query: usize,
    pub(super) positions: usize,
    pub(super) output: usize,
}

impl FixedPairRoute {
    const UNSET: Self = Self {
        key_update: usize::MAX,
        value_update: usize::MAX,
        query: usize::MAX,
        positions: usize::MAX,
        output: usize::MAX,
    };
}

fn query_scratch_route(
    pairs: &[ReplayStatePair],
    query: impl FnOnce(&[ReplayStatePair], &mut [ReplayScratchSpec], &mut usize) -> u8,
) -> Result<Option<Vec<ReplayScratchSpec>>> {
    let mut scratch = vec![ReplayScratchSpec::default(); MAX_SCRATCH_DESCRIPTORS];
    let mut count = scratch.len();
    if query(pairs, &mut scratch, &mut count) != 1 {
        return Ok(None);
    }
    if count == 0 || count > scratch.len() {
        return Err(kernel_error(format!(
            "retained Device query returned {count} scratch descriptors outside 1..={}; use a plugin that reports its complete compiled route within the Native scratch limit",
            scratch.len()
        )));
    }
    scratch.truncate(count);
    Ok(Some(scratch))
}

struct TypedScratch {
    source: usize,
    dtype: DataType,
    trailing_width: usize,
    paired: Option<(PairedRecurrentRouteV1, usize)>,
    corridor_width: Option<usize>,
}

impl TypedScratch {
    fn resolve(&self, inputs: &[TensorSpec]) -> Result<TensorSpec> {
        let input = &inputs[self.source];
        let shape = if let Some((route, slot)) = self.paired {
            let &[1, rows, hidden] = input.shape.as_slice() else {
                return Err(kernel_error(
                    "paired recurrent workspace requires [1, rows, hidden] activation",
                ));
            };
            if hidden != route.hidden {
                return Err(kernel_error(
                    "paired recurrent workspace activation width differs from its compiled route",
                ));
            }
            route.workspace(rows).and_then(|shapes| shapes.into_iter().nth(slot))
                .ok_or_else(|| kernel_error("paired recurrent workspace extent is not addressable; reduce logical row capacity"))?
        } else if let Some(width) = self.corridor_width {
            let &[1, rows, _] = input.shape.as_slice() else {
                return Err(kernel_error(
                    "closed recurrent/FFN scratch needs symbolic activation rows",
                ));
            };
            vec![1, rows, width]
        } else {
            let mut shape = input.shape.clone();
            if self.trailing_width != 0 {
                shape.push(self.trailing_width);
            }
            shape
        };
        let len = checked_expected_bytes(self.dtype, &shape)
            .filter(|&bytes| bytes != 0 && bytes <= isize::MAX as usize)
            .ok_or_else(|| kernel_error(format!(
                "retained {:?} scratch from input {} shape {:?} needs a nonempty addressable extent",
                self.dtype, self.source, input.shape
            )))?;
        Ok(TensorSpec {
            dtype: self.dtype,
            shape,
            len,
        })
    }
}

pub(super) struct ScratchLoans {
    slots: Vec<(Rc<DeviceBuffer>, TensorSpec)>,
    next: usize,
    rejected: bool,
}

impl ScratchLoans {
    pub(super) fn take(
        &mut self,
        slot: usize,
        dtype: i32,
        bytes: usize,
        live: &mut HashSet<*mut c_void>,
    ) -> Result<*mut c_void> {
        if self.rejected {
            return Err(kernel_error(
                "a retained scratch request already failed in this generation; discard the recording",
            ));
        }
        let result = self.try_take(slot, dtype, bytes, live);
        self.rejected = result.is_err();
        result
    }

    fn try_take(
        &mut self,
        slot: usize,
        dtype: i32,
        bytes: usize,
        live: &mut HashSet<*mut c_void>,
    ) -> Result<*mut c_void> {
        let Some((storage, logical)) = self.slots.get(slot).filter(|_| slot == self.next) else {
            return Err(kernel_error(format!(
                "retained scratch slot {slot} is out of order; the next compiled slot is {} of {}",
                self.next,
                self.slots.len()
            )));
        };
        if dtype != logical.dtype.to_onnx()
            || bytes != logical.len
            || bytes > storage.len
            || !live.insert(storage.token)
        {
            return Err(kernel_error(format!(
                "retained scratch slot {slot} requests dtype {dtype} and {bytes} bytes; expected {:?} with {} logical bytes in a distinct {}-byte allocation",
                logical.dtype, logical.len, storage.len
            )));
        }
        self.next += 1;
        Ok(storage.token)
    }

    pub(super) fn require_complete(&self) -> Result<()> {
        if self.rejected || self.next != self.slots.len() {
            return Err(kernel_error(format!(
                "retained recording acquired only {} of {} compiled scratch slots; withhold the successor and recompile the exact Device route",
                self.next,
                self.slots.len()
            )));
        }
        Ok(())
    }
}

struct ReplayLayout {
    capacity: Partition,
    carry: Vec<Option<usize>>,
    fixed: Option<FixedPairLayout>,
    replace: Option<RecurrentReplaceLayout>,
    corridor_alignment: usize,
}

struct RecurrentReplaceLayout {
    empty_output: Option<usize>,
}

/// Authored fixed-state roles supported by the exact replacement-only route.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecurrentReplaceRole {
    ConvolutionHistory,
    GatedDeltaMatrix,
}

/// The hidden caller must resolve these fields from the actual authored state
/// declaration. This is separate from the plugin's executable route certificate.
#[doc(hidden)]
pub struct AuthoredRecurrentReplace<'a> {
    pub pair: ReplayStatePair,
    pub role: RecurrentReplaceRole,
    pub shape: &'a [usize],
    pub dtype: DataType,
    pub invariant_replace: bool,
    pub forbid_aliasing: bool,
    pub literal_fp32_seed: Option<f32>,
}

/// An earlier fixed writer supplies its sealed positions to another writer
/// in the same runtime. Both input indices refer to compiled port order.
pub struct SharedReplayPositions<'a> {
    pub source: &'a PreparedDeviceReplay,
    pub source_input: usize,
    pub destination_input: usize,
}

struct FixedPairLayout {
    shared_positions: Option<Rc<DeviceBuffer>>,
    pairs: [(usize, usize); 2],
    route: FixedPairRoute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AppendSpan {
    start: usize,
    end: usize,
}

impl AppendSpan {
    fn seal(self, staging: &HostOrtValue) -> Result<()> {
        let geometry_error =
            || kernel_error("fixed retained append needs the exact owned INT64 position staging");
        let HostOrtValueStorage::Staging(storage) = &staging.storage else {
            return Err(geometry_error());
        };
        let rows = self
            .end
            .checked_sub(self.start)
            .ok_or_else(geometry_error)?;
        if rows == 0 || rows.checked_mul(size_of::<i64>()) != Some(storage.len()) {
            return Err(geometry_error());
        }
        let start = i64::try_from(self.start).map_err(|_| geometry_error())?;
        let end = i64::try_from(self.end).map_err(|_| geometry_error())?;
        // SAFETY: staging owns the initialized logical prefix. This is the
        // same allocation the invocation uploads, not the caller's slice.
        let bytes = unsafe { std::slice::from_raw_parts(storage.ptr(), storage.len()) };
        for (row, (raw, expected)) in bytes.chunks_exact(8).zip(start..end).enumerate() {
            let actual = i64::from_ne_bytes(raw.try_into().expect("eight-byte position"));
            if actual != expected {
                return Err(EpError::InvalidTensorData {
                    reason: format!(
                        "position_ids row {row} is {actual}, expected {expected}; submit the contiguous committed span [{start}, {end})"
                    ),
                });
            }
        }
        Ok(())
    }
}

impl ReplayLayout {
    fn new(capacity: Partition, pairs: &[(usize, usize)], host_slots: &[usize]) -> Result<Self> {
        let mut carry = vec![None; capacity.inputs.len()];
        let mut carried_outputs = HashSet::new();
        for &(input, output) in pairs {
            let Some((input_spec, output_spec)) =
                capacity.inputs.get(input).zip(capacity.outputs.get(output))
            else {
                return Err(kernel_error(format!(
                    "retained state pair ({input}, {output}) is outside the compiled boundary; use compiled past/present ports"
                )));
            };
            if carry[input].replace(output).is_some()
                || !carried_outputs.insert(output)
                || input_spec.dtype != output_spec.dtype
                || input_spec.shape.len() != output_spec.shape.len()
            {
                return Err(kernel_error(format!(
                    "retained state pair ({input}, {output}) must be unique with the same dtype and rank; bind a matching past/present pair"
                )));
            }
        }
        if pairs.is_empty()
            || (0..capacity.outputs.len())
                .any(|slot| !host_slots.contains(&slot) && !carried_outputs.contains(&slot))
        {
            return Err(kernel_error(
                "retained Device replay requires state pairs and Host disposition for every unpaired output; successor buffers cannot escape",
            ));
        }
        Ok(Self {
            capacity,
            carry,
            fixed: None,
            replace: None,
            corridor_alignment: 1,
        })
    }

    fn new_fixed(
        capacity: Partition,
        pairs: &[(usize, usize)],
        host_slots: &[usize],
        route: FixedPairRoute,
    ) -> Result<Self> {
        let mut layout = Self::new(capacity, pairs, host_slots)?;
        let invalid = || {
            kernel_error(
                "fixed retained replay requires two disjoint FP16 BNSH carries, distinct positions/query/K/V updates and only one unpaired Host attention output; recompile the closed fixed-cache route",
            )
        };
        let &[key, value] = pairs else {
            return Err(invalid());
        };
        let &[host_output] = host_slots else {
            return Err(invalid());
        };
        let inputs = [
            key.0,
            value.0,
            route.key_update,
            route.value_update,
            route.query,
            route.positions,
        ];
        if layout.capacity.inputs.len() != inputs.len()
            || layout.capacity.outputs.len() != 3
            || host_output >= 3
            || host_output != route.output
            || [key.1, value.1].contains(&host_output)
            || inputs
                .iter()
                .enumerate()
                .any(|(i, slot)| *slot >= inputs.len() || inputs[..i].contains(slot))
        {
            return Err(invalid());
        }
        layout.fixed = Some(FixedPairLayout {
            shared_positions: None,
            pairs: [key, value],
            route,
        });
        layout.fixed_span(&layout.capacity, 0)?;
        Ok(layout)
    }

    fn fixed_span(&self, next: &Partition, past: usize) -> Result<AppendSpan> {
        let fixed = self.fixed.as_ref().expect("fixed retained pair");
        let inputs = &next.inputs;
        let outputs = &next.outputs;
        let cache = &self.capacity.inputs[fixed.pairs[0].0];
        let [1, heads, capacity, width] = cache.shape.as_slice() else {
            return Err(kernel_error(
                "fixed retained K/V must declare rank-four [1, heads, capacity, width]; compile the single-sequence fixed-cache route",
            ));
        };
        let matches_cache = |spec: &TensorSpec| {
            spec.dtype == DataType::Float16 && spec.shape == cache.shape && spec.len == cache.len
        };
        if cache.len == 0
            || i64::try_from(*capacity).is_err()
            || fixed.pairs.iter().any(|&(input, output)| {
                !matches_cache(&self.capacity.inputs[input])
                    || !matches_cache(&self.capacity.outputs[output])
                    || !matches_cache(&inputs[input])
                    || !matches_cache(&outputs[output])
            })
        {
            return Err(kernel_error(
                "fixed retained past and present must keep the same nonempty FP16 BNSH capacity; bind the exact compiled cache shapes",
            ));
        }
        let positions = &inputs[fixed.route.positions];
        let [1, query] = positions.shape.as_slice() else {
            return Err(kernel_error(
                "fixed retained position_ids must be INT64 [1, query]; bind one contiguous sequence",
            ));
        };
        let q = &inputs[fixed.route.query];
        let y = &outputs[fixed.route.output];
        let supported = positions.dtype == DataType::Int64
            && positions.len != 0
            && q.dtype == DataType::Float32
            && y.dtype == q.dtype
            && y.shape == q.shape
            && matches!(q.shape.as_slice(), [1, q_heads, q_rows, q_width]
                if *q_heads > 0 && q_heads.is_multiple_of(*heads)
                    && q_rows == query && q_width == width)
            && [fixed.route.key_update, fixed.route.value_update]
                .into_iter()
                .all(|index| {
                    let spec = &inputs[index];
                    spec.dtype == DataType::Float16 && spec.shape == [1, *heads, *query, *width]
                });
        if !supported {
            return Err(kernel_error(
                "fixed retained positions, projected FP16 K/V and FP32 query/result must share the same nonempty query extent; bind the compiled single-sequence attention ports",
            ));
        }
        let end = past.checked_add(*query).filter(|end| end <= capacity).ok_or_else(|| {
            kernel_error(format!(
                "fixed retained append starts at {past} with {query} rows but capacity is {capacity}; reduce the query or recreate a larger plan"
            ))
        })?;
        Ok(AppendSpan { start: past, end })
    }

    fn validate(
        &self,
        next: &Partition,
        committed: Option<&ReplayPosition>,
        inputs: &[Option<&[u8]>],
    ) -> Result<Option<AppendSpan>> {
        if inputs.len() != self.capacity.inputs.len() {
            return Err(kernel_error(format!(
                "retained plan expects {} Host input slots, got {}; pass None for carried state or shared positions",
                self.capacity.inputs.len(),
                inputs.len()
            )));
        }
        for (kind, next, capacity) in [
            ("input", &next.inputs, &self.capacity.inputs),
            ("output", &next.outputs, &self.capacity.outputs),
        ] {
            for (index, (next, capacity)) in next.iter().zip(capacity).enumerate() {
                if next.dtype != capacity.dtype
                    || next.shape.len() != capacity.shape.len()
                    || next
                        .shape
                        .iter()
                        .zip(&capacity.shape)
                        .any(|(next, limit)| next > limit)
                    || next.len > capacity.len
                {
                    return Err(kernel_error(format!(
                        "retained {kind} {index} shape {:?} exceeds its logical ceiling {:?}; recreate the plan with a sufficient ceiling",
                        next.shape, capacity.shape
                    )));
                }
            }
        }
        for (index, (spec, host)) in next.inputs.iter().zip(inputs).enumerate() {
            if let Some(output) = self.carry[index] {
                if self.fixed.is_some() {
                    if host.is_some() {
                        return Err(kernel_error(
                            "fixed retained cache is a private carry; omit Host past payloads",
                        ));
                    }
                    continue;
                }
                let prior = committed.map(|prior| &prior.partition.outputs[output]);
                if self.replace.is_some() {
                    let capacity = &self.capacity.inputs[index];
                    let exact = |view: &TensorSpec| {
                        view.dtype == capacity.dtype
                            && view.shape == capacity.shape
                            && view.len == capacity.len
                    };
                    if host.is_some()
                        || !exact(spec)
                        || !exact(&next.outputs[output])
                        || prior.is_some_and(|prior| !exact(prior))
                    {
                        return Err(kernel_error(format!(
                            "recurrent replacement input {index} and successor {output} require their exact invariant FP32 shapes and no Host override"
                        )));
                    }
                    continue;
                }
                if host.is_some()
                    || prior.map_or(spec.len != 0, |prior| {
                        prior.shape != spec.shape
                            || prior.dtype != spec.dtype
                            || prior.len != spec.len
                    })
                {
                    return Err(kernel_error(format!(
                        "retained input {index} must be an empty initial past or exactly the last completed output {output}; omit its Host payload and correct the logical extents"
                    )));
                }
                if next.outputs[output].len <= spec.len {
                    return Err(kernel_error(format!(
                        "retained output {output} must advance carried input {index}; supply logical extents for a growing successor"
                    )));
                }
            } else if self.fixed.as_ref().is_some_and(|fixed| {
                fixed.shared_positions.is_some() && fixed.route.positions == index
            }) {
                if host.is_some() {
                    return Err(kernel_error(format!(
                        "shared positions input {index} cannot take a Host override. Supply only the completed source turn"
                    )));
                }
            } else if host.is_none_or(|bytes| bytes.len() != spec.len) {
                return Err(kernel_error(format!(
                    "retained Host input {index} needs {} bytes for {:?} {:?}; supply the exact logical payload",
                    spec.len, spec.dtype, spec.shape
                )));
            }
        }
        self.fixed
            .as_ref()
            .map(|_| self.fixed_span(next, committed.map_or(0, |prior| prior.live_prefix)))
            .transpose()
    }
}

struct ReplayBank {
    state: Option<State>,
    recorded_source: Option<usize>,
    outputs: Vec<Rc<DeviceBuffer>>,
    scratch: Vec<Rc<DeviceBuffer>>,
    slot: u64,
}

struct ReplayOwner {
    banks: Vec<ReplayBank>,
    inputs: Vec<Option<Rc<DeviceBuffer>>>,
    // Stream uploads may overlap until the fence. Each compiled port owns
    // its own staging, including the exact bytes checked by the index seals.
    uploads: Box<[Option<HostOrtValue>]>,
    transfer: Transfer,
    stream: Rc<InvocationStream>,
    generation: u64,
    last: Option<ReplayPosition>,
}

#[derive(Clone)]
struct ReplayPosition {
    bank: usize,
    partition: Partition,
    live_prefix: usize,
}

enum ReplayCursor<'a> {
    Committed,
    Provisional {
        current: Option<&'a ReplayPosition>,
        pinned: Option<usize>,
    },
}

#[derive(Clone, Copy)]
pub(in crate::abi) enum ReplayMode {
    Step,
    FixedStep(FixedReplayStorage),
    Turn { backing_limit: usize },
}

impl ReplayMode {
    fn banks(self) -> usize {
        match self {
            Self::FixedStep(FixedReplayStorage::Append) => 1,
            Self::Step | Self::FixedStep(FixedReplayStorage::Separate) => 2,
            Self::Turn { .. } => 3,
        }
    }

    fn is_turn(self) -> bool {
        matches!(self, Self::Turn { .. })
    }
}

fn replay_backing_bytes(
    inputs: &[Option<&TensorSpec>],
    outputs: &[&TensorSpec],
    scratch: &[TensorSpec],
    banks: usize,
) -> Option<usize> {
    let bytes = |spec: &TensorSpec| spec.len.max(spec.dtype.byte_size());
    let input = inputs
        .iter()
        .flatten()
        .map(|spec| bytes(spec))
        .try_fold(0usize, usize::checked_add)?;
    let bank = outputs
        .iter()
        .copied()
        .chain(scratch)
        .map(bytes)
        .try_fold(0usize, usize::checked_add)?;
    bank.checked_mul(banks)?.checked_add(input)
}

fn check_fixed_backing(ports: impl IntoIterator<Item = (usize, usize)>) -> Result<()> {
    check_disjoint_backing(ports, "fixed", "ingress and both complete banks")
}

fn check_disjoint_backing(
    ports: impl IntoIterator<Item = (usize, usize)>,
    route: &str,
    required: &str,
) -> Result<()> {
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for (start, bytes) in ports {
        let end = start.checked_add(bytes).filter(|_| start != 0 && bytes != 0)
            .ok_or_else(|| kernel_error(format!("{route} retained Device backing has an invalid address or extent; use a compatible allocator")))?;
        if ranges
            .iter()
            .any(|range| start < range.end && range.start < end)
        {
            return Err(kernel_error(format!(
                "{route} retained Device backing overlaps a live port; allocate disjoint {required}",
            )));
        }
        ranges.push(start..end);
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum IndexBound {
    Fixed(i64),
    LogicalOutput { slot: usize, axis: usize },
}

#[derive(Clone, Copy)]
struct IndexPlan {
    spec: ReplayIndexSpec,
    bound: IndexBound,
}

impl IndexPlan {
    fn compile(spec: ReplayIndexSpec, layout: &ReplayLayout, host_slots: &[usize]) -> Result<Self> {
        let invalid = || {
            kernel_error(format!(
                "invalid retained index descriptor {spec:?}; bind a unique signed Host endpoint and its compiled fixed table or logical output axis"
            ))
        };
        let input = layout
            .capacity
            .inputs
            .get(spec.input)
            .filter(|input| {
                layout.carry[spec.input].is_none()
                    && input.len != 0
                    && matches!(input.dtype, DataType::Int32 | DataType::Int64)
                    && spec.onnx_dtype == input.dtype.to_onnx()
            })
            .ok_or_else(invalid)?;
        let bound = if let Some(seal) = spec.fixed_seal() {
            IndexBound::Fixed(seal.rows)
        } else if let Some((slot, axis)) = spec.output_axis() {
            let output = layout.capacity.outputs.get(slot).ok_or_else(invalid)?;
            if input.dtype != DataType::Int64
                || input.shape != [1]
                || !matches!(output.shape.as_slice(), [1, rows, width] if *rows != 0 && *width != 0)
                || output.dtype != DataType::Float32
                || axis != 1
                || !host_slots.contains(&slot)
                || layout.carry.contains(&Some(slot))
            {
                return Err(invalid());
            }
            IndexBound::LogicalOutput { slot, axis }
        } else {
            return Err(invalid());
        };
        Ok(Self { spec, bound })
    }

    fn compile_route(
        indices: &[ReplayIndexSpec],
        layout: &ReplayLayout,
        host_slots: &[usize],
    ) -> Result<[Option<IndexPlan>; REPLAY_INDEX_LIMIT]> {
        let mut plans = [None; REPLAY_INDEX_LIMIT];
        if indices.len() > plans.len() {
            return Err(kernel_error(
                "retained index route exceeds the bounded descriptor limit; use the complete compiled route within Native's supported capacity",
            ));
        }
        for (i, &spec) in indices.iter().enumerate() {
            if indices[..i].iter().any(|other| other.input == spec.input) {
                return Err(kernel_error(format!(
                    "retained index input {} has multiple bound descriptors; certify it exactly once",
                    spec.input
                )));
            }
            plans[i] = Some(IndexPlan::compile(spec, layout, host_slots)?);
        }
        Ok(plans)
    }

    fn resolve(self, logical: &Partition) -> Result<ActiveIndexSeal> {
        let rows = match self.bound {
            IndexBound::Fixed(rows) => rows,
            IndexBound::LogicalOutput { slot, axis } => logical
                .outputs
                .get(slot)
                .and_then(|output| output.shape.get(axis))
                .and_then(|&extent| i64::try_from(extent).ok().filter(|&rows| rows > 0))
                .ok_or_else(|| {
                    kernel_error(format!(
                        "retained index input {} needs a positive signed logical extent at output {slot} axis {axis}; bind the current query shape, not its capacity",
                        self.spec.input
                    ))
                })?,
        };
        Ok(ActiveIndexSeal {
            spec: self.spec,
            resolved: ReplayIndexSeal {
                input: self.spec.input,
                onnx_dtype: self.spec.onnx_dtype,
                rows,
            },
        })
    }
}

impl Drop for ReplayOwner {
    fn drop(&mut self) {
        // Graphs embed predecessor and successor addresses. Retire all states
        // before releasing any backing or the exact issuing stream.
        for bank in &mut self.banks {
            bank.state = None;
        }
    }
}

/// Native-private, thread-local retained recording and cache transaction.
/// Owns all capacity backing; no Device views or owner handles are returned.
pub struct PreparedDeviceReplay {
    shared: Arc<PluginKernelShared>,
    owner: Option<ReplayOwner>,
    layout: ReplayLayout,
    scratch: Vec<TypedScratch>,
    index_plans: [Option<IndexPlan>; REPLAY_INDEX_LIMIT],
    host_slots: Box<[usize]>,
    mode: ReplayMode,
}

fn replay_template(shared: &PluginKernelShared) -> Result<&PartitionTemplate> {
    match shared.resident_geometry()? {
        DeviceGeometry::Explicit(template) => Ok(template),
        DeviceGeometry::Static(_) => Err(kernel_error(
            "retained replay requires an exact symbolic strict Device partition",
        )),
    }
}

type QueryRecurrentReplaceV1 =
    unsafe extern "C" fn(*const ort::OrtNodeComputeInfo, *mut RecurrentReplaceRouteV1) -> u8;

pub(in crate::abi) fn prepare_recurrent_replace(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    authored: &[AuthoredRecurrentReplace<'_>; 2],
    backing_limit: usize,
) -> Result<PreparedDeviceReplay> {
    replay_template(shared)?;
    let unsupported = || {
        kernel_error(
            "this compiled Device image does not authorize the exact replacement-only recurrent route; use an explicitly certified two-writer plan",
        )
    };
    // SAFETY: The optional symbol and ComputeInfo belong to the same pinned image.
    let query = unsafe {
        shared
            .runtime
            .lib
            .library()
            .get::<QueryRecurrentReplaceV1>(b"nxrt_query_recurrent_replace_device_v1\0")
    }
    .map_err(|_| unsupported())?;
    let invalid_pair = ReplayStatePair {
        past: usize::MAX,
        present: usize::MAX,
    };
    let mut route = RecurrentReplaceRouteV1 {
        convolution: invalid_pair,
        recurrent: invalid_pair,
        context_output: usize::MAX,
        convolution_scratch: ReplayScratchSpec::default(),
        convolution_geometry: [0; 2],
        recurrent_geometry: [0; 3],
    };
    // SAFETY: The v1 query receives live info and one writable initialized descriptor.
    if unsafe { query(shared.info, &mut route) } != 1 {
        return Err(unsupported());
    }
    prepare_recurrent_replace_authorized(
        shared,
        host_slots,
        maximum_extents,
        authored,
        route,
        backing_limit,
    )
}

pub(super) fn prepare_recurrent_replace_authorized(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    authored: &[AuthoredRecurrentReplace<'_>; 2],
    route: RecurrentReplaceRouteV1,
    backing_limit: usize,
) -> Result<PreparedDeviceReplay> {
    let template = replay_template(shared)?;
    let CompactReplayLayout {
        layout,
        scratch,
        index_plans,
    } = resolve_recurrent_replace_layout(template, host_slots, maximum_extents, authored, route)?;
    prepare_layout(
        shared,
        host_slots,
        layout,
        scratch,
        index_plans,
        ReplayMode::Turn { backing_limit },
    )
}

type QueryPairedRecurrentV1 =
    unsafe extern "C" fn(*const ort::OrtNodeComputeInfo, *mut PairedRecurrentRouteV1) -> u8;

pub(in crate::abi) fn prepare_paired_recurrent(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    authored: &[AuthoredRecurrentReplace<'_>; 2],
    backing_limit: usize,
) -> Result<PreparedDeviceReplay> {
    let template = replay_template(shared)?;
    let unsupported = || {
        kernel_error(
            "compiled Device image does not authorize the exact paired recurrent workspace; select the composed recorder",
        )
    };
    // SAFETY: The optional symbol and ComputeInfo belong to the same pinned image.
    let query = unsafe {
        shared
            .runtime
            .lib
            .library()
            .get::<QueryPairedRecurrentV1>(b"nxrt_query_paired_recurrent_device_v1\0")
    }
    .map_err(|_| unsupported())?;
    let mut route = PairedRecurrentRouteV1::default();
    // SAFETY: `route` is writable for this exact query version.
    if unsafe { query(shared.info, &mut route) } != 1 {
        return Err(unsupported());
    }
    let invalid = || {
        kernel_error(
            "invalid paired recurrent boundary: bind public FP32 [1, rows, hidden] activation and result, and exact invariant history/matrix pairs",
        )
    };
    let [x, _, _] = template.inputs.as_slice() else {
        return Err(invalid());
    };
    let [y, _, _] = template.outputs.as_slice() else {
        return Err(invalid());
    };
    let &[Dim::Static(1), Dim::Symbolic(rows), Dim::Static(hidden)] = x.dims.as_slice() else {
        return Err(invalid());
    };
    if host_slots != [0]
        || hidden != route.hidden
        || x.dtype != DataType::Float32
        || y.dtype != x.dtype
        || y.dims != x.dims
        || maximum_extents.len() != 1
        || maximum_extents
            .get(&rows)
            .and_then(|&extent| route.workspace(extent))
            .is_none()
    {
        return Err(invalid());
    }
    let pairs = [
        ReplayStatePair {
            past: 1,
            present: 1,
        },
        ReplayStatePair {
            past: 2,
            present: 2,
        },
    ];
    require_typed_replace(
        template,
        &authored[0],
        pairs[0],
        RecurrentReplaceRole::ConvolutionHistory,
        &[1, route.channels, route.history],
    )?;
    require_typed_replace(
        template,
        &authored[1],
        pairs[1],
        RecurrentReplaceRole::GatedDeltaMatrix,
        &[1, route.heads, route.head_width, route.head_width],
    )?;
    let empty_output = (route.history == 0).then_some(1);
    let capacity = template.resolve_boundary(maximum_extents, true, empty_output)?;
    let mut layout = ReplayLayout::new(capacity, &[(1, 1), (2, 2)], host_slots)?;
    layout.replace = Some(RecurrentReplaceLayout { empty_output });
    let scratch = (0..PairedRecurrentRouteV1::RANGES)
        .map(|slot| TypedScratch {
            source: 0,
            dtype: DataType::Float32,
            trailing_width: 0,
            paired: Some((route, slot)),
            corridor_width: None,
        })
        .collect();
    prepare_layout(
        shared,
        host_slots,
        layout,
        scratch,
        [None; REPLAY_INDEX_LIMIT],
        ReplayMode::Turn { backing_limit },
    )
}

type QueryRecurrentFfnV1 =
    unsafe extern "C" fn(*const ort::OrtNodeComputeInfo, *mut RecurrentFfnRouteV1) -> u8;

pub(in crate::abi) fn prepare_recurrent_ffn(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    authored: &[AuthoredRecurrentReplace<'_>; 2],
    backing_limit: usize,
) -> Result<PreparedDeviceReplay> {
    let template = replay_template(shared)?;
    let refused = || {
        kernel_error(
            "compiled Device image does not authorize the exact closed recurrent/FFN replay",
        )
    };
    // SAFETY: the distinct versioned export and the opaque ComputeInfo are
    // pinned to the same image. Never substitute either previous query.
    let query = unsafe {
        shared
            .runtime
            .lib
            .library()
            .get::<QueryRecurrentFfnV1>(b"nxrt_query_recurrent_ffn_device_v1\0")
    }
    .map_err(|_| refused())?;
    let mut route = RecurrentFfnRouteV1::default();
    // SAFETY: writable storage for precisely one descriptor in this version.
    if unsafe { query(shared.info, &mut route) } != 1 {
        return Err(refused());
    }
    let [x, _, _] = template.inputs.as_slice() else {
        return Err(refused());
    };
    let [normalized, skip, _, _] = template.outputs.as_slice() else {
        return Err(refused());
    };
    let &[Dim::Static(1), Dim::Symbolic(rows), Dim::Static(hidden)] = x.dims.as_slice() else {
        return Err(refused());
    };
    let paired = route.paired;
    if host_slots != [0, 1]
        || x.dtype != DataType::Float32
        || hidden != paired.hidden
        || [normalized, skip]
            .into_iter()
            .any(|output| output.dtype != x.dtype || output.dims != x.dims)
        || maximum_extents.len() != 1
        || maximum_extents
            .get(&rows)
            .and_then(|&extent| paired.workspace(extent))
            .is_none()
    {
        return Err(refused());
    }
    let widths = route.routed_widths().ok_or_else(refused)?;
    require_typed_replace(
        template,
        &authored[0],
        ReplayStatePair {
            past: 1,
            present: 2,
        },
        RecurrentReplaceRole::ConvolutionHistory,
        &[1, paired.channels, paired.history],
    )?;
    require_typed_replace(
        template,
        &authored[1],
        ReplayStatePair {
            past: 2,
            present: 3,
        },
        RecurrentReplaceRole::GatedDeltaMatrix,
        &[1, paired.heads, paired.head_width, paired.head_width],
    )?;
    let empty_output = (paired.history == 0).then_some(2);
    let capacity = template.resolve_boundary(maximum_extents, true, empty_output)?;
    let mut layout = ReplayLayout::new(capacity, &[(1, 2), (2, 3)], host_slots)?;
    layout.replace = Some(RecurrentReplaceLayout { empty_output });
    layout.corridor_alignment = PairedRecurrentRouteV1::ALIGNMENT;
    let routed = |width| TypedScratch {
        source: 0,
        dtype: DataType::Float32,
        trailing_width: 0,
        paired: None,
        corridor_width: Some(width),
    };
    let scratch = widths[..2]
        .iter()
        .copied()
        .map(routed)
        .chain(
            (0..PairedRecurrentRouteV1::RANGES).map(|slot| TypedScratch {
                source: 0,
                dtype: DataType::Float32,
                trailing_width: 0,
                paired: Some((paired, slot)),
                corridor_width: None,
            }),
        )
        .chain(widths[2..].iter().copied().map(routed))
        .collect();
    prepare_layout(
        shared,
        host_slots,
        layout,
        scratch,
        [None; REPLAY_INDEX_LIMIT],
        ReplayMode::Turn { backing_limit },
    )
}

fn require_typed_replace(
    template: &PartitionTemplate,
    state: &AuthoredRecurrentReplace<'_>,
    pair: ReplayStatePair,
    role: RecurrentReplaceRole,
    dims: &[usize],
) -> Result<()> {
    let exact = |port: &TensorShape| {
        port.dtype == DataType::Float32
            && port
                .dims
                .iter()
                .map(|dim| dim.as_static())
                .eq(dims.iter().copied().map(Some))
    };
    if state.pair != pair
        || state.role != role
        || state.shape != dims
        || state.dtype != DataType::Float32
        || !state.invariant_replace
        || !state.forbid_aliasing
        || state.literal_fp32_seed.map(f32::to_bits) != Some(0)
        || !exact(&template.inputs[pair.past])
        || !exact(&template.outputs[pair.present])
    {
        return Err(kernel_error(format!(
            "recurrent {role:?} carry {pair:?} requires matching authored invariant FP32 Replace ports {dims:?}, forbidden aliasing and a literal +0 seed"
        )));
    }
    Ok(())
}

fn resolve_recurrent_replace_layout(
    template: &PartitionTemplate,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    authored: &[AuthoredRecurrentReplace<'_>; 2],
    route: RecurrentReplaceRouteV1,
) -> Result<CompactReplayLayout> {
    let invalid = || {
        kernel_error(
            "invalid recurrent replacement route: bind the exact private FP32 convolution and matrix pairs, one conv scratch, and the certified Host context",
        )
    };
    let [channels, history] = route.convolution_geometry;
    let [heads, key_width, value_width] = route.recurrent_geometry;
    let scratch = route.convolution_scratch;
    let pairs = [route.convolution, route.recurrent];
    if template.inputs.len() != 5
        || template.outputs.len() != 3
        || host_slots != [route.context_output]
        || route.context_output >= 3
        || channels == 0
        || heads == 0
        || key_width == 0
        || value_width == 0
        || scratch.slot != 0
        || scratch.trailing_width != 0
        || scratch.onnx_dtype != DataType::Float32.to_onnx()
        || scratch.source_input >= 5
        || pairs[0].past == pairs[1].past
        || pairs[0].present == pairs[1].present
        || pairs.iter().any(|pair| {
            pair.past >= 5
                || pair.present >= 3
                || pair.past == scratch.source_input
                || pair.present == route.context_output
        })
    {
        return Err(invalid());
    }
    let x = &template.inputs[scratch.source_input];
    let &[Dim::Static(1), Dim::Static(c), Dim::Symbolic(query)] = x.dims.as_slice() else {
        return Err(invalid());
    };
    let context = &template.outputs[route.context_output];
    if x.dtype != DataType::Float32
        || c != channels
        || context.dtype != DataType::Float32
        || context.dims
            != [
                Dim::Static(1),
                Dim::Symbolic(query),
                heads.into(),
                value_width.into(),
            ]
    {
        return Err(invalid());
    }
    for (state, pair, role, dims) in [
        (
            &authored[0],
            pairs[0],
            RecurrentReplaceRole::ConvolutionHistory,
            &[1, channels, history][..],
        ),
        (
            &authored[1],
            pairs[1],
            RecurrentReplaceRole::GatedDeltaMatrix,
            &[1, heads, key_width, value_width][..],
        ),
    ] {
        require_typed_replace(template, state, pair, role, dims)?;
    }
    let empty_output = (history == 0).then_some(route.convolution.present);
    let capacity = template.resolve_boundary(maximum_extents, true, empty_output)?;
    let ports = pairs.map(|p| (p.past, p.present));
    let mut resolved = resolve_compact_layout(capacity, host_slots, &ports, &[scratch], &[])?;
    resolved.layout.replace = Some(RecurrentReplaceLayout { empty_output });
    Ok(resolved)
}

pub(crate) fn prepare_replay(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    pairs: &[(usize, usize)],
    mode: ReplayMode,
) -> Result<PreparedDeviceReplay> {
    replay_template(shared)?;
    let route = authorize_compact_route(shared, pairs)?;
    prepare_authorized(
        shared,
        host_slots,
        maximum_extents,
        pairs,
        &route.scratch,
        &route.indices,
        mode,
    )
}

pub(in crate::abi) fn prepare_fixed_replay(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    pairs: &[(usize, usize)],
    storage: FixedReplayStorage,
    positions: Option<SharedReplayPositions<'_>>,
) -> Result<PreparedDeviceReplay> {
    let unsupported = || {
        kernel_error(
            "this compiled Device plan does not authorize fixed-pair replay; select a closed compiled FP16 append and prefix-bounded attention region",
        )
    };
    if pairs.len() != 2 {
        return Err(unsupported());
    }
    let requested = pairs
        .iter()
        .map(|&(past, present)| ReplayStatePair { past, present })
        .collect::<Vec<_>>();
    // SAFETY: the provider image is pinned by this exact compiled info.
    let query = unsafe {
        shared
            .runtime
            .lib
            .library()
            .get::<QueryFixedPairV1>(b"nxrt_query_retained_fixed_pair_device_v1\0")
    }
    .map_err(|_| unsupported())?;
    let mut input = FixedPairRoute::UNSET;
    // SAFETY: the inputs are two initialized ordered pairs and the output
    // is the versioned structure. A refusal never falls back to compact.
    if unsafe { query(shared.info, requested.as_ptr(), requested.len(), &mut input) } != 1 {
        return Err(unsupported());
    }
    if storage == FixedReplayStorage::Append {
        // A fixed geometry and a prefix-bounded reader alone give no write
        // authority. Require a second declaration for all carries together.
        let denied = || {
            kernel_error(
                "compiled Device writer did not certify the requested axis-2 append for every carry. Use separate replay storage or a plugin with nxrt_query_device_append_v1",
            )
        };
        // SAFETY: the same pinned provider owns this live compiled plan.
        let append = unsafe {
            shared
                .runtime
                .lib
                .library()
                .get::<QueryDeviceAppendV1>(b"nxrt_query_device_append_v1\0")
        }
        .map_err(|_| denied())?;
        // SAFETY: the exact initialized pair array lives through the query.
        if unsafe {
            append(
                shared.info,
                requested.as_ptr(),
                requested.len(),
                input.positions,
                2,
            )
        } != 1
        {
            return Err(denied());
        }
    }
    prepare_fixed_authorized(
        shared,
        host_slots,
        maximum_extents,
        pairs,
        input,
        storage,
        positions,
    )
}

struct CompactReplayRoute {
    scratch: Vec<ReplayScratchSpec>,
    indices: Vec<ReplayIndexSpec>,
}

fn authorize_compact_route(
    shared: &PluginKernelShared,
    pairs: &[(usize, usize)],
) -> Result<CompactReplayRoute> {
    let unsupported = || {
        kernel_error(
            "this compiled Device plan does not authorize retained replay with these state pairs; select a supported aggregate partition and supply its exact compiled past/present ports",
        )
    };
    let requested = pairs
        .iter()
        .map(|&(past, present)| ReplayStatePair { past, present })
        .collect::<Vec<_>>();
    let library = shared.runtime.lib.library();
    let mut indices = [ReplayIndexSpec::default(); REPLAY_INDEX_LIMIT];
    // SAFETY: Both optional symbols come from the image pinned by this exact
    // compiled info. A present v4 query is authoritative, even on refusal.
    let (scratch, index_count) = if let Ok(query) =
        unsafe { library.get::<QueryRetainedV4>(b"nxrt_query_retained_device_v4\0") }
    {
        let mut count = indices.len();
        let scratch = query_scratch_route(&requested, |pairs, scratch, scratch_count| {
            // SAFETY: Both independent output capacities describe their complete storage.
            unsafe {
                query(
                    shared.info,
                    pairs.as_ptr(),
                    pairs.len(),
                    scratch.as_mut_ptr(),
                    scratch_count,
                    indices.as_mut_ptr(),
                    &mut count,
                )
            }
        })?
        .ok_or_else(unsupported)?;
        if count > indices.len() {
            return Err(kernel_error(format!(
                "retained Device query returned {count} index descriptors, exceeding capacity {}; use a matching plugin that reports the complete bounded index route",
                indices.len()
            )));
        }
        (scratch, count)
    } else {
        let query = unsafe { library.get::<QueryRetainedV3>(b"nxrt_query_retained_device_v3\0") }
            .map_err(|_| unsupported())?;
        let mut seal = ReplayIndexSeal::default();
        let scratch = query_scratch_route(&requested, |pairs, scratch, count| {
            // SAFETY: The scratch count is its capacity, and v3 returns one fixed seal.
            unsafe {
                query(
                    shared.info,
                    pairs.as_ptr(),
                    pairs.len(),
                    scratch.as_mut_ptr(),
                    count,
                    &mut seal,
                )
            }
        })?
        .ok_or_else(unsupported)?;
        indices[0] = ReplayIndexSpec::fixed(seal);
        (scratch, usize::from(seal != ReplayIndexSeal::default()))
    };
    Ok(CompactReplayRoute {
        scratch,
        indices: indices[..index_count].to_vec(),
    })
}

pub(super) fn prepare_authorized(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    pairs: &[(usize, usize)],
    specs: &[ReplayScratchSpec],
    indices: &[ReplayIndexSpec],
    mode: ReplayMode,
) -> Result<PreparedDeviceReplay> {
    let CompactReplayLayout {
        layout,
        scratch,
        index_plans,
    } = resolve_compact_layout(
        replay_capacity(shared, maximum_extents)?,
        host_slots,
        pairs,
        specs,
        indices,
    )?;
    if matches!(mode, ReplayMode::FixedStep(_)) {
        return Err(kernel_error(
            "fixed-pair replay requires its own authorized layout; use the matching compiled plugin",
        ));
    }
    prepare_layout(shared, host_slots, layout, scratch, index_plans, mode)
}

struct CompactReplayLayout {
    layout: ReplayLayout,
    scratch: Vec<TypedScratch>,
    index_plans: [Option<IndexPlan>; REPLAY_INDEX_LIMIT],
}

fn resolve_compact_layout(
    partition: Partition,
    host_slots: &[usize],
    pairs: &[(usize, usize)],
    specs: &[ReplayScratchSpec],
    indices: &[ReplayIndexSpec],
) -> Result<CompactReplayLayout> {
    let layout = ReplayLayout::new(partition, pairs, host_slots)?;
    let index_plans = IndexPlan::compile_route(indices, &layout, host_slots)?;
    let scratch = specs.iter().enumerate().map(|(order, spec)| {
        let dtype = DataType::from_onnx(spec.onnx_dtype)
            .filter(|dtype| dtype.byte_size() != 0 && !matches!(dtype, DataType::Undefined | DataType::String));
        match dtype {
            Some(dtype) if spec.slot == order
                && layout.carry.get(spec.source_input) == Some(&None) =>                 Ok(TypedScratch { source: spec.source_input, dtype, trailing_width: spec.trailing_width, paired: None, corridor_width: None }),
            _ => Err(kernel_error(format!(
                "invalid retained scratch descriptor {spec:?}; use the complete ordered typed route sized from its non-carried source inputs"
            ))),
        }
    }).collect::<Result<Vec<_>>>()?;
    if scratch.is_empty() {
        return Err(kernel_error(
            "compact retained replay requires an exact nonempty typed scratch route; use the matching compiled plugin",
        ));
    }
    Ok(CompactReplayLayout {
        layout,
        scratch,
        index_plans,
    })
}

fn replay_capacity(
    shared: &PluginKernelShared,
    maximum_extents: &HashMap<SymbolId, usize>,
) -> Result<Partition> {
    let template = replay_template(shared)?;
    template.resolve(maximum_extents, true)
}

pub(super) fn prepare_fixed_authorized(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    pairs: &[(usize, usize)],
    inputs: FixedPairRoute,
    storage: FixedReplayStorage,
    positions: Option<SharedReplayPositions<'_>>,
) -> Result<PreparedDeviceReplay> {
    let capacity = match shared.resident_geometry()? {
        DeviceGeometry::Static(partition) if maximum_extents.is_empty() => partition.clone(),
        DeviceGeometry::Static(_) => {
            return Err(kernel_error(
                "static Device replay does not accept extents; omit the symbol bindings",
            ));
        }
        DeviceGeometry::Explicit(template) => template.resolve(maximum_extents, true)?,
    };
    let mut layout = ReplayLayout::new_fixed(capacity, pairs, host_slots, inputs)?;
    if let Some(link) = positions {
        let source = link.source;
        let slot = link.source_input;
        if storage != FixedReplayStorage::Append
            || !Arc::ptr_eq(&source.shared.runtime, &shared.runtime)
            || link.destination_input != inputs.positions
            || source.uploaded_position_input() != Some(slot)
            || source.layout.capacity.inputs[slot].shape
                != layout.capacity.inputs[inputs.positions].shape
        {
            return Err(kernel_error(format!(
                "cannot share fixed positions from input {slot} to input {}. Use the certified position ports of two append writers with the same runtime and capacity",
                link.destination_input
            )));
        }
        let owner = source.owner.as_ref().ok_or_else(quarantined_replay)?;
        layout.fixed.as_mut().expect("fixed pair").shared_positions = Some(
            owner.inputs[slot]
                .as_ref()
                .expect("positions backing")
                .clone(),
        );
    }
    prepare_layout(
        shared,
        host_slots,
        layout,
        Vec::new(),
        [None; REPLAY_INDEX_LIMIT],
        ReplayMode::FixedStep(storage),
    )
}

struct ReplayBacking<'a> {
    inputs: Vec<Option<&'a TensorSpec>>,
    outputs: Vec<&'a TensorSpec>,
    scratch: Vec<TensorSpec>,
    alignment: usize,
}

fn resolve_backing<'a>(
    layout: &'a ReplayLayout,
    scratch: &[TypedScratch],
) -> Result<ReplayBacking<'a>> {
    let capacity = scratch
        .iter()
        .map(|item| item.resolve(&layout.capacity.inputs))
        .collect::<Result<Vec<_>>>()?;
    let inputs = layout
        .capacity
        .inputs
        .iter()
        .zip(&layout.carry)
        .map(|(spec, carry)| carry.is_none().then_some(spec))
        .collect::<Vec<_>>();
    let outputs = layout
        .capacity
        .outputs
        .iter()
        .enumerate()
        .map(|(index, spec)| {
            layout
                .carry
                .iter()
                .position(|mapped| *mapped == Some(index))
                .map(|input| &layout.capacity.inputs[input])
                .filter(|input| input.len > spec.len)
                .unwrap_or(spec)
        })
        .collect::<Vec<_>>();
    Ok(ReplayBacking {
        inputs,
        outputs,
        scratch: capacity,
        alignment: layout.corridor_alignment,
    })
}

impl ReplayBacking<'_> {
    fn turn_bytes(&self, mode: ReplayMode) -> Result<usize> {
        let invalid = || {
            kernel_error(
                "retained turn backing size is unrepresentable; choose smaller logical ceilings",
            )
        };
        if self.alignment == 1 {
            return replay_backing_bytes(&self.inputs, &self.outputs, &self.scratch, mode.banks())
                .ok_or_else(invalid);
        }
        let add = |acc: usize, s: &TensorSpec| {
            acc.checked_add(
                s.len
                    .max(s.dtype.byte_size())
                    .checked_next_multiple_of(self.alignment)?,
            )
        };
        let inputs = self
            .inputs
            .iter()
            .flatten()
            .copied()
            .try_fold(0, add)
            .ok_or_else(invalid)?;
        let bank = self
            .outputs
            .iter()
            .copied()
            .chain(&self.scratch)
            .try_fold(0, add)
            .ok_or_else(invalid)?;
        bank.checked_mul(mode.banks())
            .and_then(|b| b.checked_add(inputs))
            .ok_or_else(invalid)
    }
}

impl PreparedDeviceReplay {
    pub(in crate::abi) fn turn_backing_fits(
        shared: &PluginKernelShared,
        host_slots: &[usize],
        maximum_extents: &HashMap<SymbolId, usize>,
        pairs: &[(usize, usize)],
        backing_limit: usize,
    ) -> Result<bool> {
        replay_template(shared)?;
        let route = authorize_compact_route(shared, pairs)?;
        let compact = resolve_compact_layout(
            replay_capacity(shared, maximum_extents)?,
            host_slots,
            pairs,
            &route.scratch,
            &route.indices,
        )?;
        let mode = ReplayMode::Turn { backing_limit };
        Ok(resolve_backing(&compact.layout, &compact.scratch)?.turn_bytes(mode)? <= backing_limit)
    }
}

fn prepare_layout(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    layout: ReplayLayout,
    scratch: Vec<TypedScratch>,
    index_plans: [Option<IndexPlan>; REPLAY_INDEX_LIMIT],
    mode: ReplayMode,
) -> Result<PreparedDeviceReplay> {
    let runtime = &shared.runtime;
    let boundary = runtime
        .device
        .as_ref()
        .expect("checked retained Device boundary");
    let backing = resolve_backing(&layout, &scratch)?;
    if let ReplayMode::Turn { backing_limit } = mode {
        let bytes = backing.turn_bytes(mode)?;
        if bytes > backing_limit {
            return Err(kernel_error(format!(
                "retained turn needs {bytes} Device backing bytes across three banks and shared inputs, above the {backing_limit}-byte limit; reduce logical ceilings or fund the complete turn"
            )));
        }
    }
    let ReplayBacking {
        inputs,
        outputs,
        scratch: capacity,
        ..
    } = backing;
    let _reservation =
        bound::DispatchReservation::acquire(boundary, DeviceTransaction::PreparingDispatch)?;
    let stream = InvocationStream::create(runtime, boundary)?.ok_or_else(|| {
        kernel_error(
            "retained replay requires the exact Device stream and Flush; use a compatible plugin",
        )
    })?;
    let allocator = DeviceAllocator::create(runtime, boundary.info)?;
    let transfer = Transfer::create(runtime)?;
    let host = memory_info::host_cpu_memory_info().cast();
    transfer.check_pair("retained Host upload", host, boundary.info.cast())?;
    if !host_slots.is_empty() {
        transfer.check_pair("retained Host readback", boundary.info.cast(), host)?;
    }
    let slot = NEXT_SLOT
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
            next.checked_add(mode.banks() as u64)
        })
        .map_err(|_| {
            kernel_error("retained Device slot identities are exhausted; restart the process")
        })?;
    let mut live = HashSet::new();
    let mut allocate = |spec: &TensorSpec| {
        allocator
            .allocate(spec, boundary.info, &mut live)
            .map(Rc::new)
    };
    let inputs = inputs
        .into_iter()
        .enumerate()
        .map(|(index, spec)| {
            if let Some(fixed) = &layout.fixed
                && fixed.route.positions == index
                && let Some(buffer) = &fixed.shared_positions
            {
                return Ok(Some(buffer.clone()));
            }
            spec.map(&mut allocate).transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut bank = |slot| -> Result<ReplayBank> {
        let outputs = outputs
            .iter()
            .copied()
            .map(&mut allocate)
            .collect::<Result<_>>()?;
        let scratch = capacity.iter().map(&mut allocate).collect::<Result<_>>()?;
        Ok(ReplayBank {
            state: None,
            recorded_source: None,
            outputs,
            scratch,
            slot,
        })
    };
    let banks = (0..mode.banks())
        .map(|offset| bank(slot + offset as u64))
        .collect::<Result<Vec<_>>>()?;
    if layout.corridor_alignment != 1
        && inputs
            .iter()
            .flatten()
            .chain(
                banks
                    .iter()
                    .flat_map(|bank| bank.outputs.iter().chain(&bank.scratch)),
            )
            .any(|buffer| {
                !buffer
                    .token
                    .addr()
                    .is_multiple_of(layout.corridor_alignment)
            })
    {
        return Err(kernel_error(
            "closed recurrent/FFN backing lacks its certified 64-byte alignment",
        ));
    }
    if layout.fixed.is_some() {
        check_fixed_backing(
            inputs
                .iter()
                .flatten()
                .chain(banks.iter().flat_map(|bank| &bank.outputs))
                .map(|buffer| (buffer.token.addr(), buffer.len)),
        )?;
    }
    if layout.replace.is_some() {
        let allocation = |buffer: &Rc<DeviceBuffer>, spec: &TensorSpec| {
            (buffer.token.addr(), spec.len.max(spec.dtype.byte_size()))
        };
        check_disjoint_backing(
            inputs
                .iter()
                .zip(&layout.capacity.inputs)
                .filter_map(|(buffer, spec)| buffer.as_ref().map(|buffer| allocation(buffer, spec)))
                .chain(banks.iter().flat_map(|bank| {
                    bank.outputs
                        .iter()
                        .zip(outputs.iter().copied())
                        .chain(bank.scratch.iter().zip(&capacity))
                        .map(|(buffer, spec)| allocation(buffer, spec))
                })),
            "recurrent",
            "ingress and all replacement banks",
        )?;
    }
    Ok(PreparedDeviceReplay {
        shared: shared.clone(),
        owner: Some(ReplayOwner {
            banks,
            uploads: std::iter::repeat_with(|| None).take(inputs.len()).collect(),
            inputs,
            transfer,
            stream,
            generation: 0,
            last: None,
        }),
        layout,
        scratch,
        index_plans,
        host_slots: host_slots.into(),
        mode,
    })
}

fn bind(
    buffer: &Rc<DeviceBuffer>,
    spec: &TensorSpec,
    writable: bool,
    live: &mut HashSet<*mut c_void>,
) -> Result<HostOrtValue> {
    if spec.len > buffer.len || !live.insert(buffer.token) {
        return Err(kernel_error(format!(
            "retained {:?} {:?} binding exceeds capacity or aliases live storage; recreate disjoint Device banks",
            spec.dtype, spec.shape
        )));
    }
    spec.value(HostOrtValueStorage::Replay {
        buffer: buffer.clone(),
        len: spec.len,
        writable,
    })
}

impl PreparedDeviceReplay {
    /// Compiled position input that this plan can lend after upload.
    /// An intermediate reader cannot certify that the original uploader
    /// has not refilled the buffer, so it cannot lend it again.
    pub fn uploaded_position_input(&self) -> Option<usize> {
        let fixed = self.layout.fixed.as_ref()?;
        (matches!(self.mode, ReplayMode::FixedStep(FixedReplayStorage::Append))
            && fixed.shared_positions.is_none())
        .then_some(fixed.route.positions)
    }

    /// Discard a suffix after a completed fixed replay. Zero resets the
    /// logical state while retaining all allocations and recorded graphs.
    /// Stale rows cannot become visible again without a successful overwrite.
    pub fn truncate_fixed_prefix(&mut self, rows: usize) -> Result<()> {
        Self::truncate_fixed_prefixes(std::slice::from_mut(self), rows)
    }

    /// Discard the same suffix across a set of fixed writers. Check every
    /// committed range and fence before changing any visible length.
    pub fn truncate_fixed_prefixes(plans: &mut [Self], rows: usize) -> Result<()> {
        for plan in plans.iter() {
            plan.check_truncation(rows)?;
        }
        for plan in plans {
            if let Some(last) = plan.owner.as_mut().and_then(|owner| owner.last.as_mut()) {
                last.live_prefix = rows;
            }
        }
        Ok(())
    }

    fn check_truncation(&self, rows: usize) -> Result<()> {
        if self.layout.fixed.is_none() {
            return Err(kernel_error(
                "only fixed prefix-bounded replay can discard rows. Use the original turn rollback for other state",
            ));
        }
        let owner = self.owner.as_ref().ok_or_else(quarantined_replay)?;
        let live = owner.last.as_ref().map_or(0, |p| p.live_prefix);
        if rows > live {
            return Err(kernel_error(format!(
                "cannot grow the committed Device prefix from {live} to {rows} by truncation. Append the missing rows first"
            )));
        }
        Ok(())
    }

    /// Run with concrete logical extents, supplying payloads for non-state
    /// inputs only. Outputs are Host bytes in compiled order; `None` marks
    /// private carried outputs. Prior state survives input rejection.
    pub fn run(
        &mut self,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
    ) -> Result<Vec<Option<Vec<u8>>>> {
        if self.mode.is_turn() {
            return Err(kernel_error(
                "this retained Device plan requires an explicit turn; begin a turn before running or committing state",
            ));
        }
        let (outputs, successor) = self.run_forward(
            inputs,
            extents,
            ReplayCursor::Committed,
            None,
            StagedReadback,
        )?;
        self.owner.as_mut().expect("fenced replay owner").last = Some(successor);
        Ok(outputs)
    }

    /// Begin a provisional turn on a three-bank or private append plan.
    /// A private append can only write beyond the committed prefix. Dropping
    /// the turn leaves the old cursor in force, even after several forwards.
    /// The guard borrows the plan exclusively; a second turn cannot begin
    /// until this turn commits, rolls back, or is dropped.
    ///
    /// ```compile_fail
    /// use nxrt_ep_api::abi::PreparedDeviceReplay;
    /// fn nested(plan: &mut PreparedDeviceReplay) {
    ///     let turn = plan.begin_turn().unwrap();
    ///     let _nested = plan.begin_turn().unwrap();
    ///     turn.rollback().unwrap();
    /// }
    /// ```
    #[doc(hidden)]
    pub fn begin_turn(&mut self) -> Result<PreparedDeviceReplayTurn<'_>> {
        let progress = self.start_turn()?;
        Ok(PreparedDeviceReplayTurn {
            plan: self,
            progress,
        })
    }

    fn start_turn(&self) -> Result<TurnProgress> {
        if !self.mode.is_turn()
            && !matches!(self.mode, ReplayMode::FixedStep(FixedReplayStorage::Append))
        {
            return Err(kernel_error(
                "two-bank Device replay cannot preserve a turn baseline; prepare the opt-in three-bank turn plan",
            ));
        }
        let current = self
            .owner
            .as_ref()
            .ok_or_else(quarantined_replay)?
            .last
            .clone();
        Ok(TurnProgress {
            pinned: current.as_ref().map(|last| last.bank),
            current,
            progressed: false,
            failed: false,
        })
    }

    fn run_forward<T: ReadbackTarget>(
        &mut self,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
        cursor: ReplayCursor<'_>,
        source_turn: Option<&PreparedDeviceReplayTurn<'_>>,
        target: T,
    ) -> Result<(Vec<Option<T::Output>>, ReplayPosition)> {
        let shared = &self.shared;
        let runtime = &shared.runtime;
        let contract = shared.ports.device().expect("replay Device contract");
        let partition = if let Some(replace) = &self.layout.replace {
            let DeviceGeometry::Explicit(template) = contract else {
                unreachable!("replacement admission requires an explicit Device contract");
            };
            template.resolve_boundary(extents, true, replace.empty_output)?
        } else {
            let static_binding =
                matches!(contract, DeviceGeometry::Static(_)) && extents.is_empty();
            contract
                .invocation_partition((!static_binding).then_some(extents))?
                .into_owned()
        };
        let owner = self.owner.as_mut().ok_or_else(quarantined_replay)?;
        let (last, pinned) = match cursor {
            ReplayCursor::Committed => (owner.last.as_ref(), None),
            ReplayCursor::Provisional { current, pinned } => (current, pinned),
        };
        let append = self.layout.validate(&partition, last, inputs)?;
        match (
            self.layout
                .fixed
                .as_ref()
                .and_then(|f| f.shared_positions.as_ref()),
            source_turn,
        ) {
            (None, None) => {}
            (Some(buffer), Some(turn)) => {
                turn.check_positions(buffer, append.expect("fixed span"))?
            }
            _ => {
                return Err(kernel_error(
                    "fixed replay positions source does not match the prepared route. Pass a completed turn only for a shared input",
                ));
            }
        }
        let positions = self
            .layout
            .fixed
            .as_ref()
            .map(|fixed| fixed.route.positions);
        let mut index_seals = [None; REPLAY_INDEX_LIMIT];
        for (out, plan) in index_seals.iter_mut().zip(self.index_plans) {
            *out = plan.map(|plan| plan.resolve(&partition)).transpose()?;
        }
        let boundary = runtime.device.as_ref().expect("replay Device boundary");
        let predecessor = last.map(|last| last.bank);
        let in_place = matches!(self.mode, ReplayMode::FixedStep(FixedReplayStorage::Append));
        let (slot, source) = if in_place {
            // The single private bank has no outstanding readers. The
            // authority above covers only the span verified by seal below.
            (0, 0)
        } else {
            let slot = (0..owner.banks.len())
                .find(|&slot| Some(slot) != predecessor && Some(slot) != pinned)
                .ok_or_else(|| kernel_error("retained Device replay has no bank disjoint from its predecessor and committed turn; recreate the plan"))?;
            // Even empty past inputs need a valid, disjoint Device token.
            (
                slot,
                predecessor.unwrap_or_else(|| (slot + 1) % owner.banks.len()),
            )
        };
        let mut live = HashSet::new();
        let mut bound = Vec::with_capacity(partition.inputs.len());
        // Large zero seeds are one-shot. Keep them local so even rejection
        // before submission retires them without growing the warm workspace.
        let mut seeds = Vec::new();
        for (index, spec) in partition.inputs.iter().enumerate() {
            let (buffer, writable) = if let Some(output) = self.layout.carry[index] {
                let seed = self.layout.replace.is_some() && predecessor.is_none() && spec.len != 0;
                if seed {
                    seeds.push((
                        index,
                        spec.value(HostOrtValueStorage::Staging(HostStaging::new(
                            &shared.host_provider,
                            spec,
                        )?))?,
                    ));
                }
                (&owner.banks[source].outputs[output], seed)
            } else if source_turn.is_some() && positions == Some(index) {
                // Never grant a transfer endpoint or a write loan for a
                // borrowed input, even during preparation of the upload list.
                (
                    owner.inputs[index].as_ref().expect("shared positions"),
                    false,
                )
            } else {
                let upload = &mut owner.uploads[index];
                if let Some(bytes) = inputs[index].filter(|bytes| !bytes.is_empty()) {
                    let idle = upload.take().map(HostStaging::reclaim);
                    let staged =
                        upload.insert(staged_value(&shared.host_provider, spec, bytes, idle)?);
                    if let Some(seal) = index_seals
                        .iter()
                        .flatten()
                        .find(|seal| seal.spec.input == index)
                    {
                        seal_host_indices(staged, spec, seal.resolved.rows)?;
                    }
                    if let Some(span) = append.filter(|_| positions == Some(index)) {
                        span.seal(staged)?;
                    }
                } else if index_seals
                    .iter()
                    .flatten()
                    .any(|seal| seal.spec.input == index)
                {
                    return Err(kernel_error(format!(
                        "retained index input {index} requires a nonempty signed Host payload on each submission"
                    )));
                } else {
                    // Empty logical inputs cannot inherit a prior upload.
                    *upload = None;
                }
                (
                    owner.inputs[index].as_ref().expect("uncarried allocation"),
                    true,
                )
            };
            // The paired output below owns the only storage loan. The
            // input descriptor exposes identity, never a second write loan.
            let value = if in_place && self.layout.carry[index].is_some() {
                spec.value(HostOrtValueStorage::Replay {
                    buffer: buffer.clone(),
                    len: spec.len,
                    writable: false,
                })?
            } else {
                bind(buffer, spec, writable, &mut live)?
            };
            bound.push(Some(value));
        }
        let outputs = owner.banks[slot]
            .outputs
            .iter()
            .zip(&partition.outputs)
            .map(|(buffer, spec)| bind(buffer, spec, true, &mut live))
            .collect::<Result<_>>()?;
        let scratch = owner.banks[slot]
            .scratch
            .iter()
            .zip(&self.scratch)
            .map(|(buffer, spec)| {
                spec.resolve(&partition.inputs)
                    .map(|logical| (buffer.clone(), logical))
            })
            .collect::<Result<_>>()?;
        // Host funding may invoke external code. Reserve all destinations
        // before acquiring the submission right or changing the replay bank.
        let mut readbacks = self
            .host_slots
            .iter()
            .map(|&index| {
                Ok((
                    index,
                    target.prepare_readback(&partition.outputs[index], &shared.host_provider)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let reservation =
            bound::DispatchReservation::acquire(boundary, DeviceTransaction::PendingDispatch)?;
        let generation = owner.generation.checked_add(1).ok_or_else(|| {
            kernel_error("retained Device generation is exhausted; recreate the plan")
        })?;
        let bank = &mut owner.banks[slot];
        if bank.recorded_source != Some(source) {
            // An executable retains only this exact predecessor/successor
            // pair. Bound the cache to one executable per destination bank.
            bank.state = None;
        }
        if bank.state.is_none() {
            bank.state = Some(State::create(shared)?);
            bank.recorded_source = Some(source);
        }
        let state = bank.state.as_ref().expect("retained state");
        let scratch = DeviceScratch {
            info: boundary.info,
            live,
            backing: ScratchBacking::Replay(ScratchLoans {
                slots: scratch,
                next: 0,
                rejected: false,
            }),
        };
        let mut context = state.context(bound, outputs, Some(scratch));
        context.device_replay = Some(ReplaySubmission {
            stream: 0,
            plan: shared.info.addr(),
            slot: bank.slot,
            generation,
        });
        context.stream = Some(owner.stream.clone());
        owner.generation = generation;
        let upload = (|| -> Result<()> {
            // Merge transient and reusable sources in compiled input order.
            let mut seeds = seeds.iter().peekable();
            for (index, source) in owner.uploads.iter().enumerate() {
                let source = match source {
                    Some(view) => view,
                    None => match seeds.next_if(|(slot, _)| *slot == index) {
                        Some((_, seed)) => seed,
                        None => continue,
                    },
                };
                owner.transfer.copy_with_stream(
                    shared.index,
                    "retained Host upload",
                    source,
                    context.device_inputs_mut()[index]
                        .as_mut()
                        .expect("bound input"),
                    Some(&owner.stream),
                )?;
                if self.layout.replace.is_some() && self.layout.carry[index].is_some() {
                    let Some(HostOrtValue {
                        storage: HostOrtValueStorage::Replay { writable, .. },
                        ..
                    }) = &mut context.device_inputs_mut()[index]
                    else {
                        return Err(kernel_error(
                            "recurrent seed lost its exact owned input; recreate the plan",
                        ));
                    };
                    *writable = false;
                }
            }
            for input in index_seals
                .iter()
                .flatten()
                .map(|seal| seal.spec.input)
                .chain(positions)
            {
                let Some(HostOrtValue {
                    storage: HostOrtValueStorage::Replay { writable, .. },
                    ..
                }) = &mut context.device_inputs_mut()[input]
                else {
                    return Err(kernel_error(format!(
                        "retained sealed input {input} lost its exact owned upload endpoint; recreate the plan"
                    )));
                };
                *writable = false;
            }
            context.device_index_seals = index_seals;
            Ok(())
        })();
        let outcome = (|| -> std::result::Result<(), SubmissionFailure> {
            upload?;
            state.compute_and_flush(&mut context)?;
            let written = context.acquired_device_outputs().map_err(|error| {
                // Only these layouts can discard the successor or overwrite
                // provisional rows after a fenced descriptor rejection.
                if self.mode.is_turn() || append.is_some() {
                    SubmissionFailure::Retire(error)
                } else {
                    SubmissionFailure::Quarantine(error)
                }
            })?;
            for (index, host) in &mut readbacks {
                owner.transfer.copy(
                    shared.index,
                    "retained Host readback",
                    &written[*index],
                    host,
                )?;
            }
            Ok(())
        })();
        match outcome {
            Ok(()) => {}
            Err(SubmissionFailure::Retire(error)) => {
                bank.state = None;
                return Err(error);
            }
            Err(SubmissionFailure::Quarantine(error)) => {
                return Err(
                    reservation.quarantine((self.owner.take(), context, seeds, readbacks), error)
                );
            }
        }
        let mut result: Vec<_> = std::iter::repeat_with(|| None)
            .take(partition.outputs.len())
            .collect();
        for (index, host) in readbacks {
            result[index] = Some(target.finish(host));
        }
        shared.calls.fetch_add(1, Ordering::Relaxed);
        Ok((
            result,
            ReplayPosition {
                bank: slot,
                partition,
                live_prefix: append.map_or(0, |span| span.end),
            },
        ))
    }
}

fn quarantined_replay() -> EpError {
    kernel_error(
        "retained Device replay is quarantined because completion is unproven; restart before replay",
    )
}

/// One provisional turn. A failed forward prevents commit. Dropping the
/// guard rolls back completed work without copying Device state. An unknown
/// fence still quarantines the entire plan and cannot be rolled back safely.
#[must_use = "commit the retained Device turn to publish its candidate state, or drop it to roll back"]
pub struct PreparedDeviceReplayTurn<'a> {
    plan: &'a mut PreparedDeviceReplay,
    progress: TurnProgress,
}

struct TurnProgress {
    pinned: Option<usize>,
    current: Option<ReplayPosition>,
    progressed: bool,
    failed: bool,
}

impl TurnProgress {
    fn run<T: ReadbackTarget>(
        &mut self,
        plan: &mut PreparedDeviceReplay,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
        source_turn: Option<&PreparedDeviceReplayTurn<'_>>,
        target: T,
    ) -> Result<Vec<Option<T::Output>>> {
        if self.failed {
            return Err(if plan.owner.is_none() {
                quarantined_replay()
            } else {
                kernel_error(
                    "retained Device turn has a failed forward; roll back before beginning another turn",
                )
            });
        }
        let cursor = ReplayCursor::Provisional {
            current: self.current.as_ref(),
            pinned: self.pinned,
        };
        // A failed or unwound refill invalidates the previous seal even
        // when the turn already completed an earlier forward.
        self.failed = true;
        let (outputs, successor) =
            plan.run_forward(inputs, extents, cursor, source_turn, target)?;
        self.current = Some(successor);
        self.progressed = true;
        self.failed = false;
        Ok(outputs)
    }

    fn successor(&self, plan: &PreparedDeviceReplay) -> Result<&ReplayPosition> {
        plan.owner.as_ref().ok_or_else(quarantined_replay)?;
        self.current.as_ref().filter(|_| self.progressed && !self.failed).ok_or_else(|| {
            kernel_error("cannot commit a failed or empty retained Device turn; begin a fresh turn and complete at least one forward")
        })
    }

    fn publish(&mut self, plan: &mut PreparedDeviceReplay) {
        plan.owner.as_mut().expect("validated replay owner").last = self.current.take();
    }

    fn commit(&mut self, plan: &mut PreparedDeviceReplay) -> Result<()> {
        self.successor(plan)?;
        self.publish(plan);
        Ok(())
    }
}

impl PreparedDeviceReplayTurn<'_> {
    // The source turn borrows its only uploader exclusively through this
    // submission. Its most recent successful forward sealed exactly the
    // contiguous range ending at live_prefix and fenced before returning.
    fn check_positions(&self, buffer: &Rc<DeviceBuffer>, span: AppendSpan) -> Result<()> {
        let last = self.progress.successor(self.plan)?;
        let invalid = || {
            kernel_error(format!(
                "shared positions require the original completed upload for rows {}..{}. Run that writer first with matching positions",
                span.start, span.end
            ))
        };
        let slot = self.plan.uploaded_position_input().ok_or_else(invalid)?;
        let owner = self.plan.owner.as_ref().ok_or_else(quarantined_replay)?;
        if !owner.inputs[slot]
            .as_ref()
            .is_some_and(|source| Rc::ptr_eq(source, buffer))
            || last.live_prefix != span.end
            || last.partition.inputs[slot].shape[1] != span.end - span.start
        {
            return Err(invalid());
        }
        Ok(())
    }

    /// Atomically publish one logical prefix for a sequence of fixed append
    /// writers. A failed, empty or mismatched writer rolls back the whole set.
    pub fn commit_fixed_appends(turns: Vec<Self>) -> Result<()> {
        if turns.is_empty() {
            return Err(kernel_error(
                "cannot commit an empty append group. Supply a completed turn for each fixed writer",
            ));
        }
        let mut prefix = None;
        for turn in &turns {
            let next = turn.progress.successor(turn.plan)?.live_prefix;
            if !matches!(
                turn.plan.mode,
                ReplayMode::FixedStep(FixedReplayStorage::Append)
            ) || prefix.is_some_and(|n| n != next)
            {
                return Err(kernel_error(
                    "fixed Device writers must all append through the same row. Check each writer's positions and query width",
                ));
            }
            prefix = Some(next);
        }
        // Exclusive turn borrows keep every checked owner live. Publication
        // only moves cursors, without plugin calls or another fallible step.
        for mut turn in turns {
            turn.progress.publish(turn.plan);
        }
        Ok(())
    }

    /// Return fenced Host outputs for use inside this provisional turn.
    /// Do not publish external responses until the whole turn commits.
    pub fn run(
        &mut self,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
    ) -> Result<Vec<Option<Vec<u8>>>> {
        self.progress
            .run(self.plan, inputs, extents, None, StagedReadback)
    }

    /// Use the caller's Host allocation domain for provisional outputs.
    /// The enclosing turn still controls publication of the successor.
    /// When borrowing positions, omit that Host payload and pass the
    /// original uploader after its matching forward completes.
    pub fn run_in(
        &mut self,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
        owner: &Arc<dyn crate::ExecutionProvider>,
        source_turn: Option<&PreparedDeviceReplayTurn<'_>>,
    ) -> Result<Vec<Option<crate::HostOutputBytes>>> {
        self.progress
            .run(self.plan, inputs, extents, source_turn, owner)
    }

    /// Publish the final already-fenced successor logically, without a Device copy.
    pub fn commit(mut self) -> Result<()> {
        self.progress.commit(self.plan)
    }

    /// Explicitly discard this turn while keeping the last committed owner.
    pub fn rollback(self) -> Result<()> {
        if self.plan.owner.is_none() {
            return Err(quarantined_replay());
        }
        Ok(())
    }
}

enum TurnSlot {
    Ready(Box<PreparedDeviceReplay>),
    Borrowed,
    Quarantined,
}

/// Thread-affine checkout for callers that must own their turn across other
/// mutable state operations. Exactly one turn can take the prepared plan.
#[doc(hidden)]
pub struct DeviceReplayTurnOwner(Rc<Cell<TurnSlot>>);

impl DeviceReplayTurnOwner {
    pub fn new(plan: PreparedDeviceReplay) -> Result<Self> {
        plan.start_turn()?;
        Ok(Self(Rc::new(Cell::new(TurnSlot::Ready(Box::new(plan))))))
    }

    pub fn begin(&self) -> Result<OwnedPreparedDeviceReplayTurn> {
        match self.0.replace(TurnSlot::Borrowed) {
            TurnSlot::Ready(plan) => match plan.start_turn() {
                Ok(progress) => Ok(OwnedPreparedDeviceReplayTurn {
                    owner: Rc::clone(&self.0),
                    plan: Some(plan),
                    progress,
                }),
                Err(error) => {
                    self.0.set(TurnSlot::Ready(plan));
                    Err(error)
                }
            },
            TurnSlot::Borrowed => Err(kernel_error(
                "a retained Device turn already owns this plan; finish that turn before beginning another",
            )),
            TurnSlot::Quarantined => {
                self.0.set(TurnSlot::Quarantined);
                Err(quarantined_replay())
            }
        }
    }
}

/// A checked-out turn returns its plan on commit, rollback, or drop.
/// Unknown completion permanently poisons the checkout slot.
#[doc(hidden)]
#[must_use = "commit the retained Device turn, or drop it to return its committed plan unchanged"]
pub struct OwnedPreparedDeviceReplayTurn {
    owner: Rc<Cell<TurnSlot>>,
    plan: Option<Box<PreparedDeviceReplay>>,
    progress: TurnProgress,
}

impl OwnedPreparedDeviceReplayTurn {
    pub fn run(
        &mut self,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
    ) -> Result<Vec<Option<Vec<u8>>>> {
        self.progress.run(
            self.plan.as_deref_mut().expect("checked-out plan"),
            inputs,
            extents,
            None,
            StagedReadback,
        )
    }

    pub fn commit(mut self) -> Result<()> {
        self.progress
            .commit(self.plan.as_deref_mut().expect("checked-out plan"))
    }

    pub fn rollback(self) -> Result<()> {
        if self.plan.as_ref().is_none_or(|plan| plan.owner.is_none()) {
            return Err(quarantined_replay());
        }
        Ok(())
    }
}

impl Drop for OwnedPreparedDeviceReplayTurn {
    fn drop(&mut self) {
        if let Some(plan) = self.plan.take() {
            // Only a successful checkout can own this guard. `begin` leaves a
            // borrowed slot unchanged on re-entry. No RefCell borrow or callback
            // is needed to return the plan, even when unwinding.
            self.owner.set(if plan.owner.is_some() {
                TurnSlot::Ready(plan)
            } else {
                TurnSlot::Quarantined
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrent_replay_accepts_only_private_invariant_state_and_certified_empty_history() {
        let query = SymbolId(0);
        let fp32 = |dims| TensorShape {
            name: None,
            dtype: DataType::Float32,
            dims,
        };
        for history in [0, 2] {
            let x = || fp32(vec![1.into(), 40.into(), Dim::Symbolic(query)]);
            let conv = || fp32(vec![1.into(), 40.into(), history.into()]);
            let matrix = || fp32(vec![1.into(), 6.into(), 4.into(), 4.into()]);
            let context = || fp32(vec![1.into(), Dim::Symbolic(query), 6.into(), 4.into()]);
            let gate = || fp32(vec![1.into(), Dim::Symbolic(query), 6.into()]);
            let template = PartitionTemplate {
                inputs: vec![x(), conv(), matrix(), gate(), gate()],
                outputs: vec![context(), conv(), matrix()],
            };
            let route = RecurrentReplaceRouteV1 {
                convolution: ReplayStatePair {
                    past: 1,
                    present: 1,
                },
                recurrent: ReplayStatePair {
                    past: 2,
                    present: 2,
                },
                context_output: 0,
                convolution_scratch: ReplayScratchSpec {
                    slot: 0,
                    source_input: 0,
                    trailing_width: 0,
                    onnx_dtype: DataType::Float32.to_onnx(),
                },
                convolution_geometry: [40, history],
                recurrent_geometry: [6, 4, 4],
            };
            let conv_shape = [1, 40, history];
            let matrix_shape = [1, 6, 4, 4];
            let author = || {
                [
                    AuthoredRecurrentReplace {
                        pair: route.convolution,
                        role: RecurrentReplaceRole::ConvolutionHistory,
                        shape: &conv_shape,
                        dtype: DataType::Float32,
                        invariant_replace: true,
                        forbid_aliasing: true,
                        literal_fp32_seed: Some(0.0),
                    },
                    AuthoredRecurrentReplace {
                        pair: route.recurrent,
                        role: RecurrentReplaceRole::GatedDeltaMatrix,
                        shape: &matrix_shape,
                        dtype: DataType::Float32,
                        invariant_replace: true,
                        forbid_aliasing: true,
                        literal_fp32_seed: Some(0.0),
                    },
                ]
            };
            let empty = (history == 0).then_some(1);
            let max = HashMap::from([(query, 6)]);
            let step = HashMap::from([(query, 1)]);
            let capacity = template.resolve_boundary(&max, true, empty).unwrap();
            let next = template.resolve_boundary(&step, true, empty).unwrap();
            if history == 0 {
                assert!(template.resolve_boundary(&max, true, None).is_err());
                assert!(template.resolve_boundary(&step, true, Some(2)).is_err());
            }
            let x = [0; 40 * 4];
            let gate = [0; 6 * 4];
            let inputs = [
                Some(x.as_slice()),
                None,
                None,
                Some(gate.as_slice()),
                Some(gate.as_slice()),
            ];
            let compact = ReplayLayout::new(capacity, &[(1, 1), (2, 2)], &[0]).unwrap();
            assert!(compact.validate(&next, None, &inputs).is_err());

            let authored = author();
            let mut invalid_seed = author();
            invalid_seed[1].literal_fp32_seed = Some(-0.0);
            assert!(
                resolve_recurrent_replace_layout(&template, &[0], &max, &invalid_seed, route)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("literal +0 seed")
            );
            let duplicate = RecurrentReplaceRouteV1 {
                recurrent: route.convolution,
                ..route
            };
            assert!(
                resolve_recurrent_replace_layout(&template, &[0], &max, &authored, duplicate)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("invalid recurrent replacement route")
            );
            let mut fixed_inputs = template.inputs.clone();
            fixed_inputs[0].dims[2] = 6.into();
            let fixed = PartitionTemplate {
                inputs: fixed_inputs,
                outputs: template.outputs.clone(),
            };
            assert!(
                resolve_recurrent_replace_layout(&fixed, &[0], &max, &authored, route).is_err()
            );

            let layout = resolve_recurrent_replace_layout(&template, &[0], &max, &authored, route)
                .unwrap()
                .layout;
            let committed = ReplayPosition {
                bank: 1,
                partition: template.resolve_boundary(&max, true, empty).unwrap(),
                live_prefix: 0,
            };
            assert_eq!(layout.validate(&next, None, &inputs).unwrap(), None);
            assert_eq!(
                layout.validate(&next, Some(&committed), &inputs).unwrap(),
                None
            );
            assert!(
                layout
                    .validate(
                        &next,
                        Some(&committed),
                        &[inputs[0], Some(&[]), None, inputs[3], inputs[4]]
                    )
                    .unwrap_err()
                    .to_string()
                    .contains("no Host override")
            );
            let mut wrong = template.resolve_boundary(&step, true, empty).unwrap();
            wrong.outputs[1].shape[1] = 39;
            wrong.outputs[1].len = 39 * history * 4;
            assert!(
                layout
                    .validate(&wrong, Some(&committed), &inputs)
                    .unwrap_err()
                    .to_string()
                    .contains("exact invariant FP32 shapes")
            );
        }
    }

    fn fixed_partition(query: usize) -> Partition {
        let tensor = |dtype, shape: &[usize]| TensorSpec {
            dtype,
            shape: shape.to_vec(),
            len: checked_expected_bytes(dtype, shape).unwrap(),
        };
        let cache = tensor(DataType::Float16, &[1, 2, 6, 8]);
        let update = tensor(DataType::Float16, &[1, 2, query, 8]);
        let value = tensor(DataType::Float32, &[1, 4, query, 8]);
        let positions = tensor(DataType::Int64, &[1, query]);
        Partition {
            inputs: vec![
                cache.clone(),
                cache.clone(),
                update.clone(),
                update,
                value.clone(),
                positions,
            ],
            outputs: vec![cache.clone(), cache, value],
        }
    }

    #[test]
    fn fixed_replay_admits_only_private_disjoint_pairs_and_certified_y() {
        let route = FixedPairRoute {
            key_update: 2,
            value_update: 3,
            query: 4,
            positions: 5,
            output: 2,
        };
        let pairs = [(0, 0), (1, 1)];
        assert!(ReplayLayout::new_fixed(fixed_partition(4), &pairs, &[2], route).is_ok());
        for bad in [
            FixedPairRoute {
                positions: 2,
                ..route
            },
            FixedPairRoute {
                value_update: 0,
                ..route
            },
            FixedPairRoute { query: 5, ..route },
            FixedPairRoute { output: 1, ..route },
            FixedPairRoute::UNSET,
        ] {
            assert!(ReplayLayout::new_fixed(fixed_partition(4), &pairs, &[2], bad).is_err());
        }
        assert!(
            ReplayLayout::new_fixed(fixed_partition(4), &[(0, 0), (0, 1)], &[2], route).is_err()
        );
        assert!(ReplayLayout::new_fixed(fixed_partition(4), &pairs, &[0, 2], route).is_err());
        let mut bad = fixed_partition(4);
        bad.outputs[1].shape = vec![1, 2, 3, 16];
        assert!(ReplayLayout::new_fixed(bad, &pairs, &[2], route).is_err());
    }

    #[test]
    fn fixed_layout_uses_a_separate_live_cursor_and_one_query_extent() {
        let route = FixedPairRoute {
            key_update: 2,
            value_update: 3,
            query: 4,
            positions: 5,
            output: 2,
        };
        let pairs = [(0, 0), (1, 1)];
        let layout = ReplayLayout::new_fixed(fixed_partition(4), &pairs, &[2], route).unwrap();
        let next = fixed_partition(2);
        let bytes = [0; 256];
        let inputs = [
            None,
            None,
            Some(&bytes[..next.inputs[2].len]),
            Some(&bytes[..next.inputs[3].len]),
            Some(&bytes[..next.inputs[4].len]),
            Some(&bytes[..next.inputs[5].len]),
        ];
        let compact = ReplayLayout::new(fixed_partition(4), &pairs, &[2]).unwrap();
        assert!(compact.validate(&next, None, &inputs).is_err());
        assert_eq!(
            layout.validate(&next, None, &inputs).unwrap(),
            Some(AppendSpan { start: 0, end: 2 })
        );
        let mut old = ReplayPosition {
            bank: 0,
            partition: fixed_partition(4),
            live_prefix: 4,
        };
        assert_eq!(
            layout.validate(&next, Some(&old), &inputs).unwrap(),
            Some(AppendSpan { start: 4, end: 6 })
        );
        for past in [5, usize::MAX] {
            old.live_prefix = past;
            assert!(layout.validate(&next, Some(&old), &inputs).is_err());
        }
        for slot in [2, 3, 4, 5] {
            let mut bad = next.clone();
            bad.inputs[slot] = fixed_partition(1).inputs[slot].clone();
            let mut truncated = inputs;
            truncated[slot] = Some(&bytes[..bad.inputs[slot].len]);
            assert!(layout.validate(&bad, None, &truncated).is_err());
        }
        let mut raw_past = inputs;
        raw_past[0] = Some(&[]);
        assert!(layout.validate(&next, None, &raw_past).is_err());
        let zero = [
            None,
            None,
            Some(&[][..]),
            Some(&[][..]),
            Some(&[][..]),
            Some(&[][..]),
        ];
        assert!(layout.validate(&fixed_partition(0), None, &zero).is_err());
    }

    #[test]
    fn fixed_position_seal_checks_owned_bytes_against_the_current_span() {
        let spec = &fixed_partition(2).inputs[5];
        let span = AppendSpan { start: 2, end: 4 };
        for (positions, valid) in [
            ([2_i64, 3], true),
            ([0, 1], false),
            ([2, 2], false),
            ([2, 4], false),
            ([2, -1], false),
        ] {
            let mut caller: Vec<_> = positions.into_iter().flat_map(i64::to_ne_bytes).collect();
            let SubmissionInput::Staged(Some(owned)) =
                stage_input(&staging_provider(), spec, &caller).unwrap()
            else {
                panic!("expected owned position staging");
            };
            caller.fill(0);
            assert_eq!(span.seal(&owned).is_ok(), valid, "{positions:?}");
        }
    }

    #[test]
    fn fixed_backing_rejects_shifted_aliases_and_overflow() {
        assert!(check_fixed_backing([(1024, 48), (1072, 48), (1120, 16)]).is_ok());
        assert!(check_fixed_backing([(1024, 48), (1070, 48), (1120, 16)]).is_err());
        assert!(check_fixed_backing([(1024, 48), (usize::MAX - 7, 16)]).is_err());
    }

    #[test]
    fn replay_turn_backing_budget_includes_empty_ingress_and_checks_total_overflow() {
        let empty = TensorSpec {
            dtype: DataType::Int64,
            shape: vec![0],
            len: 0,
        };
        let output = TensorSpec {
            dtype: DataType::Float32,
            shape: vec![2],
            len: 8,
        };
        let scratch = TensorSpec {
            dtype: DataType::Float32,
            shape: vec![4],
            len: 16,
        };
        assert_eq!(
            replay_backing_bytes(
                &[Some(&empty), None],
                &[&output],
                std::slice::from_ref(&scratch),
                3
            ),
            Some(80)
        );
        let huge = TensorSpec {
            len: usize::MAX / 2 + 1,
            ..scratch
        };
        assert_eq!(replay_backing_bytes(&[], &[&output], &[huge], 3), None);
    }

    #[test]
    fn compact_turn_price_prefers_checked_typed_capacity_without_a_device() -> Result<()> {
        let tensor = |dtype, shape: &[usize]| TensorSpec {
            dtype,
            shape: shape.to_vec(),
            len: checked_expected_bytes(dtype, shape).unwrap(),
        };
        let metadata = |query| Partition {
            inputs: vec![
                tensor(DataType::Int64, &[1, query]),
                tensor(DataType::Float16, &[1, 2, 15, 8]),
            ],
            outputs: vec![
                tensor(DataType::Float32, &[1, 1, 16]),
                tensor(DataType::Float16, &[1, 2, 16, 8]),
            ],
        };
        let spec = ReplayScratchSpec {
            slot: 0,
            source_input: 0,
            onnx_dtype: DataType::Float32.to_onnx(),
            trailing_width: 16,
        };
        let price = |query, spec| {
            let plan = resolve_compact_layout(metadata(query), &[0], &[(1, 1)], &[spec], &[])?;
            resolve_backing(&plan.layout, &plan.scratch)?
                .turn_bytes(ReplayMode::Turn { backing_limit: 0 })
        };
        assert_eq!(price(32, spec)?, 8_128);
        assert_eq!(price(128, spec)?, 27_328);
        // The carried prior is not separately charged; the larger present
        // covers it in every bank. Neither branch has an allocator to use.
        assert!(price(128, spec)? <= 27_328);
        assert!(price(128, spec)? > 27_327 && price(32, spec)? <= 27_327);
        assert!(price(0, spec).is_err());
        for malformed in [
            ReplayScratchSpec { slot: 1, ..spec },
            ReplayScratchSpec {
                source_input: 1,
                ..spec
            },
            ReplayScratchSpec {
                onnx_dtype: DataType::String.to_onnx(),
                ..spec
            },
        ] {
            assert!(
                price(128, malformed)
                    .unwrap_err()
                    .to_string()
                    .contains("invalid retained scratch descriptor")
            );
        }
        Ok(())
    }

    #[test]
    fn replay_index_route_keeps_fixed_and_logical_bounds_independent() {
        let tensor = |dtype, shape: &[usize]| TensorSpec {
            dtype,
            shape: shape.to_vec(),
            len: checked_expected_bytes(dtype, shape).unwrap(),
        };
        let layout = ReplayLayout::new(
            Partition {
                inputs: vec![
                    tensor(DataType::Int32, &[1, 4]),
                    tensor(DataType::Int64, &[1]),
                    tensor(DataType::Float16, &[1, 1, 4, 64]),
                ],
                outputs: vec![
                    tensor(DataType::Float32, &[1, 4, 64]),
                    tensor(DataType::Float16, &[1, 1, 5, 64]),
                ],
            },
            &[(2, 1)],
            &[0],
        )
        .unwrap();
        let fixed = ReplayIndexSpec::fixed(ReplayIndexSeal {
            input: 0,
            onnx_dtype: DataType::Int32.to_onnx(),
            rows: 7,
        });
        let i64 = DataType::Int64.to_onnx();
        let dynamic = ReplayIndexSpec::logical_output(1, i64, 0, 1);
        let [Some(table), Some(query)] =
            IndexPlan::compile_route(&[fixed, dynamic], &layout, &[0]).unwrap()
        else {
            panic!("both compiled seals are required");
        };
        let live = |s| Partition {
            inputs: layout.capacity.inputs.clone(),
            outputs: vec![
                tensor(DataType::Float32, &[1, s, 64]),
                layout.capacity.outputs[1].clone(),
            ],
        };
        assert_eq!(table.resolve(&live(1)).unwrap().resolved.rows, 7);
        let old = query.resolve(&live(4)).unwrap();
        let current = query.resolve(&live(1)).unwrap();
        assert_eq!(old.resolved.rows, 4);
        assert_eq!(current.resolved.rows, 1);
        assert_ne!(old.resolved, current.resolved);
        assert!(query.resolve(&live(0)).is_err());
        let input = &layout.capacity.inputs[1];
        for raw in [0_i64, -1, 1, -2, i64::MIN] {
            let SubmissionInput::Staged(Some(staged)) =
                stage_input(&staging_provider(), input, &raw.to_ne_bytes()).unwrap()
            else {
                panic!("expected owned Host bytes");
            };
            assert_eq!(
                seal_host_indices(&staged, input, current.resolved.rows).is_ok(),
                matches!(raw, -1 | 0)
            );
        }
        for wrong in [
            ReplayIndexSpec::logical_output(1, i64, 0, 0),
            ReplayIndexSpec::logical_output(1, i64, 1, 1),
            ReplayIndexSpec::logical_output(2, i64, 0, 1),
            ReplayIndexSpec::logical_output(1, DataType::Int32.to_onnx(), 0, 1),
            ReplayIndexSpec::default(),
        ] {
            assert!(IndexPlan::compile_route(&[fixed, wrong], &layout, &[0]).is_err());
        }
        assert!(IndexPlan::compile_route(&[dynamic, dynamic], &layout, &[0]).is_err());
        assert!(IndexPlan::compile_route(&[fixed, dynamic], &layout, &[1]).is_err());
        assert!(IndexPlan::compile_route(&[fixed, dynamic, fixed], &layout, &[0]).is_err());
    }

    #[test]
    fn query_scratch_route_accepts_more_descriptors_than_carry_pairs() {
        let pairs = [ReplayStatePair {
            past: 1,
            present: 2,
        }];
        let route = query_scratch_route(&pairs, |requested, scratch, count| {
            assert_eq!(requested, pairs);
            assert_eq!(*count, scratch.len());
            assert!(scratch.len() > requested.len());
            for (slot, descriptor) in scratch[..2].iter_mut().enumerate() {
                *descriptor = ReplayScratchSpec {
                    slot,
                    source_input: 0,
                    onnx_dtype: DataType::Float32.to_onnx(),
                    trailing_width: 48,
                };
            }
            *count = 2;
            1
        })
        .unwrap()
        .unwrap();
        assert_eq!(route.len(), 2);
        assert_eq!(route[1].slot, 1);
        assert_eq!(route[1].trailing_width, 48);
    }

    #[test]
    fn query_scratch_route_rejects_malformed_success_counts() {
        let pairs = [ReplayStatePair {
            past: 1,
            present: 2,
        }];
        for invalid in [0, MAX_SCRATCH_DESCRIPTORS + 1, usize::MAX] {
            let error = query_scratch_route(&pairs, |_, _, count| {
                *count = invalid;
                1
            })
            .unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains(&format!("returned {invalid} scratch descriptors")),
                "{message}"
            );
        }
    }
}
