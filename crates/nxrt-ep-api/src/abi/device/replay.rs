use super::{super::device_submission::ActiveIndexSeal, *};
use crate::device_recording::{
    REPLAY_INDEX_LIMIT, ReplayIndexSeal, ReplayIndexSpec, ReplayScratchSpec, ReplayStatePair,
    ReplaySubmission,
};
use std::{
    cell::{Cell, RefCell},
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
}

impl TypedScratch {
    fn resolve(&self, inputs: &[TensorSpec]) -> Result<TensorSpec> {
        let input = &inputs[self.source];
        let mut shape = input.shape.clone();
        if self.trailing_width != 0 {
            shape.push(self.trailing_width);
        }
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

    fn require_complete(&self) -> Result<()> {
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
        Ok(Self { capacity, carry })
    }

    fn validate(
        &self,
        next: &Partition,
        committed: Option<&Partition>,
        inputs: &[Option<&[u8]>],
    ) -> Result<()> {
        if inputs.len() != self.capacity.inputs.len() {
            return Err(kernel_error(format!(
                "retained plan expects {} Host input slots, got {}; pass None only for carried state",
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
                let prior = committed.map(|prior| &prior.outputs[output]);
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
            } else if host.is_none_or(|bytes| bytes.len() != spec.len) {
                return Err(kernel_error(format!(
                    "retained Host input {index} needs {} bytes for {:?} {:?}; supply the exact logical payload",
                    spec.len, spec.dtype, spec.shape
                )));
            }
        }
        Ok(())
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
    transfer: Transfer,
    stream: Option<InvocationStream>,
    generation: u64,
    last: Option<ReplayPosition>,
}

#[derive(Clone)]
struct ReplayPosition {
    bank: usize,
    partition: Partition,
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
    Turn { backing_limit: usize },
}

impl ReplayMode {
    fn banks(self) -> usize {
        match self {
            Self::Step => 2,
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

fn available(boundary: &DeviceBoundary) -> Result<std::sync::MutexGuard<'_, DeviceTransaction>> {
    let guard = boundary.transaction.lock().map_err(|_| {
        kernel_error("retained Device transaction lock is poisoned; restart before replay")
    })?;
    if *guard != DeviceTransaction::Idle {
        return Err(kernel_error(
            "retained Device replay cannot enter a reserved or quarantined runtime; wait for acquisition or restart after unproven completion",
        ));
    }
    Ok(guard)
}

pub(crate) fn prepare_replay(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    pairs: &[(usize, usize)],
    mode: ReplayMode,
) -> Result<PreparedDeviceReplay> {
    let runtime = &shared.runtime;
    if runtime.device.is_none()
        || !matches!(shared.device_contract, Some(DeviceContract::Explicit(_)))
    {
        return Err(kernel_error(
            "retained replay requires an exact symbolic strict Device partition",
        ));
    }
    let unsupported = || {
        kernel_error(
            "this compiled Device plan does not authorize retained replay with these state pairs; select a supported aggregate partition and supply its exact compiled past/present ports",
        )
    };
    let requested = pairs
        .iter()
        .map(|&(past, present)| ReplayStatePair { past, present })
        .collect::<Vec<_>>();
    let mut indices = [ReplayIndexSpec::default(); REPLAY_INDEX_LIMIT];
    // SAFETY: Both optional symbols come from the image pinned by this exact
    // compiled info. A present v4 query is authoritative, even on refusal.
    let library = runtime.lib.library();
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
    prepare_authorized(
        shared,
        host_slots,
        maximum_extents,
        pairs,
        &scratch,
        &indices[..index_count],
        mode,
    )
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
    let runtime = &shared.runtime;
    let Some((boundary, DeviceContract::Explicit(template))) =
        runtime.device.as_ref().zip(shared.device_contract.as_ref())
    else {
        return Err(kernel_error(
            "retained replay requires an exact symbolic strict Device partition",
        ));
    };
    let unsupported = || {
        kernel_error(
            "this compiled Device plan does not authorize retained replay; select a supported aggregate partition and matching plugin",
        )
    };
    let layout = ReplayLayout::new(template.resolve(maximum_extents, true)?, pairs, host_slots)?;
    let index_plans = IndexPlan::compile_route(indices, &layout, host_slots)?;
    let scratch = specs.iter().enumerate().map(|(order, spec)| {
        let dtype = DataType::from_onnx(spec.onnx_dtype)
            .filter(|dtype| dtype.byte_size() != 0 && !matches!(dtype, DataType::Undefined | DataType::String));
        match dtype {
            Some(dtype) if spec.slot == order
                && layout.carry.get(spec.source_input) == Some(&None) =>                 Ok(TypedScratch { source: spec.source_input, dtype, trailing_width: spec.trailing_width }),
            _ => Err(kernel_error(format!(
                "invalid retained scratch descriptor {spec:?}; use the complete ordered typed route sized from its non-carried source inputs"
            ))),
        }
    }).collect::<Result<Vec<_>>>()?;
    if scratch.is_empty() {
        return Err(unsupported());
    }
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
    if let ReplayMode::Turn { backing_limit } = mode {
        let bytes = replay_backing_bytes(&inputs, &outputs, &capacity, mode.banks())
            .ok_or_else(|| kernel_error("retained turn backing size is unrepresentable; choose smaller logical ceilings"))?;
        if bytes > backing_limit {
            return Err(kernel_error(format!(
                "retained turn needs {bytes} Device backing bytes across three banks and shared inputs, above the {backing_limit}-byte limit; reduce logical ceilings or fund the complete turn"
            )));
        }
    }
    let _transaction = available(boundary)?;
    let stream = InvocationStream::create(runtime, boundary)?.ok_or_else(unsupported)?;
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
        .map(|spec| spec.map(&mut allocate).transpose())
        .collect::<Result<_>>()?;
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
        .collect::<Result<_>>()?;
    Ok(PreparedDeviceReplay {
        shared: shared.clone(),
        owner: Some(ReplayOwner {
            banks,
            inputs,
            transfer,
            stream: Some(stream),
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
        let (outputs, successor) = self.run_forward(inputs, extents, ReplayCursor::Committed)?;
        self.owner.as_mut().expect("fenced replay owner").last = Some(successor);
        Ok(outputs)
    }

    /// Begin a provisional multi-forward turn on a three-bank replay plan.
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
        if !self.mode.is_turn() {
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

    fn run_forward(
        &mut self,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
        cursor: ReplayCursor<'_>,
    ) -> Result<(Vec<Option<Vec<u8>>>, ReplayPosition)> {
        let shared = &self.shared;
        let runtime = &shared.runtime;
        let partition = shared
            .device_contract
            .as_ref()
            .expect("replay Device contract")
            .invocation_partition(Some(extents))?
            .into_owned();
        let owner = self.owner.as_mut().ok_or_else(quarantined_replay)?;
        let (last, pinned) = match cursor {
            ReplayCursor::Committed => (owner.last.as_ref(), None),
            ReplayCursor::Provisional { current, pinned } => (current, pinned),
        };
        self.layout
            .validate(&partition, last.map(|last| &last.partition), inputs)?;
        let mut index_seals = [None; REPLAY_INDEX_LIMIT];
        for (out, plan) in index_seals.iter_mut().zip(self.index_plans) {
            *out = plan.map(|plan| plan.resolve(&partition)).transpose()?;
        }
        let boundary = runtime.device.as_ref().expect("replay Device boundary");
        let mut transaction = available(boundary)?;
        let predecessor = last.map(|last| last.bank);
        let slot = (0..owner.banks.len())
            .find(|&slot| Some(slot) != predecessor && Some(slot) != pinned)
            .ok_or_else(|| kernel_error("retained Device replay has no bank disjoint from its predecessor and committed turn; recreate the plan"))?;
        // Even empty past inputs need a valid, disjoint Device token.
        let source = predecessor.unwrap_or_else(|| (slot + 1) % owner.banks.len());
        let mut live = HashSet::new();
        let mut uploads = Vec::new();
        let mut bound = Vec::with_capacity(partition.inputs.len());
        for (index, spec) in partition.inputs.iter().enumerate() {
            let (buffer, writable) = if let Some(output) = self.layout.carry[index] {
                (&owner.banks[source].outputs[output], false)
            } else {
                if let Some(bytes) = inputs[index].filter(|bytes| !bytes.is_empty()) {
                    let SubmissionInput::Staged(Some(staged)) = stage_input(spec, bytes)? else {
                        unreachable!("staging always returns owned bytes")
                    };
                    if let Some(seal) = index_seals
                        .iter()
                        .flatten()
                        .find(|seal| seal.spec.input == index)
                    {
                        seal_host_indices(&staged, spec, seal.resolved.rows)?;
                    }
                    uploads.push((index, staged));
                } else if index_seals
                    .iter()
                    .flatten()
                    .any(|seal| seal.spec.input == index)
                {
                    return Err(kernel_error(format!(
                        "retained index input {index} requires a nonempty signed Host payload on each submission"
                    )));
                }
                (
                    owner.inputs[index].as_ref().expect("uncarried allocation"),
                    true,
                )
            };
            bound.push(Some(bind(buffer, spec, writable, &mut live)?));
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
        let mut readbacks = self
            .host_slots
            .iter()
            .map(|&index| {
                let spec = &partition.outputs[index];
                Ok((
                    index,
                    spec.value(HostOrtValueStorage::Staging(HostStaging::new(spec)?))?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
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
        let mut context = HostKernelContext::device(bound, outputs);
        context.device_scratch = Some(RefCell::new(DeviceScratch {
            allocator: bank.scratch[0].allocator.clone(),
            info: boundary.info,
            live,
            buffers: Vec::new(),
            replay: Some(ScratchLoans {
                slots: scratch,
                next: 0,
                rejected: false,
            }),
        }));
        context.device_replay = Some(ReplaySubmission {
            stream: 0,
            plan: shared.info.addr(),
            slot: bank.slot,
            generation,
        });
        let stream = owner.stream.take().expect("retained stream");
        owner.generation = generation;
        let upload = (|| -> Result<()> {
            for (index, source) in &uploads {
                owner.transfer.copy_with_stream(
                    shared.index,
                    "retained Host upload",
                    source,
                    context.device_inputs_mut()[*index]
                        .as_mut()
                        .expect("bound input"),
                    Some(&stream),
                )?;
            }
            for seal in index_seals.iter().flatten() {
                let Some(HostOrtValue {
                    storage: HostOrtValueStorage::Replay { writable, .. },
                    ..
                }) = &mut context.device_inputs_mut()[seal.spec.input]
                else {
                    return Err(kernel_error(format!(
                        "retained index input {} lost its exact owned upload endpoint; recreate the plan",
                        seal.spec.input
                    )));
                };
                *writable = false;
            }
            context.device_index_seals = index_seals;
            Ok(())
        })();
        context.stream = Some(stream);
        let outcome = (|| -> std::result::Result<(), ComputeFailure> {
            upload?;
            compute_and_flush(&mut context, runtime, shared.index, |context| unsafe {
                (shared.compute)(shared.info, state.raw, context)
            })?;
            context
                .device_scratch
                .as_ref()
                .expect("replay scratch")
                .borrow()
                .replay
                .as_ref()
                .expect("retained scratch")
                .require_complete()
                .map_err(|error| ComputeFailure {
                    error,
                    completed: true,
                })?;
            let written = context
                .acquired_device_outputs()
                .map_err(|error| ComputeFailure {
                    error,
                    // This is descriptor validation after a proven fence, not a
                    // transfer failure. Preserve the existing Step policy.
                    completed: self.mode.is_turn(),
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
        if let Err(failure) = outcome {
            if failure.completed {
                // Both the predecessor and the pinned turn baseline were
                // read-only. Retiring this slot cannot change either.
                bank.state = None;
                owner.stream = context.stream.take();
                return Err(failure.error);
            }
            return Err(quarantine_submission(
                &mut transaction,
                (self.owner.take(), context, uploads, readbacks),
                failure.error,
            ));
        }
        let mut result = vec![None; partition.outputs.len()];
        for (index, host) in readbacks {
            let HostOrtValueStorage::Staging(bytes) = host.storage else {
                unreachable!("Host staging")
            };
            // SAFETY: All requested readbacks completed into these owned buffers.
            result[index] =
                Some(unsafe { std::slice::from_raw_parts(bytes.ptr(), bytes.len()) }.to_vec());
        }
        owner.stream = context.stream.take();
        shared.calls.fetch_add(1, Ordering::Relaxed);
        Ok((
            result,
            ReplayPosition {
                bank: slot,
                partition,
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
    fn run(
        &mut self,
        plan: &mut PreparedDeviceReplay,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
    ) -> Result<Vec<Option<Vec<u8>>>> {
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
        match plan.run_forward(inputs, extents, cursor) {
            Ok((outputs, successor)) => {
                self.current = Some(successor);
                self.progressed = true;
                Ok(outputs)
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }

    fn commit(&mut self, plan: &mut PreparedDeviceReplay) -> Result<()> {
        let owner = plan.owner.as_mut().ok_or_else(quarantined_replay)?;
        if self.failed || !self.progressed {
            return Err(kernel_error(
                "cannot commit a failed or empty retained Device turn; begin a fresh turn and complete at least one forward",
            ));
        }
        owner.last = self.current.take();
        Ok(())
    }
}

impl PreparedDeviceReplayTurn<'_> {
    /// Return fenced Host outputs for use inside this provisional turn.
    /// Do not publish external responses until the whole turn commits.
    pub fn run(
        &mut self,
        inputs: &[Option<&[u8]>],
        extents: &HashMap<SymbolId, usize>,
    ) -> Result<Vec<Option<Vec<u8>>>> {
        self.progress.run(self.plan, inputs, extents)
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
                staged_only: false,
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
            staged_only: false,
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
                stage_input(input, &raw.to_ne_bytes()).unwrap()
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
