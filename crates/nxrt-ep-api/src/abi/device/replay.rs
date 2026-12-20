use super::*;
use crate::device_recording::{
    ReplayIndexSeal, ReplayScratchSpec, ReplayStatePair, ReplaySubmission,
};
use std::{
    cell::RefCell,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_SLOT: AtomicU64 = AtomicU64::new(1);

// The lowered ComputeInfo is opaque to Native. Bound its descriptor exchange
// to 16 KiB on 64-bit hosts, independently of KV carries. Only the certified
// prefix is used to size Device backing from the plan's checked shape ceilings.
const MAX_SCRATCH_DESCRIPTORS: usize = 16 * 1024 / size_of::<ReplayScratchSpec>();

type QueryRetained = unsafe extern "C" fn(
    *const ort::OrtNodeComputeInfo,
    *const ReplayStatePair,
    usize,
    *mut ReplayScratchSpec,
    *mut usize,
    *mut ReplayIndexSeal,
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
    outputs: Vec<Rc<DeviceBuffer>>,
    scratch: Vec<Rc<DeviceBuffer>>,
    slot: u64,
}

struct ReplayOwner {
    banks: [ReplayBank; 2],
    inputs: Vec<Option<Rc<DeviceBuffer>>>,
    transfer: Transfer,
    stream: Option<InvocationStream>,
    generation: u64,
    last: Option<(usize, Partition)>,
}

impl Drop for ReplayOwner {
    fn drop(&mut self) {
        // Each graph embeds addresses in both banks. Retire both states
        // before either bank or the exact issuing stream can be released.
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
    index_seal: Option<ReplayIndexSeal>,
    host_slots: Box<[usize]>,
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
    // SAFETY: This optional v3 symbol comes from the image pinned by the
    // exact compiled info it will inspect.
    let query = unsafe {
        runtime
            .lib
            .library()
            .get::<QueryRetained>(b"nxrt_query_retained_device_v3\0")
    }
    .map_err(|_| unsupported())?;
    let requested = pairs
        .iter()
        .map(|&(past, present)| ReplayStatePair { past, present })
        .collect::<Vec<_>>();
    let mut seal = ReplayIndexSeal::default();
    let scratch = query_scratch_route(&requested, |pairs, scratch, count| {
        // SAFETY: The pair slice and complete writable descriptor array live
        // across the call; the incoming count is exactly the array capacity.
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
    prepare_authorized(
        shared,
        host_slots,
        maximum_extents,
        pairs,
        &scratch,
        (seal != ReplayIndexSeal::default()).then_some(seal),
    )
}

pub(super) fn prepare_authorized(
    shared: &Arc<PluginKernelShared>,
    host_slots: &[usize],
    maximum_extents: &HashMap<SymbolId, usize>,
    pairs: &[(usize, usize)],
    specs: &[ReplayScratchSpec],
    index_seal: Option<ReplayIndexSeal>,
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
    if let Some(seal) = index_seal {
        let valid = layout.capacity.inputs.get(seal.input).is_some_and(|spec| {
            layout.carry[seal.input].is_none()
                && matches!(spec.dtype, DataType::Int32 | DataType::Int64)
                && seal.onnx_dtype == spec.dtype.to_onnx()
                && spec.len != 0
                && seal.rows > 0
        });
        if !valid {
            return Err(kernel_error(
                "retained index seal must describe an exact non-carried signed Host input and a positive compiled packed table row bound",
            ));
        }
    }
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
            next.checked_add(2)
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
    let inputs = layout
        .capacity
        .inputs
        .iter()
        .zip(&layout.carry)
        .map(|(spec, carry)| {
            if carry.is_some() {
                Ok(None)
            } else {
                allocate(spec).map(Some)
            }
        })
        .collect::<Result<_>>()?;
    let mut bank = |slot| -> Result<ReplayBank> {
        let outputs = layout
            .capacity
            .outputs
            .iter()
            .enumerate()
            .map(|(index, spec)| {
                if let Some(input) = layout
                    .carry
                    .iter()
                    .position(|mapped| *mapped == Some(index))
                    && layout.capacity.inputs[input].len > spec.len
                {
                    return allocate(&layout.capacity.inputs[input]);
                }
                allocate(spec)
            })
            .collect::<Result<_>>()?;
        let scratch = capacity.iter().map(&mut allocate).collect::<Result<_>>()?;
        Ok(ReplayBank {
            state: None,
            outputs,
            scratch,
            slot,
        })
    };
    Ok(PreparedDeviceReplay {
        shared: shared.clone(),
        owner: Some(ReplayOwner {
            banks: [bank(slot)?, bank(slot + 1)?],
            inputs,
            transfer,
            stream: Some(stream),
            generation: 0,
            last: None,
        }),
        layout,
        scratch,
        index_seal,
        host_slots: host_slots.into(),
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
        let shared = &self.shared;
        let runtime = &shared.runtime;
        let partition = shared
            .device_contract
            .as_ref()
            .expect("replay Device contract")
            .invocation_partition(Some(extents))?
            .into_owned();
        let owner = self.owner.as_mut().ok_or_else(|| {
            kernel_error("retained Device slot is quarantined; restart before replay")
        })?;
        self.layout.validate(
            &partition,
            owner.last.as_ref().map(|(_, last)| last),
            inputs,
        )?;
        let boundary = runtime.device.as_ref().expect("replay Device boundary");
        let mut transaction = available(boundary)?;
        let slot = owner.last.as_ref().map_or(0, |(bank, _)| 1 - *bank);
        let mut live = HashSet::new();
        let mut uploads = Vec::new();
        let mut bound = Vec::with_capacity(partition.inputs.len());
        for (index, spec) in partition.inputs.iter().enumerate() {
            let (buffer, writable) = if let Some(output) = self.layout.carry[index] {
                (&owner.banks[1 - slot].outputs[output], false)
            } else {
                if let Some(bytes) = inputs[index].filter(|bytes| !bytes.is_empty()) {
                    let SubmissionInput::Staged(Some(staged)) = stage_input(spec, bytes)? else {
                        unreachable!("staging always returns owned bytes")
                    };
                    if let Some(seal) = self.index_seal.filter(|seal| seal.input == index) {
                        seal_host_indices(&staged, spec, seal.rows)?;
                    }
                    uploads.push((index, staged));
                } else if self.index_seal.is_some_and(|seal| seal.input == index) {
                    return Err(kernel_error(
                        "retained packed GetRows requires nonempty sealed Host indices",
                    ));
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
        if bank.state.is_none() {
            bank.state = Some(State::create(shared)?);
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
            if let Some(seal) = self.index_seal {
                let Some(HostOrtValue {
                    storage: HostOrtValueStorage::Replay { writable, .. },
                    ..
                }) = &mut context.device_inputs_mut()[seal.input]
                else {
                    return Err(kernel_error(
                        "retained packed indices lost their exact owned upload endpoint",
                    ));
                };
                *writable = false;
                context.device_index_seal = Some(seal);
            }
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
            let written = context.acquired_device_outputs()?;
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
                // The prior committed bank was read-only. Invalidating this
                // slot's partial executable cannot change published state.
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
        owner.last = Some((slot, partition));
        shared.calls.fetch_add(1, Ordering::Relaxed);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
