//! Physical backing for private values shared by compiled Host regions.
use super::{
    DataType, DeviceBuffer, EpId, ExecutionProvider, Graph, HeterogeneousPlan, ResidentValue,
    Result, SessionError, TensorLayout, ValueId,
};
use crate::{DeviceIoBinding, PersistentInputBacking, tensor::DeviceBindingSpec};
use nxrt_ep_api::{
    ExternalDeviceAllocation, RetainedInputBacking, SharedHostAllocator,
    resources::{ResourceClass, ResourceFunding, ResourceGrant},
};
use nxrt_memory_api::DeviceKey;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};

/// Field order releases the tensor (including plugin callbacks) before its capacity.
pub(super) enum SharedBacking {
    External {
        tensor: Box<dyn ExternalDeviceAllocation + Send + Sync>,
        _grant: ResourceGrant,
    },
    Managed(PersistentInputBacking),
}

impl SharedBacking {
    pub(super) fn registered_input(&self) -> Option<&PersistentInputBacking> {
        match self {
            Self::Managed(owner) => Some(owner),
            Self::External { .. } => None,
        }
    }

    fn address(&self) -> Result<*mut std::ffi::c_void> {
        match self {
            Self::External { tensor, .. } => Ok(tensor.address().as_ptr()),
            Self::Managed(owner) if owner.completion_is_valid() => Ok(owner.base().0.cast_mut()),
            Self::Managed(_) => Err(SessionError::Internal(
                "prepared Host boundary has unresolved device work; rebuild the session before reuse".into()
            )),
        }
    }
}

enum Allocator {
    External {
        storage: Arc<dyn SharedHostAllocator>,
        funding: ResourceFunding,
    },
    Managed {
        producer: Arc<dyn ExecutionProvider>,
        alignment: usize,
    },
}

impl Allocator {
    fn for_pair(
        from: &Arc<dyn ExecutionProvider>,
        to: &Arc<dyn ExecutionProvider>,
    ) -> Result<Option<Self>> {
        let (Some(domain), Some(source), Some(destination)) = (
            from.resource_domain(),
            from.host_payload_funding(),
            to.host_payload_funding(),
        ) else {
            return Ok(None);
        };
        if !domain.has_funding(DeviceKey::HOST)? {
            return Ok(None);
        }
        let funding = domain.funding(DeviceKey::HOST)?;
        if !funding.matches_host_payload(&source) || !funding.matches_host_payload(&destination) {
            return Ok(None);
        }
        for (provider, peer) in [(from, to), (to, from)] {
            if let Some(compiler) = provider.host_region_compiler()
                && let Some(storage) = compiler.shared_host_allocator(peer)?
            {
                return Ok(Some(Self::External { storage, funding }));
            }
        }
        Ok(from
            .host_input_granularity()
            .filter(|&n| n.is_power_of_two() && n >= TensorLayout::contiguous().alignment)
            .map(|alignment| Self::Managed {
                producer: from.clone(),
                alignment,
            }))
    }

    fn supports(&self, dtype: DataType, bytes: usize) -> bool {
        match self {
            Self::External { storage, .. } => storage.supports_dtype(dtype),
            Self::Managed { alignment, .. } => bytes.is_multiple_of(*alignment),
        }
    }
}

struct Slot {
    allocator: Arc<Allocator>,
    dtype: DataType,
    shape: Vec<usize>,
    bytes: usize,
    prepared: Option<Arc<SharedBacking>>,
}

impl Slot {
    fn acquire(&self, class: ResourceClass) -> Result<Option<Arc<SharedBacking>>> {
        let (storage, funding) = match self.allocator.as_ref() {
            Allocator::External { storage, funding } => (storage, funding),
            Allocator::Managed {
                producer,
                alignment,
            } => {
                if class != ResourceClass::SessionWorkspace {
                    return Ok(None);
                }
                // Only explicit warmup can extend the producer's managed
                // allocation lifetime. It already carries its original charge.
                let mut binding = DeviceIoBinding::allocate_aligned(
                    producer.clone(),
                    DeviceBindingSpec {
                        input_name: "private region input".into(),
                        bind_input: true,
                        output_name: None,
                        dtype: self.dtype,
                        physical_shape: self.shape.clone(),
                        logical_shape: self.shape.clone(),
                        expose_logical_input_shape: false,
                        decode_freeze_safe_mask: false,
                        fixed_physical_strides: false,
                        allocation_bytes: None,
                        committed_ranges: None,
                    },
                    *alignment,
                )?;
                let owner = binding.retain_input_backing()?;
                if owner.len() != self.bytes || !owner.base().0.addr().is_multiple_of(*alignment) {
                    return Ok(None);
                }
                return Ok(Some(Arc::new(SharedBacking::Managed(owner))));
            }
        };
        let Some(grant) = funding.try_reserve(class, self.bytes as u64)? else {
            return Ok(None);
        };
        let tensor = storage.allocate(self.dtype, &self.shape)?;
        let alignment = TensorLayout::contiguous().alignment;
        if !tensor.address().as_ptr().addr().is_multiple_of(alignment)
            || tensor.byte_len() != self.bytes
        {
            return Ok(None);
        }
        Ok(Some(Arc::new(SharedBacking::External {
            tensor,
            _grant: grant,
        })))
    }
}

pub(super) fn private_edges(
    graph: &Graph,
    plan: &HeterogeneousPlan,
) -> BTreeMap<ValueId, (EpId, EpId)> {
    // External outputs escape the execution. Values with more than one
    // remote consumer domain need a common import proof across all peers.
    let mut excluded: HashSet<_> = graph.outputs().iter().copied().collect();
    let mut peers = BTreeMap::new();
    for part in &plan.partitions {
        for &id in &part.inputs {
            let Some(node) = graph.value(id).producer() else {
                continue;
            };
            let Some(&from) = plan.node_placement.get(&node) else {
                continue;
            };
            if from != part.ep
                && peers
                    .insert(id, (from, part.ep))
                    .is_some_and(|(_, last)| last != part.ep)
            {
                excluded.insert(id);
            }
        }
    }
    peers.retain(|id, pair| {
        !excluded.contains(id) && plan.shared_host_boundaries.binary_search(pair).is_ok()
    });
    peers
}

/// Stable iteration gives optional capacity to the same ports across builds.
#[derive(Default)]
pub(super) struct SharedBoundaries(BTreeMap<ValueId, Slot>);

impl SharedBoundaries {
    pub(super) fn plan(
        graph: &Graph,
        plan: &HeterogeneousPlan,
        providers: &HashMap<EpId, Arc<dyn ExecutionProvider>>,
    ) -> Result<Self> {
        let mut slots = Self::default();
        if plan.shared_host_boundaries.is_empty() {
            return Ok(slots);
        }
        let mut allocators = HashMap::new();
        for (value, (from, to)) in private_edges(graph, plan) {
            // Managed backing belongs to the producer, so direction matters.
            let pair = (from, to);
            let allocator = match allocators.entry(pair) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => e.insert(
                    Allocator::for_pair(&providers[&pair.0], &providers[&pair.1])?.map(Arc::new),
                ),
            };
            let Some(allocator) = allocator else { continue };
            let metadata = graph.value(value);
            let dtype = metadata.dtype();
            let Some(shape) = nxrt_ir::as_static_shape(metadata.shape()) else {
                continue;
            };
            if let Some(bytes @ 1..) = nxrt_ir::checked_expected_bytes(dtype, &shape)
                && bytes <= isize::MAX as usize
                && allocator.supports(dtype, bytes)
            {
                slots.0.insert(
                    value,
                    Slot {
                        allocator: allocator.clone(),
                        dtype,
                        shape,
                        bytes,
                        prepared: None,
                    },
                );
            }
        }
        Ok(slots)
    }

    /// Prepare only fixed, private ports. Install new leases together so a
    /// failed allocation leaves all previously prepared bindings intact.
    pub(super) fn warmup(&mut self) -> Result<()> {
        let mut pending = Vec::new();
        for slot in self.0.values_mut() {
            if slot.prepared.is_none()
                && let Some(backing) = slot.acquire(ResourceClass::SessionWorkspace)?
            {
                pending.push((slot, backing));
            }
        }
        for (slot, backing) in pending {
            slot.prepared = Some(backing);
        }
        Ok(())
    }

    pub(super) fn resident(
        &mut self,
        value: ValueId,
        dtype: DataType,
        shape: Vec<usize>,
        owner: Arc<dyn ExecutionProvider>,
    ) -> Result<ResidentValue> {
        let Some(slot) = self.0.get_mut(&value) else {
            return ResidentValue::allocate(dtype, shape, owner);
        };
        if slot.dtype != dtype || slot.shape != shape {
            return Err(SessionError::Internal(format!(
                "shared boundary #{} expected {:?} {:?}, received {dtype:?} {shape:?}; rebuild the region plan",
                value.0, slot.dtype, slot.shape
            )));
        }
        let backing = if let Some(prepared) = &mut slot.prepared {
            if Arc::get_mut(prepared).is_none() {
                return Err(SessionError::Internal(format!(
                    "shared boundary #{} still has an active binding; wait for the prior run to finish",
                    value.0
                )));
            }
            Arc::clone(prepared)
        } else if let Some(backing) = slot.acquire(ResourceClass::StepWorkspace)? {
            backing
        } else {
            return ResidentValue::allocate(dtype, shape, owner);
        };
        // SAFETY: the allocator certified a unique aligned Host span of this
        // exact extent. The resident retains its owner through all scoped
        // bindings. One producer writes, followed by synchronous readers.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_mut_parts(
                backing.address()?,
                owner.device_id(),
                slot.bytes,
                TensorLayout::contiguous().alignment,
            )
        }
        .expect("shared tensor provides a non-null address");
        Ok(ResidentValue {
            dtype,
            shape,
            owner,
            buffer: Some(buffer),
            shared: Some(backing),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    use std::{
        ffi::c_void,
        ptr::NonNull,
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };

    #[repr(align(64))]
    struct Block([u8; 64]);
    struct Allocation(Mutex<Box<Block>>);

    // SAFETY: the boxed block never moves or gets replaced. Only the scoped
    // resident accesses the bytes, and the allocation owns them until drop.
    unsafe impl ExternalDeviceAllocation for Allocation {
        fn address(&self) -> NonNull<c_void> {
            NonNull::from(&mut self.0.lock().unwrap().0).cast()
        }
        fn byte_len(&self) -> usize {
            64
        }
    }

    #[derive(Default)]
    struct Storage(AtomicUsize);

    // SAFETY: each allocation yields a fresh CPU block without a second grant.
    unsafe impl SharedHostAllocator for Storage {
        fn supports_dtype(&self, dtype: DataType) -> bool {
            dtype == DataType::Float32
        }

        fn allocate(
            &self,
            dtype: DataType,
            shape: &[usize],
        ) -> nxrt_ep_api::Result<Box<dyn ExternalDeviceAllocation + Send + Sync>> {
            assert!(self.supports_dtype(dtype));
            assert_eq!(shape, [16]);
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(Allocation(Mutex::new(Box::new(Block([0; 64]))))))
        }
    }

    #[cfg(unix)]
    #[test]
    fn managed_boundaries_keep_distinct_owners_and_unwind_partial_warmup() {
        use nxrt_memory_api::Tier;
        let manager = ProcessMemoryManager::new().unwrap();
        let ungoverned = CpuExecutionProvider::new().unwrap();
        assert!(ungoverned.host_input_granularity().is_none());
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        // Enough for two warmed sessions. A third allocation must fail.
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            (2 * page) as u64,
            0,
        )));
        let memory = CpuBufferMemory::governed(&manager, books).unwrap();
        let resources = CpuMemoryResources::default()
            .with_buffer_memory(memory.clone())
            .unwrap();
        let producer: Arc<dyn ExecutionProvider> =
            Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
        let allocator = Arc::new(Allocator::for_pair(&producer, &producer).unwrap().unwrap());
        let dtype = DataType::Float32;
        assert!(!allocator.supports(dtype, page - 4));
        assert!(allocator.supports(dtype, page));
        let slot = || Slot {
            allocator: allocator.clone(),
            dtype,
            shape: vec![page / 4],
            bytes: page,
            prepared: None,
        };
        let a = ValueId(1);
        let b = ValueId(2);
        let mut first = SharedBoundaries(BTreeMap::from([(a, slot())]));
        let mut second = SharedBoundaries(BTreeMap::from([(a, slot()), (b, slot())]));
        let identity = |slots: &SharedBoundaries| {
            slots.0[&a]
                .prepared
                .as_ref()
                .unwrap()
                .registered_input()
                .unwrap()
                .identity()
        };
        first.warmup().unwrap();
        let original = identity(&first);
        assert!(second.warmup().is_err());
        assert!(second.0.values().all(|s| s.prepared.is_none()));
        memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(manager.process_used(Tier::Host), page as u64);
        second.0.remove(&b);
        second.warmup().unwrap();
        assert_ne!(identity(&second), original);
        assert_eq!(manager.process_used(Tier::Host), (2 * page) as u64);
        drop(second);
        first.warmup().unwrap();
        assert_eq!(identity(&first), original);
        drop(first);
        memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(manager.process_used(Tier::Host), 0);
    }

    #[test]
    fn prepared_boundary_reuses_one_address_only_after_release() {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        let memory = CpuMemoryResources::default()
            .with_buffer_memory(CpuBufferMemory::governed(&manager, books).unwrap())
            .unwrap();
        let owner: Arc<dyn ExecutionProvider> =
            Arc::new(CpuExecutionProvider::initialized_with_resources(memory).unwrap());
        let funding = owner
            .resource_domain()
            .unwrap()
            .funding(DeviceKey::HOST)
            .unwrap();
        let storage = Arc::new(Storage::default());
        let value = ValueId(0);
        let dtype = DataType::Float32;
        let slot = Slot {
            allocator: Arc::new(Allocator::External {
                storage: storage.clone(),
                funding,
            }),
            dtype,
            shape: vec![16],
            bytes: 64,
            prepared: None,
        };
        let mut slots = SharedBoundaries(BTreeMap::from([(value, slot)]));
        slots.warmup().unwrap();
        let first = slots
            .resident(value, dtype, vec![16], owner.clone())
            .unwrap();
        let address = first.buffer().as_ptr();
        assert!(first.buffer().is_borrowed());
        assert!(
            slots
                .resident(value, dtype, vec![16], owner.clone())
                .is_err()
        );
        first.release().unwrap();
        slots.warmup().unwrap();
        assert!(
            slots
                .resident(value, dtype, vec![17], owner.clone())
                .is_err()
        );
        let second = slots.resident(value, dtype, vec![16], owner).unwrap();
        assert_eq!(second.buffer().as_ptr(), address);
        assert_eq!(storage.0.load(Ordering::Relaxed), 1);
    }
}
