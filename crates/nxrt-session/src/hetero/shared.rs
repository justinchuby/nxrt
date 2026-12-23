//! Physical backing for private values shared by compiled Host regions.
use super::{
    DataType, DeviceBuffer, EpId, ExecutionProvider, Graph, HeterogeneousPlan, ResidentValue,
    Result, SessionError, TensorLayout, ValueId,
};
use nxrt_ep_api::{
    ExternalDeviceAllocation, SharedHostAllocator,
    resources::{ResourceClass, ResourceFunding, ResourceGrant},
};
use nxrt_memory_api::DeviceKey;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};

/// Field order releases the tensor (including plugin callbacks) before its capacity.
pub(super) struct SharedBacking {
    tensor: Box<dyn ExternalDeviceAllocation + Send + Sync>,
    _grant: ResourceGrant,
}

struct Allocator {
    storage: Arc<dyn SharedHostAllocator>,
    funding: ResourceFunding,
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
                return Ok(Some(Self { storage, funding }));
            }
        }
        Ok(None)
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
        let Some(grant) = self
            .allocator
            .funding
            .try_reserve(class, self.bytes as u64)?
        else {
            return Ok(None);
        };
        let tensor = self.allocator.storage.allocate(self.dtype, &self.shape)?;
        let alignment = TensorLayout::contiguous().alignment;
        if !tensor.address().as_ptr().addr().is_multiple_of(alignment)
            || tensor.byte_len() != self.bytes
        {
            return Ok(None);
        }
        Ok(Some(Arc::new(SharedBacking {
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
            // The same verified pair can use one allocator in both directions.
            let pair = (from.min(to), from.max(to));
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
            if allocator.storage.supports_dtype(dtype)
                && let Some(bytes @ 1..) = nxrt_ir::checked_expected_bytes(dtype, &shape)
                && bytes <= isize::MAX as usize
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
                backing.tensor.address().as_ptr(),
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
            _shared: Some(backing),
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
            allocator: Arc::new(Allocator {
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
