//! Physical backing for private values shared by compiled Host regions.
use super::{
    BoundaryLayout, BoundaryLayouts, DataType, DeviceBuffer, EpId, ExecutionProvider, Graph,
    HeterogeneousPlan, Partition, RegionRelease, RegionStep, RegionTarget, ResidentStorage,
    ResidentValue, Result, SessionError, TensorLayout, ValueId,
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
    layout: Arc<BoundaryLayout>,
}

impl Slot {
    fn new(allocator: &Arc<Allocator>, layout: &Arc<BoundaryLayout>) -> Option<Self> {
        if layout.bytes == 0 || !allocator.supports(layout.dtype, layout.bytes) {
            return None;
        }
        Some(Self {
            allocator: allocator.clone(),
            layout: layout.clone(),
        })
    }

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
                        dtype: self.layout.dtype,
                        physical_shape: self.layout.shape.clone(),
                        logical_shape: self.layout.shape.clone(),
                        expose_logical_input_shape: false,
                        decode_freeze_safe_mask: false,
                        fixed_physical_strides: false,
                        allocation_bytes: None,
                        committed_ranges: None,
                    },
                    *alignment,
                )?;
                let owner = binding.retain_input_backing()?;
                if owner.len() != self.layout.bytes
                    || !owner.base().0.addr().is_multiple_of(*alignment)
                {
                    return Ok(None);
                }
                return Ok(Some(Arc::new(SharedBacking::Managed(owner))));
            }
        };
        let Some(grant) = funding.try_reserve(class, self.layout.bytes as u64)? else {
            return Ok(None);
        };
        let tensor = storage.allocate(self.layout.dtype, &self.layout.shape)?;
        let alignment = TensorLayout::contiguous().alignment;
        if !tensor.address().as_ptr().addr().is_multiple_of(alignment)
            || tensor.byte_len() != self.layout.bytes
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

/// Immutable allocator negotiation and geometry, ordered by source value.
/// A second context uses this exact contract without probing providers again.
#[derive(Default)]
pub(super) struct SharedBoundaryPlan {
    assignments: Box<[(ValueId, usize)]>,
    slots: Box<[Slot]>,
}

/// Empty until explicit warmup. Each context owns its own aligned storage.
#[derive(Default)]
pub(super) struct BoundaryLeases(Box<[Option<Arc<SharedBacking>>]>);

impl BoundaryLeases {
    pub(super) fn warmed(&self) -> bool {
        !self.0.is_empty()
    }
}

impl SharedBoundaryPlan {
    pub(super) fn plan(
        graph: &Graph,
        plan: &HeterogeneousPlan,
        providers: &HashMap<EpId, Arc<dyn ExecutionProvider>>,
        steps: &[RegionStep],
        layouts: &BoundaryLayouts,
    ) -> Result<Self> {
        if plan.shared_host_boundaries.is_empty() {
            return Ok(Self::default());
        }
        let peers = private_edges(graph, plan);
        let mut allocators = HashMap::new();
        for &pair in peers.values() {
            if let std::collections::hash_map::Entry::Vacant(entry) = allocators.entry(pair) {
                entry.insert(
                    Allocator::for_pair(&providers[&pair.0], &providers[&pair.1])?.map(Arc::new),
                );
            }
        }
        Ok(Self::schedule(
            layouts,
            &plan.partitions,
            steps,
            &peers,
            |pair| allocators[&pair].as_ref(),
        ))
    }

    /// Assign outputs before retiring inputs. A reader and its writer can
    /// never alias in the same call, even for identical storage geometry.
    fn schedule<'a>(
        layouts: &BoundaryLayouts,
        partitions: &[Partition],
        steps: &[RegionStep],
        peers: &BTreeMap<ValueId, (EpId, EpId)>,
        allocator: impl Fn((EpId, EpId)) -> Option<&'a Arc<Allocator>>,
    ) -> Self {
        if peers.is_empty() {
            return Self::default();
        }
        let mut slots = Vec::new();
        let mut assignments = BTreeMap::new();
        let mut free = HashMap::new();
        let key = |value, slot| {
            let &pair = peers.get(&value)?;
            let layout = layouts.planned(slot)?;
            Some(((pair, layout.dtype, layout.shape.as_slice()), layout))
        };
        for (step, partition) in steps.iter().zip(partitions) {
            // A Device batch may overlap later Host work. Only a completed
            // synchronous Host reader can recycle shared storage here.
            if !matches!(step.runner, RegionTarget::Native(_)) {
                continue;
            }
            for (&value, &slot) in partition.outputs.iter().zip(&step.output_slots) {
                let Some((geometry @ (pair, _, _), layout)) = key(value, slot) else {
                    continue;
                };
                let Some(allocator) = allocator(pair) else {
                    continue;
                };
                let available = free.entry(geometry).or_insert_with(Vec::new);
                let index = if let Some(index) = available.pop() {
                    index
                } else {
                    let Some(slot) = Slot::new(allocator, layout) else {
                        continue;
                    };
                    let index = slots.len();
                    slots.push(slot);
                    index
                };
                assignments.insert(value, index);
            }
            for &release in &step.release_after {
                if let RegionRelease::Resident(value, owner, slot) = release
                    && let Some(&index) = assignments.get(&value)
                    && let Some((geometry @ ((producer, _), _, _), _)) = key(value, slot)
                    && producer == owner
                {
                    free.entry(geometry).or_default().push(index);
                }
            }
        }
        Self {
            assignments: assignments.into_iter().collect(),
            slots: slots.into_boxed_slice(),
        }
    }

    /// Stage both sets before installing either. Optional refusals leave a
    /// hole for ordinary allocation and a later retry. Existing addresses
    /// (including those with a failed completion) are never replaced.
    pub(super) fn warmup(
        &self,
        primary: &mut BoundaryLeases,
        verify: Option<&mut BoundaryLeases>,
    ) -> Result<()> {
        let mut pending = Vec::new();
        for leases in std::iter::once(primary).chain(verify) {
            if leases.0.len() == self.slots.len() && leases.0.iter().all(Option::is_some) {
                continue;
            }
            let mut next = Vec::with_capacity(self.slots.len());
            for (index, slot) in self.slots.iter().enumerate() {
                next.push(match leases.0.get(index) {
                    Some(Some(backing)) => Some(backing.clone()),
                    _ => slot.acquire(ResourceClass::SessionWorkspace)?,
                });
            }
            pending.push((leases, next.into_boxed_slice()));
        }
        for (leases, next) in pending {
            leases.0 = next;
        }
        Ok(())
    }

    pub(super) fn resident(
        &self,
        leases: &mut BoundaryLeases,
        value: ValueId,
        layout: &BoundaryLayout,
        owner: Arc<dyn ExecutionProvider>,
    ) -> Result<ResidentValue> {
        let Ok(position) = self.assignments.binary_search_by_key(&value, |(id, _)| *id) else {
            return ResidentValue::allocate(layout, owner);
        };
        let index = self.assignments[position].1;
        let slot = &self.slots[index];
        if slot.layout.dtype != layout.dtype || slot.layout.shape != layout.shape {
            return Err(SessionError::Internal(format!(
                "shared boundary #{} expected {:?} {:?}, received {:?} {:?}; rebuild the region plan",
                value.0, slot.layout.dtype, slot.layout.shape, layout.dtype, layout.shape
            )));
        }
        let backing = if let Some(Some(prepared)) = leases.0.get_mut(index) {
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
            return ResidentValue::allocate(layout, owner);
        };
        // SAFETY: the allocator certified a unique aligned Host span of this
        // exact extent. The resident retains its owner through all scoped
        // bindings. One producer writes, followed by synchronous readers.
        let buffer = unsafe {
            DeviceBuffer::from_borrowed_mut_parts(
                backing.address()?,
                owner.device_id(),
                layout.bytes,
                TensorLayout::contiguous().alignment,
            )
        }
        .expect("shared tensor provides a non-null address");
        Ok(ResidentValue {
            owner,
            storage: Some(ResidentStorage::Allocation(buffer)),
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
            matches!(dtype, DataType::Float32 | DataType::Int32)
        }

        fn allocate(
            &self,
            dtype: DataType,
            shape: &[usize],
        ) -> nxrt_ep_api::Result<Box<dyn ExternalDeviceAllocation + Send + Sync>> {
            assert!(self.supports_dtype(dtype));
            assert_eq!(nxrt_ir::checked_expected_bytes(dtype, shape), Some(64));
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(Allocation(Mutex::new(Box::new(Block([0; 64]))))))
        }
    }

    fn governed_host() -> (
        ProcessMemoryManager,
        Arc<dyn ExecutionProvider>,
        ResourceFunding,
    ) {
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
        (manager, owner, funding)
    }

    #[test]
    fn reuse_follows_last_reader_and_exact_provider_pair_and_geometry() {
        use super::super::{
            DeviceId, InputSource, NativeRegionId, PartitionExecution, RegionInput, RegionSlot,
            plan_releases,
        };
        use nxrt_ir::static_shape;
        let mut g = Graph::new();
        let ty = DataType::Float32;
        let [a, b, c, d, reverse] = ["a", "b", "c", "d", "reverse"]
            .map(|name| g.create_named_value(name, ty, static_shape([16])));
        let matrix = g.create_named_value("matrix", ty, static_shape([4, 4]));
        let int = g.create_named_value("int", DataType::Int32, static_shape([16]));
        let (p, q) = (EpId(0), EpId(1));
        let mut peers: BTreeMap<_, _> = [a, b, c, d, matrix, int].map(|id| (id, (p, q))).into();
        peers.insert(reverse, (q, p));
        let region = |ep, reads: &[ValueId], writes: &[ValueId]| Partition {
            execution: PartitionExecution::Extracted,
            ep,
            device: DeviceId::cpu(),
            nodes: vec![],
            inputs: reads.to_vec(),
            outputs: writes.to_vec(),
        };
        let partitions = [
            region(p, &[], &[a]),
            region(q, &[a], &[]),
            region(p, &[a], &[b]),
            region(q, &[b], &[reverse]),
            region(p, &[reverse], &[matrix, int, c, d]),
            region(q, &[matrix, int, c, d], &[]),
        ];
        let mut steps = partitions.each_ref().map(|part| RegionStep {
            ep: part.ep,
            input_feeds: part
                .inputs
                .iter()
                .map(|&value| RegionInput {
                    slot: RegionSlot(value.0 as usize),
                    value,
                    owner: peers[&value].0,
                    source: InputSource::Resident(None),
                    name: String::new(),
                })
                .collect(),
            string_slots: Box::default(),
            output_slots: part
                .outputs
                .iter()
                .map(|v| RegionSlot(v.0 as usize))
                .collect(),
            runner: RegionTarget::Native(NativeRegionId(0)),
            release_after: Vec::new(),
        });
        plan_releases(&[], &partitions, &mut steps);
        let (manager, owner, funding) = governed_host();
        let storage = Arc::new(Storage::default());
        let allocator = Arc::new(Allocator::External {
            storage: storage.clone(),
            funding,
        });
        let layouts = BoundaryLayouts::plan(&g, &partitions, &steps, g.values().len()).unwrap();
        let plan = SharedBoundaryPlan::schedule(&layouts, &partitions, &steps, &peers, |_| {
            Some(&allocator)
        });
        let ids: BTreeMap<_, _> = plan.assignments.iter().copied().collect();
        assert_eq!(plan.slots.len(), 5);
        assert!(Arc::ptr_eq(
            &plan.slots[ids[&a]].layout,
            layouts.planned(RegionSlot(a.0 as usize)).unwrap()
        ));
        assert_ne!(
            ids[&a], ids[&b],
            "last reader cannot overwrite its own input"
        );
        assert_eq!(
            HashSet::from([ids[&a], ids[&b]]),
            HashSet::from([ids[&c], ids[&d]])
        );
        assert_eq!(ids.values().copied().collect::<HashSet<_>>().len(), 5);

        let mut leases = BoundaryLeases::default();
        plan.warmup(&mut leases, None).unwrap();
        let acquire = |leases: &mut BoundaryLeases, id| {
            plan.resident(
                leases,
                id,
                layouts.get(RegionSlot(id.0 as usize)).unwrap(),
                owner.clone(),
            )
        };
        let first = acquire(&mut leases, a).unwrap();
        let address = first.buffer().as_ptr();
        let next = if ids[&a] == ids[&c] { c } else { d };
        assert!(acquire(&mut leases, next).is_err());
        first.retire(None).unwrap();
        let reused = acquire(&mut leases, next).unwrap();
        assert_eq!(reused.buffer().as_ptr(), address);
        reused.retire(None).unwrap();
        assert_eq!(storage.0.load(Ordering::Relaxed), 5);
        drop(leases);
        assert_eq!(manager.process_used(nxrt_memory_api::Tier::Host), 0);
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
            layout: Arc::new(BoundaryLayout::new(dtype, vec![page / 4]).unwrap()),
        };
        let a = ValueId(1);
        let plan = SharedBoundaryPlan {
            assignments: Box::new([(a, 0)]),
            slots: Box::new([slot()]),
        };
        let mut first = BoundaryLeases::default();
        let mut second = BoundaryLeases::default();
        let mut third = BoundaryLeases::default();
        let identity = |leases: &BoundaryLeases| {
            leases.0[0]
                .as_ref()
                .unwrap()
                .registered_input()
                .unwrap()
                .identity()
        };
        plan.warmup(&mut first, None).unwrap();
        let original = identity(&first);
        // With one page free, a paired warmup must unwind the first
        // acquisition when it cannot satisfy the second.
        assert!(plan.warmup(&mut second, Some(&mut third)).is_err());
        assert!(!second.warmed() && !third.warmed());
        memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(manager.process_used(Tier::Host), page as u64);
        plan.warmup(&mut first, Some(&mut second)).unwrap();
        let sibling = identity(&second);
        assert_ne!(sibling, original);
        assert_eq!(manager.process_used(Tier::Host), (2 * page) as u64);
        assert!(plan.warmup(&mut first, Some(&mut third)).is_err());
        assert!(!third.warmed());
        plan.warmup(&mut first, Some(&mut second)).unwrap();
        assert_eq!(identity(&first), original);
        assert_eq!(identity(&second), sibling);
        drop((first, second));
        memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(manager.process_used(Tier::Host), 0);
    }

    #[test]
    fn prepared_boundary_reuses_one_address_only_after_release() {
        let (manager, owner, funding) = governed_host();
        let pressure = funding
            .reserve(ResourceClass::SessionWorkspace, (1 << 20) - 64)
            .unwrap();
        let storage = Arc::new(Storage::default());
        let value = ValueId(0);
        let dtype = DataType::Float32;
        let layout = Arc::new(BoundaryLayout::new(dtype, vec![16]).unwrap());
        let slot = Slot {
            allocator: Arc::new(Allocator::External {
                storage: storage.clone(),
                funding,
            }),
            layout: layout.clone(),
        };
        let plan = SharedBoundaryPlan {
            assignments: Box::new([(value, 0)]),
            slots: Box::new([slot]),
        };
        let mut slots = BoundaryLeases::default();
        let mut verify = BoundaryLeases::default();
        // The optional external allocator can fund only the primary.
        plan.warmup(&mut slots, Some(&mut verify)).unwrap();
        assert!(verify.0[0].is_none());
        assert_eq!(storage.0.load(Ordering::Relaxed), 1);
        drop(pressure);
        let first = plan
            .resident(&mut slots, value, &layout, owner.clone())
            .unwrap();
        let address = first.buffer().as_ptr();
        assert!(first.buffer().is_borrowed());
        assert!(
            plan.resident(&mut slots, value, &layout, owner.clone())
                .is_err()
        );
        // Before a warmup retry the unfunded port can still borrow a
        // step allocation. It must never adopt the primary address.
        let transient = plan
            .resident(&mut verify, value, &layout, owner.clone())
            .unwrap();
        assert_ne!(transient.buffer().as_ptr(), address);
        assert!(verify.0[0].is_none());
        transient.retire(None).unwrap();
        first.retire(None).unwrap();
        plan.warmup(&mut slots, Some(&mut verify)).unwrap();
        let other = plan
            .resident(&mut verify, value, &layout, owner.clone())
            .unwrap();
        assert_ne!(other.buffer().as_ptr(), address);
        other.retire(None).unwrap();
        plan.warmup(&mut slots, Some(&mut verify)).unwrap();
        assert!(
            plan.resident(
                &mut slots,
                value,
                &BoundaryLayout::new(dtype, vec![17]).unwrap(),
                owner.clone()
            )
            .is_err()
        );
        let second = plan.resident(&mut slots, value, &layout, owner).unwrap();
        assert_eq!(second.buffer().as_ptr(), address);
        assert_eq!(storage.0.load(Ordering::Relaxed), 3);
        second.retire(None).unwrap();
        drop((slots, verify));
        assert_eq!(manager.process_used(nxrt_memory_api::Tier::Host), 0);
    }
}
