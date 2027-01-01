use super::*;

#[test]
fn validation_retirement_keeps_only_the_unresolved_slot_and_context() {
    let context = Arc::new(());
    let retired = Arc::new(());
    let pending = Arc::new(());
    let registration = |slot: &Arc<()>| {
        DeviceValidationRegistration::new(DeviceValidationOwner::new(), Arc::clone(slot))
    };
    registration(&retired)
        .retire_with(&context, |_, _| Ok(()))
        .unwrap();
    assert_eq!(Arc::strong_count(&context), 1);
    assert_eq!(Arc::strong_count(&retired), 1);

    let slot = registration(&pending);
    let id = slot.owner().get();
    // The simulated stream ends at test teardown. Keep both owners
    // through the assertions, then reclaim them under Miri.
    let mut retained = None;
    let error = slot
        .retire_into(
            &context,
            |_, _| Err(EpError::NotInitialized),
            |pair| retained = Some(pair),
        )
        .unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains(&format!("validation owner {id} ")),
        "{message}"
    );
    assert!(
        message.contains("quarantined until process exit"),
        "{message}"
    );
    let cause = std::error::Error::source(&error).unwrap().source().unwrap();
    assert!(matches!(
        cause.downcast_ref::<EpError>(),
        Some(EpError::NotInitialized)
    ));
    assert_eq!(Arc::strong_count(&pending), 2);
    assert_eq!(Arc::strong_count(&context), 2);
    assert_eq!(Arc::strong_count(&retired), 1);
    drop(retained);
    assert_eq!(Arc::strong_count(&pending), 1);
    assert_eq!(Arc::strong_count(&context), 1);
}

#[test]
fn source_region_checks_members_and_ports_without_reordering_them() {
    let mut graph = Graph::new();
    let input = graph.create_value(DataType::Float32, vec![]);
    let midpoint = graph.create_value(DataType::Float32, vec![]);
    let output = graph.create_value(DataType::Float32, vec![]);
    graph.add_input(input);
    graph.set_outputs(vec![midpoint, output]);
    let first = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![midpoint],
    ));
    let second = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(midpoint)],
        vec![output],
    ));
    let claim = SourceRegionClaim {
        node_ids: vec![first, second],
        input_values: vec![input],
        output_values: vec![output, midpoint],
        lowered_work: None,
    };
    assert!(claim.validate_source_ids(&graph).is_ok());
    assert_eq!(claim.output_values, [output, midpoint]);

    let duplicate = SourceRegionClaim {
        node_ids: vec![first, first],
        ..claim.clone()
    };
    assert!(
        duplicate
            .validate_source_ids(&graph)
            .unwrap_err()
            .contains("repeated")
    );
    let foreign_output = SourceRegionClaim {
        node_ids: vec![first],
        ..claim.clone()
    };
    assert!(
        foreign_output
            .validate_source_ids(&graph)
            .unwrap_err()
            .contains("output")
    );
    let stale = SourceRegionClaim {
        input_values: vec![ValueId(u32::MAX)],
        ..claim
    };
    assert!(
        stale
            .validate_source_ids(&graph)
            .unwrap_err()
            .contains("does not exist")
    );
}

#[test]
fn host_buffer_copy_rejects_unwritable_or_foreign_storage_without_writing() {
    let bytes = [0x12_u8, 0x34];
    let output = [0x56_u8, 0x78];
    let device = DeviceId::cpu();
    // SAFETY: Both CPU arrays stay live and both handles are read-only.
    let (source, mut target) = unsafe {
        (
            DeviceBuffer::from_borrowed_parts(
                bytes.as_ptr().cast_mut().cast(),
                device,
                bytes.len(),
                1,
            ),
            DeviceBuffer::from_borrowed_parts(
                output.as_ptr().cast_mut().cast(),
                device,
                output.len(),
                1,
            ),
        )
    };
    // SAFETY: None of these calls passes the checks for a nonzero copy.
    unsafe {
        target.copy_from_host_buffer(device, &source, 0).unwrap();
        let error = target
            .copy_from_host_buffer(device, &source, bytes.len())
            .unwrap_err();
        assert!(error.to_string().contains("read-only"));
        let error = target
            .copy_from_host_buffer(DeviceId::cuda(0), &source, bytes.len())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("owning provider's device transfer")
        );
    }
    assert_eq!(output, [0x56, 0x78]);
}

#[test]
fn host_buffer_copy_checks_both_device_ids_before_writing() {
    let device = DeviceId::cpu();
    let foreign = DeviceId::new(DeviceType::Cpu, 1);
    for (source_id, target_id) in [(foreign, device), (device, foreign)] {
        let bytes = [0x12_u8, 0x34];
        let mut output = [0x56_u8, 0x78];
        // SAFETY: Both logical CPU IDs use accessible Host test storage.
        // The arrays stay live and the destination is exclusively writable.
        let (source, mut target) = unsafe {
            (
                DeviceBuffer::from_borrowed_parts(
                    bytes.as_ptr().cast_mut().cast(),
                    source_id,
                    bytes.len(),
                    1,
                ),
                DeviceBuffer::from_borrowed_mut_parts(
                    output.as_mut_ptr().cast(),
                    target_id,
                    output.len(),
                    1,
                )
                .unwrap(),
            )
        };
        // SAFETY: The live arrays have valid provenance and do not alias.
        let error =
            unsafe { target.copy_from_host_buffer(device, &source, bytes.len()) }.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("owning provider's device transfer")
        );
        assert_eq!(output, [0x56, 0x78]);
    }
}

fn _assert_send_sync<T: Send + Sync>() {}

#[test]
fn backing_release_intent_survives_raw_escape_and_cannot_be_cleared() {
    let mut buffer = host_alloc(32, 1);
    assert!(!buffer.requires_backing_release());
    buffer.require_backing_release();
    let buffer = buffer
        .into_bound_ownership()
        .expect_err("raw owner remains intact");
    assert!(buffer.requires_backing_release());
    let (ptr, owner, retirement) = buffer.into_raw_with_bound_ownership();
    assert!(owner.is_none());
    assert!(retirement.requires_backing_release());
    // SAFETY: reconstruct the exact unique raw allocation just escaped.
    let mut restored = unsafe { DeviceBuffer::from_raw_parts(ptr, DeviceId::cpu(), 32, 1) };
    retirement.restore(&mut restored);
    BufferRetirement::default().restore(&mut restored);
    assert!(
        restored.requires_backing_release(),
        "a weaker intent cannot re-enable reuse"
    );
    let ptr = restored.into_raw();
    // SAFETY: host_alloc leaked this exact Box<[u8]>; release exactly once.
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            ptr.cast::<u8>(),
            32,
        )));
    }

    let mut storage = [7u8; 8];
    // SAFETY: storage remains live and exclusively borrowed through retirement.
    let mut borrowed = unsafe {
        DeviceBuffer::from_borrowed_mut_parts(storage.as_mut_ptr().cast(), DeviceId::cpu(), 8, 1)
    }
    .unwrap();
    borrowed.require_backing_release();
    assert!(
        borrowed.is_borrowed(),
        "retirement intent never grants ownership"
    );
    assert!(borrowed.into_bound_ownership().is_err());
    assert_eq!(storage, [7; 8]);
}

/// Leak a boxed byte slice as a stand-in host allocation.
fn host_alloc(size: usize, align: usize) -> DeviceBuffer {
    let boxed = vec![0u8; size].into_boxed_slice();
    let ptr = Box::into_raw(boxed) as *mut c_void;
    // SAFETY: `ptr` is a valid, unique, non-null allocation of `size` bytes
    // on the host, aligned to the allocator's guarantee (>= 1); we treat the
    // CPU EP as its owner and free it exactly once in `host_free`.
    unsafe { DeviceBuffer::from_raw_parts(ptr, DeviceId::cpu(), size, align) }
}

fn host_free(buf: DeviceBuffer) {
    let size = buf.len();
    let ptr = buf.into_raw() as *mut u8;
    // SAFETY: reconstruct the exact `Box<[u8]>` leaked in `host_alloc` so it
    // is freed once. `into_raw` consumed the handle, so no alias remains.
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, size)));
    }
}

#[test]
fn workspace_upgrade_attempts_follow_owner_identity_and_keep_errors_visible() {
    struct Refuse {
        calls: std::sync::atomic::AtomicUsize,
        error: std::sync::atomic::AtomicBool,
    }
    impl SynchronousHostWorkspace for Refuse {
        fn try_upgrade(
            &self,
            _: &mut Option<WorkspaceAllocation>,
            _: u64,
            _: usize,
            _: MemoryRole,
        ) -> Result<bool> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if self.error.load(Ordering::Relaxed) {
                return Err(EpError::KernelFailed("injected context failure".into()));
            }
            Ok(false)
        }
        fn replace_tight(
            &self,
            _: &mut Option<WorkspaceAllocation>,
            _: u64,
            _: usize,
            _: MemoryRole,
        ) -> Result<WorkspaceAllocation> {
            panic!("attempt suppression must not request mandatory replacement")
        }
    }
    fn demand(bytes: u64, alignment: usize) -> crate::HostAdmissionRequirement {
        crate::HostAdmissionRequirement::new(crate::WorkspaceRequirement {
            capacity: crate::CapacityRange::exact(bytes),
            alignment,
            lifetime: crate::WorkspaceLifetime::StepScoped,
        })
        .unwrap()
    }
    fn release(workspace: WorkspaceAllocation) {
        let BoundBufferOwnership::Binding(owner) =
            workspace.into_buffer().into_bound_ownership().unwrap()
        else {
            panic!("real binding owner required")
        };
        assert!(owner.release_now().unwrap().is_complete());
    }
    let binding = host_binding();
    let allocate = || {
        WorkspaceAllocation::new(DeviceBuffer::from_owning_allocation(
            binding.allocate_owning(16, 16).unwrap(),
            DeviceId::cpu(),
        ))
    };
    let mut current = Some(allocate());
    let first = current.as_ref().unwrap().bound_owner().unwrap().identity();
    let service = Refuse {
        calls: Default::default(),
        error: Default::default(),
    };
    let mut attempts = WorkspaceUpgradeAttempts::default();
    assert!(
        !attempts
            .try_upgrade(&service, &mut current, demand(64, 16))
            .unwrap()
    );
    for _ in 0..128 {
        assert!(
            !attempts
                .try_upgrade(&service, &mut current, demand(64, 16))
                .unwrap()
        );
        assert!(
            !attempts
                .try_upgrade(&service, &mut current, demand(128, 32))
                .unwrap()
        );
    }
    assert_eq!(service.calls.load(Ordering::Relaxed), 1);
    assert!(
        !attempts
            .try_upgrade(&service, &mut current, demand(32, 16))
            .unwrap()
    );
    assert!(
        !attempts
            .try_upgrade(&service, &mut current, demand(16, 64))
            .unwrap()
    );
    assert_eq!(
        service.calls.load(Ordering::Relaxed),
        3,
        "smaller/incomparable candidates retain an opportunity"
    );
    assert_eq!(attempts.declined.len(), 2);
    attempts.reset();
    assert!(
        !attempts
            .try_upgrade(&service, &mut current, demand(64, 16))
            .unwrap()
    );
    assert_eq!(service.calls.load(Ordering::Relaxed), 4);
    release(current.take().unwrap());
    current = Some(allocate());
    assert_ne!(
        current.as_ref().unwrap().bound_owner().unwrap().identity(),
        first
    );
    assert!(
        !attempts
            .try_upgrade(&service, &mut current, demand(64, 16))
            .unwrap()
    );
    assert_eq!(
        service.calls.load(Ordering::Relaxed),
        5,
        "new ownership re-arms even if an allocator reuses the address"
    );
    service.error.store(true, Ordering::Relaxed);
    for _ in 0..2 {
        assert!(
            attempts
                .try_upgrade(&service, &mut current, demand(8, 16))
                .unwrap_err()
                .to_string()
                .contains("injected context failure")
        );
    }
    assert_eq!(
        service.calls.load(Ordering::Relaxed),
        7,
        "context errors must never become cached capacity refusal"
    );
    release(current.take().unwrap());
}

#[test]
fn device_buffer_is_send_sync() {
    _assert_send_sync::<DeviceBuffer>();
}

#[test]
fn artifact_policy_is_non_authoritative_provider_data() {
    let policy = ExecutorArtifactPolicy::new(
        ExecutorArtifactProviderId::UNSCOPED,
        DeviceId::cpu(),
        ExecutorRouteResidencyConfig::Enabled,
    );
    assert_eq!(policy.device(), DeviceId::cpu());
    assert_eq!(
        policy.route_residency(),
        ExecutorRouteResidencyConfig::Enabled
    );
}

#[test]
fn buffer_metadata_and_single_free() {
    let mut buf = host_alloc(128, 64);
    assert_eq!(buf.len(), 128);
    assert!(!buf.is_empty());
    assert_eq!(buf.alignment(), 64);
    assert_eq!(buf.device(), DeviceId::cpu());
    assert!(!buf.as_ptr().is_null());
    assert!(!buf.as_mut_ptr().is_null());
    // Single free path — a double free here would trip ASan/Miri.
    host_free(buf);
}

#[test]
fn buffer_moves_across_thread() {
    let buf = host_alloc(64, 16);
    let base = buf.as_ptr() as usize;
    let handle = std::thread::spawn(move || {
        assert_eq!(buf.len(), 64);
        assert_eq!(buf.as_ptr() as usize, base);
        buf // hand ownership back so the main thread frees it once
    });
    let buf = handle.join().unwrap();
    host_free(buf);
}

#[test]
fn owned_buffer_is_not_borrowed() {
    let buf = host_alloc(32, 16);
    assert!(
        !buf.is_borrowed(),
        "from_raw_parts must produce an owned buffer"
    );
    host_free(buf);
}

/// A borrowed buffer aliases memory owned by someone else (here a `Vec`):
/// it reports `is_borrowed()`, exposes the aliased pointer, and consuming it
/// via `into_raw` must NOT free the backing — the `Vec` stays valid.
#[test]
fn borrowed_buffer_aliases_without_owning() {
    let mut backing = vec![7u8; 64];
    let ptr = backing.as_mut_ptr() as *mut c_void;
    // SAFETY: `ptr`/`len` name `backing`'s live allocation (aligned to 1);
    // `backing` outlives the buffer and every use below, and we never write
    // through the borrowed handle.
    let buf = unsafe { DeviceBuffer::from_borrowed_parts(ptr, DeviceId::cpu(), 64, 1) };
    assert!(buf.is_borrowed());
    assert_eq!(buf.len(), 64);
    assert_eq!(buf.as_ptr(), ptr as *const c_void);
    // Consume without freeing: `into_raw` must never free a borrowed buffer.
    let raw = buf.into_raw();
    assert_eq!(raw, ptr);
    // `backing` is still fully valid — a free would be a use-after-free here.
    assert!(backing.iter().all(|&b| b == 7));
    backing[0] = 9;
    assert_eq!(backing[0], 9);
}

/// A host-backed binding, so the bound-ownership contract can be exercised
/// without a device.
fn host_binding() -> nxrt_memory_api::MemoryBinding {
    use nxrt_memory_api::{BindingRegistry, DeviceKey, HostAllocator};
    use std::sync::Arc;

    #[derive(Debug)]
    struct Pin;

    let registry = BindingRegistry::new().expect("registry");
    let context = registry
        .register_provider_context(DeviceKey::HOST, Arc::new(Pin))
        .expect("provider context");
    let authority = registry
        .register_authority(DeviceKey::HOST, Arc::new(Pin))
        .expect("authority");
    let mechanism = registry
        .register_allocator(context, authority, Arc::new(HostAllocator))
        .expect("allocator");
    registry.select(mechanism).expect("selection");
    registry.bind(DeviceKey::HOST).expect("binding")
}

#[test]
fn workspace_capture_pin_retains_real_owner_until_every_segment_retires() {
    let binding = host_binding();
    let owner = binding.allocate_owning(128, 16).unwrap();
    let workspace =
        WorkspaceAllocation::new(DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu()));
    let base = workspace.as_ptr() as usize;
    let first = workspace.device_graph_resource().unwrap().unwrap();
    let span = first.workspace_span().unwrap();
    assert_eq!(span.binding(), binding.identity());
    assert!(span.covers(base, 128));
    assert!(span.covers(base + 16, 32));
    assert!(!span.covers(base - 1, 1));
    assert!(!span.covers(base + 127, 2));
    assert!(!span.covers(usize::MAX, 2));
    let installed_segment = first.clone();
    let continuation = workspace.device_graph_resource().unwrap().unwrap();
    assert_eq!(workspace.bound_owner().unwrap().outstanding_views(), 2);
    drop(first);
    let BoundBufferOwnership::Binding(owner) =
        workspace.into_buffer().into_bound_ownership().unwrap()
    else {
        panic!("binding owner")
    };
    let refused = owner.release_now().unwrap_err();
    assert_eq!(refused.allocation().outstanding_views(), 2);
    let (_, owner) = refused.into_parts();
    // Aborting the new segment drops only its pin, not the installed one.
    drop(continuation);
    let refused = owner.release_now().unwrap_err();
    assert_eq!(refused.allocation().outstanding_views(), 1);
    let (_, owner) = refused.into_parts();
    drop(installed_segment);
    assert!(owner.release_now().unwrap().is_complete());
}

#[test]
fn workspace_capture_retires_view_before_retained_backing() {
    use std::sync::Arc;

    struct Backing(Option<nxrt_memory_api::OwningAllocation>);

    impl Drop for Backing {
        fn drop(&mut self) {
            assert!(self.0.take().unwrap().release_now().unwrap().is_complete());
        }
    }

    let backing = Arc::new(Backing(Some(
        host_binding().allocate_owning(128, 16).unwrap(),
    )));
    let observer = Arc::downgrade(&backing);
    let graph_pin = crate::DeviceGraphResource::for_workspace(backing.0.as_ref().unwrap())
        .unwrap()
        .with_backing_owner(Arc::clone(&backing));
    let last_segment = graph_pin.clone();
    drop(backing);
    drop(graph_pin);
    assert!(observer.upgrade().is_some());
    drop(last_segment);
    assert!(observer.upgrade().is_none());
}

#[test]
fn workspace_capture_pin_requires_bound_ownership_not_arbitrary_tokens() {
    let raw = WorkspaceAllocation::new(host_alloc(64, 16));
    assert!(raw.device_graph_resource().unwrap().is_none());
    let token = crate::DeviceGraphResource::new(raw.as_ptr() as usize, std::sync::Arc::new(()));
    assert!(token.workspace_span().is_none());
    host_free(raw.into_buffer());
}

#[test]
fn workspace_capture_pin_preserves_provider_context_identity() {
    let first = host_binding();
    let second = host_binding();
    let owner = first.allocate_owning(32, 16).unwrap();
    let pin = crate::DeviceGraphResource::for_workspace(&owner).unwrap();
    let span = pin.workspace_span().unwrap();
    assert_eq!(
        span.binding().provider_context(),
        first.identity().provider_context()
    );
    assert_ne!(
        span.binding().provider_context(),
        second.identity().provider_context()
    );
    span.require_context(first.identity().provider_context())
        .unwrap();
    let error = span
        .require_context(second.identity().provider_context())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("allocate capture workspace through this provider")
    );
    drop(pin);
    assert!(owner.release_now().unwrap().is_complete());
}

/// Give back the host bytes a test deliberately left quarantined.
///
/// Quarantine is retention, not release: the runtime keeps the address and
/// discharges it only at confirmed context termination, which makes no
/// allocator call because the device state is gone by then. That is right
/// for device memory and wrong for the host heap, where nothing else ever
/// reclaims those bytes -- so a test that asserts quarantine happened is,
/// under Miri's leak check, a test that leaks. Rather than exempt these
/// tests from that check or weaken it globally, the test reclaims what it
/// asked the runtime to retain.
fn reclaim_quarantined(binding: &nxrt_memory_api::MemoryBinding) -> usize {
    use nxrt_memory_api::{DeviceAllocator, HostAllocator};

    let quarantined = binding.quarantined().expect("quarantine list");
    for record in &quarantined {
        let Some(ptr) = std::ptr::NonNull::new(record.address as *mut u8) else {
            continue;
        };
        // SAFETY: the record carries the exact address, size and alignment
        // `HostAllocator` handed out, the runtime has stopped tracking it as
        // live, and quarantined ownership is by construction not aliased by
        // any surviving handle.
        unsafe { assert!((HostAllocator.release(ptr, record.bytes, record.align)).is_complete()) };
    }
    quarantined.len()
}

#[test]
fn a_bound_buffer_carries_the_owner_that_minted_it() {
    let binding = host_binding();
    let owner = binding.allocate_owning(256, 64).expect("owning allocation");
    let identity = owner.identity();
    let address = owner.as_ptr().as_ptr() as usize;
    let buffer = DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu());
    assert!(buffer.is_bound());
    assert!(!buffer.is_borrowed(), "a bound buffer owns its allocation");
    assert_eq!(buffer.len(), 256);
    assert_eq!(buffer.alignment(), 64);
    assert_eq!(buffer.as_ptr() as usize, address);
    assert_eq!(
        buffer.bound_owner().expect("bound owner").identity(),
        identity,
        "the buffer never describes a different allocation than its owner"
    );
    // The only way ownership leaves the handle is the consuming extractor,
    // and what comes back is the same generation-checked owner.
    let BoundBufferOwnership::Binding(recovered) = buffer.into_bound_ownership().expect("bound")
    else {
        panic!("plain binding owner changed representation");
    };
    assert_eq!(recovered.identity(), identity);
    let outcome = recovered.release_now().expect("release");
    assert!(outcome.is_complete());
}

#[test]
fn a_managed_buffer_keeps_charge_attached_to_bound_ownership() {
    use nxrt_memory_api::{DeviceKey, HostAllocator, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationPublication, AllocationRegistry, AllocationRequest, LeaseLedger, MemoryAuthority,
        MemoryLedger,
    };
    use std::sync::Arc;

    #[derive(Debug)]
    struct Pin;

    let manager = AllocationRegistry::new().unwrap();
    let context = manager
        .register_provider_context(DeviceKey::HOST, "host context", Arc::new(Pin))
        .unwrap();
    let governor = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024,
        0,
    )));
    let authority = manager
        .register_authority(
            DeviceKey::HOST,
            "host authority",
            Arc::new(Pin),
            governor.clone() as Arc<dyn MemoryAuthority + Send + Sync>,
        )
        .unwrap();
    let holder = manager
        .register_holder(&authority, "workspace", None)
        .unwrap();
    let mechanism = manager
        .register_allocator(
            &context,
            &authority,
            "host allocator",
            Arc::new(HostAllocator),
        )
        .unwrap();
    let owner = manager
        .bind_registered(&mechanism)
        .unwrap()
        .allocate(
            AllocationRequest::managed(
                128,
                16,
                Tier::Host,
                MemoryRole::Workspace { step_scoped: false },
                holder,
                128,
            ),
            AllocationPublication::exclusive(128, 128, 128),
        )
        .unwrap();
    assert_eq!(governor.used(Tier::Host), 128);
    let mut owner = Box::new(owner);
    let wrapper = std::ptr::from_ref(owner.as_ref());
    let address = owner.as_ptr();
    for escape in 0..2 {
        let buffer = DeviceBuffer::from_managed_allocation(owner, DeviceId::cpu());
        assert!(buffer.is_bound());
        assert_eq!(std::ptr::from_ref(buffer.managed_owner().unwrap()), wrapper);
        let ownership = match escape {
            0 => buffer.into_bound_ownership().expect("managed ownership"),
            _ => {
                let (ptr, ownership, retirement) = buffer.into_raw_with_bound_ownership();
                assert!(!retirement.requires_backing_release());
                assert_eq!(ptr, address.as_ptr().cast());
                ownership.unwrap()
            }
        };
        let BoundBufferOwnership::Managed(returned) = ownership else {
            panic!("manager ownership changed representation");
        };
        assert_eq!(std::ptr::from_ref(returned.as_ref()), wrapper);
        assert_eq!(governor.used(Tier::Host), 128);
        owner = returned;
    }
    crate::host_buffer::release_bound(BoundBufferOwnership::Managed(owner)).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
}

#[test]
fn workspace_release_keeps_funding_until_physical_completion() {
    use nxrt_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationPublication, AllocationRegistry, AllocationRequest, LeaseLedger,
        ManagedAllocationState, MemoryAuthority, MemoryLedger,
    };

    #[derive(Clone, Copy, Debug)]
    enum Release {
        Complete,
        Fail,
        Abandon,
    }

    #[derive(Debug)]
    struct WorkspaceDeallocationEp {
        release: Release,
    }

    impl ExecutionProvider for WorkspaceDeallocationEp {
        fn name(&self) -> &str {
            "workspace-deallocation-test"
        }

        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }

        fn device_id(&self) -> DeviceId {
            DeviceId::cpu()
        }

        fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
            Ok(())
        }

        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }

        fn supports_op(
            &self,
            _op: &Node,
            _opset: u64,
            _shapes: &[Shape],
            _input_dtypes: &[DataType],
            _layouts: &[TensorLayout],
        ) -> KernelMatch {
            KernelMatch::unsupported("unused test provider")
        }

        fn get_kernel(
            &self,
            _op: &Node,
            _shapes: &[Vec<usize>],
            _opset: u64,
        ) -> Result<Box<dyn Kernel>> {
            Err(EpError::KernelFailed("unused test kernel".into()))
        }

        fn allocate(&self, _size: usize, _alignment: usize) -> Result<DeviceBuffer> {
            Err(EpError::KernelFailed("unused test allocation".into()))
        }

        fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
            if matches!(self.release, Release::Fail) {
                return Err(EpError::KernelFailed(
                    "injected workspace deallocation failure".into(),
                ));
            }
            if matches!(self.release, Release::Complete) {
                let BoundBufferOwnership::Managed(owner) = buffer.into_bound_ownership().unwrap()
                else {
                    panic!("test workspace must retain its managed owner");
                };
                assert!(owner.release_now().unwrap().is_complete());
            }
            Ok(())
        }

        fn copy(&self, _src: &DeviceBuffer, _dst: &mut DeviceBuffer, _size: usize) -> Result<()> {
            Err(EpError::KernelFailed("unused test copy".into()))
        }

        fn copy_async(
            &self,
            _src: &DeviceBuffer,
            _dst: &mut DeviceBuffer,
            _size: usize,
        ) -> Result<Fence> {
            Err(EpError::KernelFailed("unused test async copy".into()))
        }

        fn sync(&self) -> Result<()> {
            Ok(())
        }
    }

    for release in [Release::Fail, Release::Abandon, Release::Complete] {
        let books = std::sync::Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let manager = AllocationRegistry::new().unwrap();
        let context = manager
            .register_provider_context(
                DeviceKey::HOST,
                "test Host context",
                std::sync::Arc::new(()),
            )
            .unwrap();
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "test Host authority",
                std::sync::Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let holder = manager
            .register_holder(&authority, "test workspace", None)
            .unwrap();
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                "test Host backing",
                std::sync::Arc::new(HostAllocator),
            )
            .unwrap();
        let owner = manager
            .bind_registered(&mechanism)
            .unwrap()
            .allocate(
                AllocationRequest::managed(
                    64,
                    16,
                    Tier::Host,
                    MemoryRole::Workspace { step_scoped: true },
                    holder,
                    64,
                ),
                AllocationPublication::exclusive(64, 64, 64),
            )
            .unwrap();
        let raw = owner.as_ptr();
        let identity = owner.identity();
        let workspace = WorkspaceAllocation::new(DeviceBuffer::from_managed_allocation(
            Box::new(owner),
            DeviceId::cpu(),
        ));
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.process_used(Tier::Host), 64);
        let result = WorkspaceDeallocationEp { release }.deallocate_workspace(workspace);
        if matches!(release, Release::Fail) {
            assert!(result.unwrap_err().to_string().contains("injected"));
        } else {
            result.unwrap();
        }
        if !matches!(release, Release::Complete) {
            assert_eq!(
                books.used(Tier::Host),
                64,
                "dropping an unsettled owner must not refund backing, even if the EP returns Ok"
            );
            assert_eq!(manager.process_used(Tier::Host), 64);
            let allocations = manager.snapshot().unwrap().allocations;
            let entry = allocations.iter().find(|a| a.identity == identity).unwrap();
            assert_eq!(entry.state, ManagedAllocationState::Quarantined);
            assert_eq!(entry.charged_bytes, 64);
            // Test-only teardown: the dropped owner quarantined rather than
            // freeing this exact Host allocation. Prove physical release
            // before confirming termination of this isolated test context.
            // No synthetic release outcome or early quota refund is used.
            // SAFETY: raw preserves the original allocation's provenance;
            // neither the consumed owner nor any view can access it again.
            unsafe { assert!((HostAllocator.release(raw, 64, 16)).is_complete()) };
            assert_eq!(books.used(Tier::Host), 64);
            manager
                .invalidate_device(DeviceKey::HOST, "test backing physically released")
                .unwrap();
            manager.confirm_context_terminated(&context).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
            assert!(manager.snapshot().unwrap().allocations.is_empty());
        } else {
            assert_eq!(
                books.used(Tier::Host),
                0,
                "only proven physical release refunds its owner"
            );
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }
}

#[test]
fn a_raw_or_borrowed_buffer_has_no_bound_owner() {
    let raw = host_alloc(64, 16);
    assert!(!raw.is_bound());
    assert!(raw.bound_owner().is_none());
    // Failing to extract hands the buffer back untouched rather than losing
    // it, which is what lets a generation-checked path fail closed.
    let raw = raw.into_bound_ownership().expect_err("not bound");
    assert_eq!(raw.len(), 64);
    host_free(raw);
}

#[test]
fn into_raw_refuses_to_strip_bound_ownership() {
    let binding = host_binding();
    let owner = binding.allocate_owning(128, 16).expect("owning allocation");
    let buffer = DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu());
    // Handing out the address alone would let a caller free it without
    // matching the binding identity or the allocation generation.
    //
    // Caught rather than `#[should_panic]` so the test can still run after
    // the unwind: the buffer's `Drop` quarantines on the way out, and those
    // host bytes are the test's to give back.
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = buffer.into_raw();
    }))
    .expect_err("into_raw must refuse a bound buffer");
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .expect("panic payload is a string");
    assert!(
        message.contains("would bypass binding-identity"),
        "unexpected panic message: {message}"
    );
    assert_eq!(
        reclaim_quarantined(&binding),
        1,
        "the refused buffer is retained, not silently freed"
    );
}

#[test]
fn into_raw_with_owner_is_the_explicit_escape_hatch() {
    let binding = host_binding();
    let owner = binding.allocate_owning(128, 16).expect("owning allocation");
    let expected = owner.as_ptr().as_ptr() as usize;
    let mut buffer = DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu());
    buffer.require_backing_release();
    let (ptr, owner, retirement) = buffer.into_raw_with_bound_ownership();
    assert!(retirement.requires_backing_release());
    assert_eq!(ptr as usize, expected);
    let BoundBufferOwnership::Binding(owner) =
        owner.expect("the release obligation travels with the pointer")
    else {
        panic!("plain binding owner changed representation");
    };
    let mut restored = DeviceBuffer::from_owning_allocation(*owner, DeviceId::cpu());
    retirement.restore(&mut restored);
    BufferRetirement::default().restore(&mut restored);
    assert!(restored.requires_backing_release());
    let BoundBufferOwnership::Binding(owner) = restored.into_bound_ownership().unwrap() else {
        panic!("restored binding owner changed representation");
    };
    assert!(owner.release_now().expect("release").is_complete());

    // A raw-owning buffer keeps the historical contract: no owner, and the
    // caller still owes the free.
    let raw = host_alloc(32, 8);
    let (ptr, owner, retirement) = raw.into_raw_with_bound_ownership();
    assert!(!retirement.requires_backing_release());
    assert!(owner.is_none());
    // SAFETY: reconstruct the exact `Box<[u8]>` leaked in `host_alloc`.
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            ptr as *mut u8,
            32,
        )));
    }
}

#[test]
fn dropping_a_bound_buffer_quarantines_instead_of_freeing() {
    let binding = host_binding();
    let owner = binding.allocate_owning(64, 16).expect("owning allocation");
    let buffer = DeviceBuffer::from_owning_allocation(owner, DeviceId::cpu());
    drop(buffer);
    let quarantined = binding.quarantined().expect("quarantine list");
    assert_eq!(
        quarantined.len(),
        1,
        "a dropped bound buffer stays accounted for instead of being freed"
    );
    assert_eq!(quarantined[0].retained_bytes, 64);
    assert_eq!(reclaim_quarantined(&binding), 1);
}

#[test]
fn borrowed_mut_buffer_writes_without_owning() {
    let mut backing = vec![0u8; 8];
    let ptr = backing.as_mut_ptr() as *mut c_void;
    // SAFETY: `backing` exclusively owns this writable region and outlives
    // the temporary alias.
    let mut buffer = unsafe { DeviceBuffer::from_borrowed_mut_parts(ptr, DeviceId::cpu(), 8, 1) }
        .expect("non-null backing");
    assert!(buffer.is_borrowed());
    // SAFETY: the alias has exclusive access to all eight backing bytes.
    unsafe {
        std::ptr::copy_nonoverlapping([1u8, 2, 3].as_ptr(), buffer.as_mut_ptr().cast(), 3);
    }
    assert_eq!(buffer.into_raw(), ptr);
    assert_eq!(&backing[..3], &[1, 2, 3]);
    assert!(
        unsafe {
            DeviceBuffer::from_borrowed_mut_parts(std::ptr::null_mut(), DeviceId::cpu(), 0, 1)
        }
        .is_none()
    );
}
