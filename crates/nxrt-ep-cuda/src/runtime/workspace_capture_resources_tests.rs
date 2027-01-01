use super::*;
use nxrt_ep_api::{TensorMut, TensorView};
use nxrt_memory_api::{BindingRegistry, DeviceKey, HostAllocator};

fn binding() -> nxrt_memory_api::MemoryBinding {
    let registry = BindingRegistry::new().unwrap();
    let context = registry
        .register_provider_context(DeviceKey::HOST, Arc::new(()))
        .unwrap();
    let authority = registry
        .register_authority(DeviceKey::HOST, Arc::new(()))
        .unwrap();
    let mechanism = registry
        .register_allocator(context, authority, Arc::new(HostAllocator))
        .unwrap();
    registry.select(mechanism).unwrap();
    registry.bind(DeviceKey::HOST).unwrap()
}

#[test]
fn workspace_capture_requires_a_real_pin_for_the_complete_used_extent() {
    let binding = binding();
    let owner = binding.allocate_owning(128, 16).unwrap();
    let view = nxrt_ep_api::WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(owner.as_ptr().as_ptr().cast()),
        128,
    );
    let pin = DeviceGraphResource::for_workspace(&owner).unwrap();
    let resources = [pin];
    require_workspace_capture_pin(Some(&resources), view, "GQA metadata").unwrap();
    let subview = nxrt_ep_api::WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(owner.as_ptr().as_ptr().wrapping_add(16).cast()),
        12,
    );
    require_workspace_capture_pin(Some(&resources), subview, "metadata rows").unwrap();
    let oversized = nxrt_ep_api::WorkspaceView::new(view.ptr(), 129);
    assert!(
        require_workspace_capture_pin(Some(&resources), oversized, "full GQA workspace").is_err()
    );
    drop(resources);
    assert!(owner.release_now().unwrap().is_complete());
}

#[test]
fn workspace_capture_refuses_unregistered_fake_and_wrapping_ranges() {
    let binding = binding();
    let owner = binding.allocate_owning(64, 16).unwrap();
    let view = nxrt_ep_api::WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(owner.as_ptr().as_ptr().cast()),
        64,
    );
    let fake = [DeviceGraphResource::new(
        view.ptr().0 as usize,
        Arc::new(()),
    )];
    for resources in [None, Some(&[][..]), Some(&fake[..])] {
        let error =
            require_workspace_capture_pin(resources, view, "GQA prepared metadata").unwrap_err();
        assert!(error.to_string().contains("one real workspace owner"));
        assert!(
            error
                .to_string()
                .contains("WorkspaceAllocation::device_graph_resource")
        );
    }
    let real = [DeviceGraphResource::for_workspace(&owner).unwrap()];
    let wrapping =
        nxrt_ep_api::WorkspaceView::new(nxrt_ep_api::DevicePtrMut(usize::MAX as *mut c_void), 2);
    assert!(require_workspace_capture_pin(Some(&real), wrapping, "GQA prepared metadata").is_err());
    drop(real);
    assert!(owner.release_now().unwrap().is_complete());
}

struct ResourceKernel {
    resource: DeviceGraphResource,
    calls: Arc<AtomicUsize>,
}
impl Kernel for ResourceKernel {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> Result<()> {
        Ok(())
    }
    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        vec![self.resource.clone()]
    }
}

#[test]
fn capture_resolves_provider_context_only_for_workspace_pins() {
    let opaque = DeviceGraphResource::new(1, Arc::new(()));
    let resources = collect_capture_resources(&[], vec![opaque.clone(), opaque], || {
        panic!("kernel-only resources do not require an allocation domain")
    })
    .unwrap();
    assert_eq!(resources.len(), 1);

    let local = binding();
    let owner = local.allocate_owning(64, 16).unwrap();
    let pin = DeviceGraphResource::for_workspace(&owner).unwrap();
    let unavailable = collect_capture_resources(&[], vec![pin.clone()], || {
        Err(EpError::KernelFailed("no registered provider".into()))
    });
    assert!(
        unavailable
            .err()
            .unwrap()
            .to_string()
            .contains("no registered provider")
    );
    let other = binding();
    assert!(
        collect_capture_resources(&[], vec![pin], || Ok(other.identity().provider_context()))
            .is_err()
    );
}

#[test]
fn workspace_capture_checks_kernel_and_caller_context_after_single_enumeration() {
    let local = binding();
    let foreign = binding();
    let local_owner = local.allocate_owning(64, 16).unwrap();
    let foreign_owner = foreign.allocate_owning(64, 16).unwrap();
    let pin = DeviceGraphResource::for_workspace(&local_owner).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut kernel = ResourceKernel {
        resource: DeviceGraphResource::for_workspace(&foreign_owner).unwrap(),
        calls: calls.clone(),
    };
    let error = collect_capture_resources(&[&kernel], vec![pin.clone()], || {
        Ok(local.identity().provider_context())
    })
    .err()
    .unwrap();
    assert!(
        error
            .to_string()
            .contains("allocate capture workspace through this provider")
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    kernel.resource = pin.clone();
    let resources = collect_capture_resources(&[&kernel], vec![pin.clone()], || {
        Ok(local.identity().provider_context())
    })
    .unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(resources.len(), 1);
    assert!(
        resources[0]
            .workspace_span()
            .unwrap()
            .covers(local_owner.as_ptr().as_ptr() as usize, 64)
    );
    drop(resources);
    drop(kernel);
    drop(pin);
    assert!(foreign_owner.release_now().unwrap().is_complete());
    assert!(local_owner.release_now().unwrap().is_complete());
}
