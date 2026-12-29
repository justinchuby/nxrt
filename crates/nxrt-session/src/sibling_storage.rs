//! Explicit cold storage policy for lazily created sibling executor headers.
use crate::{Result, session_plan::SessionPlan};
use nxrt_ep_api::resources::{ResourceClass, ResourceFunding, ResourceGrant};

/// A validated capability for actual Host/process capacity. Kernel execution
/// receives no issuer; this capability is used only during sibling preparation.
#[derive(Clone)]
pub struct HostExecutorFunding(ResourceFunding);
impl HostExecutorFunding {
    pub fn new(funding: ResourceFunding) -> Result<Self> {
        if funding.device() != nxrt_memory_api::DeviceKey::HOST {
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "sibling executor headers require physical Host funding, received {:?}; pass the model's actual Host authority rather than its execution-device budget",
                funding.device()
            )).into());
        }
        Ok(Self(funding))
    }
}

/// Header storage for optional decode/verify sibling executors. This does not
/// claim admission of the executor's existing graph, maps or tensor payloads.
#[derive(Clone, Default)]
pub enum SiblingStoragePolicy {
    /// Ordinary system allocator, with no header quota claim. This is the
    /// explicit default for low-level sessions without a Host authority.
    #[default]
    SystemHost,
    /// Reserve the exact new header backing before building a sibling.
    HostFunding(HostExecutorFunding),
}
impl SiblingStoragePolicy {
    /// Resolve only declared ordinary Host sources during cold preparation.
    pub fn from_host_provider(provider: &dyn nxrt_ep_api::ExecutionProvider) -> Result<Self> {
        Self::resolve(None, provider, None)
    }
    fn resolve(
        explicit: Option<&Self>,
        primary: &dyn nxrt_ep_api::ExecutionProvider,
        fallback: Option<&dyn nxrt_ep_api::ExecutionProvider>,
    ) -> Result<Self> {
        // Capture one ordinary-buffer attestation and retain its provider.
        // A model-domain Host source may fund a different service/book; it is
        // not interchangeable with this allocator merely because both are Host.
        let selected = primary
            .host_payload_funding()
            .map(|proof| (primary, proof))
            .or_else(|| {
                fallback.and_then(|provider| {
                    provider
                        .host_payload_funding()
                        .map(|proof| (provider, proof))
                })
            });
        match (explicit, selected.as_ref()) {
            (Some(Self::HostFunding(funding)), Some((_, proof))) => {
                if !funding.0.matches_host_payload(proof) {
                    return Err(nxrt_ep_api::EpError::KernelFailed(
                        "sibling executor header funding and ordinary Host buffers have different authorities or process managers; pass the session's actual Host capability".into(),
                    ).into());
                }
                return Ok(Self::HostFunding(funding.clone()));
            }
            (Some(Self::SystemHost), Some(_)) => return Err(nxrt_ep_api::EpError::KernelFailed(
                "SystemHost metadata cannot bypass this session's governed Host source; select its actual HostFunding for sibling executor headers".into(),
            ).into()),
            (None, Some((provider, proof))) => {
                let domain = provider.resource_domain().ok_or_else(|| nxrt_ep_api::EpError::KernelFailed(
                    "ordinary Host provider has no cold funding domain for sibling headers; explicitly supply matching HostFunding or bind its actual Host resources".into(),
                ))?;
                let funding = HostExecutorFunding::new(domain.funding(nxrt_memory_api::DeviceKey::HOST)
                    .map_err(|source| nxrt_ep_api::EpError::Backend {
                        operation: "resolve ordinary Host sibling header funding",
                        source: Box::new(source),
                    })?)?;
                if !funding.0.matches_host_payload(proof) {
                    return Err(nxrt_ep_api::EpError::KernelFailed(
                        "ordinary Host provider's domain funding differs from its actual buffer authority or process manager; bind matching Host resources or explicitly supply their HostFunding".into(),
                    ).into());
                }
                return Ok(Self::HostFunding(funding));
            }
            _ => {}
        }
        let mut actual = None;
        // No provider declares ordinary Host buffers. A declared Host workspace
        // source can still fund metadata; execution-device-only domains cannot.
        for provider in std::iter::once(primary).chain(fallback) {
            let Some(domain) = provider.resource_domain() else {
                continue;
            };
            if !domain.has_funding(nxrt_memory_api::DeviceKey::HOST)? {
                continue;
            }
            actual = Some(HostExecutorFunding::new(
                domain.funding(nxrt_memory_api::DeviceKey::HOST)?,
            )?);
            break;
        }
        match (explicit, actual) {
            (Some(Self::SystemHost), Some(_)) => Err(nxrt_ep_api::EpError::KernelFailed(
                "SystemHost metadata cannot bypass this session's governed Host source; select its actual HostFunding for sibling executor headers".into(),
            ).into()),
            (Some(Self::HostFunding(chosen)), Some(actual)) => {
                if !chosen.0.shares_physical_authority(&actual.0) {
                    return Err(nxrt_ep_api::EpError::KernelFailed(
                        "sibling executor header Host funding differs from the prepared Host authority/process; retain the original model source".into(),
                    ).into());
                }
                Ok(Self::HostFunding(chosen.clone()))
            }
            (Some(policy), None) => Ok(policy.clone()),
            (None, Some(actual)) => Ok(Self::HostFunding(actual)),
            (None, None) => Ok(Self::SystemHost),
        }
    }

    fn reserve(&self, primary: &SessionPlan) -> Result<Option<ResourceGrant>> {
        let Self::HostFunding(funding) = self else {
            return Ok(None);
        };
        // One executor fits in the plan. On spill the entire vector moves
        // to separate storage. The primary retains the shared program.
        let native = primary.native_regions();
        let mut bytes = size_of::<SessionPlan>();
        if let Some(routes) = primary.routing() {
            bytes += size_of_val(routes);
        }
        if native.len() > 1 {
            bytes += size_of_val(native.as_slice());
        }
        Ok(Some(
            funding
                .0
                .reserve(ResourceClass::SessionWorkspace, bytes as u64)
                .map_err(|source| nxrt_ep_api::EpError::Backend {
                    operation: "admit Host sibling executor header backing",
                    source: Box::new(source),
                })?,
        ))
    }
}

/// Drop the plan and its box before returning the Host grant.
pub(crate) struct OwnedSibling {
    backing: Box<SessionPlan>,
    _header: Option<ResourceGrant>,
}

impl OwnedSibling {
    /// All sibling programs keep the primary layout, including a Device-only
    /// program with no Native headers. The builder cannot publish the result
    /// or retain the grant if a compiler introduces implicit state.
    pub(crate) fn build(
        primary: &mut SessionPlan,
        storage: Option<&SiblingStoragePolicy>,
        instantiate: impl FnOnce(&SessionPlan) -> Result<SessionPlan>,
    ) -> Result<Self> {
        primary.prepare_stateless_context()?;
        let owner = primary.allocation_provider();
        let fallback = primary.single().and_then(|selected| {
            if std::sync::Arc::ptr_eq(owner, selected.provider()) {
                selected.fallback_provider()
            } else {
                Some(selected.provider())
            }
        });
        let policy =
            SiblingStoragePolicy::resolve(storage, owner.as_ref(), fallback.map(AsRef::as_ref))?;
        let header = policy.reserve(primary)?;
        let mut plan = instantiate(primary)?;
        if plan.routing().is_some() != primary.routing().is_some()
            || plan.native_regions().len() != primary.native_regions().len()
        {
            return Err(crate::SessionError::Internal(
                "sibling changed the admitted region layout. Rebuild the session with stable region boundaries".into(),
            ));
        }
        if !std::sync::Arc::ptr_eq(plan.allocation_provider(), owner) {
            plan.bind_host_owner(owner.clone())?;
        }
        plan.require_stateless_regions()?;
        Ok(Self {
            backing: Box::new(plan),
            _header: header,
        })
    }
}

impl std::ops::Deref for OwnedSibling {
    type Target = SessionPlan;
    fn deref(&self) -> &SessionPlan {
        &self.backing
    }
}
impl std::ops::DerefMut for OwnedSibling {
    fn deref_mut(&mut self) -> &mut SessionPlan {
        &mut self.backing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};
    use std::sync::Arc;

    fn policy(
        limit: u64,
    ) -> (
        SiblingStoragePolicy,
        ProcessMemoryManager,
        Arc<LedgerGovernor>,
    ) {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            limit,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "real sibling header books",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let domain = nxrt_ep_api::resources::ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority, "actual sibling header owner")
            .unwrap();
        (
            SiblingStoragePolicy::HostFunding(HostExecutorFunding::new(funding).unwrap()),
            manager,
            books,
        )
    }
    fn session(policy: SiblingStoragePolicy) -> crate::InferenceSession {
        crate::InferenceSession::builder()
            .model_graph(
                nxrt_ir::Graph::new(),
                Arc::new(nxrt_loader::WeightStore::new()),
            )
            .sibling_executor_storage(policy)
            .build()
            .unwrap()
    }
    #[test]
    fn optional_sibling_headers_are_compact_and_none_never_spends_host_capacity() {
        assert!(std::mem::size_of::<Option<OwnedSibling>>() < std::mem::size_of::<SessionPlan>());
        let (policy, manager, books) = policy(0);
        let mut session = session(policy);
        assert!(!session.enable_decode_inline().unwrap());
        assert!(!session.decode_inline_ready());
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        drop(session);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn exact_header_quota_refuses_before_box_then_retries_and_releases_once() {
        let bytes = std::mem::size_of::<SessionPlan>() as u64;
        let (too_small, rejected_manager, rejected_books) = policy(bytes - 1);
        let mut rejected = session(too_small);
        let error = rejected.enable_verify_sibling().unwrap_err();
        assert!(
            format!("{error:#}").contains("sibling executor header"),
            "{error:#}"
        );
        assert!(!rejected.verify_sibling_ready());
        assert_eq!(rejected_manager.process_used(Tier::Host), 0);
        assert_eq!(rejected_books.used(Tier::Host), 0);
        drop(rejected);
        let (exact, manager, books) = policy(bytes);
        let mut session = session(exact);
        assert!(session.enable_verify_sibling().unwrap());
        assert_eq!(manager.process_used(Tier::Host), bytes);
        assert_eq!(books.used(Tier::Host), bytes);
        let original = session.verify_exec.as_deref().unwrap() as *const SessionPlan;
        assert!(session.enable_verify_sibling().unwrap());
        assert_eq!(
            original,
            session.verify_exec.as_deref().unwrap() as *const SessionPlan
        );
        assert_eq!(manager.process_used(Tier::Host), bytes);
        drop(session);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }
    #[test]
    fn device_capacity_cannot_masquerade_as_host_header_funding() {
        let manager = ProcessMemoryManager::new().unwrap();
        let device = DeviceKey::device(0);
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            device, 1024, 0, 0,
        )));
        let authority = manager
            .register_authority(device, "device-only capacity", Arc::new(()), books)
            .unwrap();
        let domain = nxrt_ep_api::resources::ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority, "device-only owner")
            .unwrap();
        let error = match HostExecutorFunding::new(funding) {
            Ok(_) => panic!("device book admitted as Host"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("physical Host funding"),
            "{error}"
        );
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Device), 0);
    }
}

#[cfg(test)]
mod managed_entry_tests {
    use super::*;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use nxrt_ep_api::resources::ResourceDomain;
    use nxrt_ep_api::{DeviceBuffer, EpConfig, ExecutionProvider, Fence, Kernel};

    struct HostFixture {
        cpu: Arc<CpuExecutionProvider>,
        domain: ResourceDomain,
        manager: ProcessMemoryManager,
        books: Arc<LedgerGovernor>,
        memory: CpuBufferMemory,
    }
    fn host_fixture(limit: u64) -> HostFixture {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            limit,
            0,
        )));
        let buffers = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let cpu = Arc::new(
            CpuExecutionProvider::initialized_with_resources(
                CpuMemoryResources::default()
                    .with_buffer_memory(buffers.clone())
                    .unwrap(),
            )
            .unwrap(),
        );
        let domain = cpu.resource_domain().unwrap().clone();
        HostFixture {
            cpu,
            domain,
            manager,
            books,
            memory: buffers,
        }
    }
    enum HostAttestation {
        ActualAllocator,
        SystemHost,
    }
    struct DomainView {
        cpu: Arc<CpuExecutionProvider>,
        domain: ResourceDomain,
        attestation: HostAttestation,
        refuse_inventory: AtomicBool,
    }
    impl ExecutionProvider for DomainView {
        fn name(&self) -> &str {
            "header_domain_view"
        }
        fn device_type(&self) -> nxrt_ir::DeviceType {
            self.cpu.device_type()
        }
        fn device_id(&self) -> nxrt_ir::DeviceId {
            self.cpu.device_id()
        }
        fn resource_domain(&self) -> Option<&ResourceDomain> {
            Some(&self.domain)
        }
        fn host_payload_funding(&self) -> Option<nxrt_ep_api::HostPayloadFunding> {
            match self.attestation {
                HostAttestation::ActualAllocator => self.cpu.host_payload_funding(),
                HostAttestation::SystemHost => None,
            }
        }
        fn initialize(&mut self, _: &EpConfig) -> nxrt_ep_api::Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            node: &nxrt_ir::Node,
            opset: u64,
            shapes: &[Vec<nxrt_ir::Dim>],
            dtypes: &[nxrt_ir::DataType],
            layouts: &[nxrt_ir::TensorLayout],
        ) -> nxrt_ep_api::KernelMatch {
            self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
        }
        fn create_node_run_state(
            &self,
            node: &nxrt_ir::Node,
            opset: u64,
        ) -> nxrt_ep_api::Result<Option<Box<dyn nxrt_ep_api::NodeRunState>>> {
            if self.refuse_inventory.load(Ordering::Relaxed) {
                return Err(nxrt_ep_api::EpError::KernelFailed(
                    "fixture cannot certify the rebuilt state inventory".into(),
                ));
            }
            self.cpu.create_node_run_state(node, opset)
        }
        fn get_kernel(
            &self,
            node: &nxrt_ir::Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
            self.cpu.get_kernel(node, shapes, opset)
        }
        fn allocate(&self, bytes: usize, align: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
            self.cpu.allocate(bytes, align)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
            self.cpu.deallocate(buffer)
        }
        fn copy(
            &self,
            source: &DeviceBuffer,
            target: &mut DeviceBuffer,
            bytes: usize,
        ) -> nxrt_ep_api::Result<()> {
            self.cpu.copy(source, target, bytes)
        }
        fn copy_async(
            &self,
            source: &DeviceBuffer,
            target: &mut DeviceBuffer,
            bytes: usize,
        ) -> nxrt_ep_api::Result<Fence> {
            self.cpu.copy_async(source, target, bytes)
        }
        fn sync(&self) -> nxrt_ep_api::Result<()> {
            self.cpu.sync()
        }
    }
    #[test]
    fn verify_rechecks_rebuilt_inventory_before_install_and_refunds_header_on_refusal() {
        use nxrt_ir::{DataType, Dim, Graph, Node, NodeId};

        let host = host_fixture(1 << 20);
        let provider = Arc::new(DomainView {
            cpu: host.cpu.clone(),
            domain: host.domain.clone(),
            attestation: HostAttestation::ActualAllocator,
            refuse_inventory: AtomicBool::new(false),
        });
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, y] = ["x", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, vec![Dim::Static(1)]));
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_provider(provider.clone())
            .build()
            .unwrap();
        host.memory.trim_idle(u64::MAX).unwrap();
        let before = host.books.used(Tier::Host);
        provider.refuse_inventory.store(true, Ordering::Relaxed);
        session.exec.require_stateless_regions().unwrap();
        let error = session.enable_verify_sibling().unwrap_err();
        assert!(
            error.to_string().contains("fixture cannot certify"),
            "{error}"
        );
        assert!(!session.verify_sibling_ready());
        // The CPU pool may retain ordinary tensor backing after the
        // rejected build. A live sibling charge cannot be trimmed.
        host.memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(host.books.used(Tier::Host), before);
        assert_eq!(host.manager.process_used(Tier::Host), before);

        provider.refuse_inventory.store(false, Ordering::Relaxed);
        assert!(session.enable_verify_sibling().unwrap());
        // The provider made no claim that its prepared graph is reusable.
        assert!(!std::ptr::eq(
            session.exec.graph(),
            session.verify_exec.as_ref().unwrap().graph()
        ));
        let input = crate::Tensor::from_f32(&[1], &[3.]).unwrap();
        let result = session
            .bound_program(crate::ProgramTarget::Verify)
            .unwrap()
            .run(crate::RegionInputs::Tensors(&[("x", &input)]), &mut [])
            .unwrap();
        assert_eq!(result[0].as_ref().unwrap().to_vec_f32(), [-3.]);
        drop(result);
        drop(session);
        host.memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(host.books.used(Tier::Host), 0);
        assert_eq!(host.manager.process_used(Tier::Host), 0);
    }

    fn empty_builder() -> crate::SessionBuilder {
        crate::InferenceSession::builder().model_graph(
            nxrt_ir::Graph::new(),
            Arc::new(nxrt_loader::WeightStore::new()),
        )
    }
    #[test]
    fn automatic_domain_host_must_match_the_actual_ordinary_allocator() {
        let bytes = std::mem::size_of::<SessionPlan>() as u64;
        let a = host_fixture(bytes + 64);
        let b = host_fixture(bytes + 64);
        let buffer = b.cpu.allocate(16, 64).unwrap();
        assert_eq!(b.manager.process_used(Tier::Host), 16);
        let provider = Arc::new(DomainView {
            cpu: b.cpu.clone(),
            domain: a.domain.clone(),
            attestation: HostAttestation::ActualAllocator,
            refuse_inventory: AtomicBool::new(false),
        });
        let mut session = empty_builder()
            .execution_provider(provider)
            .build()
            .unwrap();
        let error = session.enable_verify_sibling().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("domain funding differs from its actual buffer authority"),
            "{error}"
        );
        assert!(!session.verify_sibling_ready());
        assert_eq!(a.manager.process_used(Tier::Host), 0);
        assert_eq!(a.books.used(Tier::Host), 0);
        assert_eq!(b.manager.process_used(Tier::Host), 16);
        drop(session);
        let mut corrected = empty_builder()
            .execution_provider(b.cpu.clone())
            .build()
            .unwrap();
        assert!(corrected.enable_verify_sibling().unwrap());
        assert_eq!(a.manager.process_used(Tier::Host), 0);
        assert_eq!(b.manager.process_used(Tier::Host), bytes + 16);
        drop(corrected);
        assert_eq!(b.manager.process_used(Tier::Host), 16);
        b.cpu.deallocate(buffer).unwrap();
        assert_eq!(
            b.manager.process_used(Tier::Host),
            16,
            "published idle control keeps its original admission"
        );
        assert_eq!(b.books.used(Tier::Host), 16);
        assert_eq!(b.memory.retained_bytes(), 16);
        assert_eq!(b.memory.trim_idle(u64::MAX).unwrap(), 16);
        assert_eq!(b.manager.process_used(Tier::Host), 0);
        assert_eq!(b.books.used(Tier::Host), 0);
    }
    #[test]
    fn automatic_header_funding_uses_the_selected_fallback_allocator_not_primary_domain() {
        let bytes = std::mem::size_of::<SessionPlan>() as u64;
        let a = host_fixture(bytes + 64);
        let b = host_fixture(bytes + 64);
        let buffer = b.cpu.allocate(16, 64).unwrap();
        let primary = Arc::new(DomainView {
            cpu: Arc::new(
                CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            ),
            domain: a.domain.clone(),
            attestation: HostAttestation::SystemHost,
            refuse_inventory: AtomicBool::new(false),
        });
        let mut session = empty_builder()
            .execution_provider(primary)
            .cpu_fallback_provider(b.cpu.clone())
            .build()
            .unwrap();
        assert!(session.enable_verify_sibling().unwrap());
        assert_eq!(a.manager.process_used(Tier::Host), 0);
        assert_eq!(a.books.used(Tier::Host), 0);
        assert_eq!(b.manager.process_used(Tier::Host), bytes + 16);
        assert_eq!(b.books.used(Tier::Host), bytes + 16);
        drop(session);
        assert_eq!(b.manager.process_used(Tier::Host), 16);
        b.cpu.deallocate(buffer).unwrap();
        assert_eq!(
            b.manager.process_used(Tier::Host),
            16,
            "published idle control keeps its original admission"
        );
        assert_eq!(b.books.used(Tier::Host), 16);
        assert_eq!(b.memory.retained_bytes(), 16);
        assert_eq!(b.memory.trim_idle(u64::MAX).unwrap(), 16);
        assert_eq!(b.manager.process_used(Tier::Host), 0);
        assert_eq!(b.books.used(Tier::Host), 0);
    }

    #[test]
    fn direct_managed_entry_resolves_real_host_and_refuses_system_or_foreign_bypass() {
        let manager = ProcessMemoryManager::new().unwrap();
        let bytes = std::mem::size_of::<SessionPlan>() as u64;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            bytes,
            0,
        )));
        let buffers = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let provider = Arc::new(
            CpuExecutionProvider::initialized_with_resources(
                CpuMemoryResources::default()
                    .with_buffer_memory(buffers)
                    .unwrap(),
            )
            .unwrap(),
        );
        let mut direct = crate::InferenceSession::from_graph_with_provider(
            nxrt_ir::Graph::new(),
            Arc::new(nxrt_loader::WeightStore::new()),
            std::path::Path::new("."),
            provider.clone(),
            None,
        )
        .unwrap();
        assert!(direct.enable_verify_sibling().unwrap());
        assert_eq!(manager.process_used(Tier::Host), bytes);
        assert_eq!(books.used(Tier::Host), bytes);
        drop(direct);
        assert_eq!(manager.process_used(Tier::Host), 0);
        let mut bypass = crate::InferenceSession::builder()
            .model_graph(
                nxrt_ir::Graph::new(),
                Arc::new(nxrt_loader::WeightStore::new()),
            )
            .execution_provider(provider.clone())
            .sibling_executor_storage(SiblingStoragePolicy::SystemHost)
            .build()
            .unwrap();
        let error = bypass.enable_verify_sibling().unwrap_err();
        assert!(error.to_string().contains("cannot bypass"), "{error}");
        assert!(!bypass.verify_sibling_ready());
        assert_eq!(manager.process_used(Tier::Host), 0);
        drop(bypass);
        let foreign_manager = ProcessMemoryManager::new().unwrap();
        let foreign_books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            bytes,
            0,
        )));
        let authority = foreign_manager
            .register_authority(
                DeviceKey::HOST,
                "foreign header books",
                Arc::new(()),
                foreign_books.clone(),
            )
            .unwrap();
        let domain = nxrt_ep_api::resources::ResourceDomain::new(&foreign_manager);
        let funding = HostExecutorFunding::new(
            domain
                .register_funding(authority, "foreign header owner")
                .unwrap(),
        )
        .unwrap();
        let mut foreign = crate::InferenceSession::builder()
            .model_graph(
                nxrt_ir::Graph::new(),
                Arc::new(nxrt_loader::WeightStore::new()),
            )
            .execution_provider(provider)
            .sibling_executor_storage(SiblingStoragePolicy::HostFunding(funding))
            .build()
            .unwrap();
        let error = foreign.enable_verify_sibling().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("different authorities or process managers"),
            "{error}"
        );
        assert!(!foreign.verify_sibling_ready());
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(foreign_manager.process_used(Tier::Host), 0);
        assert_eq!(foreign_books.used(Tier::Host), 0);
    }
}
