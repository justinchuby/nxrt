//! Full graph claim/dispatch -> native input cache -> original CPU allocation.
//! These explicit Metal tests run in separate processes with fresh trace paths.
use super::*;
use crate::tensor::DeviceBindingSpec;
use nxrt_ep_api::{ExecutionProvider, abi::native_arena::NativeArenaFactory, resources::*};
use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use nxrt_ir::{Dim, Graph, Node, NodeId};
use nxrt_loader::WeightStore;
use nxrt_memory_api::{AllocationIdentity, DeviceKey, MemoryError, MemoryRole, Tier};
use nxrt_memory_governor::{
    HolderId, LeaseLedger, LedgerGovernor, MemoryAuthorityId, MemoryGovernor, MemoryLease,
    ProcessMemoryManager,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[cfg(feature = "staged-kv-tail-test-probe")]
#[path = "mlx_input_backing_tests/staged_kv_tail.rs"]
mod staged_kv_tail;

struct Books {
    inner: LedgerGovernor,
    requests: AtomicUsize,
}

impl MemoryGovernor for Books {
    fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
        self.inner.authority_id(tier)
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<MemoryLease, MemoryError> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.reserve(tier, bytes, role, holder)
    }
    fn pressure_registry(&self, tier: Tier) -> Option<nxrt_memory_governor::PressureRegistry> {
        self.inner.pressure_registry(tier)
    }
    fn record_committed(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> std::result::Result<MemoryLease, MemoryError> {
        self.requests.fetch_add(1, Ordering::SeqCst);
        self.inner.record_committed(tier, bytes, role, holder)
    }
    fn available(&self, tier: Tier) -> u64 {
        self.inner.available(tier)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.inner.used(tier)
    }
}
fn graph() -> Graph {
    let mut graph = Graph::new();
    graph.ir_version = Some(11);
    graph.set_opset_import(String::new(), 29);
    let n = Dim::Symbolic(graph.intern_symbol("elements"));
    let x = graph.create_named_value("x", DataType::Float32, vec![n]);
    let y = graph.create_named_value("y", DataType::Float32, vec![n]);
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
    graph
}
fn binding(
    cpu: Arc<dyn ExecutionProvider>,
    memory: &CpuBufferMemory,
    page: usize,
    registered: bool,
) -> DeviceIoBinding {
    let bytes = page * 2;
    // Request page-aligned backing from the same governed allocator used
    // by the cache fixture, without replacing an already registered buffer.
    let mut binding = DeviceIoBinding::allocate_aligned(
        cpu,
        DeviceBindingSpec {
            input_name: "x".into(),
            bind_input: true,
            output_name: None,
            dtype: DataType::Float32,
            physical_shape: vec![bytes / 4],
            logical_shape: vec![bytes / 4],
            expose_logical_input_shape: true,
            decode_freeze_safe_mask: false,
            fixed_physical_strides: false,
            allocation_bytes: None,
            committed_ranges: None,
        },
        page,
    )
    .unwrap();
    memory.trim_idle(u64::MAX).unwrap();
    if registered {
        drop(binding.retain_input_backing().unwrap());
    }
    binding
}
fn run(session: &mut crate::InferenceSession, binding: &mut DeviceIoBinding, value: f32) {
    let count = binding.logical_shape()[0];
    let bytes: Vec<_> = std::iter::repeat_n(value.to_le_bytes(), count)
        .flatten()
        .collect();
    binding.write_bytes(0, &bytes).unwrap();
    let mut outputs = session
        .run_with_device_bindings(&[], std::slice::from_mut(binding))
        .unwrap();
    let output = outputs
        .remove(0)
        .expect("unbound graph output must be returned");
    assert_eq!(output.shape, vec![count]);
    assert!(
        output.to_vec_f32().iter().all(|&got| got == value * 2.0),
        "current mutable input must be observed on every native cache HIT"
    );
    assert_eq!(
        binding.read_bytes_range(0, bytes.len()).unwrap(),
        bytes,
        "native output must not donate or overwrite the mutable caller input"
    );
}
fn contains(manager: &ProcessMemoryManager, identity: AllocationIdentity) -> bool {
    manager
        .snapshot()
        .unwrap()
        .allocations
        .iter()
        .any(|allocation| allocation.identity == identity)
}
fn released(
    manager: &ProcessMemoryManager,
    memory: &CpuBufferMemory,
    identity: AllocationIdentity,
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        memory.trim_idle(u64::MAX).unwrap();
        if !contains(manager, identity) {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "original allocation {identity:?} remains retained after native cache replacement/drop"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
pub(crate) fn prepared_resources(
    path: &std::ffi::OsStr,
    cpu: &dyn ExecutionProvider,
) -> Arc<ExecutionResources> {
    let factory = NativeArenaFactory::load(path).unwrap();
    let domain = cpu.resource_domain().unwrap().clone();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let scopes = [
        ResourceClass::Weights,
        ResourceClass::SessionWorkspace,
        ResourceClass::StepWorkspace,
    ]
    .into_iter()
    .map(|class| {
        factory
            .prepare_scope(&funding, class, nxrt_ep_api::CapacityRange::exact(8 << 20))
            .unwrap()
    })
    .collect();
    Arc::new(ExecutionResources::new(domain, scopes).unwrap())
}

fn check(compiled: bool) {
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE")
        .expect("supply a fresh trace path for this exact test process");
    if !compiled {
        assert_eq!(
            std::env::var("ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE").as_deref(),
            Ok("1")
        );
    }
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
    assert!(page > 0);
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(Books {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 64 << 20, 0)),
        requests: AtomicUsize::new(0),
    });
    let memory = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory.clone())
                .unwrap(),
        )
        .unwrap(),
    );
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
        .expect("select the resource-enabled owner consumer candidate");
    let resources = prepared_resources(&path, cpu.as_ref());
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "registered_input_fixture",
                "mlx",
                Default::default(),
                crate::plugin_interop::PluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph(), Arc::new(WeightStore::new()))
        .execution_provider(plugin)
        .execution_resources(resources)
        .build()
        .unwrap();
    let mut input = binding(cpu.clone(), &memory, page, true);
    let identity = input.borrowed_input_backing().unwrap().identity();
    for value in [1., 2., 3., 4.] {
        run(&mut session, &mut input, value);
    }
    assert_eq!(
        input.retained_input_owner().unwrap().owner_count(),
        2,
        "one native cold owner plus the caller, not one retain per token"
    );
    let requests = books.requests.load(Ordering::SeqCst);
    for value in 5..13 {
        run(&mut session, &mut input, value as f32);
        assert_eq!(input.retained_input_owner().unwrap().owner_count(), 2);
        assert_eq!(
            books.requests.load(Ordering::SeqCst),
            requests,
            "same-shape native HIT must not request quota again"
        );
    }
    // Same allocation, new exact geometry: rebuild the wrap and retrace as needed.
    input.set_logical_shape(vec![page / 4]).unwrap();
    for value in [17., 19., 23.] {
        run(&mut session, &mut input, value);
    }
    assert_eq!(input.retained_input_owner().unwrap().owner_count(), 2);
    drop(input);
    memory.trim_idle(u64::MAX).unwrap();
    assert!(
        contains(&manager, identity),
        "the real original allocation must outlive caller drop while native cache remains live"
    );
    // A known nxrt host with no registered input must evict the old owner and
    // must not convert this invocation-only input into a Mach-pinned cache.
    let mut plain = binding(cpu.clone(), &memory, page, false);
    let plain_identity = plain.managed_settlement_wait().unwrap().identity();
    for value in [29., 31., 37.] {
        run(&mut session, &mut plain, value);
    }
    released(&manager, &memory, identity);
    drop(plain);
    released(&manager, &memory, plain_identity);
    // Final caller still live: dropping Session/native cache first must preserve it.
    let mut final_input = binding(cpu.clone(), &memory, page, true);
    let final_identity = final_input.borrowed_input_backing().unwrap().identity();
    for value in [41., 43., 47.] {
        run(&mut session, &mut final_input, value);
    }
    drop(session);
    memory.trim_idle(u64::MAX).unwrap();
    assert!(contains(&manager, final_identity));
    assert_eq!(
        final_input.retained_input_owner().unwrap().owner_count(),
        1,
        "native Plan and cache must retire independently of the CPU owner"
    );
    drop(final_input);
    released(&manager, &memory, final_identity);
    drop(cpu);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let trace: serde_json::Value = serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let events = trace
        .as_array()
        .or_else(|| {
            trace
                .get("traceEvents")
                .and_then(serde_json::Value::as_array)
        })
        .unwrap();
    let modes: Vec<_> = events
        .iter()
        .filter(|e| e["cat"] == "ep.input_wrap")
        .map(|e| e["args"]["mode"].as_str().unwrap())
        .collect();
    // Each registered origin/layout imports on its first use. Only the
    // three unregistered invocations may take the scoped wrap path.
    let mut expected = ["reused"; 21];
    expected[0] = "created";
    expected[12] = "created";
    expected[15..18].fill("scoped");
    expected[18] = "created";
    assert_eq!(modes, expected);
    let path = if compiled { "general" } else { "eager" };
    assert!(
        events
            .iter()
            .any(|e| e["cat"] == "ep.path" && e["args"]["path"] == path),
        "must execute the actual requested MLX path, not CPU fallback"
    );
    if compiled {
        assert!(events.iter().any(|e| e["cat"] == "ep.path"
            && e["args"]["path"] == "general"
            && e["args"]["cache"] == "HIT"));
    }
}
#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH, fresh trace and actual Metal"]
fn mlx_compiled_session_registered_input_retains_original_funding_and_reads_mutations() {
    check(true);
}
#[test]
#[ignore = "requires resource-enabled NXRT_MLX_PLUGIN_PATH, forced eager, fresh trace and actual Metal"]
fn mlx_eager_session_registered_input_retains_original_funding_and_reads_mutations() {
    check(false);
}

#[test]
#[ignore = "requires an MLX plugin with nxrt_query_host_alias_v1 for ScatterElements, forced eager, fresh trace and Metal"]
fn mlx_fixed_scatter_copies_only_one_aliased_row() {
    use nxrt_ir::{Attribute, TensorData, WeightRef, static_shape};

    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 29);
    let data = g.create_named_value("data", DataType::Float32, static_shape([1, 2, 8, 4]));
    let index = g.create_named_value("slot", DataType::Int64, static_shape([]));
    let updates = g.create_named_value("updates", DataType::Float32, static_shape([1, 2, 1, 4]));
    let reshaped = g.create_value(DataType::Int64, static_shape([1, 1, 1, 1]));
    let expanded = g.create_value(DataType::Int64, static_shape([1, 2, 1, 4]));
    let out = g.create_named_value("present", DataType::Float32, static_shape([1, 2, 8, 4]));
    for id in [data, index, updates] {
        g.add_input(id);
    }
    g.add_output(out);
    let mut constant = |dims: &[i64]| {
        let v = g.create_value(DataType::Int64, static_shape([dims.len()]));
        g.set_initializer(
            v,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![dims.len()],
                dims.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ))),
        );
        v
    };
    let axes = constant(&[0, 1, 2, 3]);
    let shape = constant(&[1, 2, 1, 4]);
    g.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(index), Some(axes)],
        vec![reshaped],
    ));
    g.insert_node(Node::new(
        NodeId(1),
        "Expand",
        vec![Some(reshaped), Some(shape)],
        vec![expanded],
    ));
    let mut scatter = Node::new(
        NodeId(2),
        "ScatterElements",
        vec![Some(data), Some(expanded), Some(updates)],
        vec![out],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    g.insert_node(scatter);
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(Books {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 64 << 20, 0)),
        requests: AtomicUsize::new(0),
    });
    let memory = CpuBufferMemory::governed(&manager, books).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    );
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "mlx_scatter_fixture",
                "metal",
                Default::default(),
                crate::plugin_interop::PluginPlacement::Exclusive,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(g, Arc::new(WeightStore::new()))
        .execution_provider(plugin)
        .build()
        .unwrap();
    let partition = session
        .host_alias_writer("data", "present", "slot")
        .expect("fixture must execute through the compiled MLX partition");
    assert!(
        crate::plugin_interop::plugin_supports_host_alias(
            partition, "data", "present", "slot", 2, 1
        ),
        "this test needs an MLX plugin certifying a single ScatterElements row via nxrt_query_host_alias_v1. Use the linear TensorScatter test for a plugin without that contract"
    );
    assert!(!crate::plugin_interop::plugin_supports_host_alias(
        partition, "data", "present", "slot", 2, 2
    ));
    assert!(!crate::plugin_interop::plugin_supports_host_alias(
        partition, "data", "present", "other", 2, 1
    ));
    let dims = vec![1, 2, 8, 4];
    let mut expected: Vec<f32> = (0..64).map(|v| v as f32).collect();
    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let mut state = Tensor::from_f32(&dims, &expected).unwrap();
    let original_address = state.as_bytes().as_ptr();
    let run = |session: &mut crate::InferenceSession,
               slot: &Tensor,
               updates: &Tensor,
               state: &mut Tensor| {
        let mut binding = crate::ExternalTensorBinding::alias_host("data", "present", state);
        // SAFETY: the fixture uses owned Host tensors and synchronous MLX publication.
        unsafe {
            session.run_with_external_tensor_bindings(
                crate::RegionInputs::ScopedHost(&[
                    ("slot", slot.borrow_host().unwrap()),
                    ("updates", updates.borrow_host().unwrap()),
                ]),
                std::slice::from_mut(&mut binding),
            )
        }
        .map(|(outputs, _)| outputs)
    };
    let invalid_slot = Tensor::from_i64(&[], &[8]).unwrap();
    let updates = Tensor::from_f32(&[1, 2, 1, 4], &[99.0; 8]).unwrap();
    assert!(
        run(&mut session, &invalid_slot, &updates, &mut state).is_err(),
        "an out-of-range slot must fail before publishing a write"
    );
    assert_eq!(state.as_bytes(), bytes(&expected));
    assert_eq!(state.as_bytes().as_ptr(), original_address);

    let negative_slot = Tensor::from_i64(&[], &[-1]).unwrap();
    assert!(run(&mut session, &negative_slot, &updates, &mut state).is_err());
    assert_eq!(state.as_bytes(), bytes(&expected));
    for (row, value) in [(7_i64, 99_f32), (2, -10.0)] {
        let slot = Tensor::from_i64(&[], &[row]).unwrap();
        let updates = Tensor::from_f32(&[1, 2, 1, 4], &[value; 8]).unwrap();
        for head in 0..2 {
            let start = head * 32 + row.rem_euclid(8) as usize * 4;
            expected[start..start + 4].fill(value);
        }
        let result = run(&mut session, &slot, &updates, &mut state).unwrap();
        assert!(result[0].is_none());
        assert_eq!(state.as_bytes(), bytes(&expected));
        assert_eq!(state.as_bytes().as_ptr(), original_address);
    }
    let unbound = Tensor::from_f32(&dims, &expected).unwrap();
    let slot = Tensor::from_i64(&[], &[0]).unwrap();
    let updates = Tensor::from_f32(&[1, 2, 1, 4], &[2.0; 8]).unwrap();
    let result = session
        .run(&[("data", &unbound), ("slot", &slot), ("updates", &updates)])
        .unwrap();
    assert_eq!(unbound.as_bytes(), bytes(&expected));
    expected[..4].fill(2.0);
    expected[32..36].fill(2.0);
    assert_eq!(result[0].as_bytes(), bytes(&expected));

    // Use the same partition with a genuinely managed, page-aligned owner.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
    let state = Tensor::from_f32(&dims, &expected).unwrap();
    let mut registered = HostTensorAllocator::new(cpu)
        .unwrap()
        .prepare_retained_host_cache(state, page)
        .unwrap();
    assert!(registered.retained_host_owner().is_some());
    let slot = Tensor::from_i64(&[], &[5]).unwrap();
    let run_registered = |session: &mut crate::InferenceSession, state: &mut Tensor| {
        let mut alias = crate::ExternalTensorBinding::alias_host("data", "present", state);
        // SAFETY: writes are synchronous and confined to the certified row.
        // A failed Metal read join quarantines the registered original owner.
        unsafe {
            session.run_with_external_tensor_bindings(
                crate::RegionInputs::Tensors(&[("slot", &slot), ("updates", &updates)]),
                std::slice::from_mut(&mut alias),
            )
        }
        .map(|(outputs, _)| outputs)
    };
    let result = run_registered(&mut session, &mut registered).unwrap();
    assert!(result[0].is_none());
    expected[20..24].fill(2.);
    expected[52..56].fill(2.);
    assert_eq!(registered.try_as_host_bytes().unwrap(), bytes(&expected));
    if std::env::var_os("NXRT_MLX_TEST_ALIAS_FAILED_JOIN").is_some() {
        let probe = CompletionProbe::install(
            std::path::Path::new(&std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap()),
            3,
        );
        let failed_publication = run_registered(&mut session, &mut registered);
        // The failed join can return before the MLX worker encodes the
        // queued read. Observe encoding while the event still blocks it.
        use std::time::{Duration, Instant};
        let deadline = Instant::now() + Duration::from_secs(5);
        while !probe.encoded() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        let was_in_flight = probe.encoded() && probe.value().is_none();
        let rejected_write = registered
            .unique_host_bytes_mut()
            .err()
            .map(SessionError::from);
        let rejected_read = registered.try_as_host_bytes().err().map(SessionError::from);
        let rejected_retry = run_registered(&mut session, &mut registered).err();
        probe.open();
        assert!(
            was_in_flight,
            "probe must block a real GPU read of the alias. Compute returned {failed_publication:?}"
        );
        assert!(
            failed_publication
                .unwrap_err()
                .to_string()
                .contains("injected completion join failure")
        );
        for error in [rejected_write, rejected_read, rejected_retry] {
            let error = error.unwrap();
            assert!(error.to_string().contains("quarantined"), "{error}");
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while probe.value().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(probe.value(), Some(expected[0]));
    }
    drop(session);
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    // No past array is imported, cloned, or submitted to MLX for the three
    // write-only loans. The independent result must still run the full graph.
    let writes: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.write_only_scatter")
        .map(|e| e["args"]["bytes"].as_u64().unwrap())
        .collect();
    assert_eq!(writes, [32, 32, 32]);
    assert!(!events.iter().any(|e| e["name"] == "mlx.host_alias_copy_in"));
    assert_eq!(events.iter().filter(|e| e["cat"] == "ep.path").count(), 1);
    let copies: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.copyout_bytes")
        .map(|e| (e["args"]["delta"].as_u64(), e["args"]["full"].as_u64()))
        .collect();
    assert_eq!(
        copies,
        [
            (Some(32), None),
            (Some(32), None),
            (None, Some(256)),
            (Some(32), None)
        ]
    );
}

#[test]
#[ignore = "requires the Native MLX plugin and a fresh Metal trace"]
fn mlx_retained_kv_tail_uses_exact_compiled_rows() {
    use crate::plugin_interop::{NativePluginSpec, PluginPlacement};
    use nxrt_ir::{Attribute, static_shape};
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(Books {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 64 << 20, 0)),
        requests: AtomicUsize::new(0),
    });
    let memory = CpuBufferMemory::governed(&manager, books).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory)
                .unwrap(),
        )
        .unwrap(),
    );

    let allocator = HostTensorAllocator::new(cpu.clone()).unwrap();
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
    let shape = [1, 2, 5, 3];
    let dtype = DataType::Float16;
    let original: Vec<_> = (0..30u16)
        .flat_map(|i| (0x3800 + i).to_le_bytes())
        .collect();
    let make = || Tensor::from_raw(dtype, shape.to_vec(), &original).unwrap();
    let history = allocator.prepare_retained_host_cache(make(), page).unwrap();
    let address = history.as_bytes().as_ptr();
    let sessions = |graph: Graph, mixed: bool| {
        let reference = crate::InferenceSession::from_graph(graph.clone()).unwrap();
        let placement = if mixed {
            PluginPlacement::AllowCpuFallback
        } else {
            PluginPlacement::Exclusive
        };
        let plugin = crate::PluginExecutionProvider::new(
            NativePluginSpec::host(
                path.clone().into(),
                None,
                "mlx",
                "metal",
                Default::default(),
                placement,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap();
        let session = crate::InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(Arc::new(plugin))
            .build()
            .unwrap();
        let plan = session.heterogeneous_plan().expect("compiled Host plan");
        assert_eq!(
            plan.partitions
                .iter()
                .any(|part| part.ep != plan.partitions[0].ep),
            mixed
        );
        assert!(
            plan.transfers.is_empty(),
            "Host boundaries should be borrowed"
        );
        (reference, session)
    };
    let mut writes = Vec::new();
    for (gather, mixed, rows) in [
        (true, false, 1),
        (true, true, 2),
        (false, false, 2),
        (false, true, 1),
    ] {
        let mut graph = scatter_positions_graph(gather, true, dtype, rows);
        let patch_shape = [1, 2, rows, 3];
        let (name, patch_type) = if mixed {
            // Force a CPU producer before this MLX region. Its output is
            // a regular resident binding beside the retained history loan.
            let [past, patch, slot] = *graph.inputs() else {
                unreachable!()
            };
            let raw =
                graph.create_named_value("raw", DataType::Float8E4M3FN, static_shape(patch_shape));
            graph.set_inputs(vec![past, raw, slot]);
            let mut cast = Node::new(NodeId(8), "Cast", vec![Some(raw)], vec![patch]);
            cast.attributes
                .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
            graph.insert_node(cast);
            ("raw", DataType::Float8E4M3FN)
        } else {
            ("patch", dtype)
        };
        let (mut reference, mut session) = sessions(graph, mixed);
        let writer = session
            .host_alias_writer("history", "next", "positions")
            .unwrap();
        let query = |slot| {
            crate::plugin_interop::plugin_host_retained_kv_tail_rows(
                writer, "history", "next", slot,
            )
        };
        assert_eq!(query(name), None);
        assert_eq!(query("positions"), Some(rows as u32));
        let mut output = session
            .allocate_retained_kv_tail("history", "next", "positions", dtype, shape, rows)
            .unwrap();
        let n = rows * 12;
        assert_eq!(output.physical_shape(), patch_shape);
        let mut expected = vec![0xa5; n];
        output.write_bytes(0, &expected).unwrap();
        let feed = session
            .allocate_device_binding(
                name,
                None::<String>,
                patch_type,
                patch_shape.to_vec(),
                patch_shape.to_vec(),
            )
            .unwrap();
        let mut bindings = [output, feed];
        // Keep the original Host-feed case, then put the compact destination
        // on either side of another binding. In mixed plans they belong to
        // different regions, so the local index can differ from the caller's.
        let mut lane = session.execution_lane();
        for (base, valid, output_slot) in [
            (0, true, 0),
            (5, false, 1),
            (5 - rows, true, 1),
            (1, true, 0),
        ] {
            let mut positions: Vec<_> = (base..base + rows).map(|p| p as i64).collect();
            if !valid && rows == 2 {
                positions = vec![1, 3];
            }
            let slot = Tensor::from_i64(&[1, rows], &positions).unwrap();
            let patch_bytes: Vec<_> = (0..rows * 6)
                .flat_map(|i| {
                    let v = (base * 6 + i) as u8;
                    if mixed {
                        vec![0x30 + v]
                    } else {
                        (0x4000 + u16::from(v)).to_le_bytes().to_vec()
                    }
                })
                .collect();
            let patch = Tensor::from_raw(patch_type, patch_shape.to_vec(), &patch_bytes).unwrap();
            if bindings[output_slot].output_name().is_none() {
                bindings.swap(0, 1);
            }
            bindings[1 - output_slot]
                .write_bytes(0, patch.as_bytes())
                .unwrap();
            let invoke = |lane: &mut crate::SessionExecutionLane<'_>,
                          history: &Tensor,
                          bindings: &mut [DeviceIoBinding],
                          pairs: &[(&str, &str)]| {
                let feeds = [
                    ("history", history.borrow_host().unwrap()),
                    ("positions", slot.borrow_host().unwrap()),
                    (name, patch.borrow_host().unwrap()),
                ];
                let host_patch = base == 0;
                lane.run_host_inputs_with_retained_kv_tails(
                    if host_patch { &feeds } else { &feeds[..2] },
                    if host_patch {
                        &mut bindings[..1]
                    } else {
                        bindings
                    },
                    pairs,
                    "positions",
                )
            };
            let pair = ("history", "next");
            if base == 0 {
                let error = invoke(&mut lane, &make(), &mut bindings, &[pair]).unwrap_err();
                assert!(error.to_string().contains("live original"), "{error}");
                assert_eq!(
                    bindings[output_slot].read_bytes_range(0, n).unwrap(),
                    expected
                );
            }
            if output_slot == 1 && valid {
                let error = invoke(&mut lane, &history, &mut bindings, &[pair, pair]).unwrap_err();
                assert!(error.to_string().contains("requested twice"), "{error}");
                assert_eq!(
                    bindings[output_slot].read_bytes_range(0, n).unwrap(),
                    expected
                );
            }
            let result = invoke(&mut lane, &history, &mut bindings, &[pair]);
            if valid {
                assert!(result.unwrap()[0].is_none());
                let full = reference
                    .run(&[("history", &history), ("positions", &slot), (name, &patch)])
                    .unwrap();
                expected = full[0]
                    .as_bytes()
                    .chunks_exact(5 * 6)
                    .flat_map(|head| head[base * 6..(base + rows) * 6].iter().copied())
                    .collect();
                writes.push(n as u64);
                // Querying the capability must leave ordinary full outputs intact.
                let ordinary = lane
                    .run(&[("history", &history), ("positions", &slot), (name, &patch)])
                    .unwrap();
                assert_eq!(ordinary[0].as_bytes(), full[0].as_bytes());
            } else {
                let error = result.unwrap_err().to_string();
                assert!(
                    error.contains(if rows == 2 {
                        "contiguous positions"
                    } else {
                        "outside the certified interval"
                    }),
                    "{error}"
                );
            }
            assert_eq!(
                bindings[output_slot].read_bytes_range(0, n).unwrap(),
                expected
            );
            assert_eq!(history.as_bytes().as_ptr(), address);
            assert_eq!(history.as_bytes(), original);
        }
    }
    let mut expected_copies = vec![60; writes.len()];
    let (mut reference, mut session) = sessions(paired_scatter_graph(shape, dtype), true);
    let pairs = [("history", "next"), ("history_v", "next_v")];
    let [k, v] = pairs.map(|(input, output)| {
        session
            .allocate_retained_kv_tail(input, output, "positions", dtype, shape, 2)
            .unwrap()
    });
    // Logits are consumed by another region, so only bind the terminal outputs.
    let mut bindings = [v, k];
    let history_v = allocator.prepare_retained_host_cache(make(), page).unwrap();
    let patch = Tensor::from_raw(
        dtype,
        vec![1, 2, 2, 3],
        &(0x4000u16..0x400c)
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let raw = Tensor::from_raw(
        DataType::Float8E4M3FN,
        vec![1, 2, 2, 2],
        &[0x38, 0x40, 0x40, 0x38, 0x38, 0x38, 0x40, 0x40],
    )
    .unwrap();
    for (base, k_index) in [(1usize, 1), (3, 0)] {
        let projection = Tensor::from_f32(&[2, 3], &[base as f32, 2., 3., 4., 5., 6.]).unwrap();
        let slot = Tensor::from_i64(&[1, 2], &[base as i64, base as i64 + 1]).unwrap();
        let feeds = [
            ("history", &history),
            ("history_v", &history_v),
            ("positions", &slot),
            ("patch", &patch),
            ("raw", &raw),
            ("projection", &projection),
        ];
        let full = reference.run(&feeds).unwrap();
        let inputs = feeds.map(|(name, t)| (name, t.borrow_host().unwrap()));
        // A bad second declaration must fail before either writer runs.
        for binding in &mut bindings {
            binding.write_bytes(0, &[0xa5; 24]).unwrap();
        }
        let err = session
            .run_host_inputs_with_retained_kv_tails(
                &inputs,
                &mut bindings,
                &[pairs[0], ("history", "next_v")],
                "positions",
            )
            .unwrap_err();
        assert!(err.to_string().contains("next_v"), "{err}");
        for binding in &mut bindings {
            assert_eq!(binding.read_bytes_range(0, 24).unwrap(), [0xa5; 24]);
        }
        let outputs = session
            .run_host_inputs_with_retained_kv_tails(&inputs, &mut bindings, &pairs, "positions")
            .unwrap();
        assert!(outputs[0].is_none() && outputs[2].is_none());
        assert_eq!(outputs[1].as_ref().unwrap().as_bytes(), full[1].as_bytes());
        for (port, idx) in [(k_index, 0), (1 - k_index, 2)] {
            let expected: Vec<_> = full[idx]
                .as_bytes()
                .chunks_exact(30)
                .flat_map(|head| head[base * 6..base * 6 + 12].iter().copied())
                .collect();
            assert_eq!(bindings[port].read_bytes_range(0, 24).unwrap(), expected);
        }
        assert_eq!(history.as_bytes(), original);
        assert_eq!(history_v.as_bytes(), original);
        bindings.swap(0, 1);
        writes.extend([24, 24]);
        expected_copies.push(48);
    }
    drop(session);
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let actual: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.retained_kv_tail")
        .map(|e| e["args"]["bytes"].as_u64().unwrap())
        .collect();
    assert_eq!(actual, writes);
    // Only the ordinary calls and projections evaluate MLX.
    let full: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.copyout_bytes")
        .filter_map(|e| e["args"]["full"].as_u64())
        .collect();
    assert_eq!(full, expected_copies);
    assert_eq!(
        events.iter().filter(|e| e["name"] == "mlx.eval").count(),
        expected_copies.len()
    );
}

fn paired_scatter_graph(shape: [usize; 4], dtype: DataType) -> Graph {
    // Two terminal TensorScatter writers share positions and have independent histories.
    // The projected values are both an ordinary output and the source
    // of V updates. FP8 casts keep the MLX projection between CPU regions.
    use nxrt_ir::{Attribute, static_shape};
    let mut graph = scatter_positions_graph(true, true, dtype, 2);
    let positions = graph.inputs()[2];
    let history_v = graph.create_named_value("history_v", dtype, static_shape(shape));
    let patch_v = graph.create_named_value("patch_v", dtype, static_shape([1, 2, 2, 3]));
    let next_v = graph.create_named_value("next_v", dtype, static_shape(shape));
    graph.add_input(history_v);

    let index = graph.create_value(DataType::Int64, static_shape([]));
    graph.set_initializer(
        index,
        nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Int64,
            vec![],
            0i64.to_le_bytes().to_vec(),
        ))),
    );
    let start = graph.create_value(DataType::Int64, static_shape([1]));
    let mut gather = Node::new(
        NodeId(3),
        "Gather",
        vec![Some(positions), Some(index)],
        vec![start],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(gather);
    let mut scatter = Node::new(
        NodeId(4),
        "TensorScatter",
        vec![Some(history_v), Some(patch_v), Some(start)],
        vec![next_v],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(scatter);
    let raw = graph.create_named_value("raw", DataType::Float8E4M3FN, static_shape([1, 2, 2, 2]));
    let projection =
        graph.create_named_value("projection", DataType::Float32, static_shape([2, 3]));
    graph.add_input(raw);
    graph.add_input(projection);
    let x = graph.create_value(DataType::Float32, static_shape([1, 2, 2, 2]));
    let logits = graph.create_named_value("logits", DataType::Float32, static_shape([1, 2, 2, 3]));
    let narrow = graph.create_value(DataType::Float8E4M3FN, static_shape([1, 2, 2, 3]));
    for (id, src, dst, to) in [
        (5, raw, x, DataType::Float32),
        (7, logits, narrow, DataType::Float8E4M3FN),
        (8, narrow, patch_v, dtype),
    ] {
        let mut cast = Node::new(NodeId(id), "Cast", vec![Some(src)], vec![dst]);
        cast.attributes
            .insert("to".into(), Attribute::Int(i64::from(to.to_onnx())));
        graph.insert_node(cast);
    }
    graph.insert_node(Node::new(
        NodeId(6),
        "MatMul",
        vec![Some(x), Some(projection)],
        vec![logits],
    ));
    graph.add_output(logits);
    graph.add_output(next_v);
    graph
}

fn scatter_positions_graph(gather: bool, eligible: bool, dtype: DataType, count: usize) -> Graph {
    use nxrt_ir::{Attribute, TensorData, WeightRef, static_shape};
    let shape = [1, 2, 5, 3];
    let rows = [1, 2, count, 3];
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let data = graph.create_named_value("history", dtype, static_shape(shape));
    let patch = graph.create_named_value("patch", dtype, static_shape(rows));
    let slot = graph.create_named_value("positions", DataType::Int64, static_shape([1, count]));
    let out = graph.create_named_value("next", dtype, static_shape(shape));
    graph.set_inputs(vec![data, patch, slot]);
    graph.add_output(out);
    let literal = |g: &mut Graph, shape: Vec<usize>, values: &[i64]| {
        let v = g.create_value(DataType::Int64, static_shape(shape.iter().copied()));
        g.set_initializer(
            v,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                shape,
                values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ))),
        );
        v
    };
    let mut scatter = if gather {
        let index = literal(&mut graph, vec![], &[i64::from(!eligible)]);
        let start = graph.create_value(DataType::Int64, static_shape([1]));
        let mut node = Node::new(
            NodeId(0),
            "Gather",
            vec![Some(slot), Some(index)],
            vec![start],
        );
        node.attributes.insert("axis".into(), Attribute::Int(1));
        graph.insert_node(node);
        Node::new(
            NodeId(1),
            "TensorScatter",
            vec![Some(data), Some(patch), Some(start)],
            vec![out],
        )
    } else {
        let axes = literal(&mut graph, vec![2], &[1, 3]);
        let target = literal(&mut graph, vec![4], &[1, 2, count as i64, 3]);
        let lifted = graph.create_value(DataType::Int64, static_shape([1, 1, count, 1]));
        let expanded = graph.create_value(DataType::Int64, static_shape(rows));
        graph.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(slot), Some(axes)],
            vec![lifted],
        ));
        graph.insert_node(Node::new(
            NodeId(1),
            "Expand",
            vec![Some(lifted), Some(target)],
            vec![expanded],
        ));
        let mut node = Node::new(
            NodeId(2),
            "ScatterElements",
            vec![Some(data), Some(expanded), Some(patch)],
            vec![out],
        );
        if !eligible {
            node.attributes
                .insert("reduction".into(), Attribute::String("add".into()));
        }
        node
    };
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(scatter);

    graph
}

#[test]
#[ignore = "requires Native MLX plugin on Metal"]
fn mlx_scatter_positions_require_the_exact_compiled_writer() {
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let shape = [1, 2, 5, 3];
    let rows = [1, 2, 2, 3];
    // Each negative control has identical data ports but a different
    // index expression or reduction. Neither may borrow the write proof.
    for (gather, eligible) in [(true, true), (true, false), (false, true), (false, false)] {
        let graph = scatter_positions_graph(gather, eligible, DataType::Float32, 2);
        let mut reference = crate::InferenceSession::from_graph(graph.clone()).unwrap();
        let plugin = crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.clone().into(),
                None,
                "mlx_rows",
                "metal",
                Default::default(),
                crate::plugin_interop::PluginPlacement::Exclusive,
            )
            .unwrap(),
            Arc::new(CpuExecutionProvider::new().unwrap()),
        )
        .unwrap();
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(Arc::new(plugin))
            .build()
            .unwrap();
        let region = session
            .host_alias_writer("history", "next", "positions")
            .expect("the compiled MLX partition must own the history output");
        assert_eq!(
            crate::plugin_interop::plugin_supports_host_alias(
                region,
                "history",
                "next",
                "positions",
                2,
                2
            ),
            eligible,
            "gather={gather}"
        );
        assert_eq!(
            crate::plugin_interop::plugin_host_retained_kv_tail_rows(
                region,
                "history",
                "next",
                "positions",
            ),
            None,
            "the retained contract requires FP16"
        );
        if !eligible {
            continue;
        }
        let mut state = Tensor::from_f32(&shape, &[9.; 30]).unwrap();
        let patch =
            Tensor::from_f32(&rows, &std::array::from_fn::<_, 12, _>(|i| i as f32)).unwrap();
        let mut run = |state: &mut Tensor, indices: &[i64]| {
            let slots = Tensor::from_i64(&[1, 2], indices).unwrap();
            let mut alias = crate::ExternalTensorBinding::alias_host("history", "next", state);
            // SAFETY: checked the compiled declaration above. Inputs are
            // disjoint and the only writable store is exclusively borrowed.
            unsafe {
                session.run_with_external_tensor_bindings(
                    crate::RegionInputs::Tensors(&[("positions", &slots), ("patch", &patch)]),
                    std::slice::from_mut(&mut alias),
                )
            }
        };
        if !gather {
            let error = run(&mut state, &[1, 3]).unwrap_err();
            assert!(
                error.to_string().contains("contiguous positions"),
                "{error}"
            );
        }
        assert!(run(&mut state, &[4, 5]).is_err());
        assert_eq!(state.to_vec_f32(), [9.; 30]);
        for start in [3, 0] {
            let indices = [start, start + 1];
            let slots = Tensor::from_i64(&[1, 2], &indices).unwrap();
            let expected = reference
                .run(&[
                    ("history", &state),
                    ("positions", &slots),
                    ("patch", &patch),
                ])
                .unwrap();
            assert!(run(&mut state, &indices).unwrap().0[0].is_none());
            assert_eq!(state.as_bytes(), expected[0].as_bytes());
        }
    }
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, forced eager, fresh trace and actual Metal"]
fn mlx_linear_tensor_scatter_publishes_only_the_aliased_interval() {
    use nxrt_ir::{Attribute, static_shape};

    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let data = graph.create_named_value("data", DataType::Float32, static_shape([1, 2, 8, 4]));
    let updates =
        graph.create_named_value("updates", DataType::Float32, static_shape([1, 2, 2, 4]));
    let start = graph.create_named_value("start", DataType::Int64, static_shape([1]));
    let present =
        graph.create_named_value("present", DataType::Float32, static_shape([1, 2, 8, 4]));
    for input in [data, updates, start] {
        graph.add_input(input);
    }
    graph.add_output(present);
    let mut scatter = Node::new(
        NodeId(0),
        "TensorScatter",
        vec![Some(data), Some(updates), Some(start)],
        vec![present],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(scatter);

    let cpu = Arc::new(CpuExecutionProvider::new().unwrap());
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "mlx_tensor_scatter_fixture",
                "metal",
                Default::default(),
                crate::plugin_interop::PluginPlacement::Exclusive,
            )
            .unwrap(),
            cpu,
        )
        .unwrap(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .execution_provider(plugin)
        .build()
        .unwrap();
    let partition = session
        .host_alias_writer("data", "present", "start")
        .expect("the compiled MLX partition must own the scatter output");
    for (data, out, axis, rows, expected) in [
        ("data", "present", 2, 2, true),
        ("updates", "present", 2, 2, false),
        ("data", "other", 2, 2, false),
        ("data", "present", 1, 2, false),
        ("data", "present", 2, 1, false),
        ("data", "present", 2, 0, false),
    ] {
        assert_eq!(
            crate::plugin_interop::plugin_supports_host_alias(
                partition, data, out, "start", axis, rows
            ),
            expected
        );
    }
    let shape = [1, 2, 8, 4];
    let mut expected: Vec<f32> = (0..64).map(|v| v as f32).collect();
    let mut state = Tensor::from_f32(&shape, &expected).unwrap();
    let updates = Tensor::from_f32(&[1, 2, 2, 4], &[100.0; 16]).unwrap();
    let run = |session: &mut crate::InferenceSession, state: &mut Tensor, start| {
        let start = Tensor::from_i64(&[1], &[start]).unwrap();
        let mut binding = crate::ExternalTensorBinding::alias_host("data", "present", state);
        // SAFETY: the state is an exclusive Host allocation, lent to one
        // synchronous execution, and TensorScatter permits an aliased output.
        unsafe {
            session.run_with_external_tensor_bindings(
                crate::RegionInputs::ScopedHost(&[
                    ("updates", updates.borrow_host().unwrap()),
                    ("start", start.borrow_host().unwrap()),
                ]),
                std::slice::from_mut(&mut binding),
            )
        }
    };
    for start in [7, i64::MIN, i64::MAX, -1] {
        assert!(run(&mut session, &mut state, start).is_err());
    }
    assert_eq!(
        state.as_bytes(),
        Tensor::from_f32(&shape, &expected).unwrap().as_bytes()
    );
    assert!(run(&mut session, &mut state, 3).unwrap().0[0].is_none());
    expected[12..20].fill(100.0);
    expected[44..52].fill(100.0);
    assert_eq!(
        state.as_bytes(),
        Tensor::from_f32(&shape, &expected).unwrap().as_bytes()
    );
    drop(session);

    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let output_copies: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.copyout_bytes")
        .map(|e| e["args"]["delta"].as_u64())
        .collect();
    assert_eq!(output_copies, [Some(64)]);
    assert!(
        events
            .iter()
            .any(|e| e["name"] == "mlx.write_only_scatter" && e["args"]["bytes"] == 64)
    );
}

/// Explicit feature-built fixture API. Ordinary production plugins omit these
/// symbols. Keeping this loader alive also keeps every probe callback resident.
struct CompletionProbe {
    image: usize,
    raw: usize,
    encoded: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
    output_donatable: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
    donation_reused: unsafe extern "C" fn(*const std::ffi::c_void) -> i32,
    open: unsafe extern "C" fn(*const std::ffi::c_void),
    result: unsafe extern "C" fn(*const std::ffi::c_void, *mut f32) -> i32,
    release: unsafe extern "C" fn(*const std::ffi::c_void),
}
impl CompletionProbe {
    fn install(path: &std::path::Path, mode: u32) -> Self {
        use std::os::unix::ffi::OsStrExt;
        let path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: fixture symbols have the exact signatures below. The image
        // and unique owned probe handle remain live through worker completion.
        unsafe {
            let image = libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            assert!(
                !image.is_null(),
                "load the explicit completion-test-probe plugin"
            );
            macro_rules! symbol {
                ($name:literal, $ty:ty) => {{
                    let pointer = libc::dlsym(image, $name.as_ptr().cast());
                    assert!(!pointer.is_null(), "plugin omits test-only probe symbol");
                    std::mem::transmute::<*mut std::ffi::c_void, $ty>(pointer)
                }};
            }
            let storage_contract = symbol!(
                b"nxrt_mlx_completion_probe_storage_contract\0",
                unsafe extern "C" fn(*mut std::ffi::c_char, usize) -> i32
            );
            let mut error = [0 as std::ffi::c_char; 1024];
            let status = storage_contract(error.as_mut_ptr(), error.len());
            assert_eq!(
                status,
                0,
                "physical storage alias/epoch/move contract: {}",
                std::ffi::CStr::from_ptr(error.as_ptr()).to_string_lossy()
            );
            let install = symbol!(
                b"nxrt_mlx_completion_probe_install\0",
                unsafe extern "C" fn(u32, *mut *const std::ffi::c_void) -> i32
            );
            let mut raw = std::ptr::null();
            assert_eq!(install(mode, &mut raw), 0, "install Metal completion probe");
            assert!(!raw.is_null());
            Self {
                image: image as usize,
                raw: raw as usize,
                encoded: symbol!(
                    b"nxrt_mlx_completion_probe_encoded\0",
                    unsafe extern "C" fn(*const std::ffi::c_void) -> i32
                ),
                output_donatable: symbol!(
                    b"nxrt_mlx_completion_probe_output_donatable\0",
                    unsafe extern "C" fn(*const std::ffi::c_void) -> i32
                ),
                donation_reused: symbol!(
                    b"nxrt_mlx_completion_probe_donation_reused\0",
                    unsafe extern "C" fn(*const std::ffi::c_void) -> i32
                ),
                open: symbol!(
                    b"nxrt_mlx_completion_probe_open\0",
                    unsafe extern "C" fn(*const std::ffi::c_void)
                ),
                result: symbol!(
                    b"nxrt_mlx_completion_probe_result\0",
                    unsafe extern "C" fn(*const std::ffi::c_void, *mut f32) -> i32
                ),
                release: symbol!(
                    b"nxrt_mlx_completion_probe_release\0",
                    unsafe extern "C" fn(*const std::ffi::c_void)
                ),
            }
        }
    }
    fn encoded(&self) -> bool {
        // SAFETY: this fixture retains its unique live native control.
        unsafe { (self.encoded)(self.raw as *const _) != 0 }
    }
    fn output_donatable(&self) -> Option<bool> {
        // SAFETY: fixture control remains live, and its query reads an atomic.
        match unsafe { (self.output_donatable)(self.raw as *const _) } {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn donation_reused(&self) -> Option<bool> {
        // SAFETY: fixture control remains live and the query reads an atomic.
        match unsafe { (self.donation_reused)(self.raw as *const _) } {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn open(&self) {
        // SAFETY: shared-event signaling is explicitly safe from the controller.
        unsafe { (self.open)(self.raw as *const _) };
    }
    fn value(&self) -> Option<f32> {
        let mut value = 0.;
        // SAFETY: native control and output remain live for the call.
        (unsafe { (self.result)(self.raw as *const _, &mut value) } != 0).then_some(value)
    }
}
impl Drop for CompletionProbe {
    fn drop(&mut self) {
        // Always unblock GPU work, including assertion/timeout unwinding.
        self.open();
        // SAFETY: this is the one release of this owned fixture handle. Normal
        // test flow joins the run worker before releasing code or control.
        unsafe {
            (self.release)(self.raw as *const _);
            libc::dlclose(self.image as *mut _);
        }
    }
}
fn completion_gate(mode: u32, scoped: bool) {
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };
    let path = std::path::PathBuf::from(
        std::env::var_os("NXRT_MLX_PLUGIN_PATH")
            .expect("select the explicit completion-test-probe plugin"),
    );
    let worker_path = path.clone();
    let (ready_tx, ready_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let (returned_tx, returned_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(Books {
            inner: LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                64 << 20,
                0,
            )),
            requests: AtomicUsize::new(0),
        });
        let memory = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let cpu = Arc::new(
            CpuExecutionProvider::initialized_with_resources(
                CpuMemoryResources::default()
                    .with_buffer_memory(memory.clone())
                    .unwrap(),
            )
            .unwrap(),
        );
        let plugin = Arc::new(
            crate::PluginExecutionProvider::new(
                crate::plugin_interop::NativePluginSpec::host(
                    worker_path.clone(),
                    None,
                    "completion_gate_fixture",
                    "mlx",
                    Default::default(),
                    crate::plugin_interop::PluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                cpu.clone(),
            )
            .unwrap(),
        );
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph(), Arc::new(WeightStore::new()))
            .execution_provider(plugin);
        if scoped {
            let factory = NativeArenaFactory::load(&worker_path).unwrap();
            let domain = cpu.resource_domain().unwrap().clone();
            let funding = domain.funding(DeviceKey::HOST).unwrap();
            let scopes = [
                ResourceClass::Weights,
                ResourceClass::SessionWorkspace,
                ResourceClass::StepWorkspace,
            ]
            .into_iter()
            .map(|class| {
                factory
                    .prepare_scope(&funding, class, nxrt_ep_api::CapacityRange::exact(8 << 20))
                    .unwrap()
            })
            .collect();
            builder = builder
                .execution_resources(Arc::new(ExecutionResources::new(domain, scopes).unwrap()));
        }
        let mut session = builder.build().unwrap();
        let mut input = binding(cpu.clone(), &memory, page, true);
        run(&mut session, &mut input, 7.);
        let identity = input.borrowed_input_backing().unwrap().identity();
        ready_tx
            .send((
                manager.clone(),
                memory.clone(),
                books.clone(),
                identity,
                page * 2,
                input.retained_input_owner().unwrap().owner_count_probe(),
            ))
            .unwrap_or_else(|_| panic!("completion controller closed before the worker was ready"));
        go_rx.recv().unwrap();
        let failure = session
            .run_with_device_bindings(&[], std::slice::from_mut(&mut input))
            .expect_err("probe must fail the actual native Compute")
            .to_string();
        returned_tx.send(()).unwrap();
        let mut refusals = Vec::new();
        if mode == 3 {
            refusals.push(input.write_bytes(0, &[0]).unwrap_err().to_string());
            refusals.push(
                session
                    .run_with_device_bindings(&[], std::slice::from_mut(&mut input))
                    .expect_err("poisoned binding must refuse the next dispatch")
                    .to_string(),
            );
            // A fresh valid original allocation must not revive the failed Plan.
            let mut replacement = binding(cpu.clone(), &memory, page, true);
            refusals.push(
                session
                    .run_with_device_bindings(&[], std::slice::from_mut(&mut replacement))
                    .expect_err("failed compiled state must reject replacement inputs")
                    .to_string(),
            );
            drop(replacement);
        }
        drop(input);
        drop(session);
        drop(cpu);
        memory.trim_idle(u64::MAX).unwrap();
        // Send only after both caller and native cache were dropped: the blocked
        // GPU read must retain the actual original owner independently.
        done_tx.send((failure, refusals)).unwrap();
    });
    let (manager, memory, books, identity, bytes, original_owner) =
        ready_rx.recv_timeout(Duration::from_secs(30)).unwrap();
    let probe = CompletionProbe::install(&path, mode);
    go_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !probe.encoded() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    let encoded = probe.encoded();
    // Observe Compute itself, before any caller/session destructor could add a
    // second synchronization and conceal a missing production error barrier.
    let returned_early = returned_rx.recv_timeout(Duration::from_millis(150)).is_ok();
    let early = if mode == 3 {
        done_rx.recv_timeout(Duration::from_secs(1)).ok()
    } else {
        done_rx.try_recv().ok()
    };
    let output_donatable = probe.output_donatable();
    let donation_reused = probe.donation_reused();
    let original_owner_count = original_owner();
    let before = manager.snapshot().unwrap();
    let original_charge = before
        .allocations
        .iter()
        .find(|a| a.identity == identity)
        .map(|a| a.charged_bytes);
    // Cleanup before assertions: even a broken barrier must not hang the host.
    probe.open();
    let done = early
        .clone()
        .or_else(|| done_rx.recv_timeout(Duration::from_secs(10)).ok());
    let joined = worker.join();
    let deadline = Instant::now() + Duration::from_secs(5);
    while probe.value().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    let read_value = probe.value();
    let deadline = Instant::now() + Duration::from_secs(5);
    while original_owner() != 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    let final_owner_count = original_owner();
    drop(probe);
    assert!(
        encoded,
        "actual Metal primitive did not encode its blocked original-input read"
    );
    assert_eq!(
        original_charge,
        Some(bytes as u64),
        "GPU work must retain the exact original funded allocation"
    );
    assert!(
        joined.is_ok(),
        "native Run worker failed outside the expected error boundary"
    );
    let (failure, refusals) =
        done.expect("Compute did not return after the controller opened its gate");
    assert_eq!(
        read_value,
        Some(if mode == 5 { -7. } else { 7. }),
        "GPU must produce the final observation from the actual original input"
    );
    if !matches!(mode, 4 | 6) {
        assert_eq!(
            output_donatable,
            Some(true),
            "completion retention must preserve ordinary output donation while GPU work is pending"
        );
    }
    if mode == 5 {
        assert_eq!(
            donation_reused,
            Some(true),
            "the actual next negative primitive must reuse the first output buffer while GPU work is pending"
        );
    }
    if mode == 3 {
        assert!(
            returned_early,
            "injected failed join must return so the host can quarantine"
        );
        assert!(
            early.is_some(),
            "caller and native cache must retire while the GPU read remains blocked"
        );
        assert!(
            original_owner_count > 0,
            "native completion must retain the original owner object, not merely rely on manager quarantine"
        );
        assert_eq!(
            final_owner_count, 0,
            "actual completion must retire the last native original-owner reference"
        );
        assert!(failure.contains("join failure"), "{failure}");
        assert!(
            refusals.iter().all(|error| error.contains("quarantined")),
            "{refusals:?}"
        );
        memory.trim_idle(u64::MAX).unwrap();
        assert!(
            contains(&manager, identity),
            "failed completion must never refund its original grant"
        );
        assert!(books.used(Tier::Host) >= bytes as u64);
    } else {
        assert!(
            !returned_early,
            "Compute returned before the actual GPU input read completed"
        );
        let expected = if mode == 2 {
            "panic"
        } else if mode == 4 {
            "primitive error"
        } else if mode == 6 {
            "completion error after explicit Metal commit"
        } else {
            "completion error"
        };
        assert!(failure.contains(expected), "{failure}");
        released(&manager, &memory, identity);
        memory.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}
macro_rules! completion_gate_test {
    ($name:ident, $mode:expr, $scoped:expr) => {
        #[test]
        #[ignore = "requires the explicit completion-test-probe plugin and actual Metal; run each in a fresh process"]
        fn $name() { completion_gate($mode, $scoped); }
    };
}
completion_gate_test!(mlx_error_waits_for_original_gpu_read_scoped, 1, true);
completion_gate_test!(mlx_explicit_command_joins_original_gpu_read, 6, true);
completion_gate_test!(mlx_error_waits_for_original_gpu_read_unscoped, 1, false);
completion_gate_test!(mlx_panic_waits_for_original_gpu_read_scoped, 2, true);
completion_gate_test!(mlx_panic_waits_for_original_gpu_read_unscoped, 2, false);
completion_gate_test!(
    mlx_failed_join_quarantines_original_and_compiled_state_scoped,
    3,
    true
);
completion_gate_test!(
    mlx_failed_join_quarantines_original_and_compiled_state_unscoped,
    3,
    false
);
completion_gate_test!(
    mlx_primitive_error_retains_original_gpu_read_scoped,
    4,
    true
);
completion_gate_test!(
    mlx_primitive_error_retains_original_gpu_read_unscoped,
    4,
    false
);

completion_gate_test!(
    mlx_next_primitive_reuses_pending_output_storage_scoped,
    5,
    true
);
completion_gate_test!(
    mlx_next_primitive_reuses_pending_output_storage_unscoped,
    5,
    false
);

struct MixedFixture {
    session: crate::InferenceSession,
    shape: [usize; 1],
    memory: CpuBufferMemory,
    manager: ProcessMemoryManager,
    books: Arc<LedgerGovernor>,
}

enum MixedGraph {
    Square,
    Product,
    RepeatedSquare,
}

fn mixed_fixture(graph: MixedGraph, scoped: bool) -> MixedFixture {
    use nxrt_ir::{Attribute, static_shape};
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        64 << 20,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default()
                .with_buffer_memory(memory.clone())
                .unwrap(),
        )
        .unwrap(),
    );
    let resources = scoped.then(|| prepared_resources(&path, cpu.as_ref()));
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path.into(),
                None,
                "mlx",
                "mlx",
                Default::default(),
                crate::plugin_interop::PluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu,
        )
        .unwrap(),
    );
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    // The CPU cast produces a full Host page. MLX claims Mul and Neg.
    let shape = [usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap() / 4];
    let x = g.create_named_value("x", DataType::Float8E4M3FN, static_shape(shape));
    let f = g.create_named_value("f", DataType::Float32, static_shape(shape));
    let square = g.create_named_value("square", DataType::Float32, static_shape(shape));
    let y = g.create_named_value("y", DataType::Float32, static_shape(shape));
    g.add_input(x);
    let factor = if matches!(graph, MixedGraph::Product) {
        let z = g.create_named_value("z", DataType::Float32, static_shape(shape));
        g.add_input(z);
        z
    } else {
        f
    };

    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![f]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    g.insert_node(cast);
    g.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(f), Some(factor)],
        vec![square],
    ));
    g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(square)], vec![y]));
    let repeat = matches!(graph, MixedGraph::RepeatedSquare);
    if repeat {
        let low = g.create_named_value("low", DataType::Float8E4M3FN, static_shape(shape));
        let again = g.create_named_value("again", DataType::Float32, static_shape(shape));
        let squared = g.create_named_value("squared", DataType::Float32, static_shape(shape));
        let result = g.create_named_value("result", DataType::Float32, static_shape(shape));
        for (input, output, dtype) in [
            (y, low, DataType::Float8E4M3FN),
            (low, again, DataType::Float32),
        ] {
            let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
            cast.attributes
                .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
            g.insert_node(cast);
        }
        g.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(again), Some(again)],
            vec![squared],
        ));
        g.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(squared)],
            vec![result],
        ));
        g.add_output(result);
    } else {
        g.add_output(y);
    }
    let mut builder = crate::InferenceSession::builder()
        .model_graph(g, Arc::new(WeightStore::new()))
        .execution_provider(plugin);
    if let Some(resources) = &resources {
        builder = builder.execution_resources(resources.clone());
    }
    let session = builder.build().unwrap();
    let report = session.heterogeneous_placement_report().unwrap();
    let (regions, mlx_nodes, cpu_nodes) = if repeat { (4, 4, 3) } else { (2, 2, 1) };
    assert!(
        report.contains(&format!("{regions} partition(s)"))
            && report.contains("borrowing shared Host boundaries")
            && report.contains(&format!("{mlx_nodes} node(s) on mlx"))
            && report.contains(&format!("{cpu_nodes} node(s) on cpu_ep"))
            && report.contains("0 cross-provider transfer(s)"),
        "{report}"
    );
    if let Some(resources) = &resources {
        assert_eq!(session.exec.native_regions().count(), regions);
        for region in session.exec.native_regions() {
            assert!(Arc::ptr_eq(
                region.execution_resources().unwrap(),
                resources
            ));
        }
    }
    MixedFixture {
        session,
        shape,
        memory,
        manager,
        books,
    }
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, fresh trace and actual Metal"]
fn mlx_recycles_completed_cpu_boundaries() {
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let MixedFixture {
        mut session,
        shape,
        memory,
        manager,
        books,
    } = mixed_fixture(MixedGraph::RepeatedSquare, true);
    let before = manager.process_used(Tier::Host);
    session.warmup(&[]).unwrap();
    let reserved = manager.process_used(Tier::Host) - before;
    let page = (shape[0] * 4) as u64;
    eprintln!("CPU boundary warmup {reserved} bytes for two {page}-byte values");
    for (byte, expected) in [(0x38, -1.), (0x40, -16.), (0x44, -81.), (0x38, -1.)] {
        let x = Tensor::from_raw(
            DataType::Float8E4M3FN,
            shape.to_vec(),
            &vec![byte; shape[0]],
        )
        .unwrap();
        let outputs = session.run(&[("x", &x)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), vec![expected; shape[0]]);
    }
    drop(session);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let summary = events
        .iter()
        .rev()
        .find(|e| e["name"] == "mlx.session_summary")
        .unwrap();
    assert_eq!(summary["args"]["managed_copied_bytes"], 0);
    assert_eq!(summary["args"]["full_copyout_bytes"], 8 * page);
    assert_eq!(reserved, page);
}

#[test]
#[ignore = "requires MLX and Drift Metal plugins with the same Host memory access"]
fn mlx_mixed_borrows_drift_external_tensors_in_both_directions()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    check_drift_handoff(false)
}

#[test]
#[ignore = "requires MLX and Drift Metal plugins and a fresh MLX trace"]
fn mlx_mixed_reuses_registered_drift_output() -> std::result::Result<(), Box<dyn std::error::Error>>
{
    check_drift_handoff(true)
}

fn check_drift_handoff(registered: bool) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::plugin_interop::{NativePluginSpec, PluginPlacement};
    use crate::{ExternalTensorBinding, InferenceSession, PluginExecutionProvider, RegionInputs};
    use nxrt_ep_api::ExternalDeviceAllocation;
    use nxrt_ep_api::abi::shared_tensor::PluginSharedTensor;
    use nxrt_ir::static_shape;

    let MixedFixture {
        mut session,
        shape,
        memory,
        manager,
        books,
    } = mixed_fixture(MixedGraph::Product, true);
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default().with_buffer_memory(memory.clone())?,
    )?);
    let plugin = Arc::new(PluginExecutionProvider::new(
        NativePluginSpec::host(
            std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN")
                .unwrap()
                .into(),
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            PluginPlacement::Exclusive,
        )?,
        cpu.clone(),
    )?);
    let allocator = plugin
        .shared_tensor_allocator()?
        .expect("Metal shared storage");
    let dtype = DataType::Float32;
    enum Factor {
        Shared(PluginSharedTensor),
        Registered(Tensor),
    }
    let mut factor = if registered {
        let tensor = HostTensorAllocator::new(cpu)?.prepare_retained_host_cache(
            Tensor::zeros(dtype, shape.to_vec())?,
            shape[0] * size_of::<f32>(),
        )?;
        assert!(tensor.retained_host_owner().is_some());
        Factor::Registered(tensor)
    } else {
        let buffer = allocator.allocate(dtype, &shape)?;
        assert!(buffer.is_host_accessible());
        Factor::Shared(buffer)
    };
    let mut product = allocator.allocate(dtype, &shape)?;
    assert!(product.is_host_accessible());
    let addresses = |factor: &Factor, product: &PluginSharedTensor| {
        let source = match factor {
            Factor::Shared(buffer) => buffer.address().as_ptr().cast_const().cast(),
            Factor::Registered(tensor) => tensor.as_bytes().as_ptr(),
        };
        [source, product.address().as_ptr().cast_const().cast()]
    };
    let original = addresses(&factor, &product);
    assert_ne!(original[0], original[1]);

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [input, square, output] =
        ["a", "square", "b"].map(|name| graph.create_named_value(name, dtype, static_shape(shape)));
    graph.add_input(input);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(input), Some(input)],
        vec![square],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(square)],
        vec![output],
    ));
    graph.add_output(output);
    let mut drift = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(plugin)
        .build()?;
    session.warmup(&[])?;
    for (value, byte, scale) in [(2., 0x38, 1.), (3., 0x40, 2.), (1., 0x44, 3.)] {
        let a = Tensor::from_f32(&shape, &vec![value; shape[0]])?;
        let x = Tensor::from_raw(
            DataType::Float8E4M3FN,
            shape.to_vec(),
            &vec![byte; shape[0]],
        )?;
        // SAFETY: each synchronous call finishes before the next borrow.
        // Both allocations are dense, Host-accessible and disjoint. Only
        // successful complete writes are passed on to the next reader.
        let result = unsafe {
            let (written, stats) = drift.run_with_external_tensor_bindings(
                RegionInputs::Tensors(&[("a", &a)]),
                &mut [match &mut factor {
                    Factor::Shared(buffer) => {
                        ExternalTensorBinding::output("b", dtype, &shape, buffer)
                    }
                    Factor::Registered(tensor) => ExternalTensorBinding::output_host("b", tensor),
                }],
            )?;
            assert!(matches!(written.as_slice(), [None]));
            assert_eq!(stats, [Default::default()]);
            let output = ExternalTensorBinding::output("y", dtype, &shape, &mut product);
            let (written, stats) = match &factor {
                Factor::Shared(buffer) => session.run_with_external_tensor_bindings(
                    RegionInputs::Tensors(&[("x", &x)]),
                    &mut [
                        ExternalTensorBinding::input("z", dtype, &shape, buffer),
                        output,
                    ],
                )?,
                Factor::Registered(tensor) => session.run_with_external_tensor_bindings(
                    RegionInputs::ScopedHost(&[
                        ("x", x.borrow_host()?),
                        ("z", tensor.borrow_host()?),
                    ]),
                    &mut [output],
                )?,
            };
            assert!(matches!(written.as_slice(), [None]));
            assert_eq!(stats.len(), if registered { 1 } else { 2 });
            assert!(stats.iter().all(|stat| *stat == Default::default()));
            let (outputs, stats) = drift.run_with_external_tensor_bindings(
                RegionInputs::Tensors(&[]),
                &mut [ExternalTensorBinding::input("a", dtype, &shape, &product)],
            )?;
            assert_eq!(stats, [Default::default()]);
            outputs
        };
        assert_eq!(addresses(&factor, &product), original);
        let y = value * value * scale;
        assert_eq!(
            result[0].as_ref().unwrap().to_vec_f32(),
            vec![-y * y; shape[0]]
        );
    }
    drop((session, drift, factor, product, allocator));
    if registered {
        let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
        let events: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(trace)?)?;
        let modes = events
            .iter()
            .filter(|e| e["cat"] == "ep.input_wrap" && e["args"]["input"] == 1)
            .map(|e| e["args"]["mode"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(modes, ["created", "reused", "reused"]);
    }
    memory.trim_idle(u64::MAX)?;
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    Ok(())
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, fresh trace and actual Metal"]
fn mlx_routed_verify_interleaves_scoped_host_boundaries() {
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let MixedFixture {
        mut session,
        shape,
        memory,
        manager,
        books,
    } = mixed_fixture(MixedGraph::Square, true);
    session.warmup(&[]).unwrap();
    session.enable_verify_sibling().unwrap();
    let verify = session.verify_exec.as_deref().unwrap();
    for (primary, sibling) in session.exec.native_regions().zip(verify.native_regions()) {
        assert_ne!(primary.instance_id(), sibling.instance_id());
        assert!(Arc::ptr_eq(
            primary.execution_resources().unwrap(),
            sibling.execution_resources().unwrap()
        ));
    }
    let mut binding = session
        .allocate_device_output_binding("y", DataType::Float32, shape.to_vec(), shape.to_vec())
        .unwrap();
    for (step, (verify, byte, expected)) in [
        (false, 0x38, -1.),
        (true, 0x40, -4.),
        (false, 0x44, -9.),
        (true, 0x38, -1.),
    ]
    .into_iter()
    .enumerate()
    {
        if step == 2 {
            session.warmup(&[]).unwrap();
        }
        let x = Tensor::from_raw(
            DataType::Float8E4M3FN,
            shape.to_vec(),
            &vec![byte; shape[0]],
        )
        .unwrap();
        let feeds = [("x", &x)];
        let ports = std::slice::from_mut(&mut binding);
        let result = if verify {
            session
                .bound_program(crate::ProgramTarget::Verify)
                .unwrap()
                .run(crate::RegionInputs::Tensors(&feeds), ports)
        } else {
            session.run_with_device_bindings(&feeds, ports)
        }
        .unwrap();
        assert!(result[0].is_none());
        assert_eq!(
            binding.read_bytes().unwrap(),
            Tensor::from_f32(&shape, &vec![expected; shape[0]])
                .unwrap()
                .as_bytes()
        );
    }
    drop(binding);
    drop(session);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let modes = events
        .iter()
        .filter(|e| e["cat"] == "ep.input_wrap" && e["args"]["input"] == 0)
        .map(|e| e["args"]["mode"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(modes, ["created", "created", "reused", "reused"]);
    // The counters are cumulative and may be emitted by multiple
    // partition destructors. Check the completed run without summing.
    let summary = events
        .iter()
        .rev()
        .find(|e| e["name"] == "mlx.session_summary")
        .unwrap();
    assert_eq!(summary["args"]["managed_copied_bytes"], 0);
    assert_eq!(summary["args"]["full_copyout_bytes"], 4 * shape[0] * 4);
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, fresh trace and actual Metal"]
fn mlx_mixed_session_imports_warmed_cpu_boundary() {
    check_mixed_imports(false);
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH, fresh trace and actual Metal"]
fn mlx_scoped_mixed_session_imports_warmed_cpu_boundary() {
    check_mixed_imports(true);
}

fn check_mixed_imports(scoped: bool) {
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    let MixedFixture {
        mut session,
        shape,
        memory,
        manager,
        books,
    } = mixed_fixture(MixedGraph::Product, scoped);
    // z is a direct graph input of the second region. Its registered owner
    // must survive routing alongside f, the warmed CPU-produced boundary.
    let cpu = CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default()
            .with_buffer_memory(memory.clone())
            .unwrap(),
    )
    .unwrap();
    let factor = HostTensorAllocator::new(Arc::new(cpu))
        .unwrap()
        .prepare_retained_host_cache(
            Tensor::from_f32(&shape, &vec![5.; shape[0]]).unwrap(),
            shape[0] * 4,
        )
        .unwrap();
    assert!(factor.retained_host_owner().is_some());
    for (i, (byte, expected)) in [(0x38, -5.0f32), (0x40, -10.), (0x44, -15.)]
        .into_iter()
        .enumerate()
    {
        if i != 0 {
            session.warmup(&[]).unwrap();
        }
        let x = Tensor::from_raw(
            DataType::Float8E4M3FN,
            shape.to_vec(),
            &vec![byte; shape[0]],
        )
        .unwrap();
        let y = session
            .execution_lane()
            .run_scoped_host_inputs(&[
                ("z", factor.borrow_host().unwrap()),
                ("x", x.borrow_host().unwrap()),
            ])
            .unwrap();
        assert_eq!(y[0].to_vec_f32(), vec![expected; shape[0]]);
    }
    drop(factor);
    drop(session);
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert_eq!(books.used(Tier::Host), 0);
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let modes = |port: u64| {
        events
            .iter()
            .filter(|e| e["cat"] == "ep.input_wrap" && e["args"]["input"] == port)
            .map(|e| e["args"]["mode"].as_str().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(modes(0), ["scoped", "created", "reused"]);
    assert_eq!(modes(1), ["created", "reused", "reused"]);
    assert!(events.iter().any(|e| e["cat"] == "ep.path"
        && e["args"]["path"] == "general"
        && e["args"]["cache"] == "HIT"));
}

#[test]
#[ignore = "requires the completion-test-probe plugin in a fresh process and actual Metal"]
fn mlx_mixed_failed_join_blocks_cpu_overwrite() {
    check_mixed_failed_join(MixedGraph::Square);
}

#[test]
#[ignore = "requires the completion-test-probe plugin in a fresh process and actual Metal"]
fn mlx_recycled_boundary_blocks_overwrite_after_failed_join() {
    check_mixed_failed_join(MixedGraph::RepeatedSquare);
}

fn check_mixed_failed_join(graph: MixedGraph) {
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };
    let path = std::path::PathBuf::from(std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap());
    let (ready_tx, ready_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let MixedFixture {
            mut session, shape, ..
        } = mixed_fixture(graph, false);
        session.warmup(&[]).unwrap();
        let mut run = |byte| {
            let x = Tensor::from_raw(
                DataType::Float8E4M3FN,
                shape.to_vec(),
                &vec![byte; shape[0]],
            )
            .unwrap();
            session.run_host_inputs(&[("x", x.borrow_host().unwrap())])
        };
        run(0x38).unwrap();
        ready_tx.send(()).unwrap();
        go_rx.recv().unwrap();
        let failure = run(0x40).expect_err("injected join failure");
        let retry = run(0x44).expect_err("CPU must not overwrite a pending MLX read");
        done_tx
            .send((failure.to_string(), retry.to_string()))
            .unwrap();
    });
    ready_rx.recv_timeout(Duration::from_secs(30)).unwrap();
    let probe = CompletionProbe::install(&path, 3);
    go_tx.send(()).unwrap();
    let done = done_rx.recv_timeout(Duration::from_secs(10));
    let encoded = probe.encoded();
    probe.open();
    worker.join().unwrap();
    let (failure, retry) = done.expect("failed join must quarantine without waiting for the gate");
    assert!(encoded);
    assert!(failure.contains("join failure"), "{failure}");
    assert!(retry.contains("unresolved device work"), "{retry}");
    let deadline = Instant::now() + Duration::from_secs(5);
    while probe.value().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    // The second Cast wrote 2. A premature third producer would have written 3.
    assert_eq!(probe.value(), Some(2.));
}

#[test]
#[ignore = "requires NXRT_MLX_PLUGIN_PATH and actual Metal"]
fn mlx_mixed_tensor_scatter_reuses_bound_state() {
    use nxrt_ir::{Attribute, static_shape};
    let trace = std::env::var_os("ONNXRUNTIME_EP_MLX_TRACE").unwrap();
    for rows in [1, 2] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let shape = [1, 2, 8, 4];
        let patch = [1, 2, rows, 4];
        let data = graph.create_named_value("data", DataType::Float32, static_shape(shape));
        let raw = graph.create_named_value("raw", DataType::Float8E4M3FN, static_shape(patch));
        let updates = graph.create_named_value("updates", DataType::Float32, static_shape(patch));
        let start = graph.create_named_value("start", DataType::Int64, static_shape([1]));
        let present = graph.create_named_value("present", DataType::Float32, static_shape(shape));
        graph.set_inputs(vec![data, raw, start]);
        graph.set_outputs(vec![present, raw]);
        // The prefix is CPU-only. MLX consumes both its result and a
        // caller-owned state tensor through the same region invocation.
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![updates]);
        cast.attributes.insert(
            "to".into(),
            Attribute::Int(i64::from(DataType::Float32.to_onnx())),
        );
        graph.insert_node(cast);
        let mut scatter = Node::new(
            NodeId(1),
            "TensorScatter",
            vec![Some(data), Some(updates), Some(start)],
            vec![present],
        );
        scatter.attributes.insert("axis".into(), Attribute::Int(2));
        graph.insert_node(scatter);

        let mut reference = crate::InferenceSession::builder()
            .model_graph(graph.clone(), Arc::new(WeightStore::new()))
            .execution_provider(Arc::new(CpuExecutionProvider::new().unwrap()))
            .build()
            .unwrap();
        let plugin = Arc::new(
            crate::PluginExecutionProvider::new(
                crate::plugin_interop::NativePluginSpec::host(
                    std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap().into(),
                    None,
                    "mlx",
                    "mlx",
                    Default::default(),
                    crate::plugin_interop::PluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                Arc::new(
                    CpuExecutionProvider::initialized_with_resources(CpuMemoryResources::default())
                        .unwrap(),
                ),
            )
            .unwrap(),
        );
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .execution_provider(plugin)
            .build()
            .unwrap();
        let report = session
            .heterogeneous_placement_report()
            .expect("expected CPU and MLX");
        assert!(
            report.contains("1 node(s) on mlx") && report.contains("1 node(s) on cpu_ep"),
            "{report}"
        );
        let writer = session
            .host_alias_writer("data", "present", "start")
            .unwrap();
        let query = |n| {
            crate::plugin_interop::plugin_supports_host_alias(
                writer, "data", "present", "start", 2, n,
            )
        };
        assert!(query(rows as u32));
        assert!(!query(3 - rows as u32));
        assert!(
            session
                .host_alias_writer("data", "present", "raw")
                .is_none()
        );
        assert!(
            session
                .host_alias_writer("raw", "present", "start")
                .is_none()
        );
        let original: Vec<_> = (0..64).map(|i| 100. + i as f32).collect();
        let mut expected = original.clone();
        let mut state = Tensor::from_f32(&shape, &original).unwrap();
        let address = state.as_bytes().as_ptr();
        let mut lane = session.execution_lane();
        let mut run = |state: &mut Tensor, offset: i64, byte: u8| -> crate::Result<()> {
            let raw = Tensor::from_raw(
                DataType::Float8E4M3FN,
                patch.to_vec(),
                &vec![byte; rows * 8],
            )
            .unwrap();
            let start = Tensor::from_i64(&[1], &[offset]).unwrap();
            let cpu = reference.run(&[("data", state), ("raw", &raw), ("start", &start)]);
            let mut binding = crate::ExternalTensorBinding::alias_host("data", "present", state);
            // SAFETY: this synchronous TensorScatter evaluates the input before
            // publication. The entire exclusive allocation may be replaced.
            let (outputs, stats) = unsafe {
                lane.run_with_external_tensor_bindings(
                    crate::RegionInputs::ScopedHost(&[
                        ("raw", raw.borrow_host().unwrap()),
                        ("start", start.borrow_host().unwrap()),
                    ]),
                    std::slice::from_mut(&mut binding),
                )
            }?;
            let cpu = cpu.expect("a successful mixed scatter must have a matching CPU result");
            assert_eq!(state.as_bytes(), cpu[0].as_bytes());
            assert!(outputs[0].is_none());
            assert_eq!(outputs[1].as_ref().unwrap().as_bytes(), raw.as_bytes());
            assert_eq!(stats.len(), 1);
            Ok(())
        };
        for (offset, byte, value) in [(0, 0x38, 1.), (rows, 0x40, 2.), (rows, 0x44, 3.)] {
            if value == 2. {
                let failure = run(&mut state, (9 - rows) as i64, byte).unwrap_err();
                assert!(failure.to_string().contains("TensorScatter"), "{failure}");
                assert_eq!(state.to_vec_f32(), expected);
            }
            run(&mut state, offset as i64, byte).unwrap();
            for head in 0..2 {
                let begin = head * 32 + offset * 4;
                expected[begin..begin + rows * 4].fill(value);
            }
            assert_eq!(state.to_vec_f32(), expected);
            assert_eq!(state.as_bytes().as_ptr(), address);
        }
        // Reset the same allocation for a fresh request, updating the last
        // legal interval. A distinct destination must receive the full tensor.
        state
            .unique_host_bytes_mut()
            .unwrap()
            .copy_from_slice(Tensor::from_f32(&shape, &original).unwrap().as_bytes());
        run(&mut state, (8 - rows) as i64, 0x38).unwrap();
        expected.clone_from(&original);
        for head in 0..2 {
            let end = (head + 1) * 32;
            expected[end - rows * 4..end].fill(1.);
        }
        assert_eq!(state.to_vec_f32(), expected);
        assert_eq!(state.as_bytes().as_ptr(), address);
        let raw = Tensor::from_raw(
            DataType::Float8E4M3FN,
            patch.to_vec(),
            &vec![0x40; rows * 8],
        )
        .unwrap();
        let start = Tensor::from_i64(&[1], &[0]).unwrap();
        let mut distinct = Tensor::from_f32(&shape, &[-1.; 64]).unwrap();
        let binding = crate::ExternalTensorBinding::output_host("present", &mut distinct);
        // SAFETY: distinct exclusive destination on a synchronous Host plan.
        unsafe {
            session.run_with_external_tensor_bindings(
                crate::RegionInputs::Tensors(&[("data", &state), ("raw", &raw), ("start", &start)]),
                &mut [binding],
            )
        }
        .unwrap();
        assert_eq!(state.to_vec_f32(), expected);
        for head in 0..2 {
            expected[head * 32..head * 32 + rows * 4].fill(2.);
        }
        assert_eq!(distinct.to_vec_f32(), expected);

        // Allocate through the compiled writer. An invalid slot between
        // successful calls must leave every byte of the prior state intact.
        assert!(
            session
                .prepare_host_alias("data", "present", "start", 2, 3 - rows as u32)
                .is_err()
        );
        assert!(
            session
                .allocate_device_binding(
                    "data",
                    Some("present"),
                    DataType::Float32,
                    shape.to_vec(),
                    shape.to_vec()
                )
                .is_err()
        );
        session
            .prepare_host_alias("data", "present", "start", 2, rows as u32)
            .unwrap();
        let mut persistent = session
            .allocate_device_binding(
                "data",
                Some("present"),
                DataType::Float32,
                shape.to_vec(),
                shape.to_vec(),
            )
            .unwrap();
        persistent.write_bytes(0, distinct.as_bytes()).unwrap();
        let address = persistent.device_ptr();
        // A second compiled writer must never inherit the primary writer's
        // range permission, even when both contexts use the same provider.
        session.enable_verify_sibling().unwrap();
        for offset in [0, 8 - rows, 0] {
            let position = Tensor::from_i64(&[1], &[offset as i64]).unwrap();
            let feeds = [("data", &state), ("raw", &raw), ("start", &position)];
            let cpu = reference.run(&feeds).unwrap();
            let verify = session
                .bound_program(crate::ProgramTarget::Verify)
                .unwrap()
                .run(crate::RegionInputs::Tensors(&feeds), &mut [])
                .unwrap();
            assert_eq!(verify[0].as_ref().unwrap().as_bytes(), cpu[0].as_bytes());
            assert_eq!(verify[1].as_ref().unwrap().as_bytes(), raw.as_bytes());
        }
        let error = session
            .bound_program(crate::ProgramTarget::Verify)
            .unwrap()
            .run(
                crate::RegionInputs::Tensors(&[("raw", &raw), ("start", &start)]),
                std::slice::from_mut(&mut persistent),
            )
            .unwrap_err();
        assert!(error.to_string().contains("prepare_host_alias"), "{error}");
        assert_eq!(persistent.read_bytes().unwrap(), distinct.as_bytes());
        let mut lane = session.execution_lane();
        lane.prepare_with_device_bindings(
            &[("raw", &raw), ("start", &start)],
            std::slice::from_mut(&mut persistent),
        )
        .unwrap()
        .require_complete()
        .unwrap();
        assert_eq!(persistent.read_bytes().unwrap(), distinct.as_bytes());
        for offset in [rows, 9 - rows, 2 * rows] {
            let start = Tensor::from_i64(&[1], &[offset as i64]).unwrap();
            let inputs = [
                ("raw", raw.borrow_host().unwrap()),
                ("start", start.borrow_host().unwrap()),
            ];
            let result = lane.run_with_device_bindings(
                crate::RegionInputs::ScopedHost(&inputs),
                std::slice::from_mut(&mut persistent),
            );
            if offset + rows > shape[2] {
                let failure = result.unwrap_err();
                assert!(failure.to_string().contains("TensorScatter"), "{failure}");
            } else {
                let outputs = result.unwrap();
                assert!(outputs[0].is_none());
                assert_eq!(outputs[1].as_ref().unwrap().as_bytes(), raw.as_bytes());
                for head in 0..2 {
                    let begin = head * 32 + offset * 4;
                    expected[begin..begin + rows * 4].fill(2.);
                }
            }
            assert_eq!(persistent.device_ptr(), address);
            assert_eq!(
                persistent.read_bytes().unwrap(),
                Tensor::from_f32(&shape, &expected).unwrap().as_bytes()
            );
        }
    }
    let events: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(trace).unwrap()).unwrap();
    let bytes: Vec<_> = events
        .iter()
        .filter(|e| e["name"] == "mlx.copyout_bytes")
        .map(|e| (e["args"]["delta"].as_u64(), e["args"]["full"].as_u64()))
        .collect();
    let mut expected = Vec::new();
    for count in [32, 64] {
        expected.extend([(Some(count), None); 4]);
        // One distinct output and three full verification results.
        expected.extend([(None, Some(256)); 4]);
        expected.extend([(Some(count), None); 2]);
    }
    assert_eq!(bytes, expected);
}
