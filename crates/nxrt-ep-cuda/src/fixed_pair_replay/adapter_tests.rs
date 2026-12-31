use super::*;
use std::{
    path::Path,
    ptr,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use nxrt_api as ort;
use nxrt_ep_api::{
    Cost, DeviceBuffer, ExecutionProvider, Fence, GraphKernelRequest, HostToDeviceCopier,
    KernelMatch, SealedDeviceAllocation, WorkspacePlanning,
    abi::{
        NATIVE_COMPILE_ONLY, STAGED_DEVICE_PARTITIONS, check_host_status, host_ort_api_base,
        with_ort_graph,
    },
    device_recording::ReplayStatePair,
};
use nxrt_ep_plugin::{
    compute::ExportedComputeInfo,
    ep::{ExportedEp, KernelRegistryEntry},
    factory::{DeviceInitializerOwnership, ExportedFactory},
};
use nxrt_ir::{DeviceType, NodeId, Shape, TensorLayout};
use nxrt_memory_api::AllocationIdentity;

struct Probe {
    profile: Option<Profile>,
    fixture: Fixture,
    capacity: usize,
    reload: bool,
    uploads: Arc<Mutex<Vec<usize>>>,
    copier: Arc<RefusingCopier>,
}

#[derive(Default)]
struct RefusingCopier {
    offers: AtomicUsize,
    attempts: AtomicUsize,
}

impl HostToDeviceCopier for RefusingCopier {
    unsafe fn copy_host_to_device(&self, _: &[u8], _: *mut c_void) -> Result<()> {
        self.attempts.fetch_add(1, Ordering::Relaxed);
        Err(refuse(
            "driverless probe refuses an ordinary Host staging upload",
        ))
    }
}

fn unavailable() -> EpError {
    refuse("driverless adapter probe has no GPU execution backend")
}

impl ExecutionProvider for Probe {
    fn name(&self) -> &str {
        "fixed-pair-adapter-probe"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cuda
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cuda(0)
    }
    fn initialize(&mut self, _: &nxrt_ep_api::EpConfig) -> Result<()> {
        Err(unavailable())
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
    fn allocate(&self, _: usize, _: usize) -> Result<DeviceBuffer> {
        Err(unavailable())
    }
    fn deallocate(&self, _: DeviceBuffer) -> Result<()> {
        Err(unavailable())
    }
    fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<()> {
        Err(unavailable())
    }
    fn copy_async(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<Fence> {
        Err(unavailable())
    }
    fn sync(&self) -> Result<()> {
        Err(unavailable())
    }
    fn supports_op(
        &self,
        node: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        if node.is_default_domain() && node.op_type == "Identity" {
            return KernelMatch::Supported {
                cost: Cost::ZERO,
                workspace_planning: WorkspacePlanning::None,
                required_input_layouts: None,
                output_layouts: vec![],
            };
        }
        KernelMatch::unsupported("probe has only the configured graph kernel")
    }
    fn get_kernel(&self, node: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
        if node.is_default_domain() && node.op_type == "Identity" {
            return Ok(Box::new(ProbeKernel::Identity {
                recordable: self.fixture == Fixture::RecordingIdentity,
            }));
        }
        panic!("fixed replay must not compile an ordinary kernel")
    }
    fn host_to_device_copier(&self) -> Option<Arc<dyn HostToDeviceCopier>> {
        self.copier.offers.fetch_add(1, Ordering::Relaxed);
        Some(self.copier.clone())
    }
    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        // A reloaded partition must compile with the source pass removed.
        if self.reload {
            return Vec::new();
        }
        if let Some(profile) = self.profile {
            vec![Box::new(Fuse(profile))]
        } else {
            vec![]
        }
    }
    fn accepts_owned_device_call(&self, graph: &Graph, node: &Node) -> bool {
        self.profile
            .is_some_and(|profile| crate::fixed_pair_replay::claims(graph, node, profile))
    }

    fn claim_graph(&self, graph: &Graph) -> Result<Vec<NodeId>> {
        Ok(graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                self.profile
                    .is_some_and(|profile| claims(graph, node, profile))
                    .then_some(id)
            })
            .collect())
    }
    fn get_graph_kernel(
        &self,
        request: GraphKernelRequest<'_>,
        _: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        assert!(opset == 1 && request.inputs == request.node.inputs());
        let profile = self.profile.unwrap();
        let geometry = selected(request.graph, request.node, profile).unwrap();
        Ok(Box::new(ProbeKernel::Fixed(geometry, profile)))
    }
    fn upload_sealed_constant_parts(
        &self,
        size: usize,
        align: usize,
        parts: &[(usize, &[u8])],
    ) -> Result<Arc<dyn SealedDeviceAllocation>> {
        assert_eq!(align, 64);
        assert_eq!(parts.len(), if self.reload { 1 } else { 5 });
        let mut allocation = ProbeAllocation {
            bytes: [0; 320],
            len: size,
        };
        let mut payloads = Vec::new();
        for &(offset, bytes) in parts {
            allocation.bytes[offset..offset + bytes.len()].copy_from_slice(bytes);
            payloads.push(bytes);
        }
        payloads.sort_unstable();
        if self.reload {
            // Source-only Range and Unsqueeze metadata must not survive.
            assert_eq!(payloads, [&0i64.to_le_bytes()[..]]);
        } else {
            assert_eq!(
                payloads,
                [
                    &0i64.to_le_bytes()[..],
                    &0i64.to_le_bytes(),
                    &1i64.to_le_bytes(),
                    &[1i64.to_le_bytes(), 3i64.to_le_bytes()].concat(),
                    &i64::try_from(self.capacity).unwrap().to_le_bytes(),
                ]
            );
        }
        self.uploads.lock().unwrap().push(size);
        Ok(Arc::new(allocation))
    }
}

#[repr(C, align(64))]
struct ProbeAllocation {
    bytes: [u8; 320],
    len: usize,
}

impl SealedDeviceAllocation for ProbeAllocation {
    fn ptr(&self) -> DevicePtr {
        DevicePtr(self.bytes.as_ptr().cast())
    }
    fn len(&self) -> usize {
        self.len
    }
    fn device(&self) -> DeviceId {
        DeviceId::cuda(0)
    }
    fn provider_context(&self) -> ProviderContextIdentity {
        panic!("no runtime in the adapter probe")
    }
    fn allocation_identity(&self) -> AllocationIdentity {
        panic!("no runtime in the adapter probe")
    }
    fn runtime_identity(&self) -> usize {
        panic!("no runtime in the adapter probe")
    }
}

enum ProbeKernel {
    Fixed(Geometry, Profile),
    Identity { recordable: bool },
}

impl Kernel for ProbeKernel {
    fn execute(&self, _: &[TensorView<'_>], _: &mut [TensorMut<'_>]) -> Result<()> {
        Err(unavailable())
    }
    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        match self {
            Self::Fixed(..) | Self::Identity { recordable: true } => Some(self),
            Self::Identity { recordable: false } => None,
        }
    }
    fn supports_metadata_output_shapes(&self) -> bool {
        matches!(self, Self::Fixed(..))
    }
    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let Self::Fixed(g, profile) = *self else {
            return Ok(None);
        };
        let g = if profile == Profile::TransitionFlash {
            transition_geometry(g, inputs)?
        } else {
            g
        };
        Ok(Some(output_shapes(g)))
    }
}

impl DeviceRecordingKernel for ProbeKernel {
    fn owned_i64_zero_input(&self) -> Option<usize> {
        matches!(self, Self::Fixed(..)).then_some(ZERO)
    }
    fn begin_recording(&self, _: NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        Err(unavailable())
    }
    unsafe fn record(
        &self,
        _: &mut dyn DeviceRecording,
        _: &[TensorView<'_>],
        _: &mut [TensorMut<'_>],
    ) -> Result<()> {
        Err(unavailable())
    }
}

#[derive(Default)]
struct Claims(Vec<(Vec<*const ort::OrtNode>, bool)>);

unsafe extern "C" fn add_claim(
    support: *mut ort::OrtEpGraphSupportInfo,
    nodes: *const *const ort::OrtNode,
    count: usize,
    options: *const ort::OrtNodeFusionOptions,
) -> ort::OrtStatusPtr {
    if support.is_null() || nodes.is_null() || count == 0 {
        return nxrt_ep_plugin::status::fail_status(
            "fixed-pair probe: expected a live claim collector and a nonempty source-node group",
        );
    }
    // SAFETY: the adapter borrows the live collector and a validated node array
    // for this callback; copy the pointers without dereferencing any node.
    unsafe {
        let drop_owned = options
            .as_ref()
            .is_some_and(|o| o.drop_constant_initializers);
        (*support.cast::<Claims>()).0.push((
            std::slice::from_raw_parts(nodes, count).to_vec(),
            drop_owned,
        ));
    }
    ptr::null_mut()
}

unsafe extern "C" fn ep_api() -> *const ort::OrtEpApi {
    static API: OnceLock<ort::OrtEpApi> = OnceLock::new();
    API.get_or_init(|| ort::OrtEpApi {
        EpGraphSupportInfo_AddNodesToFuse: Some(add_claim),
        ..Default::default()
    })
}

fn check(operation: &str, status: ort::OrtStatusPtr) -> nxrt_ep_api::Result<()> {
    // SAFETY: the probe only returns statuses from the Native host.
    unsafe { check_host_status(Path::new("fixed CUDA adapter probe"), operation, status) }
}

struct Case {
    reload: bool,
    fixture: Fixture,
    query_rows: usize,
    symbolic: bool,
    profile: Option<Profile>,
    staged: bool,
    entry: Option<KernelRegistryEntry>,
    index: i64,
    wrong_q_dtype: bool,
    escape: bool,
    claimed: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fixture {
    Fixed,
    Mixed,
    OrdinaryIdentity,
    RecordingIdentity,
}

fn run_case(case: Case) {
    use nxrt_ep_plugin::{device::DeviceSupport, factory};
    let cache = if case.symbolic {
        [1, 2, source::TRANSITION_CAPACITY, 2]
    } else if case.query_rows == source::PREFILL_ROWS {
        source::PREFILL_CACHE
    } else if case.profile == Some(Profile::SingletonFlash) {
        [1, 2, source::SINGLETON_FLASH_CAPACITY, 2]
    } else {
        source::CACHE
    };
    let mut graph = match case.fixture {
        Fixture::Fixed | Fixture::Mixed if case.symbolic => {
            source::authored_transition(case.index, case.escape)
        }
        Fixture::Fixed | Fixture::Mixed => {
            source::authored_fixed(case.index, case.escape, case.query_rows, cache[2])
        }
        Fixture::OrdinaryIdentity | Fixture::RecordingIdentity => {
            let mut graph = Graph::new();
            graph.set_opset_import("", 29);
            let input =
                graph.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([1]));
            graph.add_input(input);
            graph
        }
    };
    if case.fixture != Fixture::Fixed {
        let input = if case.fixture == Fixture::Mixed {
            graph.inputs()[4]
        } else {
            graph.inputs()[0]
        };
        let result = graph.create_named_value(
            "identity_result",
            DataType::Float32,
            graph.value(input).shape().to_vec(),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![result],
        ));
        graph.add_output(result);
    }
    if case.reload {
        graph = super::reload(graph, case.profile.unwrap());
    }
    if case.wrong_q_dtype {
        let q = graph.inputs()[4];
        graph.value_mut(q).set_dtype(DataType::Float16);
    }
    // Keep the registry nonempty even when the private descriptor is absent.
    let mut entries = vec![KernelRegistryEntry {
        op_type: "Identity",
        domain: "",
        since_version: 1,
        end_version: i32::MAX,
        supported_dtypes: &[DataType::Float32],
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    }];
    entries.extend(case.entry);
    let uploads = Arc::new(Mutex::new(Vec::new()));
    let copier = Arc::new(RefusingCopier::default());
    let backend = Arc::new(Mutex::new(Box::new(Probe {
        profile: case.profile,
        fixture: case.fixture,
        capacity: cache[2],
        reload: case.reload,
        uploads: uploads.clone(),
        copier: copier.clone(),
    }) as Box<dyn ExecutionProvider + Send>));
    with_ort_graph(&graph, |native, mut raw| {
        // SAFETY: all handles are created by the Native host or the real
        // adapter, remain live across callbacks, and are released in order.
        unsafe {
            let mut factory = ptr::null_mut();
            let mut count = 0;
            check(
                "Create shared factory",
                factory::create_ep_factories_for_shared_ep(
                    host_ort_api_base(),
                    &mut factory,
                    1,
                    &mut count,
                    "probe",
                    backend,
                    entries,
                    DeviceSupport::gpu("probe", 0x10de),
                    ptr::null_mut(),
                ),
            )
            .unwrap();
            assert_eq!(count, 1);
            let exported = &mut *factory.cast::<ExportedFactory>();
            exported.device_initializer_ownership = DeviceInitializerOwnership::Governed;
            exported.device_initializer_rewrites = case.profile.is_some();
            factory::exclude_operators(factory, nxrt_ep_plugin::ep::SHIPPED_ORT_EXCLUSIONS);

            let api = native;
            let mut options = ptr::null_mut();
            check(
                "CreateSessionOptions",
                api.CreateSessionOptions.unwrap()(&mut options),
            )
            .unwrap();
            check(
                "Select Native compile-only",
                api.AddSessionConfigEntry.unwrap()(
                    options,
                    NATIVE_COMPILE_ONLY.as_ptr(),
                    c"1".as_ptr(),
                ),
            )
            .unwrap();
            if case.staged {
                check(
                    "Select staged Device partition profile",
                    api.AddSessionConfigEntry.unwrap()(
                        options,
                        STAGED_DEVICE_PARTITIONS.as_ptr(),
                        c"1".as_ptr(),
                    ),
                )
                .unwrap();
            }
            let mut ep = ptr::null_mut();
            check(
                "CreateEp",
                (*factory).CreateEp.unwrap()(
                    factory,
                    ptr::null(),
                    ptr::null(),
                    0,
                    options,
                    ptr::null(),
                    &mut ep,
                ),
            )
            .unwrap();
            api.ReleaseSessionOptions.unwrap()(options);
            assert!((*ep).GetKernelRegistry.is_none());
            assert!(!(*ep.cast::<ExportedEp>()).registry_entries.is_empty());

            let mut host_nodes = vec![ptr::null(); graph.nodes().len()];
            check(
                "Read original nodes",
                api.Graph_GetNodes.unwrap()(raw, host_nodes.as_mut_ptr(), host_nodes.len()),
            )
            .unwrap();
            static CAPTURE_API: OnceLock<ort::OrtApi> = OnceLock::new();
            nxrt_ep_plugin::status::set_host_api(CAPTURE_API.get_or_init(|| ort::OrtApi {
                GetEpApi: Some(ep_api),
                ..*api
            }));
            let mut found = Claims::default();
            let status = (*ep).GetCapability.unwrap()(ep, raw, ptr::from_mut(&mut found).cast());
            nxrt_ep_plugin::status::set_host_api(native);
            check("GetCapability", status).unwrap();
            if case.claimed {
                let [(nodes, drops_constants)] = found.0.as_slice() else {
                    panic!("expected one complete claim")
                };
                assert_eq!(*drops_constants, case.fixture == Fixture::Fixed);
                assert_eq!(nodes.len(), host_nodes.len());
                assert!(host_nodes.iter().all(|node| nodes.contains(node)));
            } else {
                assert!(found.0.is_empty());
            }

            if case.claimed {
                let mut info = ptr::null_mut();
                let compiled = check(
                    "Compile",
                    (*ep).Compile.unwrap()(
                        ep,
                        &mut raw,
                        ptr::null_mut(),
                        1,
                        &mut info,
                        ptr::null_mut(),
                    ),
                );
                if case.fixture == Fixture::RecordingIdentity {
                    let error = compiled.unwrap_err().to_string();
                    assert!(
                        error.contains("rewritten Native Device partition with preplaced inputs"),
                        "{error}"
                    );
                    assert!(info.is_null());
                } else if case.index != 0 {
                    let error = compiled.unwrap_err().to_string();
                    assert!(error.contains("requires a rank-zero INT64 zero"), "{error}");
                    assert!(info.is_null());
                } else if case.fixture == Fixture::OrdinaryIdentity {
                    compiled.unwrap();
                    assert_eq!(
                        ExportedComputeInfo::from_callback(info)
                            .unwrap()
                            .replay_scratch_count(),
                        None
                    );
                    assert_eq!(
                        Arc::strong_count(&copier),
                        3,
                        "the ordinary compiled plan retains the advertised staging copier"
                    );
                    (*ep).ReleaseNodeComputeInfos.unwrap()(ep, &mut info, 1);
                } else {
                    compiled.unwrap();
                    let compiled = ExportedComputeInfo::from_callback(info).unwrap();
                    let [entry] = compiled.entries.as_slice() else {
                        panic!("expected exactly one compiled graph kernel");
                    };
                    assert_eq!(
                        entry.output_dtypes,
                        [DataType::Float16, DataType::Float16, DataType::Float32]
                    );
                    use nxrt_ep_plugin::compute::ShapeInference;
                    if case.symbolic {
                        assert!(matches!(
                            entry.shape_inference,
                            ShapeInference::GraphMetadata { .. }
                        ));
                        for width in [1, 2, 1, 3] {
                            let update = [1, 2, width, 2];
                            let positions = [1, width];
                            let inputs = [
                                TensorMetadata::new(DataType::Float16, &cache, true),
                                TensorMetadata::new(DataType::Float16, &cache, true),
                                TensorMetadata::new(DataType::Float16, &update, true),
                                TensorMetadata::new(DataType::Float16, &update, true),
                                TensorMetadata::new(DataType::Float32, &update, true),
                                TensorMetadata::new(DataType::Int64, &positions, true),
                                TensorMetadata::new(DataType::Int64, &[], true),
                            ];
                            let resolved = entry.kernel.resolve_output_shapes(&inputs);
                            if width <= 2 {
                                assert_eq!(
                                    resolved.unwrap().unwrap(),
                                    [cache.to_vec(), cache.to_vec(), update.to_vec()]
                                );
                            } else {
                                assert!(
                                    resolved
                                        .unwrap_err()
                                        .to_string()
                                        .contains("one or two rows")
                                );
                            }
                        }
                    } else {
                        let ShapeInference::StaticOutputs(shapes) = &entry.shape_inference else {
                            panic!("expected three fixed compiled output shapes");
                        };
                        assert_eq!(
                            shapes,
                            &[
                                cache.to_vec(),
                                cache.to_vec(),
                                vec![1, 2, case.query_rows, 2]
                            ]
                        );
                    }
                    assert_eq!(compiled.replay_scratch_count(), Some(0));
                    let pairs = [
                        ReplayStatePair {
                            past: 0,
                            present: 0,
                        },
                        ReplayStatePair {
                            past: 1,
                            present: 1,
                        },
                    ];
                    let route = fixed_route_from_compiled(compiled, &pairs).unwrap();
                    assert_eq!(
                        [
                            route.key_update,
                            route.value_update,
                            route.query,
                            route.positions,
                            route.output
                        ],
                        [2, 3, 4, 5, 2]
                    );
                    assert_eq!(compiled.replay_boundary_pair(0, ZERO, 2), None);
                    assert!(fixed_route_from_compiled(compiled, &[pairs[1], pairs[0]]).is_none());
                    assert!(fixed_route_from_compiled(compiled, &pairs[..1]).is_none());
                    assert!(fixed_route_from_compiled(compiled, &[pairs[0], pairs[0]]).is_none());
                    assert!(
                        query_fixed_route(compiled, &pairs).is_none(),
                        "production certification must reject the stand-in kernel"
                    );
                    assert_eq!(
                        Arc::strong_count(&copier),
                        2,
                        "recording keeps the provider, not an ordinary staging copier"
                    );
                    (*ep).ReleaseNodeComputeInfos.unwrap()(ep, &mut info, 1);
                }
            }
            assert_eq!(
                Arc::strong_count(&copier),
                2,
                "no compiled info retains the copier after release"
            );
            (*factory).ReleaseEp.unwrap()(factory, ep);
            check("Release factory", factory::release_ep_factory(factory)).unwrap();
        }
    })
    .unwrap();
    assert_eq!(
        uploads.lock().unwrap().len(),
        usize::from(case.claimed && case.fixture == Fixture::Fixed && case.index == 0)
    );
    assert_eq!(
        copier.offers.load(Ordering::Relaxed),
        usize::from(case.claimed)
    );
    assert_eq!(
        copier.attempts.load(Ordering::Relaxed),
        0,
        "Compile never copies through the ordinary staging path"
    );
}

#[test]
fn configured_fixed_pair_capability_and_compile_driverless() {
    // The adapter's Host API pointer is image-global. Isolate the temporary
    // GetCapability collector from the other CUDA plugin tests.
    const CHILD: &str = "CUDA_FIXED_PAIR_ADAPTER_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                concat!(
                    module_path!(),
                    "::configured_fixed_pair_capability_and_compile_driverless"
                )
                .split_once("::")
                .unwrap()
                .1,
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    for (configured, profile) in [(false, false), (false, true), (true, false), (true, true)] {
        assert_eq!(
            profile_descriptor(configured, profile).is_some(),
            configured && profile
        );
    }
    let positive = || Case {
        reload: false,
        fixture: Fixture::Fixed,
        query_rows: source::ROW[2],
        symbolic: false,
        profile: Some(Profile::ByQueryShape),
        staged: false,
        entry: profile_descriptor(true, true),
        index: 0,
        wrong_q_dtype: false,
        escape: false,
        claimed: true,
    };
    for (profile, symbolic, query_rows) in [
        (Profile::ByQueryShape, false, 1),
        (Profile::ByQueryShape, false, source::PREFILL_ROWS),
        (Profile::SingletonFlash, false, 1),
        (Profile::TransitionFlash, true, source::PREFILL_ROWS),
    ] {
        run_case(Case {
            reload: true,
            profile: Some(profile),
            symbolic,
            query_rows,
            ..positive()
        });
    }
    run_case(Case {
        reload: true,
        wrong_q_dtype: true,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        reload: true,
        staged: true,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        reload: true,
        entry: None,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        reload: true,
        index: 1,
        ..positive()
    });
    run_case(positive());
    run_case(Case {
        symbolic: true,
        profile: Some(Profile::TransitionFlash),
        ..positive()
    });
    run_case(Case {
        symbolic: true,
        profile: Some(Profile::TransitionFlash),
        index: 1,
        ..positive()
    });
    run_case(Case {
        symbolic: true,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        profile: Some(Profile::TransitionFlash),
        claimed: false,
        ..positive()
    });
    run_case(Case {
        profile: Some(Profile::SingletonFlash),
        ..positive()
    });
    run_case(Case {
        profile: Some(Profile::SingletonFlash),
        query_rows: source::PREFILL_ROWS,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        query_rows: source::PREFILL_ROWS,
        ..positive()
    });
    run_case(Case {
        query_rows: source::PREFILL_ROWS,
        index: 1,
        ..positive()
    });
    run_case(Case {
        fixture: Fixture::OrdinaryIdentity,
        ..positive()
    });
    run_case(Case {
        fixture: Fixture::RecordingIdentity,
        ..positive()
    });
    run_case(Case {
        staged: true,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        fixture: Fixture::Mixed,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        index: 1,
        ..positive()
    });
    run_case(Case {
        entry: None,
        claimed: false,
        ..positive()
    });
    let mut bad = profile_descriptor(true, true).unwrap();
    let mut wrong_slot = bad.input_dtype_constraints.to_vec();
    wrong_slot[0].1 = &[DataType::Float32];
    bad.input_dtype_constraints = wrong_slot.leak();
    run_case(Case {
        entry: Some(bad),
        claimed: false,
        ..positive()
    });
    run_case(Case {
        wrong_q_dtype: true,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        escape: true,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        profile: None,
        entry: None,
        claimed: false,
        ..positive()
    });
    run_case(Case {
        profile: None,
        claimed: false,
        ..positive()
    });
}
