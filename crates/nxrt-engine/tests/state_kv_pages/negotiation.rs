//! Inject failures on both sides of the private append. Ordinary provider
//! entry points delegate to the CPU and confer no state access.
use super::*;
use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch,
    Result as EpResult,
    state_region::{KvRowDispatch, StateCompiler, StateKernel, StateRegion, StateSupport},
};
use nxrt_ir::{DeviceId, DeviceType, Node, NodeId, Shape, TensorLayout};
use nxrt_session::state::StateHandle;

#[path = "negotiation/fixed.rs"]
pub(super) mod fixed;

#[derive(Clone, Debug)]
enum Fault {
    Fixed(fixed::Counter),
    Decline,
    Compile,
    AfterAppend,
    MissingReader,
    QueryWidth,
    MissingAccess,
    Duplicate,
    SecondTensorRead(&'static str, Arc<std::sync::atomic::AtomicUsize>),
    NoInventory,
    Rewrite(fn(&mut nxrt_ir::Graph)),
    ReplayConcat,
    FilenamePlugin,
}

struct Mock {
    inner: CpuExecutionProvider,
    fault: Fault,
    pause: Option<Pause>,
    fail_upload: Option<(Arc<std::sync::atomic::AtomicBool>, Option<usize>)>,
}

impl ExecutionProvider for Mock {
    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        self.inner.independent_regions()
    }

    fn fixed_bundle_compiler(&self) -> Option<&dyn nxrt_ep_api::state_region::FixedBundleCompiler> {
        match &self.fault {
            Fault::Fixed(compiler) => Some(compiler),
            _ => None,
        }
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
    fn kv_row_compiler(&self) -> Option<&dyn StateCompiler<KvRowRegion>> {
        if matches!(self.fault, Fault::NoInventory) {
            return None;
        }
        if matches!(self.fault, Fault::Rewrite(_) | Fault::ReplayConcat) {
            return self.inner.kv_row_compiler();
        }
        Some(self)
    }

    fn claim_graph(&self, graph: &nxrt_ir::Graph) -> EpResult<Vec<NodeId>> {
        Ok(graph
            .nodes()
            .iter()
            .filter_map(|(id, n)| is_bound(n).then_some(id))
            .collect())
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        _: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        let node = bound_concat(request.node).expect("claimed a bound concat");
        Ok(Box::new(BoundConcat(
            self.inner.get_kernel(&node, shapes, 29)?,
        )))
    }

    fn handles_ep_context_in_custom_passes(&self) -> bool {
        matches!(self.fault, Fault::FilenamePlugin)
    }

    fn context_source_keys(&self) -> Vec<String> {
        if matches!(self.fault, Fault::ReplayConcat) {
            vec!["test-concat".into()]
        } else {
            Vec::new()
        }
    }

    fn load_context(&self, ctx: &nxrt_ep_api::EpContext<'_>) -> EpResult<()> {
        assert!(matches!(self.fault, Fault::ReplayConcat));
        assert!(matches!(ctx.data, std::borrow::Cow::Borrowed(_)));
        assert_eq!(ctx.data.len(), BINARY_SIZE);
        assert!(ctx.data.iter().all(|&byte| byte == 0xa5));
        Ok(())
    }

    fn bind_context(
        &self,
        graph: &nxrt_ir::Graph,
        ctx: &nxrt_ep_api::EpContext<'_>,
        _: Option<&nxrt_ep_api::SharedWeightSessionGuard>,
    ) -> EpResult<Vec<Node>> {
        assert!(matches!(self.fault, Fault::ReplayConcat));
        assert!(matches!(ctx.data, std::borrow::Cow::Borrowed(_)));
        assert_eq!(ctx.data.as_ref(), b"concat-axis-2");
        assert_eq!(ctx.covered_nodes.len(), 2);
        Ok(ctx
            .covered_nodes
            .iter()
            .map(|&id| {
                let mut node = graph.node(id).clone();
                node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
                node.op_type = "BoundConcat".into();
                node.attributes.clear();
                node.attributes
                    .insert("axis".into(), nxrt_ir::Attribute::Int(2));
                node
            })
            .collect())
    }

    fn optimize_graph(
        &self,
        graph: &mut nxrt_ir::Graph,
        _: &nxrt_ir::graph_rewrite::PassContext,
        _: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
        _: nxrt_ep_api::GraphPreparationScope,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        if let Fault::Rewrite(rewrite) = self.fault {
            rewrite(graph);
        }
        Ok(())
    }

    fn create_node_run_state(
        &self,
        node: &Node,
        opset: u64,
    ) -> EpResult<Option<Box<dyn nxrt_ep_api::NodeRunState>>> {
        if matches!(self.fault, Fault::NoInventory) {
            return Err(EpError::KernelFailed(format!(
                "test_state_ep cannot inventory {}, select a provider with replay support",
                node.op_type
            )));
        }
        if let Some(concat) = bound_concat(node) {
            return self.inner.create_node_run_state(&concat, 29);
        }
        self.inner.create_node_run_state(node, opset)
    }

    fn name(&self) -> &str {
        "test_state_ep"
    }
    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }
    fn device_id(&self) -> DeviceId {
        self.inner.device_id()
    }
    fn initialize(&mut self, config: &EpConfig) -> EpResult<()> {
        self.inner.initialize(config)
    }
    fn shutdown(&mut self) -> EpResult<()> {
        self.inner.shutdown()
    }
    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.inner
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> EpResult<Box<dyn Kernel>> {
        let kernel = self.inner.get_kernel(op, shapes, opset)?;
        // A reader can be another launch of this kernel or another
        // node in the same graph. Count both in the same domain.
        if let Fault::SecondTensorRead(target, calls) = &self.fault
            && op.op_type == *target
        {
            return Ok(Box::new(FailSecondRead(kernel, calls.clone())));
        }
        Ok(kernel)
    }
    fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
        self.inner.deallocate(buffer)
    }
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
        self.inner.copy(src, dst, size)
    }
    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> EpResult<Fence> {
        self.inner.copy_async(src, dst, size)
    }
    fn copy_from_host_at(&self, src: &[u8], dst: &mut DeviceBuffer, offset: usize) -> EpResult<()> {
        self.inner.copy_from_host_at(src, dst, offset)?;
        if self.fail_upload.as_ref().is_some_and(|(armed, at)| {
            at.is_none_or(|n| n == offset)
                && armed.swap(false, std::sync::atomic::Ordering::Relaxed)
        }) {
            return Err(EpError::KernelFailed(
                "injected failure after ranged upload".into(),
            ));
        }
        Ok(())
    }
    fn sync(&self) -> EpResult<()> {
        self.inner.sync()
    }
}

impl StateCompiler<KvRowRegion> for Mock {
    fn probe(&self, region: &KvRowRegion) -> StateSupport {
        if region.reader_options().any(|rule| {
            rule.alignment != nxrt_ir::state::KvAlignment::End
                || rule.log_normalizer
                || rule.score.is_some()
                || rule.attention != Default::default()
        }) {
            StateSupport::Decline("only unrestricted reads supported")
        } else if matches!(self.fault, Fault::Decline) {
            StateSupport::Decline("unavailable row profile")
        } else {
            StateSupport::Whole
        }
    }
    fn compile(&self, _: &KvRowRegion) -> EpResult<Box<dyn StateKernel<KvRowRegion>>> {
        if let Some(pause) = &self.pause {
            return Ok(Box::new(pause.clone()));
        }
        match self.fault.clone() {
            Fault::Decline => panic!("declined profile reached compile"),
            Fault::Compile => Err(EpError::KernelFailed("injected compile failure".into())),
            f => Ok(Box::new(f)),
        }
    }
}

impl StateKernel<KvRowRegion> for Fault {
    fn run(&self, call: &mut KvRowDispatch<'_>) -> EpResult<Vec<Vec<f32>>> {
        let outputs = vec![vec![0.; 4]; 2];
        if matches!(self, Self::MissingAccess) {
            return Ok(call
                .rows()
                .output_shapes()
                .map(|shape| vec![0.; shape.into_iter().product()])
                .collect());
        }
        let reader = call.acquire()?;
        if matches!(self, Self::QueryWidth) {
            return Ok(outputs);
        }
        assert_eq!(reader.key(0, 1)?, [1., 2.]);
        match self {
            Self::AfterAppend => Err(EpError::KernelFailed("injected dispatch failure".into())),
            Self::MissingReader => Ok(vec![vec![0.; 4]]),
            Self::Duplicate => {
                assert!(call.acquire().is_err());
                // A faulty provider may try to suppress the second error.
                Ok(outputs)
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn external_prefix_is_a_reader_requirement_and_checked_before_dispatch() -> anyhow::Result<()> {
    let g = fixture_with_length()?;
    let region = KvRowRegion::probe(&g, fixture_binding(&g, 16)).expect("external length");
    assert!(region.plan().has_value_guards());
    let ep = Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::Compile,
        fail_upload: None,
        pause: None,
    };
    let cpu = CpuExecutionProvider::new()?;
    let selected = StateProgram::select(region, &[&ep, &cpu])?;
    assert_eq!(
        selected.declines[0].reason,
        "only unrestricted reads supported"
    );
    let program = selected.program.unwrap();
    assert_eq!(program.provider(), cpu.name());
    let q = [1., 2., 3., 4.];
    let rows = [
        ("q", q.as_slice()),
        ("q2", &q),
        ("k", &[1., 2.]),
        ("v", &[3., 4.]),
    ];
    // The append grows two keys to three. Only the first reader is bounded.
    for n in [-1i64, 0, 1, 3, 4, i64::MAX] {
        let raw = n.to_le_bytes();
        let masks = [("valid", KvRowMask::ValidLength(&raw))];
        let result = program.region().bind(
            2,
            1,
            2,
            2,
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        );
        if (0..=3).contains(&n) {
            let bound = result.map_err(anyhow::Error::msg)?;
            assert_eq!(bound.read_len(), 3);
            assert_eq!(bound.queries()[0].valid_keys, n as usize);
            assert_eq!(bound.queries()[1].valid_keys, 3);
        } else {
            let error = result.err().expect("invalid length");
            assert!(
                error.contains("nonpad_kv_seqlen") && error.contains("lane 0"),
                "{error}"
            );
        }
    }
    Ok(())
}

#[test]
fn one_masked_reader_requires_whole_region_support() -> anyhow::Result<()> {
    let graph = fixture_with_masks(16, 2, [Some("visible"), None])?;
    let proof = || KvRowRegion::probe(&graph, fixture_binding(&graph, 16)).unwrap();
    let ep = Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::Compile,
        fail_upload: None,
        pause: None,
    };
    let cpu = CpuExecutionProvider::new()?;
    let fallback = StateProgram::select(proof(), &[&ep])?;
    assert!(fallback.program.is_none());
    assert_eq!(
        fallback.declines[0].reason,
        "only unrestricted reads supported"
    );
    let selected = StateProgram::select(proof(), &[&ep, &cpu])?;
    assert_eq!(selected.program.unwrap().provider(), cpu.name());

    let (mut native, input) = super::native::reload()?;
    let reader = native.value(native.outputs()[1]).producer().unwrap();
    native
        .node_mut(reader)
        .attributes_mut()
        .insert("left_window_size".into(), nxrt_ir::Attribute::Int(0));
    let region = KvRowRegion::native(&native, input)
        .map_err(anyhow::Error::msg)?
        .unwrap();
    assert_eq!(region.mask_inputs(), 0);
    let selected = StateProgram::select(region, &[&ep, &cpu])?;
    assert_eq!(
        selected.declines[0].reason,
        "only unrestricted reads supported"
    );
    assert_eq!(selected.program.unwrap().provider(), cpu.name());
    Ok(())
}

#[test]
fn only_a_decline_allows_fallback_and_every_failed_stage_retains_its_parent() -> anyhow::Result<()>
{
    let g = fixture()?;
    let proof = || KvRowRegion::probe(&g, fixture_binding(&g, 16)).unwrap();
    let cpu = CpuExecutionProvider::new()?;
    let mut ep = Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::Decline,
        fail_upload: None,
        pause: None,
    };
    let declined = StateProgram::select(proof(), &[&ep])?;
    assert!(declined.program.is_none());
    assert_eq!(declined.declines[0].reason, "unavailable row profile");
    let selected = StateProgram::select(proof(), &[&ep, &cpu])?;
    assert_eq!(selected.program.as_ref().unwrap().provider(), cpu.name());
    ep.fault = Fault::Compile;
    let err = StateProgram::select(proof(), &[&ep, &cpu])
        .err()
        .expect("compile fault hidden");
    assert!(err.to_string().contains("injected compile failure"));
    let mut cache = PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 4,
            dtype: KvDType::F32,
        },
        4,
    );
    let root = cache.create_sequence();
    cache.append_token_kv(
        root,
        &[LayerKv {
            key: &[4., 5.],
            value: &[6., 7.],
        }],
    )?;
    let pages = cache.page_table.get_sequence(root).unwrap().to_vec();
    let live = cache.page_table.live_page_counts();
    let q = &[1., 0., 0., 1.][..];
    let feeds = [("q", q), ("q2", q), ("k", &[1., 2.]), ("v", &[3., 4.])];
    for fault in [
        Fault::AfterAppend,
        Fault::MissingReader,
        Fault::MissingAccess,
        Fault::Duplicate,
    ] {
        ep.fault = fault.clone();
        let plan = PagedKvStep::new(
            StateProgram::select(proof(), &[&ep, &cpu])?
                .program
                .unwrap(),
        );
        let error = plan
            .stage(&mut cache, root, KvRowInputs::unmasked(&feeds))
            .err()
            .expect("faulty candidate published");
        let reason = if matches!(fault, Fault::AfterAppend) {
            "injected dispatch failure"
        } else {
            "one successful append"
        };
        assert!(error.to_string().contains(reason), "{fault:?}: {error:#}");
        assert_eq!(cache.page_table.get_sequence(root).unwrap(), pages);
        assert_eq!(cache.page_table.live_page_counts(), live);
        assert_eq!(cache.page_table.sequences.len(), 1);
        assert_eq!(cache.page_table.pages()[&pages[0]].ref_count, 1);
        assert_eq!(cache.materialize_sequence(root)?.layers[0].value, [6., 7.]);
    }
    let retry = PagedKvStep::new(selected.program.unwrap());
    let child = retry
        .stage(&mut cache, root, KvRowInputs::unmasked(&feeds))?
        .commit();
    assert_eq!(
        cache.materialize_sequence(child)?.layers[0].value,
        [6., 7., 3., 4.]
    );
    Ok(())
}

#[test]
fn query_sized_context_is_rejected_after_private_append() -> anyhow::Result<()> {
    let g = fixture_with_geometry(16, 3)?;
    let ep = Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::QueryWidth,
        fail_upload: None,
        pause: None,
    };
    let proof = KvRowRegion::probe(&g, fixture_binding(&g, 16)).unwrap();
    let step = PagedKvStep::new(StateProgram::select(proof, &[&ep])?.program.unwrap());
    let mut cache = PagedKvCache::new_with_layer_tensor_configs(
        4,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 3)],
        3,
    );
    let root = cache.create_sequence();
    let live = cache.page_table.live_page_counts();
    let q = &[1., 0., 0., 1.][..];
    let feeds = [("q", q), ("q2", q), ("k", &[1., 2.]), ("v", &[3., 4., 5.])];
    let error = step
        .stage(&mut cache, root, KvRowInputs::unmasked(&feeds))
        .err()
        .expect("published a truncated context");
    assert!(
        error.to_string().contains("complete context tensors")
            && error.to_string().contains("[1, 2, 1, 3]"),
        "{error}"
    );
    assert_eq!(cache.page_table.live_page_counts(), live);
    assert_eq!(cache.page_table.sequences.len(), 1);
    assert_eq!(cache.materialize_sequence(root)?.sequence_len, 0);
    Ok(())
}

// A third-party profile with opaque state. No KV ports, generic tensor
// wrapper or additional dispatch variant in the runtime.
struct Counter([NodeId; 1]);
struct Advance<'a> {
    source: &'a Counter,
    base: &'a u64,
}
impl StateRegion for Counter {
    const PROFILE: &'static str = "test.counter/v1";
    type Invocation<'a> = Advance<'a>;
    type Completion = u64;
    fn nodes(&self) -> &[NodeId] {
        &self.0
    }
    fn compiler(ep: &dyn ExecutionProvider) -> Option<&dyn StateCompiler<Self>> {
        Some(ep.as_any()?.downcast_ref::<Mock>()?)
    }
    fn source<'a>(call: &'a Advance<'_>) -> &'a Self {
        call.source
    }
    fn validate_completion(call: &Advance<'_>, result: &u64) -> EpResult<()> {
        if *result <= *call.base {
            return Err(EpError::KernelFailed("counter did not advance".into()));
        }
        Ok(())
    }
}
impl StateCompiler<Counter> for Mock {
    fn probe(&self, _: &Counter) -> StateSupport {
        StateSupport::Whole
    }
    fn compile(&self, _: &Counter) -> EpResult<Box<dyn StateKernel<Counter>>> {
        Ok(Box::new(Increment))
    }
}
struct Increment;
impl StateKernel<Counter> for Increment {
    fn run(&self, call: &mut Advance<'_>) -> EpResult<u64> {
        call.base
            .checked_add(1)
            .ok_or_else(|| EpError::KernelFailed("counter exhausted".into()))
    }
}

#[test]
fn opaque_program_rejects_equal_foreign_ids_and_never_publishes_itself() -> anyhow::Result<()> {
    let ep = Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::Decline,
        fail_upload: None,
        pause: None,
    };
    let select = || {
        StateProgram::select(Counter([NodeId(4)]), &[&ep])
            .unwrap()
            .program
            .unwrap()
    };
    let a = select();
    let b = select();
    assert_eq!(a.region().nodes(), b.region().nodes());
    let handle = StateHandle::new(9u64);
    let ticket = handle.reserve(&handle.version()?)?;
    let base = ticket.base().get();
    assert!(
        a.dispatch(Advance {
            source: b.region(),
            base
        })
        .is_err()
    );
    let candidate = a.dispatch(Advance {
        source: a.region(),
        base,
    })?;
    assert_eq!(candidate, 10);
    assert_eq!(*handle.pin()?.get(), 9);
    ticket.cancellation().cancel();
    assert!(ticket.publish(candidate).is_err());
    assert_eq!(*handle.pin()?.get(), 9);
    let ticket = handle.reserve(&handle.version()?)?;
    let next = b.dispatch(Advance {
        source: b.region(),
        base: ticket.base().get(),
    })?;
    ticket.publish(next)?;
    assert_eq!(*handle.pin()?.get(), 10);
    Ok(())
}

#[derive(Clone)]
struct Pause {
    started: std::sync::mpsc::Sender<usize>,
    released: Arc<std::sync::Mutex<std::sync::mpsc::Receiver<EpResult<()>>>>,
}
impl StateKernel<KvRowRegion> for Pause {
    fn run(&self, call: &mut KvRowDispatch<'_>) -> EpResult<Vec<Vec<f32>>> {
        let view = call.acquire()?;
        self.started
            .send(view.value(0, 0)?.as_ptr().addr())
            .unwrap();
        let result = self
            .released
            .lock()
            .unwrap()
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        assert_eq!(view.value(0, 0)?, [3., 4.]);
        result?;
        Ok(vec![vec![3., 4., 3., 4.]; 2])
    }
}

struct PausedProvider {
    ep: Mock,
    row: std::sync::mpsc::Receiver<usize>,
    release: std::sync::mpsc::Sender<EpResult<()>>,
}

fn paused_provider() -> anyhow::Result<PausedProvider> {
    let (started, rx) = std::sync::mpsc::channel();
    let (tx, released) = std::sync::mpsc::channel();
    let ep = Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::AfterAppend,
        fail_upload: None,
        pause: Some(Pause {
            started,
            released: Arc::new(std::sync::Mutex::new(released)),
        }),
    };
    Ok(PausedProvider {
        ep,
        row: rx,
        release: tx,
    })
}

#[test]
fn cancellation_during_dispatch_defers_retirement_and_returns_the_cache() -> anyhow::Result<()> {
    use nxrt_engine::native_decode::{PagedChunk, PagedKvStore, PagedStoreBusy};
    use nxrt_session::state::{StateConflict, WriteOutcome};
    let g = fixture()?;
    let proof = || KvRowRegion::probe(&g, fixture_binding(&g, 16)).unwrap();
    let cpu = CpuExecutionProvider::new()?;
    let PausedProvider {
        ep,
        row: rx,
        release: tx,
    } = paused_provider()?;
    let store = PagedKvStore::new(PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 4,
            dtype: KvDType::F32,
        },
        3,
    ))?;
    let slow = store.bind(StateProgram::select(proof(), &[&ep])?.program.unwrap());
    let fast = store.bind(StateProgram::select(proof(), &[&cpu])?.program.unwrap());
    let q = &[0.; 4][..];
    let feeds = [("q", q), ("q2", q), ("k", &[1., 2.]), ("v", &[3., 4.])];
    let other = store.start()?;
    fast.stage(
        other.reserve(&other.version()?)?,
        KvRowInputs::unmasked(&feeds),
    )?
    .publish()?;
    let head = store.start()?;
    let before = head.pin()?;
    let ticket = head.reserve(before.version())?;
    let cancel = ticket.cancellation();
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let active = scope.spawn(|| slow.stage(ticket, KvRowInputs::unmasked(&feeds)));
        rx.recv_timeout(std::time::Duration::from_secs(10))?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        // Drop an unrelated live sequence while provider code owns the cache.
        drop(other);
        assert!(before.get().export().unwrap_err().is::<PagedStoreBusy>());
        let overlapping = fast
            .stage(
                head.reserve(before.version())?,
                KvRowInputs::unmasked(&feeds),
            )
            .err()
            .unwrap();
        assert!(overlapping.is::<PagedStoreBusy>());
        tx.send(Ok(())).unwrap();
        let err = active.join().unwrap().err().unwrap();
        assert_eq!(
            err.downcast_ref::<StateConflict>(),
            Some(&StateConflict::Cancelled)
        );
        Ok(())
    })?;
    assert_eq!(store.live_page_counts()?, (0, 0));
    assert_eq!(before.version(), &head.version()?);
    fast.stage(
        head.reserve(before.version())?,
        KvRowInputs::unmasked(&feeds),
    )?
    .publish()?;
    assert_eq!(head.pin()?.get().rows(), 1);

    // Cancel in the first member's first dispatch. Its second token must
    // never run, and the sibling must still be able to commit independently.
    let branch = head.pin()?.fork();
    let base = head.version()?;
    let fork = branch.version()?;
    let steps = [KvRowInputs::unmasked(&feeds); 2];
    let batch = slow.bind_batch(&[
        PagedChunk {
            handle: &head,
            expected: &base,
            steps: &steps,
        },
        PagedChunk {
            handle: &branch,
            expected: &fork,
            steps: &steps[..1],
        },
    ])?;
    let cancel = batch.cancellations().find(|(v, _)| *v == &base).unwrap().1;
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let active = scope.spawn(move || batch.stage());
        rx.recv_timeout(std::time::Duration::from_secs(10))?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        let retry = head.reserve(&base)?;
        tx.send(Ok(())).unwrap();
        rx.recv_timeout(std::time::Duration::from_secs(10))?;
        tx.send(Ok(())).unwrap();
        let mut outcomes = active.join().unwrap()?.into_iter();
        let cancelled = outcomes.next().unwrap();
        assert_eq!(cancelled.base, base);
        assert_eq!(
            cancelled.staged.err().unwrap().downcast_ref(),
            Some(&StateConflict::Cancelled)
        );
        let sibling = outcomes.next().unwrap();
        assert_eq!(sibling.base, fork);
        let published = sibling.staged?.publish_prefix(NonZeroUsize::MIN)?;
        assert_eq!(published.get().rows(), 2);
        assert_eq!(head.version()?, base);
        assert_eq!(branch.version()?, *published.version());
        retry.ensure_active()?;
        Ok(())
    })?;
    assert_eq!(store.live_page_counts()?, (2, 0));
    drop((head, branch));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

pub(super) fn fail_after_append(
    graph: &nxrt_ir::Graph,
) -> anyhow::Result<StateProgram<KvRowRegion>> {
    let ep = Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::AfterAppend,
        fail_upload: None,
        pause: None,
    };
    let proof = KvRowRegion::probe(graph, fixture_binding(graph, 16)).unwrap();
    Ok(StateProgram::select(proof, &[&ep])?.program.unwrap())
}

struct FailSecondRead(Box<dyn Kernel>, Arc<std::sync::atomic::AtomicUsize>);

impl Kernel for FailSecondRead {
    fn execute(
        &self,
        inputs: &[nxrt_ep_api::TensorView<'_>],
        outputs: &mut [nxrt_ep_api::TensorMut<'_>],
    ) -> EpResult<()> {
        if self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1 {
            return Err(EpError::KernelFailed(
                "injected second reader failure".into(),
            ));
        }
        self.0.execute(inputs, outputs)
    }
}

struct BoundConcat(Box<dyn Kernel>);

impl Kernel for BoundConcat {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> EpResult<Option<Vec<Vec<usize>>>> {
        let mut output = inputs[0].shape.to_vec();
        output[2] += inputs[1].shape[2];
        Ok(Some(vec![output]))
    }

    fn execute(
        &self,
        inputs: &[nxrt_ep_api::TensorView<'_>],
        outputs: &mut [nxrt_ep_api::TensorMut<'_>],
    ) -> EpResult<()> {
        self.0.execute(inputs, outputs)
    }
}

fn is_bound(op: &Node) -> bool {
    op.domain() == nxrt_ir::RUNTIME_DOMAIN && op.op_type == "BoundConcat"
}

fn bound_concat(op: &Node) -> Option<Node> {
    is_bound(op).then(|| {
        let mut node = op.clone();
        node.set_domain("");
        node.op_type = "Concat".into();
        node
    })
}

const BINARY_SIZE: usize = 1024 * 1024;

#[test]
fn restoring_a_compiled_context_borrows_inline_and_mapped_bytes() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, Graph};
    let ep = Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::ReplayConcat,
        fail_upload: None,
        pause: None,
    };
    let dir = tempfile::tempdir()?;
    let payload = vec![0xa5; BINARY_SIZE];
    std::fs::write(dir.path().join("compiled.bin"), &payload)?;
    for (embedded, bytes) in [(0, b"compiled.bin".to_vec()), (1, payload)] {
        let mut graph = Graph::new();
        graph.set_opset_import(nxrt_ir::EP_CONTEXT_DOMAIN, 1);
        let mut node = Node::new(NodeId(0), nxrt_ir::EP_CONTEXT_OP, vec![], vec![]);
        node.set_domain(nxrt_ir::EP_CONTEXT_DOMAIN);
        node.attributes
            .insert("source".into(), Attribute::String(b"test-concat".to_vec()));
        node.attributes
            .insert("embed_mode".into(), Attribute::Int(embedded));
        node.attributes
            .insert("ep_cache_context".into(), Attribute::String(bytes));
        let id = graph.insert_node(node);
        // Exclude graph construction, file setup and backend retention.
        let (result, [total, largest]) =
            super::invoke::allocation_observer::requested_bytes(|| {
                nxrt_session::load_ep_context_nodes(
                    &graph,
                    dir.path(),
                    &[(nxrt_ep_api::EpId(0), &ep)],
                )
                .map_err(anyhow::Error::from)
            });
        assert_eq!(result?.handled, [id]);
        assert!(
            total < BINARY_SIZE / 4,
            "embed_mode={embedded} requested {total} bytes (largest {largest}) for a {BINARY_SIZE}-byte binary"
        );
    }
    Ok(())
}

pub(super) fn filename_plugin() -> anyhow::Result<nxrt_session::ExecutionProviderOrder> {
    order(Fault::FilenamePlugin)
}

pub(super) fn replay_concat() -> anyhow::Result<nxrt_session::ExecutionProviderOrder> {
    order(Fault::ReplayConcat)
}

pub(super) fn rewriting(
    rewrite: fn(&mut nxrt_ir::Graph),
) -> anyhow::Result<nxrt_session::ExecutionProviderOrder> {
    order(Fault::Rewrite(rewrite))
}

pub(super) fn no_inventory() -> anyhow::Result<nxrt_session::ExecutionProviderOrder> {
    order(Fault::NoInventory)
}

fn order(fault: Fault) -> anyhow::Result<nxrt_session::ExecutionProviderOrder> {
    Ok(nxrt_session::ExecutionProviderOrder::new(Arc::new(Mock {
        inner: CpuExecutionProvider::new()?,
        fault,
        fail_upload: None,
        pause: None,
    })))
}

pub(super) fn fail_second_tensor_read(
    op: &'static str,
) -> anyhow::Result<Arc<dyn ExecutionProvider>> {
    Ok(Arc::new(Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::SecondTensorRead(op, Default::default()),
        fail_upload: None,
        pause: None,
    }))
}

pub(super) fn fail_upload_after_copy(
    armed: Arc<std::sync::atomic::AtomicBool>,
    at: Option<usize>,
) -> anyhow::Result<Arc<dyn ExecutionProvider>> {
    Ok(Arc::new(Mock {
        inner: CpuExecutionProvider::new()?,
        fault: Fault::Decline,
        fail_upload: Some((armed, at)),
        pause: None,
    }))
}

#[test]
fn a_write_without_contexts_still_requires_one_successful_append() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let bank = g.kv_state_input("bank")?;
    let x = g.input(
        "x",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), 2.into()],
    )?;
    let next = bank.append(&mut g.ops(), &x, &x)?;
    g.kv_state_output("next", &next)?;
    let graph = g.finish()?;
    let proof = || {
        KvRowRegion::native(
            &graph,
            nxrt_ir::state::NativeKvInput {
                input: graph.inputs()[0],
                capacity: 2.try_into().unwrap(),
            },
        )
        .unwrap()
        .unwrap()
    };
    let region = proof();
    assert_eq!(region.readers(), 0);
    assert_eq!(region.reader_options().count(), 0);
    let feeds = [("x", &[1., 2.][..])];
    let inputs = KvRowInputs::unmasked(&feeds);
    let bound = region.bind(0, 1, 2, 2, inputs).unwrap();
    let [k, v] = bound.step().unwrap();
    assert!(std::ptr::eq(k, v));
    assert!(region.bind(0, 1, 2, 3, inputs).is_err());
    assert!(
        region
            .bind(0, 1, 2, 2, KvRowInputs::unmasked(&[feeds[0], feeds[0]]))
            .is_err()
    );
    let mut cache = PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            dtype: KvDType::F32,
        },
        1,
    );
    let root = cache.create_sequence();
    let cpu = CpuExecutionProvider::new()?;
    for fault in [Fault::MissingAccess, Fault::QueryWidth] {
        let ep = Mock {
            inner: CpuExecutionProvider::new()?,
            fault,
            fail_upload: None,
            pause: None,
        };
        let step = PagedKvStep::new(
            StateProgram::select(proof(), &[&ep, &cpu])?
                .program
                .unwrap(),
        );
        let err = step.stage(&mut cache, root, inputs).err().unwrap();
        assert!(
            format!("{err:#}").contains("one successful append"),
            "{err:#}"
        );
        assert_eq!(cache.page_table.live_page_counts(), (0, 0));
    }
    let step = PagedKvStep::new(StateProgram::select(proof(), &[&cpu])?.program.unwrap());
    let staged = step.stage(&mut cache, root, inputs)?;
    assert!(staged.contexts().is_empty());
    assert_eq!(staged.bytes_read(), 0);
    let id = staged.commit();
    assert_eq!(cache.len(id)?, 1);
    assert_eq!(cache.len(root)?, 0);
    Ok(())
}

#[test]
fn a_borrow_requires_one_acquisition_and_cannot_stage_a_write() -> anyhow::Result<()> {
    use nxrt_ep_api::state_region::{KvRowReader, KvRowWriter};
    use nxrt_ir::state::NativeKvInput;
    struct Bank;
    impl KvRowReader for Bank {
        fn key(&self, _: usize, _: usize) -> EpResult<&[f32]> {
            Ok(&[1., 2.])
        }
        fn value(&self, _: usize, _: usize) -> EpResult<&[f32]> {
            Ok(&[3., 4.])
        }
    }
    impl KvRowWriter for Bank {
        fn append(&mut self, _: [&[f32]; 2]) -> EpResult<&dyn KvRowReader> {
            panic!("a borrowed region attempted to append")
        }
    }
    let graph = reader_graph()?;
    let proof = || {
        KvRowRegion::native(
            &graph,
            NativeKvInput {
                input: graph.inputs()[0],
                capacity: 2.try_into().unwrap(),
            },
        )
        .unwrap()
        .unwrap()
    };
    let cpu = CpuExecutionProvider::new()?;
    let feeds = [("q", &[0.; 4][..])];
    let inputs = KvRowInputs::unmasked(&feeds);
    let program = StateProgram::select(proof(), &[&cpu])?.program.unwrap();
    assert!(!program.region().appends());
    let rows = program
        .region()
        .bind(2, 1, 2, 2, inputs)
        .map_err(anyhow::Error::msg)?;
    assert_eq!(rows.read_len(), 2);
    assert!(rows.step().is_none());
    let wrong = program
        .dispatch(KvRowDispatch::for_append(&rows, &mut Bank))
        .unwrap_err();
    assert!(wrong.to_string().contains("proven effect"), "{wrong}");
    let result = program.dispatch(KvRowDispatch::for_read(&rows, &Bank))?;
    assert_eq!(result, vec![vec![3., 4., 3., 4.]; 2]);
    for fault in [Fault::MissingAccess, Fault::Duplicate] {
        let ep = Mock {
            inner: CpuExecutionProvider::new()?,
            fault,
            fail_upload: None,
            pause: None,
        };
        let program = StateProgram::select(proof(), &[&ep])?.program.unwrap();
        let rows = program
            .region()
            .bind(2, 1, 2, 2, inputs)
            .map_err(anyhow::Error::msg)?;
        let error = program
            .dispatch(KvRowDispatch::for_read(&rows, &Bank))
            .unwrap_err();
        assert!(error.to_string().contains("one history borrow"), "{error}");
    }
    Ok(())
}

fn reader_graph() -> anyhow::Result<nxrt_ir::Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let bank = g.kv_state_input("bank")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into(), 2.into()],
    )?;
    for name in ["a", "b"] {
        let y = bank.attention(&mut g.ops(), &q, None)?;
        g.output(name, &y)?;
    }
    Ok(g.finish()?)
}

#[test]
fn sessions_share_pages_until_the_last_reader_returns() -> anyhow::Result<()> {
    use nxrt_engine::native_decode::{PagedKvStore, PagedStoreBusy};
    use nxrt_session::{
        ExecutionProviderOrder,
        state::{InvocationSession, KvOwner},
    };
    use std::time::Duration;
    let store = PagedKvStore::new(PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 4,
            dtype: KvDType::F32,
        },
        2,
    ))?;
    let owner = KvOwner::with_store(2.try_into()?, Arc::new(store.clone()));
    let open = |ep: Arc<dyn ExecutionProvider>| -> anyhow::Result<_> {
        Ok(InvocationSession::new(
            reader_graph()?,
            Arc::new(nxrt_loader::WeightStore::new()),
            ExecutionProviderOrder::new(ep),
            &[("bank", owner.clone())],
        )?)
    };
    let mut cpu = open(Arc::new(CpuExecutionProvider::new()?))?;
    let seed = |s: &InvocationSession| -> anyhow::Result<_> {
        Ok(s.initial(
            "bank",
            [
                Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?,
                Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?,
            ],
        )?)
    };
    let bank = seed(&cpu)?;
    let unrelated = seed(&cpu)?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let read = |s: &mut InvocationSession| -> anyhow::Result<()> {
        let result = s.invoke(&[("q", &q)], &[("bank", &bank)])?;
        assert_eq!(result.tensor("a")?.to_vec_f32(), [3., 4., 3., 4.]);
        Ok(())
    };
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let a = paused_provider()?;
        let b = paused_provider()?;
        let first = scope.spawn(|| read(&mut open(Arc::new(a.ep))?));
        let row = a.row.recv_timeout(Duration::from_secs(5))?;
        let second = scope.spawn(|| read(&mut open(Arc::new(b.ep))?));
        // Both EPs hold a live slice into the same committed page.
        assert_eq!(row, b.row.recv_timeout(Duration::from_secs(5))?);
        drop(unrelated);
        assert_eq!(store.live_page_counts()?, (2, 0));
        assert!(store.start().err().unwrap().is::<PagedStoreBusy>());
        assert_eq!(bank.export()?[1].to_vec_f32(), [3., 4.]);
        read(&mut cpu)?;
        a.release
            .send(Err(EpError::KernelFailed("injected read failure".into())))
            .unwrap();
        let error = first.join().unwrap().unwrap_err();
        assert!(
            format!("{error:#}").contains("injected read failure"),
            "{error:#}"
        );
        assert_eq!(store.live_page_counts()?, (2, 0));
        assert!(store.start().err().unwrap().is::<PagedStoreBusy>());
        b.release.send(Ok(())).unwrap();
        second.join().unwrap()?;
        Ok(())
    })?;
    assert_eq!(store.live_page_counts()?, (1, 0));
    let reused = seed(&cpu)?;
    drop((reused, bank));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}
