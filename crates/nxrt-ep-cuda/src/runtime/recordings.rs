//! CUDA recording registry and lifetime on a single runtime stream.
//! Only capture setup can create entries. Replay and retirement resolve an
//! existing registration without minting a replacement generation.
use super::*;

// A dynamically loaded backend and its host can each mint the same numeric
// owner. A direct kernel recording must never be addressable by a wire token.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum GraphNamespace {
    Direct,
    Executor(DeviceGraphOwner),
}

/// Local callers choose a slot. Executor lookups must never substitute
/// the current generation for the one supplied by the caller.
#[derive(Clone, Copy)]
pub(super) enum Recording {
    Local(DeviceGraphSlot),
    Exact(DeviceGraphToken),
}

impl Recording {
    /// The fast path for an exact token never locks the local slot.
    fn token(
        self,
        current: impl FnOnce() -> Result<Option<DeviceGraphToken>>,
    ) -> Result<Option<DeviceGraphToken>> {
        match self {
            Self::Local(_) => current(),
            Self::Exact(token) => Ok(Some(token)),
        }
    }

    fn missing(self) -> EpError {
        let reason = match self {
            Self::Local(slot) => format!(
                "cuda_ep: cannot replay CUDA graph because no executable is installed in {slot:?}; capture on this runtime before replay"
            ),
            Self::Exact(token) => format!(
                "cuda_ep: cannot replay a retired executor-owned CUDA graph {token:?}; capture again with the issuing runtime"
            ),
        };
        EpError::KernelFailed(reason)
    }

    fn key(self) -> (GraphNamespace, DeviceGraphSlot) {
        match self {
            Self::Local(slot) => (GraphNamespace::Direct, slot),
            Self::Exact(token) => (GraphNamespace::Executor(token.owner()), token.slot()),
        }
    }
}

impl CudaRuntime {
    /// Begin capture on the EP stream after auditing the complete kernel sequence.
    pub fn begin_graph_capture(&self, kernels: &[&dyn Kernel]) -> Result<()> {
        self.begin_graph_capture_with_resources(kernels, Vec::new())
    }

    /// Begin capture with additional immutable address owners.
    pub fn begin_graph_capture_with_resources(
        &self,
        kernels: &[&dyn Kernel],
        resources: Vec<DeviceGraphResource>,
    ) -> Result<()> {
        self.begin_graph_capture_with_resources_in(DeviceGraphSlot::Primary, kernels, resources)
    }

    /// End stream capture and install the instantiated graph executable.
    pub fn end_graph_capture(&self) -> Result<()> {
        self.end_graph_capture_in(DeviceGraphSlot::Primary)
    }

    /// Abort an in-progress stream capture, discarding any half-recorded graph
    /// and returning the lifecycle to idle so a subsequent [`reset_graph`]
    /// succeeds. Used on the error path of segmented capture.
    pub fn abort_graph_capture(&self) -> Result<()> {
        self.abort_graph_capture_in(DeviceGraphSlot::Primary)
    }

    /// Launch the installed graph executable on the same EP stream.
    ///
    /// Replays every installed segment in capture order (one graph for a
    /// whole-subgraph capture).
    pub fn replay_graph(&self) -> Result<()> {
        self.replay_graph_in(DeviceGraphSlot::Primary)
    }

    /// Launch one installed segment by its zero-based capture-order index.
    pub fn replay_graph_segment(&self, index: usize) -> Result<()> {
        self.replay_graph_segment_in(DeviceGraphSlot::Primary, index)
    }

    /// Number of installed captured segments (1 for a whole-subgraph capture).
    pub fn graph_segment_count(&self) -> Result<usize> {
        self.graph_segment_count_in(DeviceGraphSlot::Primary)
    }

    /// Retain real graph/resource ownership while an isolated GPU benchmark
    /// times raw driver launches. Raw handles remain borrowed from the lease.
    #[cfg(feature = "gpu-tests")]
    pub fn benchmark_graph(&self) -> Result<CapturedGraphBenchmark> {
        self.direct_graph(DeviceGraphSlot::Primary)
            .ok_or_else(|| Recording::Local(DeviceGraphSlot::Primary).missing())?
            .benchmark_graph()
    }

    /// Snapshot successful primary-slot graph captures and executable launches.
    pub fn graph_execution_counts(&self) -> CudaGraphExecutionCounts {
        self.graph_execution_counts_in(DeviceGraphSlot::Primary)
    }

    /// Destroy the installed graph and graph-exec handles.
    ///
    /// Returns whether an executable was invalidated. Reset is rejected while a
    /// capture is active; callers must end the capture first.
    pub fn reset_graph(&self) -> Result<bool> {
        self.reset_graph_in(DeviceGraphSlot::Primary)
    }

    /// Whether this runtime currently owns an instantiated graph executable.
    pub fn has_graph_executable(&self) -> Result<bool> {
        self.has_graph_executable_in(DeviceGraphSlot::Primary)
    }

    pub(super) fn direct_graph(&self, slot: DeviceGraphSlot) -> Option<Arc<CudaGraphLifecycle>> {
        self.registered_graph(GraphNamespace::Direct, slot)
    }

    /// Slot-aware [`begin_graph_capture`](Self::begin_graph_capture).
    pub fn begin_graph_capture_in(
        &self,
        slot: DeviceGraphSlot,
        kernels: &[&dyn Kernel],
    ) -> Result<()> {
        self.begin_graph_capture_with_resources_in(slot, kernels, Vec::new())
    }

    /// Slot-aware capture with additional immutable address owners.
    pub fn begin_graph_capture_with_resources_in(
        &self,
        slot: DeviceGraphSlot,
        kernels: &[&dyn Kernel],
        resources: Vec<DeviceGraphResource>,
    ) -> Result<()> {
        self.begin_recording(
            GraphNamespace::Direct,
            slot,
            None,
            kernels,
            resources,
            || Ok(self.allocation_domain()?.provider_context_identity()),
        )
        .map(drop)
    }

    pub(crate) fn require_capture_latch(&self) -> Result<()> {
        if self.capture_error == 0 {
            return Err(EpError::KernelFailed(
                "CUDA capture validation is unavailable for this runtime; use synchronous Native Device execution or select a capture-capable provider".into(),
            ));
        }
        Ok(())
    }

    /// Slot-aware [`end_graph_capture`](Self::end_graph_capture).
    pub fn end_graph_capture_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.finish_recording(Recording::Local(slot), CaptureFinish::Install)?
            .into_result()
    }

    /// Slot-aware [`abort_graph_capture`](Self::abort_graph_capture).
    pub fn abort_graph_capture_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.finish_recording(Recording::Local(slot), CaptureFinish::Abort)?
            .into_result()
    }

    pub(super) fn installation(
        &self,
        recording: Recording,
    ) -> Result<Option<(Arc<CudaGraphLifecycle>, DeviceGraphToken)>> {
        let (namespace, slot) = recording.key();
        let Some(graph) = self.registered_graph(namespace, slot) else {
            return Ok(None);
        };
        let token = recording.token(|| graph.current_token())?;
        Ok(token.map(|token| (graph, token)))
    }

    /// Slot-aware [`replay_graph`](Self::replay_graph).
    pub fn replay_graph_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.launch_recording(Recording::Local(slot), None)
    }

    /// Slot-aware [`replay_graph_segment`](Self::replay_graph_segment).
    pub fn replay_graph_segment_in(&self, slot: DeviceGraphSlot, index: usize) -> Result<()> {
        self.launch_recording(Recording::Local(slot), Some(index))
    }

    /// Slot-aware [`graph_segment_count`](Self::graph_segment_count).
    pub fn graph_segment_count_in(&self, slot: DeviceGraphSlot) -> Result<usize> {
        self.installation(Recording::Local(slot))?
            .map_or(Ok(0), |(graph, token)| graph.segment_count(token))
    }

    /// Snapshot successful graph captures and executable launches for `slot`.
    pub fn graph_execution_counts_in(&self, slot: DeviceGraphSlot) -> CudaGraphExecutionCounts {
        let Some(graph) = self.direct_graph(slot) else {
            return CudaGraphExecutionCounts::default();
        };
        let (captures, replays) = graph.execution_counts();
        CudaGraphExecutionCounts { captures, replays }
    }

    /// Slot-aware [`reset_graph`](Self::reset_graph).
    pub fn reset_graph_in(&self, slot: DeviceGraphSlot) -> Result<bool> {
        self.reset_recording(Recording::Local(slot))
    }

    /// Slot-aware [`has_graph_executable`](Self::has_graph_executable).
    pub fn has_graph_executable_in(&self, slot: DeviceGraphSlot) -> Result<bool> {
        self.has_recording(Recording::Local(slot))
    }

    fn registered_graph(
        &self,
        namespace: GraphNamespace,
        slot: DeviceGraphSlot,
    ) -> Option<Arc<CudaGraphLifecycle>> {
        self.owned_graphs.load().get(&(namespace, slot)).cloned()
    }

    fn lock_graph_registry(&self) -> Result<std::sync::MutexGuard<'_, ()>> {
        self.owned_graphs_write.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep: owned CUDA graph registry was poisoned".into())
        })
    }

    pub(super) fn graph_for_begin(
        &self,
        namespace: GraphNamespace,
        slot: DeviceGraphSlot,
        continuation: Option<DeviceGraphToken>,
    ) -> Result<Arc<CudaGraphLifecycle>> {
        let _writer = self.lock_graph_registry()?;
        if let Some(graph) = self.registered_graph(namespace, slot) {
            return Ok(graph);
        }
        if continuation.is_some() {
            return Err(EpError::KernelFailed(
                "cuda_ep: CUDA graph continuation token names a retired executor graph".into(),
            ));
        }
        let owner = match namespace {
            GraphNamespace::Executor(owner) => owner,
            GraphNamespace::Direct => DeviceGraphOwner::new(),
        };
        let graph = Arc::new(CudaGraphLifecycle::new(self.stream.clone(), owner, slot));
        let current = self.owned_graphs.load_full();
        let mut next = (*current).clone();
        next.insert((namespace, slot), Arc::clone(&graph));
        self.owned_graphs.store(Arc::new(next));
        Ok(graph)
    }

    /// Begin capture in one executor-owned graph namespace.
    pub(crate) fn begin_owned_graph_capture_in(
        &self,
        owner: DeviceGraphOwner,
        slot: DeviceGraphSlot,
        continuation: Option<DeviceGraphToken>,
        kernels: &[&dyn Kernel],
        resources: Vec<DeviceGraphResource>,
        context: nxrt_memory_api::ProviderContextIdentity,
    ) -> Result<DeviceGraphToken> {
        self.begin_recording(
            GraphNamespace::Executor(owner),
            slot,
            continuation,
            kernels,
            resources,
            || Ok(context),
        )
    }

    pub(crate) fn record_fixed_pair_graph(
        self: &Arc<Self>,
        latch: &Arc<NativeDeviceAllocation>,
        mut resources: Vec<DeviceGraphResource>,
        context: nxrt_memory_api::ProviderContextIdentity,
        record: impl FnOnce() -> Result<()>,
    ) -> Result<CudaRecordedGraph> {
        if self.capture_error_ptr() != 0
            || latch.bytes() != size_of::<u32>()
            || latch.ptr() == 0
            || !Arc::ptr_eq(&latch.domain, &self.allocation_domain()?)
            || !std::ptr::eq(latch.runtime.as_ptr(), self.as_ref())
        {
            return Err(EpError::KernelFailed(
                "CUDA fixed replay capture requires a live four-byte latch from its exact governed runtime".into(),
            ));
        }
        resources.push(NativeDeviceAllocation::device_graph_resource(latch));
        let resources = collect_capture_resources(&[], resources, || Ok(context))?;
        self.record_detached_graph(resources, record)
    }

    pub(crate) fn record_detached_graph(
        self: &Arc<Self>,
        resources: Vec<DeviceGraphResource>,
        record: impl FnOnce() -> Result<()>,
    ) -> Result<CudaRecordedGraph> {
        let mut recorder = self.detached_graph_recorder();
        recorder.record_segment(resources, record)?;
        recorder.finish()
    }

    pub(crate) fn detached_graph_recorder(self: &Arc<Self>) -> DetachedGraphRecorder {
        let graph = CudaGraphLifecycle::new(
            self.stream.clone(),
            DeviceGraphOwner::new(),
            DeviceGraphSlot::Primary,
        );
        DetachedGraphRecorder {
            graph: Some(graph),
            continuation: None,
            runtime: Arc::clone(self),
        }
    }

    fn begin_recording(
        &self,
        namespace: GraphNamespace,
        slot: DeviceGraphSlot,
        continuation: Option<DeviceGraphToken>,
        kernels: &[&dyn Kernel],
        resources: Vec<DeviceGraphResource>,
        context: impl FnOnce() -> Result<nxrt_memory_api::ProviderContextIdentity>,
    ) -> Result<DeviceGraphToken> {
        self.require_capture_latch()?;
        crate::capture::require_subgraph_graph_capturable(kernels)?;
        let resources = collect_capture_resources(kernels, resources, context)?;
        self.begin_registered_capture(resources, |resources| {
            let graph = self.graph_for_begin(namespace, slot, continuation)?;
            // Only the local kernel API implicitly appends to its current
            // recording. An executor must supply the exact generation.
            let token = match namespace {
                GraphNamespace::Direct => graph.current_token()?,
                GraphNamespace::Executor(_) => continuation,
            };
            graph.begin(token, resources)
        })
    }

    pub(super) fn begin_registered_capture<T>(
        &self,
        resources: Vec<DeviceGraphResource>,
        begin: impl FnOnce(Vec<DeviceGraphResource>) -> Result<T>,
    ) -> Result<T> {
        if let Err(error) = self.graph_use.admit_capture() {
            retire_detached(resources);
            return Err(error);
        }
        let capture_resources = Arc::new(resources.clone());
        let recording = match begin(resources) {
            Ok(token) => token,
            Err(error) => {
                self.graph_use.release_capture();
                retire_detached(capture_resources);
                return Err(error);
            }
        };
        self.active_capture_resources.store(Some(capture_resources));
        Ok(recording)
    }

    pub(crate) fn end_owned_graph_capture(&self, token: DeviceGraphToken) -> Result<()> {
        self.settle_owned_graph_capture(token, CaptureFinish::Install)?
            .into_result()
    }

    pub(crate) fn abort_owned_graph_capture(&self, token: DeviceGraphToken) -> Result<()> {
        self.settle_owned_graph_capture(token, CaptureFinish::Abort)?
            .into_result()
    }

    pub(crate) fn settle_owned_graph_capture(
        &self,
        token: DeviceGraphToken,
        action: CaptureFinish,
    ) -> Result<CaptureCompletion> {
        self.finish_recording(Recording::Exact(token), action)
    }

    fn finish_recording(
        &self,
        recording: Recording,
        action: CaptureFinish,
    ) -> Result<CaptureCompletion> {
        let Some((graph, token)) = self.installation(recording)? else {
            return match action {
                CaptureFinish::Abort => Ok(CaptureCompletion::Idle),
                CaptureFinish::Install => Err(EpError::KernelFailed(
                    "cuda_ep: cannot end CUDA graph capture without an installation token; begin capture first".into(),
                )),
            };
        };
        Ok(self.complete_registered_capture(graph.finish(token, action)?))
    }

    pub(super) fn complete_registered_capture(
        &self,
        completion: CaptureCompletion,
    ) -> CaptureCompletion {
        if matches!(completion, CaptureCompletion::Finished(_)) {
            let resources = self.active_capture_resources.swap(None);
            self.graph_use.release_capture();
            if let Some(resources) = resources {
                retire_detached(resources);
            }
        }
        completion
    }

    pub(crate) fn replay_owned_graph(&self, token: DeviceGraphToken) -> Result<()> {
        self.launch_recording(Recording::Exact(token), None)
    }

    pub(crate) fn replay_owned_graph_segment(
        &self,
        token: DeviceGraphToken,
        index: usize,
    ) -> Result<()> {
        self.launch_recording(Recording::Exact(token), Some(index))
    }

    fn launch_recording(&self, recording: Recording, segment: Option<usize>) -> Result<()> {
        let _launch = self.graph_use.admit_replay()?;
        let (graph, token) = self
            .installation(recording)?
            .ok_or_else(|| recording.missing())?;
        match segment {
            Some(index) => graph.replay_segment(token, index),
            None => graph.replay(token),
        }
    }

    pub(crate) fn reset_owned_graph(&self, token: DeviceGraphToken) -> Result<bool> {
        self.reset_recording(Recording::Exact(token))
    }

    fn reset_recording(&self, recording: Recording) -> Result<bool> {
        // An absent executor owner has nothing to retire. Never enter the
        // capture gate on behalf of a stale token. Local slots keep their
        // runtime-wide retirement barrier even when currently empty.
        let exact = matches!(recording, Recording::Exact(_));
        if exact && !self.owned_graphs.load().contains_key(&recording.key()) {
            return Ok(false);
        }
        let _retirement = self.admit_graph_retirement()?;
        let _writer = exact.then(|| self.lock_graph_registry()).transpose()?;
        let Some((graph, token)) = self.installation(recording)? else {
            return Ok(false);
        };
        graph.reset(token).map(|(_, had_graph)| had_graph)
    }

    fn admit_graph_retirement(
        &self,
    ) -> Result<(GraphStreamAdmission<'_>, capture_gate::SynchronizingSection)> {
        let stream = self.graph_use.admit_retirement()?;
        let process = capture_gate::try_synchronizing_outside_capture().ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep: cannot reset a CUDA graph while a process capture is active or pending; retry reset after capture settles".into(),
            )
        })?;
        Ok((stream, process))
    }

    pub(crate) fn retire_owned_graphs(&self, owner: DeviceGraphOwner) -> Result<()> {
        let _writer = self.lock_graph_registry()?;
        let current = self.owned_graphs.load_full();
        for ((entry_owner, _), graph) in current.iter() {
            if *entry_owner == GraphNamespace::Executor(owner) && graph.current_token()?.is_some() {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: cannot retire graph owner {} while an installation is live",
                    owner.get()
                )));
            }
        }
        let mut next = (*current).clone();
        next.retain(|(entry_owner, _), _| *entry_owner != GraphNamespace::Executor(owner));
        self.owned_graphs.store(Arc::new(next));
        Ok(())
    }

    pub(crate) fn has_owned_graph(&self, token: DeviceGraphToken) -> Result<bool> {
        self.has_recording(Recording::Exact(token))
    }

    fn has_recording(&self, recording: Recording) -> Result<bool> {
        self.installation(recording)?
            .map_or(Ok(false), |(graph, token)| graph.has_executable(token))
    }

    pub(crate) fn retain_owned_graph_executable(
        self: &Arc<Self>,
        token: DeviceGraphToken,
    ) -> Result<nxrt_ep_api::SharedDeviceGraphExecutable> {
        let (graph, token) = self.installation(Recording::Exact(token))?.ok_or_else(|| {
            EpError::KernelFailed(
                "cuda_ep: cannot retain a retired CUDA graph installation; capture it again".into(),
            )
        })?;
        Ok(Arc::new(CudaOwnedGraphExecutable {
            installation: graph.seal(token)?,
            runtime: Arc::clone(self),
        }))
    }

    /// Counts for currently registered executor installations only. Direct
    /// kernel fixtures cannot establish that a session captured or replayed.
    #[cfg(feature = "gpu-tests")]
    pub fn executor_graph_execution_counts(&self) -> CudaGraphExecutionCounts {
        let mut total = CudaGraphExecutionCounts::default();
        for (&(owner, _), graph) in self.owned_graphs.load().iter() {
            if matches!(owner, GraphNamespace::Executor(_)) {
                let (captures, replays) = graph.execution_counts();
                total.captures += captures;
                total.replays += replays;
            }
        }
        total
    }

    /// Mutex acquisitions across the currently registered lifecycles.
    pub fn graph_lifecycle_lock_acquisition_count(&self) -> u64 {
        self.owned_graphs
            .load()
            .values()
            .map(|graph| graph.lock_acquisition_count())
            .sum()
    }

    /// Positive control for graph-lifecycle lock instrumentation.
    #[doc(hidden)]
    pub fn test_acquire_graph_lifecycle_lock(&self) -> Result<()> {
        self.graph_for_begin(GraphNamespace::Direct, DeviceGraphSlot::Primary, None)?
            .test_acquire_lock()
    }
}

#[test]
fn wire_generation_never_follows_the_local_recording() {
    let slot = DeviceGraphSlot::Primary;
    let owner = DeviceGraphOwner::new();
    let previous = DeviceGraphToken::new(owner, slot, 4);
    let current = DeviceGraphToken::new(owner, slot, 5);
    let local = Recording::Local(slot);
    let exact = Recording::Exact(previous);
    assert!(local.key() != exact.key());
    assert!(
        local
            .missing()
            .to_string()
            .contains("no executable is installed")
    );
    assert!(
        exact
            .missing()
            .to_string()
            .contains("retired executor-owned CUDA graph")
    );
    assert!(exact.key() == Recording::Exact(current).key());
    assert_eq!(local.token(|| Ok(Some(current))).unwrap(), Some(current));
    assert_eq!(local.token(|| Ok(None)).unwrap(), None);
    assert_eq!(
        exact
            .token(|| panic!("an exact replay must not look up the current generation"))
            .unwrap(),
        Some(previous)
    );
}
