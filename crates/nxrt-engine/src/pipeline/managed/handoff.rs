//! Execute a quoted move and one buffered turn as a single publication.
//! Reuse the destination's normal scheduler, interpreter and graph sessions.
//! Only the committed session tables are private during execution.
use super::*;
use crate::{
    Engine, GenerateResult, SessionId,
    managed::{HandoffLimit, ManagedSessionHandoff, QuotedTransfer},
};
use nxrt_session::state::StateSlots;
use session_tables::StagedSessionWrites;
use turn_transaction::CommittedOutputState;

struct PrivateTurn {
    cells: StagedSessionWrites<(String, String), WorkflowStateValue>,
    effects: StagedSessionWrites<(String, String), u64>,
    outputs: StagedSessionWrites<(String, String, OutputStreamId), CommittedOutputState>,
    versions: HashMap<String, SessionTurnVersion>,
    slots: HashMap<String, Arc<StateSlots>>,
    publications: Rc<RefCell<Vec<WorkflowOutputPublication>>>,
    tokens: usize,
}

impl PrivateTurn {
    fn new(scope: &crate::ProcessorAllocationScope, tokens: usize) -> Self {
        Self {
            cells: StagedSessionWrites::new(scope),
            effects: StagedSessionWrites::new(scope),
            outputs: StagedSessionWrites::new(scope),
            versions: HashMap::new(),
            slots: HashMap::new(),
            publications: Rc::default(),
            tokens,
        }
    }

    // Move already funded entries, including retained output payloads.
    // Everything that can fail runs before the outer commit race.
    fn publish(
        mut self,
        engine: &mut Engine,
        id: SessionId,
        name: &str,
        control: GenerationControl,
    ) -> anyhow::Result<()> {
        let runtime = &engine.workflow;
        let worker = &runtime.worker;
        let count = engine
            .workflow_sessions
            .get_mut(&id)
            .context("missing managed handoff target")?;
        let head = self.slots.remove(name).context(
            "generation returned no committed slot frame, retry on the original session",
        )?;
        let mut backend = runtime
            .backend
            .managed
            .as_ref()
            .expect("checked managed destination")
            .borrow_mut();
        let publish_slots = backend.prepare_restore(name, Some(head))?;
        let version = runtime.prepare_session_replacement_version(name)?;
        let mut cells = worker.session_state.borrow_mut();
        let mut effects = worker.session_effects.borrow_mut();
        let mut outputs = worker.session_outputs.borrow_mut();
        let cells = cells.prepare(self.cells)?;
        let effects = effects.prepare(self.effects)?;
        let outputs = outputs.prepare(self.outputs)?;
        control.require_commit()?;
        cells.publish_replacing(|(owner, _), _| owner != name);
        effects.publish_replacing(|(owner, _), _| owner != name);
        outputs.publish_replacing(|(owner, _, _), _| owner != name);
        publish_slots();
        *count = self.tokens;
        version.publish();
        control.finish_commit();
        Ok(())
    }
}

// Exclusive access keeps the session registration and allocation scope
// stable. Restore all original tables on success, error and unwind before
// deciding whether to publish the candidate. Keep caches and counters live.
struct Mounted<'a> {
    engine: &'a mut Engine,
    id: SessionId,
    frame: &'a mut PrivateTurn,
}

impl<'a> Mounted<'a> {
    fn new(engine: &'a mut Engine, id: SessionId, frame: &'a mut PrivateTurn) -> Self {
        let mut mounted = Self { engine, id, frame };
        mounted.exchange();
        mounted
    }

    fn exchange(&mut self) {
        let runtime = &mut self.engine.workflow;
        let worker = &mut runtime.worker;
        let frame = &mut self.frame;
        let backend = runtime
            .backend
            .managed
            .as_mut()
            .expect("checked managed destination")
            .get_mut();
        let count = self
            .engine
            .workflow_sessions
            .get_mut(&self.id)
            .expect("exclusive managed turn retains its registered target");
        frame.cells.swap_table(worker.session_state.get_mut());
        frame.effects.swap_table(worker.session_effects.get_mut());
        frame.outputs.swap_table(worker.session_outputs.get_mut());
        std::mem::swap(&mut frame.versions, worker.session_turn_versions.get_mut());
        std::mem::swap(
            &mut frame.publications,
            &mut worker.last_output_publications,
        );
        backend.swap_histories(&mut frame.slots);
        std::mem::swap(&mut frame.tokens, count);
    }
}

impl Drop for Mounted<'_> {
    fn drop(&mut self) {
        self.exchange();
    }
}

impl Engine {
    pub(crate) fn generate_managed_handoff(
        &mut self,
        id: SessionId,
        source: &WorkflowRuntime,
        from: &str,
        tokens: usize,
        offer: QuotedTransfer,
        mut request: PipelineGenerateRequest,
    ) -> anyhow::Result<(ManagedSessionHandoff, GenerateResult)> {
        let name = id.to_string();
        anyhow::ensure!(
            request
                .session_id
                .as_deref()
                .is_none_or(|target| target == name),
            "handoff request targets a different session, omit the session name or specify {name}"
        );
        self.workflow.require_session_idle(&name)?;
        anyhow::ensure!(
            self.workflow.backend.managed.is_some() && self.workflow_sessions.contains_key(&id),
            "missing managed handoff target, quote a registered managed session"
        );
        let control = request.generation_control.take().unwrap_or_default();
        if control.cancellation_requested() {
            return Err(GenerationCancelled {
                boundary: GenerationBoundary::BeforeWorkflowNode,
            }
            .into());
        }
        let outer = control.clone();
        // The inner commit is provisional. Forward execution guards, but
        // only the outer publication can win the caller's commit race.
        let mut local =
            GenerationControl::from_cancellation_probe(move || outer.cancellation_requested());
        if let Some(checkpoint) = control.checkpoint.clone() {
            local = local.with_checkpoint(move |boundary| match boundary {
                GenerationBoundary::BeforeSemanticCommit
                | GenerationBoundary::BeforeOutputPublication => Ok(()),
                _ => checkpoint(boundary),
            });
        }
        let mut turn = PrivateTurn::new(&self.workflow.worker.session_allocation_scope, tokens);
        let result = {
            let mut mounted = Mounted::new(self, id, &mut turn);
            let destination = &mut mounted.engine;
            let report = destination.workflow.handoff_managed(
                &name,
                source,
                from,
                tokens,
                HandoffLimit::Quoted(offer),
            )?;
            let before = destination.workflow.session_turn_version(&name);
            let output = destination.generate_with_pipeline_request(
                request
                    .with_session_id(&name)
                    .with_generation_control(local),
            )?;
            anyhow::ensure!(
                destination.workflow.session_turn_version(&name) > before,
                "generation did not commit a managed turn, retain the source and retry"
            );
            // These tables will be moved intact. A nested writer must
            // never smuggle a second session into this replacement.
            let worker = &mut destination.workflow.worker;
            anyhow::ensure!(
                worker
                    .session_state
                    .get_mut()
                    .keys()
                    .all(|(owner, _)| owner == &name)
                    && worker
                        .session_effects
                        .get_mut()
                        .keys()
                        .all(|(owner, _)| owner == &name)
                    && worker
                        .session_outputs
                        .get_mut()
                        .keys()
                        .all(|(owner, _, _)| owner == &name),
                "private generation wrote another session, retain the source and check the workflow bindings"
            );
            (report, output)
        };
        turn.publish(self, id, &name, control)?;
        Ok(result)
    }
}
