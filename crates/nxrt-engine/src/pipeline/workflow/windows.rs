//! Pipeline counted loops over stable prefixes. Only the owning thread
//! publishes output or calls the application. Workers own disjoint sessions.
use super::*;
use native_publication::{end_workflow_loop, loop_plan};
use nxrt_metadata::WorkflowWindowEdge as Edge;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, TrySendError};
use std::time::Duration;

// This flag only stops outstanding work after the owner stops accepting
// packets. Workers never poll user callbacks or decide turn outcomes.
struct StageHost<'a> {
    stopped: &'a AtomicBool,
    first: bool,
}

#[derive(Debug, thiserror::Error)]
#[error("window owner stopped accepting output")]
struct StageStopped;

impl WorkflowNodeHost for StageHost<'_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        &[]
    }

    fn execute_contract_node(&mut self, _: WorkflowNodeRequest<'_>) -> anyhow::Result<bool> {
        Ok(false)
    }

    fn observe_boundary(&mut self, _: GenerationBoundary) -> anyhow::Result<()> {
        self.check_wait()
    }

    fn first_window(&self) -> bool {
        self.first
    }

    fn check_wait(&self) -> anyhow::Result<()> {
        if self.stopped.load(Ordering::Relaxed) {
            return Err(StageStopped.into());
        }
        Ok(())
    }
}

fn receive_output(
    rx: &mpsc::Receiver<Packet>,
    host: &Option<&mut dyn WorkflowNodeHost>,
) -> anyhow::Result<Option<Packet>> {
    if host.is_none() {
        return Ok(rx.recv().ok());
    }
    loop {
        if let Some(host) = host.as_deref() {
            host.check_wait()?;
        }
        match rx.recv_timeout(Duration::from_millis(10)) {
            Ok(packet) => return Ok(Some(packet)),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
        }
    }
}

struct StageStats {
    invocations: u64,
    iterations: u64,
    runs: BTreeMap<String, u64>,
    elapsed: BTreeMap<String, u128>,
}

struct Packet {
    shape: Vec<i64>,
    dtype: DataType,
    bytes: Vec<u8>,
    end: usize,
    grant: crate::ProcessorExternalAdmission,
}
impl Packet {
    fn read(
        scope: &crate::ProcessorAllocationScope,
        values: &PipelineTensors,
        name: &str,
    ) -> anyhow::Result<Self> {
        let v = values
            .get(name)
            .with_context(|| format!("missing pipeline binding '{name}'"))?;
        let data = v.as_raw_bytes()?;
        let grant =
            scope.reserve_external(data.len() as u64, crate::ProcessorAllocationRole::Scratch)?;
        Ok(Self {
            shape: v.shape().to_vec(),
            dtype: v.dtype(),
            bytes: data.to_vec(),
            end: 0,
            grant,
        })
    }
    fn delta(
        scope: &crate::ProcessorAllocationScope,
        values: &PipelineTensors,
        key: &str,
        from: usize,
        end: usize,
        total: usize,
    ) -> anyhow::Result<Self> {
        let v = values
            .get(key)
            .with_context(|| format!("missing pipeline carry '{key}'"))?;
        anyhow::ensure!(
            v.shape().first() == Some(&(total as i64)) && from <= end && end <= total && total > 0,
            "pipeline carry '{key}' must have {total} rows, got {:?}",
            v.shape()
        );
        let bytes = v.as_raw_bytes()?;
        let width = bytes.len() / total;
        let data = &bytes[from * width..end * width];
        let grant =
            scope.reserve_external(data.len() as u64, crate::ProcessorAllocationRole::Scratch)?;
        Ok(Self {
            shape: v.shape().to_vec(),
            dtype: v.dtype(),
            bytes: data.to_vec(),
            end,
            grant,
        })
    }
    fn unpack(self) -> anyhow::Result<Value> {
        Ok(Value::from_raw_bytes(self.bytes, &self.shape, self.dtype)?
            .with_owner(Arc::new(self.grant))?)
    }
}

fn required(edge: &Edge, index: usize, total: usize) -> usize {
    edge.first
        .get()
        .saturating_add(index.saturating_mul(edge.stride.get()))
        .min(total)
}

fn terminal(node: &WorkflowNode) -> anyhow::Result<(&WorkflowNode, &str, WorkflowNode)> {
    let WorkflowNode::Sequence { nodes } = loop_plan(node)?.body else {
        anyhow::bail!("pipeline requires a terminal sequence")
    };
    let Some((
        emit @ WorkflowNode::Emit {
            value,
            mode: WorkflowEmitMode::Append,
            when: None,
            valid_length: None,
            ..
        },
        body,
    )) = nodes.split_last()
    else {
        anyhow::bail!("pipeline requires an unconditional terminal append")
    };
    Ok((
        emit,
        value,
        WorkflowNode::Sequence {
            nodes: body.to_vec(),
        },
    ))
}

impl WorkflowRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_windows(
        &self,
        nodes: &[WorkflowNode],
        workflow: &WorkflowSpec,
        values: &mut PipelineTensors,
        symbols: &mut HashMap<String, i64>,
        dynamic: &HashSet<String>,
        count: usize,
        emits: &mut HashMap<String, usize>,
        refs: &mut HashMap<String, String>,
        overrides: &HashMap<String, String>,
        journal: &mut Option<OutputPublicationJournal>,
        telemetry: &mut WorkflowRunTelemetry,
        host: &mut Option<&mut dyn WorkflowNodeHost>,
    ) -> anyhow::Result<()> {
        let edges = &workflow.manifest.window_edges;
        let start = nodes
            .len()
            .checked_sub(edges.len() + 1)
            .context("window pipeline lacks a source loop")?;
        anyhow::ensure!(
            count == 1
                && overrides.is_empty()
                && workflow.effects.is_empty()
                && !workflow_carries_session_state(workflow),
            "window pipeline requires a single invocation without effects, session state or overrides"
        );
        let (setup, loops) = nodes.split_at(start);
        let source = loop_plan(&loops[0])?;
        let (emit, output, _) = terminal(loops.last().unwrap())?;
        let mut claimed = BTreeSet::new();
        let mut stages = Vec::new();
        anyhow::ensure!(
            nodes.len() == workflow.steps.len(),
            "window pipeline requires flat top-level steps"
        );
        for (i, edge) in edges.iter().enumerate() {
            let plan = loop_plan(&loops[i])?;
            let carry = plan
                .carried
                .iter()
                .find(|c| c.cell == edge.cell)
                .with_context(|| format!("pipeline producer does not carry '{}'", edge.cell))?;
            let mut names = BTreeSet::new();
            collect_program_components(&workflow.steps[start + i + 1..start + i + 2], &mut names);
            anyhow::ensure!(
                names.is_disjoint(&claimed),
                "window pipeline stages must own separate components"
            );
            claimed.extend(names.iter().cloned());
            stages.push((names, carry.next.clone()));
        }
        let mut upstream = BTreeSet::new();
        collect_program_components(&workflow.steps[..=start], &mut upstream);
        anyhow::ensure!(
            claimed.is_disjoint(&upstream),
            "window pipeline cannot share mutable components with its source"
        );
        for n in setup {
            self.run_workflow_node(
                n, workflow, values, symbols, dynamic, count, emits, refs, overrides, journal,
                telemetry, host,
            )?;
        }
        let total = self.begin_workflow_loop(
            &source, workflow, values, symbols, dynamic, count, emits, refs, overrides, journal,
            telemetry, host,
        )?;
        if let Some(h) = host.as_deref_mut() {
            h.observe_boundary(GenerationBoundary::AfterLoopSetup)?;
        }
        let imports = edges
            .iter()
            .map(|edge| {
                edge.inputs
                    .iter()
                    .map(|k| {
                        Ok((
                            k.clone(),
                            Packet::read(&self.worker.session_allocation_scope, values, k)?,
                        ))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let components = self.backend.native_components.as_ref().unwrap();
        let stopped = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let stopped = &stopped;
            let (tx, mut rx) = mpsc::sync_channel(1);
            let mut workers = Vec::new();
            for (i, ((names, key), inputs)) in stages.into_iter().zip(imports).enumerate() {
                let (next, receiver) = mpsc::sync_channel(1);
                let models = self
                    .backend
                    .models
                    .sibling(self.backend.models.assets.directory.clone(), &names);
                let allocation = self.worker.session_allocation_scope.clone();
                let plan = self.plan.clone();
                let set = components.borrow_mut().take_stage(&names);
                let mut bindings = symbols.clone();
                workers.push(scope.spawn(move || {
                    let mut engine = WorkflowRuntime {
                        plan,
                        worker: runtime_state::WorkerRuntimeState::new(allocation),
                        backend: runtime_state::WorkerBackend::new(models, Some(RefCell::new(set))),
                    };
                    let result = engine.drive_window(
                        &loops[i + 1],
                        &edges[i..],
                        total,
                        inputs,
                        &key,
                        &mut bindings,
                        dynamic,
                        rx,
                        next,
                        &mut StageHost {
                            stopped,
                            first: false,
                        },
                    );
                    let set =
                        std::rc::Rc::into_inner(engine.backend.native_components.take().unwrap())
                            .unwrap()
                            .into_inner();
                    (set, result)
                }));
                rx = receiver;
            }
            let result = (|| {
                let mut index = 0;
                let key = &source
                    .carried
                    .iter()
                    .find(|c| c.cell == edges[0].cell)
                    .context("window source missing carry")?
                    .next;
                for step in 0..total {
                    anyhow::ensure!(
                        self.advance_workflow_loop(
                            &source, workflow, step, values, symbols, dynamic, count, emits, refs,
                            overrides, journal, telemetry, host
                        )?,
                        "pipeline source stopped before its declared extent"
                    );
                    let mut deliver = |packet: Packet,
                                       values: &mut PipelineTensors,
                                       host: &mut Option<&mut dyn WorkflowNodeHost>|
                     -> anyhow::Result<()> {
                        values.insert(output.to_owned(), packet.unpack()?);
                        self.run_workflow_node(
                            emit, workflow, values, symbols, dynamic, count, emits, refs,
                            overrides, journal, telemetry, host,
                        )
                    };
                    while let Ok(packet) = rx.try_recv() {
                        deliver(packet, values, host)?;
                    }
                    if step + 1 == required(&edges[0], index, total) {
                        let from = if index == 0 {
                            0
                        } else {
                            required(&edges[0], index - 1, total)
                        };
                        let mut packet = Packet::delta(
                            &self.worker.session_allocation_scope,
                            values,
                            key,
                            from,
                            step + 1,
                            total,
                        )?;
                        loop {
                            match tx.try_send(packet) {
                                Ok(()) => break,
                                Err(TrySendError::Disconnected(_)) => {
                                    anyhow::bail!("pipeline consumer stopped")
                                }
                                Err(TrySendError::Full(p)) => {
                                    if let Some(host) = host.as_deref() {
                                        host.check_wait()?;
                                    }
                                    packet = p;
                                    if let Ok(p) =
                                        rx.recv_timeout(std::time::Duration::from_millis(2))
                                    {
                                        deliver(p, values, host)?;
                                    }
                                }
                            }
                        }
                        index += 1;
                    }
                }
                end_workflow_loop(&source, values);
                drop(tx);
                while let Some(packet) = receive_output(&rx, host)? {
                    values.insert(output.to_owned(), packet.unpack()?);
                    self.run_workflow_node(
                        emit, workflow, values, symbols, dynamic, count, emits, refs, overrides,
                        journal, telemetry, host,
                    )?;
                }
                Ok(())
            })();
            if result.is_err() {
                stopped.store(true, Ordering::Relaxed);
            }
            drop(rx);
            let mut error = None;
            for worker in workers {
                let (set, outcome) = worker.join().expect("window worker panicked");
                components.borrow_mut().return_stage(set);
                match outcome {
                    Err(e) if e.is::<StageStopped>() => {}
                    Err(e) => {
                        if error.is_none() {
                            error = Some(e);
                        }
                    }
                    Ok(stats) => {
                        telemetry.component_invocations += stats.invocations;
                        telemetry.loop_iterations += stats.iterations;
                        for (k, n) in stats.runs {
                            *telemetry.stage_runs.entry(k).or_default() += n;
                        }
                        for (k, n) in stats.elapsed {
                            *telemetry.stage_elapsed_ns.entry(k).or_default() += n;
                        }
                    }
                }
            }
            if let Some(e) = error {
                return Err(e);
            }
            result
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_window(
        &self,
        node: &WorkflowNode,
        edges: &[Edge],
        total: usize,
        inputs: Vec<(String, Packet)>,
        key: &str,
        symbols: &mut HashMap<String, i64>,
        dynamic: &HashSet<String>,
        rx: mpsc::Receiver<Packet>,
        tx: mpsc::SyncSender<Packet>,
        stage: &mut StageHost<'_>,
    ) -> anyhow::Result<StageStats> {
        let mut values = inputs
            .into_iter()
            .map(|(k, v)| Ok((k, v.unpack()?)))
            .collect::<anyhow::Result<PipelineTensors>>()?;
        let mut plan = loop_plan(node)?;
        let trimmed;
        let output = if let Some(next) = edges.get(1) {
            &plan
                .carried
                .iter()
                .find(|c| c.cell == next.cell)
                .context("pipeline missing carry")?
                .next
        } else {
            let (_, name, body) = terminal(node)?;
            trimmed = body;
            plan.body = &trimmed;
            name
        };
        let mut telemetry = WorkflowRunTelemetry::started(false);
        let mut emits = HashMap::new();
        let mut refs = HashMap::new();
        let workflow = &self.plan.workflow;
        let limit = self.begin_workflow_loop(
            &plan,
            workflow,
            &mut values,
            symbols,
            dynamic,
            1,
            &mut emits,
            &mut refs,
            &HashMap::new(),
            &mut None,
            &mut telemetry,
            &mut Some(stage),
        )?;
        let edge = &edges[0];
        let expected = if total == 0 {
            0
        } else {
            1 + total
                .saturating_sub(edge.first.get())
                .div_ceil(edge.stride.get())
        };
        anyhow::ensure!(
            limit == expected,
            "window input '{key}' requires {expected} iterations, got {limit}"
        );
        let mut stable = 0;
        let mut _prefix_grant = None;
        let mut sent = 0;
        'windows: for i in 0..limit {
            stage.first = i == 0;
            let need = required(edge, i, total);
            while need > stable {
                let Ok(packet) = rx.recv() else {
                    // The upstream owner reports the original cancellation or
                    // failure. Never replace it with a channel-close error.
                    break 'windows;
                };
                if stable == 0 {
                    let bytes = Value::checked_element_count(&packet.shape)?
                        .checked_mul(packet.dtype.byte_size())
                        .context("pipeline input exceeds host address space")?;
                    _prefix_grant =
                        Some(self.worker.session_allocation_scope.reserve_external(
                            bytes as u64,
                            crate::ProcessorAllocationRole::Scratch,
                        )?);
                    values.insert(key.to_owned(), Value::empty(&packet.shape, packet.dtype)?);
                }
                let dest = values.get(key).with_context(|| {
                    format!("pipeline binding '{key}' was consumed before its last window")
                })?;
                anyhow::ensure!(
                    dest.shape() == packet.shape
                        && dest.dtype() == packet.dtype
                        && packet.end > stable,
                    "invalid pipeline delta for '{key}'"
                );
                dest.write_raw_bytes_at(stable * (dest.numel() / total), &packet.bytes)?;
                stable = packet.end;
            }
            anyhow::ensure!(
                self.advance_workflow_loop(
                    &plan,
                    workflow,
                    i,
                    &mut values,
                    symbols,
                    dynamic,
                    1,
                    &mut emits,
                    &mut refs,
                    &HashMap::new(),
                    &mut None,
                    &mut telemetry,
                    &mut Some(stage)
                )?,
                "window loop ended before its bound"
            );
            let packet = if edges.len() > 1 {
                let end = if need == total {
                    total
                } else {
                    need.saturating_sub(edge.hold_back)
                };
                if end == sent {
                    continue;
                }
                let packet = Packet::delta(
                    &self.worker.session_allocation_scope,
                    &values,
                    output,
                    sent,
                    end,
                    total,
                )?;
                sent = end;
                packet
            } else {
                Packet::read(&self.worker.session_allocation_scope, &values, output)?
            };
            if tx.send(packet).is_err() {
                break;
            }
        }
        Ok(StageStats {
            invocations: telemetry.component_invocations,
            iterations: telemetry.loop_iterations,
            runs: telemetry.stage_runs,
            elapsed: telemetry.stage_elapsed_ns,
        })
    }
}

#[test]
fn window_wait_polls_cancellation_without_extra_checkpoints() {
    use std::sync::atomic::AtomicUsize;
    let polls = AtomicUsize::new(0);
    let control = GenerationControl::from_cancellation_probe(move || {
        polls.fetch_add(1, Ordering::Relaxed) > 0
    })
    .with_checkpoint(|_| panic!("waiting must not generate application checkpoints"));
    let mut host = ControlledWorkflowHost {
        inner: &mut None,
        control: &control,
    };
    let (tx, rx) = mpsc::sync_channel(1);
    let error = receive_output(&rx, &Some(&mut host))
        .err()
        .expect("cancel while the producer is still connected");
    assert!(error.is::<GenerationCancelled>(), "{error:#}");
    drop(tx);
    assert!(receive_output(&rx, &None).unwrap().is_none());
}

#[test]
fn window_stage_stops_at_the_next_node_after_owner_failure() {
    let stopped = AtomicBool::new(false);
    let mut stage = StageHost {
        stopped: &stopped,
        first: false,
    };
    stage
        .observe_boundary(GenerationBoundary::BeforeWorkflowNode)
        .unwrap();
    stopped.store(true, Ordering::Relaxed);
    let error = stage
        .observe_boundary(GenerationBoundary::BeforeWorkflowNode)
        .unwrap_err();
    assert!(error.is::<StageStopped>());
}
