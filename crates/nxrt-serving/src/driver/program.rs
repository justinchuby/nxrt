//! Own one SDK model per serving worker. The pool retains admission, eviction,
//! package leases and exit accounting for the full lifetime of each owner.
use super::*;
use crate::speech::Speech;
use crate::{media_input::TaskError, speech::SpeechSampling, types::AudioSpeechRequest};
use nxrt_engine::{
    AudioOutputFormat,
    application::{
        InspectedModel,
        text::{self, AudioRender, Prompt},
    },
};
use nxrt_metadata::MediaDelivery;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) struct ProgramDriver {
    pub workers: WorkerPool,
    pub parallel_policy: WorkerPolicyResolution,
    pub resources: Arc<nxrt_engine::EngineResources>,
    pub(crate) formats: Vec<(AudioOutputFormat, MediaDelivery, String)>,
    next_transaction: AtomicU64,
    capacity: Arc<Semaphore>,
    metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
}

impl ProgramDriver {
    pub fn start(
        model: InspectedModel,
        config: &crate::state::RuntimeConfig,
        control: &nxrt_engine::ModelLoadControl,
    ) -> anyhow::Result<Self> {
        let selected = model
            .resolve(None, Some((text::ID, 1)))
            .context("select exactly one text assembly interface for speech synthesis")?;
        let mut formats = Vec::new();
        for format in [
            AudioOutputFormat::Wav,
            AudioOutputFormat::PcmS16Le,
            AudioOutputFormat::PcmF32Le,
        ] {
            for delivery in [MediaDelivery::Buffered, MediaDelivery::Streaming] {
                if let Some(key) = selected.find_audio(format, delivery)? {
                    formats.push((format, delivery, key));
                }
            }
        }
        anyhow::ensure!(
            !formats.is_empty(),
            "declare a buffered or streaming audio interface on the text program"
        );
        let depth = config.max_queue_depth;
        anyhow::ensure!(
            (1..=Semaphore::MAX_PERMITS).contains(&depth),
            "select a positive max_queue_depth within Tokio's semaphore range"
        );
        let count = match config.parallel {
            crate::ParallelWorkerCount::Auto => 1,
            crate::ParallelWorkerCount::Fixed(n) => n.get(),
        };
        count
            .checked_mul(depth)
            .context("reduce --parallel or max_queue_depth to fit queue capacity")?;
        let factory = Arc::new(selected.text_worker_factory()?);
        let scope = factory.allocation_scope()?;
        let backing = WorkerBacking::admit(&scope, count, "program worker handles")?;
        let parallel_policy = WorkerPolicyResolution {
            requested: config.parallel,
            resolved: count,
            reason: concat!(
                "text program capability uses one owner by default, ",
                "explicit workers share immutable Host weights and own private sessions"
            )
            .into(),
            backing: Some(PoolBackingReport {
                retained_payload_bytes: backing.bytes(),
                startup_readiness_payload_bytes: 0,
                physical_bytes: None,
                opaque_runtime_bytes: None,
            }),
        };
        let mut starting = StartingWorkers(Some(backing.allocate()?), ModelInstanceId::allocate()?);
        for index in 0..count {
            control.check(nxrt_engine::ModelLoadPhase::LoadSession)?;
            let factory = factory.clone();
            let (commands, mut rx) = mpsc::channel(depth);
            let (worker, ()) = WorkerHandle::spawn(
                WorkerId::new(index),
                format!("nxrt-program-{index}"),
                commands,
                move || -> anyhow::Result<_> { Ok((factory.build_worker()?, ())) },
                move |mut model| {
                    while let Some(command) = rx.blocking_recv() {
                        match command {
                            DriverCommand::Shutdown => break,
                            DriverCommand::RenderAudio {
                                request,
                                revision,
                                reply,
                                mut permit,
                            } => {
                                permit.start();
                                let _metrics = crate::metrics::GenerationMetrics::start();
                                if !reply.is_closed() {
                                    let result = match revision {
                                        Some(id) => model
                                            .revision_budget()
                                            .and_then(|budget| {
                                                model.render_pcm(
                                                    request,
                                                    budget,
                                                    &|| reply.is_closed(),
                                                    id,
                                                )
                                            })
                                            .map(|(format, windows)| {
                                                Speech::Windows(format, windows)
                                            }),
                                        None => model.render_audio(request).map(Speech::Buffered),
                                    };
                                    let _ = reply.send(result);
                                }
                            }
                            _ => tracing::error!(
                                "unexpected command routed to a program audio worker"
                            ),
                        }
                    }
                },
            )
            .map_err(worker_start_error)?;
            starting.push(worker)?;
        }
        control.check(nxrt_engine::ModelLoadPhase::PublishModel)?;
        Ok(Self {
            workers: starting.commit(),
            parallel_policy,
            resources: factory.resources(),
            formats,
            next_transaction: AtomicU64::new(1),
            capacity: Arc::new(Semaphore::new(depth)),
            metrics: config.execution_metrics.clone(),
        })
    }

    pub fn statuses(&self) -> Vec<WorkerRuntimeStatus> {
        self.workers
            .statuses()
            .into_iter()
            .map(|worker| WorkerRuntimeStatus {
                worker,
                parallel_policy: self.parallel_policy.clone(),
                kv: Default::default(),
            })
            .collect()
    }

    pub async fn render(
        &self,
        request: AudioSpeechRequest,
        format: AudioOutputFormat,
        sampling: SpeechSampling,
    ) -> Result<Speech, TaskError> {
        if request.stream
            && !self
                .formats
                .iter()
                .any(|(_, delivery, _)| *delivery == MediaDelivery::Streaming)
        {
            return Err(TaskError::invalid_request(
                "buffered-only program, stream=true requires a declared raw streaming PCM output",
            ));
        }
        if sampling.requested() {
            return Err(TaskError::invalid_request(
                "a graph-owned waveform has no token-policy control, omit sampling fields",
            ));
        }
        let delivery = if request.stream {
            MediaDelivery::Streaming
        } else {
            MediaDelivery::Buffered
        };
        let interface = self
            .formats
            .iter()
            .find(|(f, d, _)| *f == format && *d == delivery)
            .map(|(_, _, key)| key.clone())
            .ok_or_else(|| {
                TaskError::invalid_request(format!(
                    "select a declared audio format, {delivery:?} {format:?} is unavailable"
                ))
            })?;
        let prompt = if request.raw_prompt {
            if !request.instructions.is_empty() {
                return Err(TaskError::invalid_request(
                    "raw_prompt=true bypasses text assembly, omit instructions",
                ));
            }
            Prompt::Assembled(request.input)
        } else {
            Prompt::Fields {
                input: request.input,
                instructions: request.instructions,
            }
        };
        let max_bytes = usize::try_from(self.resources.snapshot().resolved_limits.host_ram_bytes)
            .unwrap_or(usize::MAX);
        let revision = if request.stream {
            let transaction = self
                .next_transaction
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .map_err(|_| {
                    TaskError::submit(GenerateSubmitError::Failed(DriverFailure::internal(
                        "audio transaction space exhausted, reload this program",
                    )))
                })?;
            Some(nxrt_engine::pipeline::program::RevisionId {
                transaction,
                lineage: self.workers.model_instance().lineage(),
            })
        } else {
            None
        };
        let request = AudioRender {
            prompt,
            interface,
            max_bytes,
            max_output_units: request.max_output_units,
        };
        let fail = |e| TaskError::submit(generate_submit_worker_error(e));
        let (id, turn) = self.workers.reserve_stateless_turn().map_err(fail)?;
        let admission = self
            .capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| TaskError::submit(GenerateSubmitError::Overloaded))?;
        let sender = self.workers.sender_for(id).map_err(fail)?;
        let permit = WorkerPermit::new(admission, turn, &self.metrics);
        let (reply, response) = oneshot::channel();
        let stopped = || TaskError::submit(GenerateSubmitError::DriverStopped);
        let slot = sender.reserve().await.map_err(|_| stopped())?;
        crate::metrics::generation_queued();
        slot.send(DriverCommand::RenderAudio {
            request,
            revision,
            reply,
            permit,
        });
        response.await.map_err(|_| stopped())?.map_err(|error| {
            TaskError::submit(GenerateSubmitError::Failed(
                DriverFailure::from_engine_error(&error),
            ))
        })
    }
}
