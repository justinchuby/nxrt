//! Live previews use a separate terminal outcome. The outcome is never queued
//! behind a held payload and is independent of the cancellation request.
use super::{
    PreviewModel, StreamRequest, StreamRun, TensorPacket,
    transport::{self, Limits, Payload, Worker},
};
use crate::pipeline::{
    GenerationBoundary, GenerationCancelled, TurnTransaction, TurnTransactionOutcome,
    TypedRevisionEnvelope, WorkflowNodeHost, WorkflowNodeRequest,
    WorkflowOutputPublication as Frame,
};
use anyhow::{Result, ensure};

pub struct Preview {
    pub inputs: Vec<(String, TensorPacket)>,
    pub journal: Limits,
    pub queue: Limits,
}

/// Fixed arguments only. No incremental input channel can be used.
pub enum NoInput {}
impl Payload for NoInput {
    fn retained_bytes(&self) -> usize {
        match *self {}
    }
}

#[derive(Debug)]
pub struct PreviewOutcome {
    pub resolution: Option<TurnTransactionOutcome>,
    pub error: Option<anyhow::Error>,
}

pub type Revision = TypedRevisionEnvelope<nxrt_session::Tensor>;
impl Payload for Revision {
    fn retained_bytes(&self) -> usize {
        self.payload
            .as_ref()
            .map_or(0, |p| p.try_as_host_bytes().map_or(usize::MAX, |b| b.len()))
    }
}
type Writer = Worker<NoInput, Revision, PreviewOutcome>;

struct Sink<'a> {
    owner: &'a mut Writer,
    resolution: Option<TurnTransactionOutcome>,
}

impl StreamRequest for Preview {
    type Input = NoInput;
    type Output = Revision;
    type Outcome = PreviewOutcome;
    type Model = PreviewModel;

    fn open<'a>(
        &'a self,
        model: &'a mut PreviewModel,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        let tensors = self
            .inputs
            .iter()
            .map(|(key, value)| (key.as_str(), value.tensor()))
            .collect::<Vec<_>>();
        let plan = model.0.publication_plan(&tensors)?;
        let mut ports = transport::open(
            self.queue,
            self.queue,
            PreviewOutcome {
                resolution: None,
                error: Some(anyhow::anyhow!(
                    "preview worker stopped before resolution, discard the preview and reopen the model"
                )),
            },
        );
        ports.sender.finish();
        Ok(StreamRun::bind(ports, move |mut owner| {
            let mut sink = Sink {
                owner: &mut owner,
                resolution: None,
            };
            let error = plan.execute_preview(self.journal, &mut sink).err();
            let resolution = sink.resolution;
            owner.complete(PreviewOutcome { resolution, error });
        }))
    }
}

impl WorkflowNodeHost for Sink<'_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        &[]
    }
    fn execute_contract_node(&mut self, _: WorkflowNodeRequest<'_>) -> Result<bool> {
        Ok(false)
    }
    fn supports_provisional_output_publications(&self) -> bool {
        true
    }
    fn before_turn_commit(&mut self, _: &TurnTransaction) -> Result<()> {
        ensure!(
            !self.owner.control().cancelled(),
            GenerationCancelled {
                boundary: GenerationBoundary::BeforeSemanticCommit
            }
        );
        Ok(())
    }
    fn publish_provisional_output_publications(&mut self, frames: &[Frame]) -> Result<()> {
        for frame in frames {
            let Frame::Revision(revision) = frame else {
                anyhow::bail!(
                    "expected a provisional revision, use committed journal delivery for events"
                )
            };
            let value = revision.map_payload(|p| {
                let shape = p
                    .shape()
                    .iter()
                    .map(|&d| usize::try_from(d))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(nxrt_session::Tensor::from_raw(
                    p.dtype(),
                    shape,
                    p.as_raw_bytes()?,
                )?)
            })?;
            if self
                .owner
                .publish_interruptible(value, "revision")?
                .is_break()
            {
                return Err(GenerationCancelled {
                    boundary: GenerationBoundary::BeforeOutputPublication,
                }
                .into());
            }
        }
        Ok(())
    }
    fn turn_committed(&mut self, outcome: TurnTransactionOutcome) {
        self.resolution = Some(outcome);
    }
    fn turn_aborted(&mut self, outcome: TurnTransactionOutcome) {
        self.resolution = Some(outcome);
    }
}
