//! Streaming input with exactly one end-of-input output bundle.
use super::{
    StreamOutcome, StreamRequest, StreamRun, TensorModel, TensorPacket, TensorUpload,
    transport::{self, Input, Limits, Payload, Rejected, Worker},
};
use anyhow::Result;

pub struct UploadRequest {
    pub input: String,
    pub fixed: Vec<(String, TensorPacket)>,
    pub outputs: Vec<String>,
    pub staging_bytes: usize,
    pub incoming: Limits,
    pub output_bytes: std::num::NonZeroUsize,
}

#[derive(Debug)]
pub struct TensorChunk {
    pub offset: usize,
    pub packet: TensorPacket,
}
impl Payload for TensorChunk {
    fn retained_bytes(&self) -> usize {
        self.packet.retained_bytes()
    }
}

/// Exactly the requested output order. One call cannot publish a partial bundle.
pub struct UploadResult(Vec<nxrt_session::Tensor>);
impl UploadResult {
    pub fn tensors(&self) -> &[nxrt_session::Tensor] {
        &self.0
    }
}
impl Payload for UploadResult {
    fn retained_bytes(&self) -> usize {
        self.0.iter().fold(0usize, |total, t| {
            total.saturating_add(t.try_as_host_bytes().map_or(usize::MAX, |b| b.len()))
        })
    }
}

impl StreamRequest for UploadRequest {
    type Input = TensorChunk;
    type Output = UploadResult;
    type Outcome = StreamOutcome;
    type Model = TensorModel;

    fn open<'a>(
        &'a self,
        model: &'a mut TensorModel,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        let fixed = self
            .fixed
            .iter()
            .map(|(key, value)| (key.as_str(), value.tensor()))
            .collect::<Vec<_>>();
        let outputs = self.outputs.iter().map(String::as_str).collect::<Vec<_>>();
        let upload = model.upload(&self.input, &fixed, &outputs, self.staging_bytes)?;
        let ports = transport::open(
            self.incoming,
            Limits {
                items: std::num::NonZeroUsize::MIN,
                bytes: self.output_bytes,
            },
            StreamOutcome::Failed(anyhow::anyhow!(
                "upload worker stopped, reopen the model and resend the full tensor"
            )),
        );
        Ok(StreamRun::bind(ports, move |mut owner| {
            let outcome = drive(upload, &mut owner).unwrap_or_else(StreamOutcome::Failed);
            owner.complete(outcome);
        }))
    }
}
fn drive(
    mut upload: TensorUpload<'_>,
    owner: &mut Worker<TensorChunk, UploadResult, StreamOutcome>,
) -> Result<StreamOutcome> {
    let control = owner.control();
    loop {
        let epoch = control.epoch();
        match owner.try_input() {
            Input::Pending => control.wait(epoch),
            Input::Packet(chunk) => upload.push(chunk.offset, chunk.packet.tensor())?,
            Input::Finished => break,
            Input::Cancelled => return Ok(StreamOutcome::Cancelled),
        }
    }
    let result = UploadResult(upload.finish()?);
    match owner.try_publish(result) {
        Ok(()) => Ok(StreamOutcome::Completed),
        Err(Rejected::Closed(_)) => Ok(StreamOutcome::Cancelled),
        Err(Rejected::Oversized { bytes, limit, .. }) => anyhow::bail!(
            "upload output bundle needs {bytes} bytes, increase output capacity from {limit}"
        ),
        Err(Rejected::WouldBlock(_)) => {
            anyhow::bail!("unexpected occupied output slot for one upload, reopen the model")
        }
    }
}
