//! Explicitly map independent complete tensor calls over a stream. This
//! host-selected operation never assumes that an axis is a temporal one.
use super::{
    StreamRequest, StreamRun, TensorModel,
    transport::{self, Input, Limits, Payload, Worker},
};
use anyhow::{Result, ensure};
use nxrt_session::Tensor;

/// A compact host tensor. Queue credit never hides a larger backing view.
#[derive(Debug)]
pub struct TensorPacket(Tensor);
impl TensorPacket {
    pub fn copy(tensor: &Tensor) -> Result<Self> {
        Ok(Self(Tensor::from_raw(
            tensor.dtype,
            tensor.shape.clone(),
            tensor.try_as_host_bytes()?,
        )?))
    }

    pub fn into_tensor(self) -> Tensor {
        self.0
    }

    pub fn tensor(&self) -> &Tensor {
        &self.0
    }
}
impl Payload for TensorPacket {
    fn retained_bytes(&self) -> usize {
        self.0
            .try_as_host_bytes()
            .map_or(usize::MAX, |bytes| bytes.len())
    }
}

#[derive(Debug)]
pub enum StreamOutcome {
    Completed,
    Cancelled,
    Failed(anyhow::Error),
}

/// Each packet starts fresh. Outputs have the same order as accepted inputs.
pub struct TensorMap {
    pub input: String,
    pub output: String,
    pub incoming: Limits,
    pub outgoing: Limits,
}

type Owner = Worker<TensorPacket, TensorPacket, StreamOutcome>;
impl StreamRequest for TensorMap {
    type Model = TensorModel;
    type Input = TensorPacket;
    type Output = TensorPacket;
    type Outcome = StreamOutcome;

    fn open<'a>(
        &'a self,
        model: &'a mut TensorModel,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        let ports = &model.0.io().inputs;
        ensure!(
            ports.len() == 1 && ports.contains_key(&self.input),
            "tensor map needs one input {:?}, inspect available inputs {:?}",
            self.input,
            ports.keys()
        );
        model.validate_outputs(&[&self.output])?;
        let endpoints = transport::open(
            self.incoming,
            self.outgoing,
            StreamOutcome::Failed(anyhow::anyhow!("tensor worker stopped, reopen the model")),
        );
        Ok(StreamRun::bind(endpoints, move |mut worker| {
            let outcome = self
                .drive(model, &mut worker)
                .unwrap_or_else(StreamOutcome::Failed);
            worker.complete(outcome);
        }))
    }
}
impl TensorMap {
    fn drive(&self, model: &mut TensorModel, owner: &mut Owner) -> Result<StreamOutcome> {
        let control = owner.control();
        loop {
            let epoch = control.epoch();
            let packet = match owner.try_input() {
                Input::Pending => {
                    control.wait(epoch);
                    continue;
                }
                Input::Finished => return Ok(StreamOutcome::Completed),
                Input::Cancelled => return Ok(StreamOutcome::Cancelled),
                Input::Packet(packet) => packet,
            };
            let mut outputs = model.run(&[(&self.input, packet.tensor())], &[&self.output])?;
            drop(packet);
            let Some(tensor) = outputs.pop() else {
                anyhow::bail!(
                    "tensor map omitted output {:?}, inspect workflow conditions",
                    self.output
                )
            };
            if owner
                .publish_interruptible(
                    TensorPacket(tensor),
                    format_args!("output {:?}", self.output),
                )?
                .is_break()
            {
                return Ok(StreamOutcome::Cancelled);
            }
        }
    }
}

impl super::StreamRunner<super::FiniteModel> {
    /// Run on the stream owner. Only compact host buffers cross the thread boundary.
    pub fn run_tensors(
        &mut self,
        projection: Option<String>,
        inputs: Vec<(String, TensorPacket)>,
        outputs: Vec<String>,
    ) -> Result<Vec<TensorPacket>> {
        self.call(move |model| {
            let inputs = inputs
                .iter()
                .map(|(name, packet)| (name.as_str(), packet.tensor()))
                .collect::<Vec<_>>();
            let outputs = outputs.iter().map(String::as_str).collect::<Vec<_>>();
            match projection {
                Some(key) => model.run_projection(&key, &inputs, &outputs),
                None => model.run(&inputs, &outputs),
            }?
            .iter()
            .map(TensorPacket::copy)
            .collect()
        })
    }
}
