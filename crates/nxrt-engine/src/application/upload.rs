//! Ordered, bounded transfer of one required tensor. Only an exact, complete
//! buffer can start a turn. No temporal semantics are inferred from the shape.
use super::{Input, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{TensorDimension, application::Port};
use nxrt_session::Tensor;

fn shape(key: &str, port: &Port) -> Result<Vec<usize>> {
    port.shape.iter().enumerate().map(|(axis, dim)| {
        let TensorDimension::Fixed(n) = dim else {
            anyhow::bail!("input {key:?} axis {axis} is dynamic, use a complete tensor or a declared streaming driver")
        };
        usize::try_from(*n).with_context(|| format!("invalid dimension {n} at {key:?} axis {axis}"))
    }).collect()
}

/// Exclusive end-only call. Dropping the upload discards all staged data.
/// The model and fixed arguments stay borrowed through finish.
pub struct TensorUpload<'a> {
    model: &'a mut TensorModel,
    key: &'a str,
    fixed: Vec<(&'a str, &'a Tensor)>,
    outputs: Vec<&'a str>,
    buffer: Tensor,
    elements: usize,
    offset: usize,
}

impl TensorModel {
    /// Select a required fixed-size port. The byte limit covers only this
    /// input's staging buffer. The source need not be opened until this returns.
    pub fn upload<'a>(
        &'a mut self,
        key: &'a str,
        fixed: &[(&'a str, &'a Tensor)],
        outputs: &[&'a str],
        max_bytes: usize,
    ) -> Result<TensorUpload<'a>> {
        let io = self.0.io();
        self.validate_outputs(outputs)?;
        let Some(Input::Tensor {
            port,
            required: true,
            minimum: None,
            ..
        }) = io.inputs.get(key)
        else {
            anyhow::bail!("choose a required data tensor for upload, got {key:?}")
        };
        for (i, &(name, tensor)) in fixed.iter().enumerate() {
            ensure!(
                name != key && !fixed[..i].iter().any(|(k, _)| *k == name),
                "duplicate input {name:?}, supply each fixed or uploaded port once"
            );
            let Some(Input::Tensor { port, minimum, .. }) = io.inputs.get(name) else {
                anyhow::bail!("unknown fixed tensor {name:?}, inspect the declared inputs")
            };
            let expected = shape(name, port)?;
            ensure!(
                tensor.dtype == crate::pipeline::workflow_value_dtype(name, &port.dtype)?
                    && tensor.shape == expected,
                "input {name:?} requires {} {expected:?}, got {:?} {:?}",
                port.dtype,
                tensor.dtype,
                tensor.shape
            );
            tensor
                .try_as_host_bytes()
                .with_context(|| format!("provide fixed input {name:?} on the host"))?;
            super::validate_minimum(name, tensor, *minimum)?;
        }
        for (name, input) in &io.inputs {
            ensure!(
                name == key
                    || !matches!(input, Input::Tensor { required: true, .. })
                    || fixed.iter().any(|(k, _)| k == name),
                "missing required fixed input {name:?}, supply it before opening the source"
            );
        }
        let dims = shape(key, port)?;
        let dtype = crate::pipeline::workflow_value_dtype(key, &port.dtype)?;
        let elements = dims
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .context("upload shape overflows host indexing, choose a smaller input")?;
        let bytes = dtype
            .checked_storage_bytes(elements)
            .context("upload size overflow, choose a smaller input")?;
        ensure!(
            !dims.is_empty() && bytes > 0 && bytes <= max_bytes && bytes <= isize::MAX as usize,
            "input {key:?} needs a nonempty nonscalar tensor of {bytes} bytes with upload budget {max_bytes}, select a fitting tensor"
        );
        let buffer = Tensor::zeros(dtype, dims)?;
        Ok(TensorUpload {
            model: self,
            key,
            fixed: fixed.to_vec(),
            outputs: outputs.to_vec(),
            buffer,
            elements,
            offset: 0,
        })
    }
}

impl TensorUpload<'_> {
    /// Contiguous row-major elements, counted from zero. Reject gaps, overlap
    /// and oversized packets without advancing the accepted prefix.
    pub fn push(&mut self, offset: usize, packet: &Tensor) -> Result<()> {
        ensure!(
            self.offset == offset,
            "{} packet starts at element {offset}, resume at {}",
            self.key,
            self.offset
        );
        let remaining = self.elements - offset;
        ensure!(
            remaining > 0,
            "{} already has all {} elements, call finish",
            self.key,
            self.elements
        );
        ensure!(
            packet.dtype == self.buffer.dtype
                && matches!(&packet.shape[..],[n] if *n>0 && *n<=remaining),
            "supply {} as a {:?} vector of 1..={remaining} elements",
            self.key,
            self.buffer.dtype
        );
        let data = packet
            .try_as_host_bytes()
            .context("provide a contiguous host packet")?;
        let width = self.buffer.dtype.byte_size();
        let next = offset + packet.shape[0];
        ensure!(
            data.len() == packet.shape[0] * width,
            "unexpected packet storage size for {}, supply contiguous elements",
            self.key
        );
        self.buffer.unique_host_bytes_mut()?[offset * width..next * width].copy_from_slice(data);
        self.offset = next;
        Ok(())
    }

    /// Execute exactly once after the entire input has been accepted.
    pub fn finish(self) -> Result<Vec<Tensor>> {
        ensure!(
            self.offset == self.elements,
            "incomplete input {:?}, received {} of {} elements, reopen the upload and supply the full tensor",
            self.key,
            self.offset,
            self.elements
        );
        let mut feeds = self.fixed;
        feeds.push((self.key, &self.buffer));
        self.model.run(&feeds, &self.outputs)
    }
}
