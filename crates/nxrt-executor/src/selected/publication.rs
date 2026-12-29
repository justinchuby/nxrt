//! Publication is independent of the number of regions that produced the
//! values. Build directly into the requested representation. The owning
//! collection escapes only after execution, validation and cleanup succeed.
use super::*;

pub struct RegionOutputs<'a>(Destination<'a>);

enum Destination<'a> {
    Tensors(&'a mut Vec<Tensor>, &'static str),
    Values(&'a mut Vec<SessionOutput>),
    Bound(&'a mut crate::DeviceBindingOutputs),
    AllBound,
}

impl RegionOutputs<'_> {
    pub fn tensors<E>(
        count: usize,
        operation: &'static str,
        execute: impl FnOnce(RegionOutputs<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Vec<Tensor>, E> {
        let mut outputs = Vec::with_capacity(count);
        execute(RegionOutputs(Destination::Tensors(&mut outputs, operation)))?;
        Ok(outputs)
    }

    pub fn values<E>(
        count: usize,
        execute: impl FnOnce(RegionOutputs<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<Vec<SessionOutput>, E> {
        let mut outputs = Vec::with_capacity(count);
        execute(RegionOutputs(Destination::Values(&mut outputs)))?;
        Ok(outputs)
    }

    pub fn bound<E>(
        count: usize,
        execute: impl FnOnce(RegionOutputs<'_>) -> std::result::Result<(), E>,
    ) -> std::result::Result<crate::DeviceBindingOutputs, E> {
        let mut outputs = crate::DeviceBindingOutputs::with_capacity(count);
        execute(RegionOutputs::device(&mut outputs))?;
        Ok(outputs)
    }

    pub(super) fn device(outputs: &mut crate::DeviceBindingOutputs) -> RegionOutputs<'_> {
        RegionOutputs(Destination::Bound(outputs))
    }

    /// Tensor-only consumers need an actionable error before any kernel runs.
    pub(super) fn tensor_operation(&self) -> Option<&'static str> {
        match &self.0 {
            Destination::Values(_) => None,
            Destination::Tensors(_, operation) => Some(operation),
            Destination::Bound(_) => Some("run_with_device_bindings"),
            Destination::AllBound => Some("execution with all outputs bound"),
        }
    }

    pub(super) fn requires_bound_outputs(&self) -> bool {
        matches!(self.0, Destination::AllBound)
    }

    pub(super) fn all_bound() -> Self {
        Self(Destination::AllBound)
    }

    pub fn push_tensor(&mut self, tensor: Tensor) -> Result<()> {
        match &mut self.0 {
            Destination::Tensors(values, _) => values.push(tensor),
            Destination::Values(values) => values.push(SessionOutput::Tensor(tensor)),
            Destination::Bound(values) => values.push(Some(tensor)),
            Destination::AllBound => return Err(RuntimeError::Internal(
                "scoped region returned an owned tensor while all output ports were bound. Check the compiled output bindings".into(),
            )),
        }
        Ok(())
    }

    pub fn push_bound(&mut self) -> Result<()> {
        match &mut self.0 {
            Destination::Bound(values) => values.push(None),
            Destination::AllBound => {}
            _ => return Err(RuntimeError::Internal(
                "an unbound invocation suppressed a graph output. Check the output binding plan"
                    .into(),
            )),
        }
        Ok(())
    }

    pub(super) fn push_value(&mut self, value: SessionOutput) -> Result<()> {
        match &mut self.0 {
            Destination::Values(values) => values.push(value),
            _ => return Err(RuntimeError::SequenceOp {
                op: "<graph output>".into(),
                reason: "tensor execution cannot return a container graph output. Use InferenceSession::run_outputs with owned Tensor inputs to preserve it.".into(),
            }),
        }
        Ok(())
    }

    /// Byte-backed copies get fresh storage from the plan. Immutable string
    /// payloads can be shared by both direct and routed results.
    pub fn copy_host_tensor(
        allocator: &crate::HostTensorAllocator,
        tensor: &Tensor,
    ) -> Result<Tensor> {
        if tensor.dtype == DataType::String {
            Ok(tensor.try_clone()?)
        } else {
            Ok(allocator.copy_tensor(tensor)?)
        }
    }

    /// Only the first occurrence consumes the producer or requests a readback.
    /// Apply invocation-local accounting and release policy to each fresh copy.
    pub fn repeat(
        &mut self,
        first: usize,
        allocator: &crate::HostTensorAllocator,
        finish: impl FnOnce(Tensor) -> Tensor,
    ) -> Result<()> {
        let duplicate = |tensor: &Tensor| Self::copy_host_tensor(allocator, tensor).map(finish);
        let missing = || {
            RuntimeError::Internal(format!(
                "repeated output references unpublished slot {first}. Rebuild the graph output order"
            ))
        };
        let value = match &mut self.0 {
            Destination::Tensors(values, _) => {
                values.push(duplicate(values.get(first).ok_or_else(missing)?)?);
                return Ok(());
            }
            Destination::Bound(values) => {
                let previous = values.get(first).ok_or_else(missing)?;
                values.push(previous.as_ref().map(duplicate).transpose()?);
                return Ok(());
            }
            Destination::Values(values) => values.get(first).ok_or_else(missing)?,
            Destination::AllBound => return Ok(()),
        };
        let copy = match value {
            SessionOutput::Tensor(tensor) => SessionOutput::Tensor(duplicate(tensor)?),
            SessionOutput::Sequence(sequence) => SessionOutput::Sequence(sequence.clone()),
            SessionOutput::MapSequence(maps) => SessionOutput::MapSequence(maps.clone()),
            SessionOutput::Map(map) => SessionOutput::Map(map.clone()),
        };
        self.push_value(copy)
    }
}
