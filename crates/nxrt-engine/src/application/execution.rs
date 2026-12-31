//! Preflight facts for the managed Host owner. Kernel and memory admission
//! remain preparation-time decisions. No probing of user plugin libraries.
use crate::{EngineConfig, managed::ManagedLoadOptions};
use nxrt_ir::DeviceId;
use nxrt_metadata::{TensorContract, TensorDimension, WorkflowSpec};
use nxrt_session::DeviceRequest;
use serde::Serialize;

/// Device eligibility for a specific entry, independent of graph admission.
#[derive(Clone, Debug, Serialize)]
pub struct Execution {
    pub provider: &'static str,
    pub device: &'static str,
    pub fallback: Option<String>,
    pub exclusion: Option<String>,
    pub binary_limit_bytes: usize,
    /// One copy of each declared workflow tensor. This excludes adapters,
    /// weights, scratch, state and queues. Unknown for symbolic extents.
    pub workflow_io_bytes: Option<usize>,
    pub estimate_source: &'static str,
}

fn bytes(name: &str, t: &TensorContract) -> Option<usize> {
    storage(name, &t.dtype, &t.shape)
}

fn storage(name: &str, dtype: &str, shape: &[TensorDimension]) -> Option<usize> {
    let count = shape.iter().try_fold(1usize, |count, dim| {
        let TensorDimension::Fixed(n) = dim else {
            return None;
        };
        count.checked_mul(usize::try_from(*n).ok()?)
    })?;
    crate::pipeline::workflow_value_dtype(name, dtype)
        .ok()?
        .checked_storage_bytes(count)
}

impl Execution {
    pub(super) fn workflow(w: &WorkflowSpec, c: &EngineConfig, request: DeviceRequest) -> Self {
        let total = w
            .inputs
            .iter()
            .map(|(n, i)| (n, &i.contract))
            .chain(w.outputs.iter().map(|(n, o)| (n, &o.contract)))
            .try_fold(0usize, |sum, (n, t)| sum.checked_add(bytes(n, t)?));
        Self::host(c, request, total)
    }

    pub(super) fn program(
        io: Option<&super::ApplicationIo>,
        c: &EngineConfig,
        request: DeviceRequest,
    ) -> Self {
        let total = io.and_then(|io| {
            io.inputs
                .iter()
                .map(|(name, input)| match input {
                    super::Input::Tensor { port, .. } => storage(name, &port.dtype, &port.shape),
                    _ => None,
                })
                .chain(
                    io.outputs
                        .iter()
                        .map(|(name, port)| storage(name, &port.dtype, &port.shape)),
                )
                .try_fold(0usize, |sum, n| sum.checked_add(n?))
        });
        Self::host(c, request, total)
    }

    fn host(c: &EngineConfig, request: DeviceRequest, total: Option<usize>) -> Self {
        let mut result = Self {
            provider: "cpu_ep",
            device: "cpu:0",
            fallback: None,
            exclusion: None,
            binary_limit_bytes: c.onnx_load_limits.binary_bytes.get(),
            workflow_io_bytes: total.filter(|&total| i64::try_from(total).is_ok()),
            estimate_source: "workflow_tensor_contracts",
        };
        if let Err(error) = ManagedLoadOptions::validate_host_config(c) {
            result.exclusion = Some(format!("{error:#}"));
            return result;
        }
        match request {
            DeviceRequest::Automatic => {}
            DeviceRequest::Prefer(d) | DeviceRequest::Require(d) if d == DeviceId::cpu() => {}
            DeviceRequest::Prefer(d) => {
                result.fallback = Some(format!(
                    "{}:{} unavailable for managed workflows, using the permitted CPU owner",
                    d.device_type.trace_name(),
                    d.index
                ))
            }
            _ => {
                result.exclusion = Some(format!(
                    "{request:?} cannot be satisfied by the managed CPU workflow owner. Choose CPU or use an explicit graph session for another provider."
                ))
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workflow_estimates_never_guess_extents() {
        let tensor = |shape: serde_json::Value| {
            serde_json::from_value::<TensorContract>(
                serde_json::json!({"dtype":"float32","shape":shape}),
            )
            .unwrap()
        };
        assert_eq!(bytes("x", &tensor(serde_json::json!([1, 2, 3]))), Some(24));
        assert_eq!(bytes("x", &tensor(serde_json::json!([1, "samples"]))), None);
        assert_eq!(bytes("x", &tensor(serde_json::json!([i64::MAX, 3]))), None);
    }
}
