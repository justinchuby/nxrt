//! Translate semantic roles into execution contracts without guessing port names.
use super::import_policy::KvStoragePlan;
use nxrt_ir::Graph;
use nxrt_metadata::{
    DecoderAbi, LiteralValue, ScalarValue, StateKind, StatePortRole, TensorDimension,
};
use nxrt_session::kv_storage::{CachePort, CacheStorage, specialize};

/// Bind every K/V port to the storage of its declared attention role.
/// Full-attention and sliding-window groups resolve independently; any other
/// K/V-role group is admitted only when both roles share one storage.
pub(crate) fn apply(
    graph: &mut Graph,
    abi: &mut DecoderAbi,
    plan: KvStoragePlan,
) -> Result<(), String> {
    let mut ports = Vec::new();
    for group in &mut abi.state_groups {
        let (key, value) = match group.kind {
            StateKind::FullAttention => plan.full,
            StateKind::SlidingAttention => plan.sliding,
            _ if plan.is_uniform() => plan.full,
            kind => {
                if group.ports.iter().any(|port| {
                    matches!(port.role, Some(StatePortRole::Key | StatePortRole::Value))
                }) {
                    return Err(format!(
                        "KV state group '{}' is {kind:?}, not full_attention or sliding_attention, so it has no full/sliding storage role; leave the sliding-window cache types unset or equal to the full-attention types for this decoder",
                        group.name
                    ));
                }
                continue;
            }
        };
        for port in &mut group.ports {
            let storage = match port.role {
                Some(StatePortRole::Key) => key,
                Some(StatePortRole::Value) => value,
                _ => continue,
            };
            let physical = storage.storage();
            let label = match physical {
                CacheStorage::Scalar(dtype) => match dtype {
                    nxrt_ir::DataType::Float32 => "float32",
                    nxrt_ir::DataType::Float16 => "float16",
                    nxrt_ir::DataType::BFloat16 => "bfloat16",
                    _ => "float8_e4m3fn",
                },
                CacheStorage::Packed(_) => "uint8",
            };
            let row_bytes = match port.contract.shape.last() {
                Some(&TensorDimension::Fixed(width)) => usize::try_from(width)
                    .ok()
                    .map(|width| physical.packed_row_bytes(width))
                    .transpose()?
                    .flatten(),
                _ if matches!(physical, CacheStorage::Packed(_)) => {
                    return Err(format!(
                        "{} K/V port '{}' needs a fixed head width in its state contract; select a floating-point storage type for this group",
                        storage.name(),
                        port.input
                    ));
                }
                _ => None,
            };
            let contracts = std::iter::once(&mut port.contract).chain(
                port.initializer
                    .as_mut()
                    .map(|seed| {
                        if row_bytes.is_some() {
                            seed.value = match &seed.value {
                                LiteralValue::Scalar(ScalarValue::Float(zero)) if *zero == 0. => {
                                    LiteralValue::Scalar(ScalarValue::Integer(0))
                                }
                                LiteralValue::Elements(values) if values.is_empty() => {
                                    LiteralValue::Elements(Vec::new())
                                }
                                _ => {
                                    return Err(format!(
                                        "{} K/V port '{}' has a nonzero initial value that cannot be packed; select a floating-point storage type for this group",
                                        storage.name(),
                                        port.input
                                    ));
                                }
                            };
                        }
                        Ok(&mut seed.contract)
                    })
                    .transpose()?,
            );
            for contract in contracts {
                contract.dtype = label.into();
                if let (Some(bytes), Some(last)) = (row_bytes, contract.shape.last_mut()) {
                    *last = TensorDimension::Fixed(bytes as i64);
                }
            }
            ports.push(CachePort {
                input: Some(&port.input),
                output: Some(&port.output),
                storage: physical,
            });
        }
    }
    specialize(graph, ports)
}
