//! Translate semantic roles into execution contracts without guessing port names.
use nxrt_ir::{DataType, Graph};
use nxrt_metadata::{DecoderAbi, StatePortRole};
use nxrt_session::kv_storage::{CachePort, specialize};

pub(crate) fn apply(
    graph: &mut Graph,
    abi: &mut DecoderAbi,
    types: (DataType, DataType),
) -> Result<(), String> {
    let mut ports = Vec::new();
    for port in abi.state_groups.iter_mut().flat_map(|g| &mut g.ports) {
        let dtype = match port.role {
            Some(StatePortRole::Key) => types.0,
            Some(StatePortRole::Value) => types.1,
            _ => continue,
        };
        let label = match dtype {
            DataType::Float32 => "float32",
            DataType::Float16 => "float16",
            DataType::BFloat16 => "bfloat16",
            DataType::Float8E4M3FN => "float8_e4m3fn",
            _ => {
                return Err(format!(
                    "unsupported KV type {dtype:?} for {}. Choose F32/F16/BF16/E4M3FN",
                    port.input
                ));
            }
        };
        port.contract.dtype = label.into();
        if let Some(seed) = &mut port.initializer {
            seed.contract.dtype = label.into();
        }
        ports.push(CachePort {
            input: Some(&port.input),
            output: Some(&port.output),
            dtype,
        });
    }
    specialize(graph, ports)
}
