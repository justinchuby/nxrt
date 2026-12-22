//! Run precision-sensitive oracles against the Native execution graph.
use nxrt_ir::DataType;
use nxrt_metadata::StatePortRole;
use nxrt_mobius::models::decoder::BuiltModel;
use nxrt_session::kv_storage::{CachePort, CacheStorage, specialize};
pub fn apply(mut model: BuiltModel, dtype: DataType) -> BuiltModel {
    graph(&mut model.graph, &mut model.decoder, dtype);
    model
}
pub fn graph(graph: &mut nxrt_ir::Graph, decoder: &mut nxrt_metadata::DecoderAbi, dtype: DataType) {
    let mut ports = Vec::new();
    for port in decoder.state_groups.iter_mut().flat_map(|g| &mut g.ports) {
        if !matches!(port.role, Some(StatePortRole::Key | StatePortRole::Value)) {
            continue;
        }
        assert_eq!(port.contract.dtype, "float32");
        let label = match dtype {
            DataType::Float32 => "float32",
            DataType::Float16 => "float16",
            DataType::BFloat16 => "bfloat16",
            _ => panic!("unexpected test dtype {dtype:?}"),
        };
        port.contract.dtype = label.into();
        if let Some(seed) = &mut port.initializer {
            seed.contract.dtype = label.into();
        }
        ports.push(CachePort {
            input: Some(&port.input),
            output: Some(&port.output),
            storage: CacheStorage::Scalar(dtype),
        });
    }
    specialize(graph, ports).unwrap();
    graph.validate().unwrap();
}
