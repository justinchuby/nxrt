//! Graph-interface projection into the existing lower typed contract.
use crate::{GraphTensorInfo, MobiusError, ModelGraphInfo, Result};
use nxrt_ir::{DataType, Graph};
pub(crate) fn dtype_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Undefined => "undefined",
        DataType::Float32 => "float32",
        DataType::Uint8 => "uint8",
        DataType::Int8 => "int8",
        DataType::Uint16 => "uint16",
        DataType::Int16 => "int16",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::String => "string",
        DataType::Bool => "bool",
        DataType::Float16 => "float16",
        DataType::Float64 => "float64",
        DataType::Uint32 => "uint32",
        DataType::Uint64 => "uint64",
        DataType::Complex64 => "complex64",
        DataType::Complex128 => "complex128",
        DataType::BFloat16 => "bfloat16",
        DataType::Float8E4M3FN => "float8_e4m3fn",
        DataType::Float8E4M3FNUZ => "float8_e4m3fnuz",
        DataType::Float8E5M2 => "float8_e5m2",
        DataType::Float8E5M2FNUZ => "float8_e5m2fnuz",
        DataType::Uint4 => "uint4",
        DataType::Int4 => "int4",
        DataType::Float4E2M1 => "float4_e2m1",
        DataType::Float8E8M0 => "float8_e8m0",
        DataType::Uint2 => "uint2",
        DataType::Int2 => "int2",
        DataType::Float6E2M3 => "float6e2m3",
        DataType::Float6E3M2 => "float6e3m2",
    }
}

/// Inspect an in-memory IR graph without opening/mapping weights.
pub fn model_graph_info(graph: &Graph) -> Result<ModelGraphInfo> {
    let ports = |ids: &[nxrt_ir::ValueId]| -> Result<Vec<GraphTensorInfo>> {
        ids.iter().map(|&id| {
            let value=graph.try_value(id).ok_or_else(||MobiusError::InvalidArgument(format!("graph interface references absent value {id:?}; repair its typed builder")))?;
            let name=value.name.as_ref().ok_or_else(||MobiusError::InvalidArgument(format!("graph interface value {id:?} has no name; name its declared port")))?.clone();
            let dtype=value.tensor_dtype().filter(|dtype|*dtype!=DataType::Undefined).ok_or_else(||MobiusError::InvalidArgument(format!("graph I/O {name:?} has no dense tensor dtype; declare its typed contract")))?;
            let shape=value.tensor_shape().ok_or_else(||MobiusError::InvalidArgument(format!("graph I/O {name:?} has unknown rank; declare a tensor shape")))?;
            Ok(GraphTensorInfo { name,dtype:dtype_name(dtype).to_owned(),dimensions:shape.iter().map(|dim|dim.as_static()).collect() })
        }).collect()
    };
    Ok(ModelGraphInfo {
        inputs: ports(graph.inputs())?,
        outputs: ports(graph.outputs())?,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_ir_projection_preserves_real_symbolic_axes_without_serialization() {
        let mut graph = Graph::new();
        let batch = graph.intern_symbol("request_batch");
        let input = graph.create_named_value(
            "input",
            DataType::Float32,
            vec![nxrt_ir::Dim::Symbolic(batch), nxrt_ir::Dim::Static(7)],
        );
        graph.add_input(input);
        graph.add_output(input);
        let info = model_graph_info(&graph).unwrap();
        assert_eq!(info.inputs, info.outputs);
        assert_eq!(info.inputs[0].dimensions, vec![None, Some(7)]);
        assert_eq!(info.inputs[0].dtype, "float32");
        graph.mark_value_shape_unknown(input);
        assert!(
            model_graph_info(&graph)
                .unwrap_err()
                .to_string()
                .contains("unknown rank")
        );
    }
}
