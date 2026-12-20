pub use nxrt_ir::graph_io::{GraphIo, TensorInfo};

/// A standalone, session-free [`GraphIo`] carrying only a graph's declared
/// input/output tensor metadata.
///
/// Built from a native component (or straight from an ONNX graph's value-info)
/// so decode resolution can run without instantiating an ORT session for a
/// component the ORT backend will never execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphIoMetadata {
    input_names: Vec<String>,
    output_names: Vec<String>,
    inputs: Vec<TensorInfo>,
    outputs: Vec<TensorInfo>,
}

impl GraphIoMetadata {
    /// Build from declared input and output tensor metadata; names are derived
    /// from each record in graph order.
    pub fn new(inputs: Vec<TensorInfo>, outputs: Vec<TensorInfo>) -> Self {
        let input_names = inputs.iter().map(|info| info.name.clone()).collect();
        let output_names = outputs.iter().map(|info| info.name.clone()).collect();
        Self {
            input_names,
            output_names,
            inputs,
            outputs,
        }
    }
}

impl GraphIo for GraphIoMetadata {
    fn inputs(&self) -> &[TensorInfo] {
        &self.inputs
    }

    fn outputs(&self) -> &[TensorInfo] {
        &self.outputs
    }

    fn input_names(&self) -> &[String] {
        &self.input_names
    }

    fn output_names(&self) -> &[String] {
        &self.output_names
    }
}
