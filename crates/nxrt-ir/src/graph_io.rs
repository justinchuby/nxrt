//! Loader-independent public graph port inventory.

impl crate::TypeProto {
    /// Borrow the nominal domain and name of a direct opaque declaration.
    /// This does not resolve operator revisions or runtime support.
    pub fn opaque_type(&self) -> Option<&crate::onnx::type_proto::Opaque> {
        match self.value.as_ref()? {
            crate::onnx::type_proto::Value::OpaqueType(opaque) => Some(opaque),
            _ => None,
        }
    }
}

/// One graph tensor declaration supplied by the package loader.
///
/// This inventory comes from the ONNX graph interface itself, so compatibility
/// conversion can preserve actual sparse ports, ranks, and dtypes instead of
/// expanding architecture-sized guesses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphTensorInfo {
    pub name: String,
    pub dtype: String,
    /// One entry per axis; `None` denotes a symbolic dimension.
    pub dimensions: Vec<Option<usize>>,
}

/// Explicit input/output inventory for one ONNX component.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelGraphInfo {
    pub inputs: Vec<GraphTensorInfo>,
    pub outputs: Vec<GraphTensorInfo>,
}

/// A typed port in graph order. Negative extents denote dynamic axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: crate::DataType,
    pub shape: Vec<i64>,
}

/// Borrow the ordered port declarations without requiring an execution session.
pub trait GraphIo {
    /// Declared input tensor metadata.
    fn inputs(&self) -> &[TensorInfo];
    /// Declared output tensor metadata.
    fn outputs(&self) -> &[TensorInfo];
    /// Declared input names, in graph order.
    fn input_names(&self) -> &[String];
    /// Declared output names, in graph order.
    fn output_names(&self) -> &[String];
}
