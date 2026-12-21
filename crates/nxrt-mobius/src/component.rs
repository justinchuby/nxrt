//! Format-independent graph artifacts. Execution and actual source
//! admission stay with the canonical runtime loader and caller.
use crate::{MobiusError, ModelGraphInfo, Result, builder::Value};
use nxrt_ir::{DataType, Graph, ValueId};
use nxrt_metadata::DecoderStateGroup;

/// Original keyed initializer geometry. Storage and decoded logical dimensions
/// remain distinct; actual source offsets/authority belong to the input frontend
/// and canonical loader, not the shared topology builder.
#[derive(Clone, Debug)]
pub struct TensorBinding {
    pub name: String,
    pub storage_dtype: DataType,
    pub storage_shape: Vec<usize>,
    pub logical_shape: Vec<usize>,
    pub packed_format: Option<String>,
}

impl TensorBinding {
    pub(crate) fn has_redundant_storage_axes(&self) -> bool {
        let n = self.storage_shape.len();
        let m = self.logical_shape.len();
        self.packed_format.is_none()
            && n > m
            && self.storage_shape[..n - m].iter().all(|&d| d == 1)
            && self.storage_shape[n - m..] == self.logical_shape
    }
}

#[derive(Clone, Debug)]
pub struct LinearWeights {
    pub weight: String,
    pub bias: Option<String>,
}

pub struct GraphArtifact {
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
}
impl GraphArtifact {
    pub fn graph_info(&self) -> Result<ModelGraphInfo> {
        crate::io::model_graph_info(&self.graph)
    }
}

/// One validated graph and its local feedback contract. A component may have no state.
pub struct ComponentArtifact {
    graph: Graph,
    state_groups: Vec<DecoderStateGroup>,
    origin: std::sync::Arc<()>,
}

impl ComponentArtifact {
    pub(crate) fn new(
        graph: Graph,
        state_groups: Vec<DecoderStateGroup>,
        origin: std::sync::Arc<()>,
    ) -> Self {
        Self {
            graph,
            state_groups,
            origin,
        }
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn state_groups(&self) -> &[DecoderStateGroup] {
        &self.state_groups
    }

    /// Resolve an authored value to an actual port of this component.
    pub fn port_name(&self, value: &Value) -> Result<&str> {
        let id: ValueId = value.in_graph(&self.origin).ok_or_else(|| {
            MobiusError::InvalidArgument(
                "component port belongs to another graph; use a value authored by this component"
                    .into(),
            )
        })?;
        if self.graph.inputs().contains(&id) || self.graph.outputs().contains(&id) {
            if let Some(name) = self.graph.value(id).name.as_deref() {
                return Ok(name);
            }
        }
        Err(MobiusError::InvalidArgument("component value is not a public port; bind the actual input or output before finalization".into()))
    }

    /// Take ownership of the validated pair. Graph rewrites after this boundary
    /// must preserve or explicitly remap the named state ports.
    pub fn into_parts(self) -> (Graph, Vec<DecoderStateGroup>) {
        (self.graph, self.state_groups)
    }
}
