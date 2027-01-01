use super::*;

#[derive(Clone)]
pub(in super::super) struct TensorSpec {
    pub(super) dtype: DataType,
    pub(super) shape: Vec<usize>,
    pub(super) len: usize,
}

impl TensorSpec {
    pub(in super::super) fn check_geometry(
        &self,
        slot: usize,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<()> {
        if self.dtype != dtype || self.shape != shape {
            return Err(kernel_error(format!(
                "Device input {slot} requires {:?} {:?}, got {dtype:?} {shape:?}. Supply a matching tensor or convert explicitly",
                self.dtype, self.shape
            )));
        }
        Ok(())
    }

    pub(in super::super) fn new(graph: &Graph, id: ValueId) -> Result<Self> {
        TensorShape::new(graph, id)?.resolve(&HashMap::new(), false)
    }
}

#[derive(Clone)]
pub(super) struct TensorShape {
    pub(super) name: Option<String>,
    pub(super) dtype: DataType,
    pub(super) dims: Vec<Dim>,
}

impl TensorShape {
    pub(super) fn new(graph: &Graph, id: ValueId) -> Result<Self> {
        let value = graph.value(id);
        let dtype = value.tensor_dtype().filter(|dtype| {
            (dtype.is_float() || dtype.is_int() || dtype.is_complex())
                && dtype.byte_size() > 0 && !dtype.is_sub_byte()
        }).ok_or_else(|| kernel_error(format!(
            "value {:?} needs a byte-aligned numeric dtype; use the Host profile for this boundary", value.name,
        )))?;
        let dims = value.tensor_shape().ok_or_else(|| {
            kernel_error(format!(
                "value {:?} needs a ranked tensor shape; supply a ranked Device boundary",
                value.name
            ))
        })?;
        Ok(Self {
            name: value.name.clone(),
            dtype,
            dims: dims.clone(),
        })
    }

    pub(super) fn resolve(
        &self,
        extents: &HashMap<SymbolId, usize>,
        allow_empty: bool,
    ) -> Result<TensorSpec> {
        let dtype = self.dtype;
        let shape = self.dims
            .iter()
            .enumerate()
            .map(|(axis, dim)| match *dim {
                Dim::Static(extent) => Ok(extent),
                Dim::Symbolic(symbol) => extents.get(&symbol).copied().ok_or_else(|| {
                    kernel_error(format!(
                        "value {:?} needs a concrete shape: axis {axis} has unresolved symbol {symbol:?}; use a static model or the Host profile",
                        self.name
                    ))
                }),
            })
            .collect::<Result<Vec<_>>>()?;
        let len = checked_expected_bytes(dtype, &shape).filter(|&len| (allow_empty || len > 0) && len <= isize::MAX as usize)
            .ok_or_else(|| kernel_error(format!("value {:?} has an empty or oversized {dtype:?} shape {shape:?}; bind a nonempty addressable tensor", self.name)))?;
        Ok(TensorSpec { dtype, shape, len })
    }
}

impl TensorSpec {
    pub(super) fn validate(
        &self,
        label: &str,
        dtype: DataType,
        shape: &[usize],
        cpu_contiguous: bool,
    ) -> Result<()> {
        if !cpu_contiguous || self.dtype != dtype || self.shape != shape {
            return Err(kernel_error(format!(
                "{label} expects contiguous, zero-offset CPU {:?} {:?}, got {dtype:?} {shape:?}; materialize the expected Host tensor",
                self.dtype, self.shape,
            )));
        }
        Ok(())
    }

    pub(super) fn value(&self, storage: HostOrtValueStorage) -> Result<HostOrtValue> {
        Ok(HostOrtValue {
            tensor: HostTensorTypeAndShapeInfo::concrete(self.dtype, &self.shape)
                .map_err(kernel_error)?,
            storage,
        })
    }
}

#[derive(Clone)]
pub(in super::super) struct Partition {
    pub(super) inputs: Vec<TensorSpec>,
    pub(super) outputs: Vec<TensorSpec>,
}

impl Partition {
    pub(in super::super) fn output_bytes(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.outputs.iter().map(|spec| spec.len)
    }
}

#[derive(Clone)]
pub(in super::super) enum DeviceGeometry {
    Static(Partition),
    Explicit(PartitionTemplate),
}

impl DeviceGeometry {
    pub(in super::super) fn for_geometry(
        graph: &Graph,
        geometry: super::super::PluginDeviceGeometry,
    ) -> Result<Self> {
        match geometry {
            super::super::PluginDeviceGeometry::Static => Partition::new(graph).map(Self::Static),
            super::super::PluginDeviceGeometry::Symbolic => {
                PartitionTemplate::new(graph).map(Self::Explicit)
            }
        }
        .map_err(|error| match error {
            // These are pre-callback checks of the requested Device boundary,
            // which can be narrower than the source graph's legal boundary.
            EpError::KernelFailed(reason) => EpError::DeviceClaimDeclined(reason),
            error => error,
        })
    }

    pub(in super::super) fn static_partition(&self) -> Result<&Partition> {
        match self {
            Self::Static(partition) => Ok(partition),
            Self::Explicit(_) => Err(kernel_error(
                "this Device plan requires explicit invocation extents; prepare a Device invocation and supply the symbol bindings",
            )),
        }
    }

    pub(in super::super) fn output_count(&self) -> usize {
        match self {
            Self::Static(partition) => partition.output_count(),
            Self::Explicit(template) => template.outputs.len(),
        }
    }

    pub(in super::super) fn invocation_partition(
        &self,
        extents: Option<&HashMap<SymbolId, usize>>,
    ) -> Result<std::borrow::Cow<'_, Partition>> {
        use std::borrow::Cow;
        match (self, extents) {
            (Self::Static(partition), None) => Ok(Cow::Borrowed(partition)),
            (Self::Explicit(template), Some(extents)) => {
                template.resolve(extents, true).map(Cow::Owned)
            }
            (Self::Static(_), Some(_)) => Err(kernel_error(
                "static Device invocation does not accept extents; omit the symbol bindings",
            )),
            (Self::Explicit(_), None) => Err(kernel_error(
                "this Device plan requires explicit invocation extents; supply the symbol bindings",
            )),
        }
    }
}

#[derive(Clone)]
pub(in super::super) struct PartitionTemplate {
    pub(super) inputs: Vec<TensorShape>,
    pub(super) outputs: Vec<TensorShape>,
}

impl Partition {
    pub(in super::super) fn input_count(&self) -> usize {
        self.inputs.len()
    }

    pub(in super::super) fn output_count(&self) -> usize {
        self.outputs.len()
    }

    pub(in super::super) fn new(graph: &Graph) -> Result<Self> {
        PartitionTemplate::new(graph)?.resolve(&HashMap::new(), false)
    }
}

pub(in super::super) fn validate_retained_functions(
    graph: &Graph,
    members: impl IntoIterator<Item = nxrt_ir::NodeId>,
) -> Result<()> {
    let catalog = &graph.model_functions;
    for id in members {
        let node = graph.try_node(id).ok_or_else(|| kernel_error(format!(
            "Device region member #{} is absent from the source graph; validate the source claim first", id.0
        )))?;
        if catalog.is_empty() {
            continue;
        }
        let key = nxrt_ir::ModelFunctionKey::from_node(node);
        if catalog.contains_key(&key)
            && !nxrt_ir::gguf_functions::verify_model_function_in_catalog(catalog, &key)
                .is_some_and(|(_, tag)| {
                    node.verified_function_specialization() == Some(tag)
                        && nxrt_ir::gguf_functions::parse_verified(node).is_some()
                })
        {
            return Err(kernel_error(format!(
                "Device local function {}::{} is not a verified canonical packed operation; inline the function or use a plugin that verifies the canonical declaration and executable body",
                node.domain(),
                node.op_type,
            )));
        }
    }
    Ok(())
}

impl PartitionTemplate {
    pub(in super::super) fn new(graph: &Graph) -> Result<Self> {
        let inputs: HashSet<_> = graph.inputs().iter().copied().collect();
        let outputs: HashSet<_> = graph.outputs().iter().copied().collect();
        if graph.nodes().is_empty()
            || inputs.is_empty()
            || inputs.len() != graph.inputs().len()
            || outputs.is_empty()
            || outputs.len() != graph.outputs().len()
            || !inputs.is_disjoint(&outputs)
            || !graph.sparse_initializers().is_empty()
            || !graph.subgraphs().is_empty()
        {
            return Err(kernel_error(
                "a nonempty graph with distinct explicit inputs and separate outputs is required; use the Host profile for sparse initializers, control flow, or aliases",
            ));
        }
        if !graph.model_functions.is_empty() {
            validate_retained_functions(graph, graph.nodes().keys())?;
        }
        let constants: HashSet<_> = graph.initializers().keys().copied().collect();
        for (&id, weight) in graph.initializers() {
            if !graph.values().contains(id)
                || inputs.contains(&id)
                || outputs.contains(&id)
                || matches!(weight, nxrt_ir::WeightRef::Unresolved { .. })
            {
                return Err(kernel_error(format!(
                    "initializer {id:?} must have immutable dense backing and cannot alias external I/O; use the Host profile"
                )));
            }
            let spec = TensorSpec::new(graph, id)?;
            if spec.dtype != weight.dtype() || spec.shape != weight.dims() {
                return Err(kernel_error(format!(
                    "initializer {id:?} dtype or dimensions disagree with its static graph type; repair the initializer"
                )));
            }
        }
        let order = graph.topological_order().map_err(|error| {
            kernel_error(format!(
                "invalid Device partition topology: {error}; supply an acyclic graph"
            ))
        })?;
        let mut producers = HashMap::new();
        for id in order {
            let node = graph.node(id);
            // Omitted optional slots have no storage or dependency. Keep the
            // positions in the plugin graph, but only validate actual edges.
            if node.has_runtime_artifact()
                || node.input_values().any(|value| {
                    !inputs.contains(&value)
                        && !constants.contains(&value)
                        && !producers.contains_key(&value)
                })
            {
                return Err(kernel_error(format!(
                    "node {:?} has an opaque artifact or input outside the explicit Device partition; use the Host profile",
                    node.name
                )));
            }
            for value in node.outputs() {
                let Some(value) = value.filter(|value| {
                    graph.values().contains(*value)
                        && !inputs.contains(value)
                        && !constants.contains(value)
                }) else {
                    return Err(kernel_error(format!(
                        "node {:?} has an absent, unknown, or aliased output; use distinct explicit Device bindings",
                        node.name
                    )));
                };
                if producers.insert(value, id).is_some() {
                    return Err(kernel_error(
                        "Device partition has multiple producers for one value; supply an SSA graph",
                    ));
                }
            }
        }
        // No work may lie outside the dependency closure of the output boundary.
        let mut pending = graph.outputs().to_vec();
        let mut reached = HashSet::new();
        let mut used_inputs = HashSet::new();
        while let Some(value) = pending.pop() {
            if let Some(&id) = producers.get(&value) {
                if reached.insert(id) {
                    pending.extend(graph.node(id).inputs().iter().flatten().copied());
                }
            } else if !constants.contains(&value) {
                used_inputs.insert(value);
            }
        }
        if reached.len() != graph.nodes().len()
            || used_inputs != inputs
            || inputs.iter().any(|&id| !graph.values().contains(id))
        {
            return Err(kernel_error(
                "the Device outputs must depend on every node and explicit input and have no undeclared dependencies; use one closed region or the Host profile",
            ));
        }
        Ok(Self {
            inputs: graph
                .inputs()
                .iter()
                .map(|&id| TensorShape::new(graph, id))
                .collect::<Result<_>>()?,
            outputs: graph
                .outputs()
                .iter()
                .map(|&id| TensorShape::new(graph, id))
                .collect::<Result<_>>()?,
        })
    }

    pub(in super::super) fn resolve(
        &self,
        extents: &HashMap<SymbolId, usize>,
        allow_empty_inputs: bool,
    ) -> Result<Partition> {
        self.resolve_boundary(extents, allow_empty_inputs, None)
    }

    pub(super) fn resolve_boundary(
        &self,
        extents: &HashMap<SymbolId, usize>,
        allow_empty_inputs: bool,
        certified_empty_output: Option<usize>,
    ) -> Result<Partition> {
        Ok(Partition {
            inputs: self
                .inputs
                .iter()
                .map(|shape| shape.resolve(extents, allow_empty_inputs))
                .collect::<Result<_>>()?,
            outputs: self
                .outputs
                .iter()
                .enumerate()
                .map(|(slot, shape)| shape.resolve(extents, certified_empty_output == Some(slot)))
                .collect::<Result<_>>()?,
        })
    }
}
