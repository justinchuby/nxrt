//! Closed ONNX 29 causal depthwise convolution with declared raw-input feedback.
use super::*;
use crate::WeightRef;
use crate::causal_conv_with_state::Dilation;

/// Ports are in schema order (omitting an absent bias). Only L may vary.
pub struct ConvRegion {
    nodes: [NodeId; 1],
    batch: usize,
    channels: usize,
    kernel: usize,
    history: usize,
    dilation: usize,
    length: Option<usize>,
    bias: bool,
    silu: bool,
}

impl ConvRegion {
    /// The caller identifies the past input and present output, in that order.
    /// A miss leaves the original graph available for ordinary tensor execution.
    pub fn probe(g: &Graph, feedback: [ValueId; 2]) -> Option<Self> {
        if g.num_nodes() != 1
            || !g.initializers().is_empty()
            || !g.sparse_initializers().is_empty()
            || g.opset_import(DOMAIN).is_some()
        {
            return None;
        }
        require_scope(g).ok()?;
        let (id, n) = g.nodes().iter().next()?;
        if !n.inputs().iter().flatten().eq(g.inputs())
            || !n.outputs().iter().flatten().eq(g.outputs())
        {
            return None;
        }
        Self::prove(g, id, feedback)
    }

    fn prove(g: &Graph, id: NodeId, feedback: [ValueId; 2]) -> Option<Self> {
        let n = g.node(id);
        let [Some(x), Some(w), bias, Some(past)] = n.inputs() else {
            return None;
        };
        let [Some(y), Some(present)] = n.outputs() else {
            return None;
        };
        if !n.is_default_domain()
            || n.op_type != "CausalConvWithState"
            || !n.overload.is_empty()
            || n.has_runtime_artifact()
            || n.attributes
                .keys()
                .any(|s| !matches!(s.as_str(), "activation" | "dilation"))
            || feedback != [*past, *present]
        {
            return None;
        }
        let mut ports = HashSet::new();
        for &port in n.inputs().iter().chain(n.outputs()).flatten() {
            if !ports.insert(port) || g.value(port).tensor_dtype()? != DataType::Float32 {
                return None;
            }
        }
        let shape = |id| g.value(id).tensor_shape().map(Vec::as_slice);
        let [Dim::Static(batch), Dim::Static(channels), length] = *shape(*x)? else {
            return None;
        };
        let [Dim::Static(filters), Dim::Static(1), Dim::Static(kernel)] = *shape(*w)? else {
            return None;
        };
        let d = Dilation::parse(n, 29).ok()?;
        let history = d.history_usize(kernel).ok()?;
        let dilation = usize::try_from(d.value()).ok()?;
        let silu = match n.attr("activation") {
            None => false,
            Some(a) => match a.as_str()? {
                "none" => false,
                "silu" | "swish" => true,
                _ => return None,
            },
        };
        let rows = batch.checked_mul(channels)?;
        let limit = isize::MAX as usize / size_of::<f32>();
        if rows == 0
            || rows > limit
            || filters != channels
            || channels.checked_mul(kernel)? > limit
            || rows.checked_mul(history)? > limit
            || rows.checked_mul(length.as_static().unwrap_or(0))? > limit
            || shape(*y)? != shape(*x)?
            || shape(*past)? != [batch.into(), channels.into(), history.into()]
            || shape(*present)? != shape(*past)?
            || bias.is_some_and(|b| shape(b) != Some(&[Dim::Static(channels)]))
        {
            return None;
        }
        Some(Self {
            nodes: [id],
            batch,
            channels,
            kernel,
            history,
            dilation,
            length: length.as_static(),
            bias: bias.is_some(),
            silu,
        })
    }

    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }
    pub fn batch(&self) -> usize {
        self.batch
    }
    pub fn channels(&self) -> usize {
        self.channels
    }
    pub fn kernel(&self) -> usize {
        self.kernel
    }
    pub fn history(&self) -> usize {
        self.history
    }
    pub fn dilation(&self) -> usize {
        self.dilation
    }
    pub fn length(&self) -> Option<usize> {
        self.length
    }
    pub fn has_bias(&self) -> bool {
        self.bias
    }
    pub fn silu(&self) -> bool {
        self.silu
    }
}

/// One signal through a nonempty chain of filters with immutable taps and
/// optional biases. Each feedback pair is independent and in signal order.
pub struct ConvChainPlan<'g> {
    region: ConvChainRegion,
    sources: Vec<ConvSource<'g>>,
}

/// The closed signal path, independent of the graph and parameter backing.
/// Only the structural proof can construct this nonempty sequence.
pub struct ConvChainRegion {
    stages: Vec<ConvRegion>,
    nodes: Vec<NodeId>,
}

impl ConvChainRegion {
    pub fn stages(&self) -> &[ConvRegion] {
        &self.stages
    }
    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }
    pub fn into_stages(self) -> Vec<ConvRegion> {
        self.stages
    }
}

pub struct ConvSource<'g> {
    pub weights: (ValueId, &'g WeightRef),
    pub bias: Option<(ValueId, &'g WeightRef)>,
}

impl<'g> ConvChainPlan<'g> {
    /// Inputs are signal then histories. Outputs are signal then successors.
    /// Caller bindings must name those exact pairs. An initializer must never
    /// be overridable by a graph input, including one in another stage.
    pub fn probe(g: &'g Graph, feedback: &[[ValueId; 2]]) -> Option<Self> {
        if feedback.is_empty()
            || g.num_nodes() != feedback.len()
            || !g.sparse_initializers().is_empty()
            || g.opset_import(DOMAIN).is_some()
        {
            return None;
        }
        require_scope(g).ok()?;
        let (&signal, inputs) = g.inputs().split_first()?;
        let (&result, outputs) = g.outputs().split_first()?;
        let mut ports = HashSet::new();
        if !feedback.iter().map(|p| p[0]).eq(inputs.iter().copied())
            || !feedback.iter().map(|p| p[1]).eq(outputs.iter().copied())
            || g.inputs()
                .iter()
                .chain(g.outputs())
                .any(|&id| !ports.insert(id) || g.initializer(id).is_some())
        {
            return None;
        }
        let mut seen = HashSet::new();
        let mut parameter = |id| {
            let weight = g.initializer(id)?;
            if weight.dtype() != DataType::Float32
                || crate::as_static_shape(g.value(id).tensor_shape()?)? != weight.dims()
            {
                return None;
            }
            seen.insert(id);
            Some((id, weight))
        };
        let mut stages = Vec::with_capacity(feedback.len());
        let mut sources = Vec::with_capacity(feedback.len());
        let mut x = signal;
        for (id, &pair) in g.topological_order().ok()?.into_iter().zip(feedback) {
            let region = ConvRegion::prove(g, id, pair)?;
            let node = g.node(id);
            if node.inputs()[0] != Some(x) {
                return None;
            }
            x = node.outputs()[0]?;
            if g.initializer(x).is_some() {
                return None;
            }
            stages.push(region);
            sources.push(ConvSource {
                weights: parameter(node.inputs()[1]?)?,
                bias: match node.inputs()[2] {
                    Some(b) => Some(parameter(b)?),
                    None => None,
                },
            });
        }
        (x == result && seen.len() == g.initializers().len()).then(|| Self {
            region: ConvChainRegion {
                nodes: stages.iter().map(|s| s.nodes()[0]).collect(),
                stages,
            },
            sources,
        })
    }

    pub fn into_parts(self) -> (ConvChainRegion, Vec<ConvSource<'g>>) {
        (self.region, self.sources)
    }
}
