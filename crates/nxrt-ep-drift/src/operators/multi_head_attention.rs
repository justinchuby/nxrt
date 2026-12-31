use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, checked_dims, diagnostic};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain() == "com.microsoft" && node.op_type == "MultiHeadAttention" && opset == 1
}

#[derive(Clone, Copy)]
pub(super) struct Attributes {
    heads: usize,
    causal: bool,
    filter: f32,
    scale: f32,
}

impl Attributes {
    fn from_node(node: &Node, opset: u64) -> Option<Self> {
        if !matches(node, opset)
            || !(3..=8).contains(&node.inputs().len())
            || !(1..=4).contains(&node.outputs().len())
            || node.inputs()[..3].iter().any(Option::is_none)
            || node.outputs()[0].is_none()
        {
            return None;
        }
        if node.inputs().get(6).is_some_and(Option::is_some)
            != node.inputs().get(7).is_some_and(Option::is_some)
        {
            return None;
        }

        let mut heads = None;
        let mut causal = false;
        let mut filter = -10000.0;
        let mut scale = 0.0;
        for (name, attribute) in &node.attributes {
            match name.as_str() {
                "num_heads" => heads = usize::try_from(attribute.as_int()?).ok(),
                "unidirectional" => match attribute.as_int()? {
                    0 => {}
                    1 => causal = true,
                    _ => return None,
                },
                "scale" => scale = attribute.as_float()?,
                "mask_filter_value" => filter = attribute.as_float()?,
                _ => return None,
            }
        }
        let heads = heads.filter(|&value| value != 0)?;
        if !scale.is_finite() || scale < 0.0 || !filter.is_finite() {
            return None;
        }

        Some(Self {
            heads,
            causal,
            filter,
            scale,
        })
    }
}

fn supports_dtype(slot: usize, dtype: DataType) -> bool {
    match dtype {
        DataType::Int32 if slot == 4 => true,
        DataType::Int64 if slot == 4 => cfg!(target_endian = "little"),
        DataType::Float32 if slot != 4 => true,
        _ => false,
    }
}

pub(super) fn admits(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    if Attributes::from_node(node, opset).is_none() {
        return false;
    }
    let concrete = node
        .inputs()
        .iter()
        .enumerate()
        .map(|(slot, name)| {
            if name.is_none() {
                return Some(Vec::new());
            }
            shapes
                .get(slot)?
                .iter()
                .map(|dim| dim.as_static())
                .collect()
        })
        .collect::<Option<Vec<_>>>();
    if let Some(shapes) = concrete {
        return MultiHeadAttention::parse(node, opset, &shapes, dtypes).is_some();
    }

    // Runtime geometry is validated again against concrete input shapes at dispatch.
    // Before placement, require known ranks and storage types for each supplied input.
    if shapes.get(1).map(Vec::len) != shapes.get(2).map(Vec::len) {
        return false;
    }
    node.inputs().iter().enumerate().all(|(slot, name)| {
        if name.is_none() {
            return true;
        }
        let Some((shape, dtype)) = shapes.get(slot).zip(dtypes.get(slot)) else {
            return false;
        };
        let rank = shape.len();
        supports_dtype(slot, *dtype)
            && match slot {
                0 => rank == 3,
                1 | 2 => rank == 3 || rank == 4,
                3 => rank == 1,
                4 => (1..=3).contains(&rank),
                _ => rank == 4,
            }
    })
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(Dispatch {
        scores: None,
        node: node.clone(),
        backend,
        compiled: Mutex::new(None),
    })
}

struct Dispatch {
    scores: Option<Attributes>,
    node: Node,
    backend: Arc<Backend>,
    compiled: Mutex<Option<(MultiHeadAttention, Arc<MultiHeadAttentionKernel>)>>,
}

impl Dispatch {
    fn plan(&self, shapes: &[Vec<usize>], dtypes: &[DataType]) -> Option<MultiHeadAttention> {
        if let Some(attrs) = self.scores {
            if shapes.len() != 3
                || shapes.iter().any(|s| s.len() != 3)
                || dtypes != [DataType::Float32; 3]
            {
                return None;
            }
            MultiHeadAttention::geometry(&self.node, attrs, shapes, dtypes, true)
        } else {
            MultiHeadAttention::parse(&self.node, 1, shapes, dtypes)
        }
    }
}

impl Kernel for Dispatch {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.scores.is_some()
    }
    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if self.scores.is_none() {
            return Ok(None);
        }
        let shapes = inputs.iter().map(|x| x.shape.to_vec()).collect::<Vec<_>>();
        let types = inputs
            .iter()
            .map(|x| {
                if x.present {
                    x.dtype
                } else {
                    DataType::Undefined
                }
            })
            .collect::<Vec<_>>();
        self.plan(&shapes, &types)
            .and_then(|p| p.outputs.into_iter().collect::<Option<Vec<_>>>())
            .map(Some)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "Attention mode 2 requires compatible dense FP32 Q/K/V shapes".into(),
                )
            })
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let shapes = inputs
            .iter()
            .map(|view| view.shape.to_vec())
            .collect::<Vec<_>>();
        let dtypes = inputs.iter().map(|view| view.dtype).collect::<Vec<_>>();
        let plan = self.plan(&shapes,&dtypes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift MultiHeadAttention requires FP32 Q/K/V with compatible head and cache geometry and an optional INT32/INT64 padding mask, got shapes {shapes:?} and dtypes {dtypes:?}"
            ))
        })?;
        let kernel = {
            let mut compiled = self.compiled.lock().map_err(|_| {
                EpError::KernelFailed(
                    "ML Drift MultiHeadAttention graph cache lock was poisoned".into(),
                )
            })?;
            if let Some((cached, kernel)) = &*compiled
                && cached == &plan
            {
                Arc::clone(kernel)
            } else {
                let kernel = Arc::new(plan.compile(Arc::clone(&self.backend))?);
                *compiled = Some((plan, Arc::clone(&kernel)));
                kernel
            }
        };
        kernel.execute(inputs, outputs)
    }
}

#[derive(PartialEq, Eq)]
pub(super) struct MultiHeadAttention {
    standard: bool,
    geometry: [i32; 16],
    mask: Option<[i32; 4]>,
    inputs: Vec<Option<(Vec<usize>, DataType)>>,
    outputs: Vec<Option<Vec<usize>>>,
}

pub(super) enum VisibleScores {
    Static(MultiHeadAttention),
    Rebind(Attributes),
}

impl VisibleScores {
    pub(super) fn prepare(self, node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        match self {
            Self::Static(plan) => Ok(Box::new(plan.compile(backend)?)),
            Self::Rebind(attrs) => Ok(Box::new(Dispatch {
                node: node.clone(),
                backend,
                scores: Some(attrs),
                compiled: Mutex::new(None),
            })),
        }
    }
}

impl MultiHeadAttention {
    pub(super) fn parse(
        node: &Node,
        opset: u64,
        shapes: &[Vec<usize>],
        dtypes: &[DataType],
    ) -> Option<Self> {
        let attrs = Attributes::from_node(node, opset)?;
        Self::geometry(node, attrs, shapes, dtypes, false)
    }

    // Standard Attention mode 2 exposes masked scores before softmax. The
    // native primitive has two additional input slots for projection bias
    // and integer padding. Map metadata only, keeping the ONNX graph intact.
    pub(super) fn scores(graph: &nxrt_ir::Graph, node: &Node, opset: u64) -> Option<VisibleScores> {
        if !node.is_default_domain()
            || node.op_type != "Attention"
            || !(23..=29).contains(&opset)
            || node.has_runtime_artifact()
            || !node.overload.is_empty()
            || !matches!(node.outputs(), [Some(_), Some(_), Some(_), Some(_)])
            || !matches!(
                node.inputs(),
                [Some(_), Some(_), Some(_)]
                    | [Some(_), Some(_), Some(_), Some(_)]
                    | [Some(_), Some(_), Some(_), Some(_), Some(_), Some(_)]
            )
            || !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(graph, node)
            || node.attr("qk_matmul_output_mode")?.as_int()? != 2
            || node.attributes.keys().any(|k| {
                !matches!(
                    k.as_str(),
                    "q_num_heads" | "kv_num_heads" | "scale" | "qk_matmul_output_mode"
                )
            })
        {
            return None;
        }
        let heads = usize::try_from(node.attr("q_num_heads")?.as_int()?).ok()?;
        if heads == 0 || node.attr("kv_num_heads")?.as_int()? != heads as i64 {
            return None;
        }
        let scale = if let Some(s) = node.attr("scale") {
            let x = s.as_float()?;
            if !x.is_finite() || x <= 0. {
                return None;
            }
            x
        } else {
            0.
        };
        let shape = |v| nxrt_ir::as_static_shape(graph.value(v).tensor_shape()?);
        if node
            .input_values()
            .chain(node.output_values())
            .any(|v| graph.value(v).dtype() != DataType::Float32)
        {
            return None;
        }
        let attrs = Attributes {
            heads,
            scale,
            causal: false,
            filter: 0.,
        };
        let Some(shapes) = node.input_values().map(shape).collect::<Option<Vec<_>>>() else {
            if node.inputs().len() == 3
                && node
                    .input_values()
                    .all(|v| graph.value(v).shape().len() == 3)
                && node
                    .output_values()
                    .zip([3, 4, 4, 4])
                    .all(|(v, r)| graph.value(v).shape().len() == r)
            {
                return Some(VisibleScores::Rebind(attrs));
            }
            return None;
        };
        if shapes[1].len() != 3 || shapes[2].len() != 3 {
            return None;
        }
        let plan = Self::geometry(node, attrs, &shapes, &[DataType::Float32; 6], true)?;
        for (v, expected) in node.output_values().zip(&plan.outputs) {
            if &shape(v)? != expected.as_ref()? {
                return None;
            }
        }
        Some(VisibleScores::Static(plan))
    }

    fn geometry(
        node: &Node,
        attrs: Attributes,
        shapes: &[Vec<usize>],
        dtypes: &[DataType],
        standard: bool,
    ) -> Option<Self> {
        let Attributes {
            heads,
            causal,
            filter,
            mut scale,
        } = attrs;

        let mut inputs = node
            .inputs()
            .iter()
            .enumerate()
            .map(|(slot, name)| {
                if name.is_none() {
                    return Some(None);
                }
                let dtype = *dtypes.get(slot)?;
                if !standard && !supports_dtype(slot, dtype) {
                    return None;
                }
                Some(Some((shapes.get(slot)?.clone(), dtype)))
            })
            .collect::<Option<Vec<_>>>()?;
        if standard {
            inputs.splice(3..3, [None, None]);
        }
        let has = |slot| inputs.get(slot).is_some_and(Option::is_some);
        let shape = |slot: usize| Some(inputs.get(slot)?.as_ref()?.0.as_slice());
        let [batch, queries, hidden] = *shape(0)? else {
            return None;
        };
        checked_dims(shape(0)?)?;
        if hidden % heads != 0 {
            return None;
        }
        let depth = hidden / heads;
        let key = shape(1)?;
        let value = shape(2)?;
        checked_dims(key)?;
        checked_dims(value)?;
        let (keys, value_depth, pretransposed) = match (key, value) {
            ([kb, k, kh], [vb, v, vh])
                if *kb == batch && *vb == batch && k == v && *kh == hidden && vh % heads == 0 =>
            {
                (*k, vh / heads, false)
            }
            ([kb, kh, k, kd], [vb, vh, v, vd])
                if *kb == batch
                    && *vb == batch
                    && *kh == heads
                    && kh == vh
                    && k == v
                    && *kd == depth =>
            {
                (*k, *vd, true)
            }
            _ => return None,
        };
        let value_hidden = heads.checked_mul(value_depth)?;
        let past = if has(6) {
            let [pb, ph, length, pd] = *shape(6)? else {
                return None;
            };
            if (pb, ph, pd) != (batch, heads, depth)
                || shape(7)? != [batch, heads, length, value_depth]
            {
                return None;
            }
            length
        } else {
            0
        };
        let total = keys.checked_add(past)?;
        let candidates = [
            vec![batch, queries, value_hidden],
            vec![batch, heads, total, depth],
            vec![batch, heads, total, value_depth],
            vec![batch, heads, queries, total],
        ];
        for dims in &candidates {
            checked_dims(dims)?;
        }
        if has(3) {
            let width = hidden.checked_mul(2)?.checked_add(value_hidden)?;
            if shape(3)? != [width] {
                return None;
            }
            checked_dims(&[width])?;
        }
        let (pad_mode, pad_words) = if has(4) {
            let (sizes, dtype) = inputs[4].as_ref()?;
            let words = usize::from(*dtype == DataType::Int64) + 1;
            let max_index = checked_dims(sizes)?
                .into_iter()
                .try_fold(words, |n, dim| n.checked_mul(dim as usize))?;
            if max_index > (i32::MAX - 3) as usize {
                return None;
            }
            let mode = if sizes == &[batch] {
                1
            } else if sizes == &[batch.checked_mul(3)?.checked_add(2)?] {
                2
            } else if sizes == &[batch, total] {
                3
            } else if sizes == &[batch, queries, total] {
                4
            } else {
                return None;
            };
            (mode, words as i32)
        } else {
            (0, 0)
        };
        let mask = if has(5) {
            let dims = shape(5)?;
            let [mb, mh, q, k] = *dims else {
                return None;
            };
            if (mb != 1 && mb != batch) || (mh != 1 && mh != heads) || q != queries || k != total {
                return None;
            }
            Some(checked_dims(dims)?.try_into().ok()?)
        } else {
            None
        };
        let mut output_flags = 0;
        let outputs = node
            .outputs()
            .iter()
            .zip(candidates)
            .enumerate()
            .map(|(slot, (name, shape))| {
                name.as_ref().map(|_| {
                    output_flags |= 1 << slot;
                    shape
                })
            })
            .collect();
        let flags = i32::from(pretransposed) | (i32::from(has(3)) << 1) | (i32::from(causal) << 2);
        if scale == 0.0 {
            scale = 1.0 / (depth as f32).sqrt();
        }
        Some(Self {
            standard,
            geometry: [
                batch as i32,
                heads as i32,
                queries as i32,
                keys as i32,
                past as i32,
                depth as i32,
                value_depth as i32,
                output_flags,
                flags,
                scale.to_bits() as i32,
                pad_mode,
                pad_words,
                filter.to_bits() as i32,
                0,
                0,
                0,
            ],
            mask,
            inputs,
            outputs,
        })
    }

    fn compile(&self, backend: Arc<Backend>) -> Result<MultiHeadAttentionKernel> {
        let handle = super::attention::lowering::compile_multi_head(
            &backend.builder_api,
            self.geometry,
            self.mask,
            self.standard,
        )?;
        Ok(MultiHeadAttentionKernel {
            standard: self.standard,
            graph: DeviceGraph { handle, backend },
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
        })
    }
}

struct MultiHeadAttentionKernel {
    standard: bool,
    graph: DeviceGraph,
    inputs: Vec<Option<(Vec<usize>, DataType)>>,
    outputs: Vec<Option<Vec<usize>>>,
}

impl Kernel for MultiHeadAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = |slot: usize, port: &str| {
            EpError::KernelFailed(format!(
                "ML Drift MultiHeadAttention {port} {slot} must match its compiled dtype and shape in a dense host buffer"
            ))
        };
        let mut sources = Vec::with_capacity(self.inputs.len());
        for (slot, spec) in self.inputs.iter().enumerate() {
            let Some((shape, dtype)) = spec else {
                continue;
            };
            let port = if self.standard && slot >= 5 {
                slot - 2
            } else {
                slot
            };
            let view = inputs.get(port).ok_or_else(|| invalid(port, "input"))?;
            if view.is_absent()
                || view.dtype != *dtype
                || view.shape != shape
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
            {
                return Err(invalid(slot, "input"));
            }
            // A zero-length past is represented by the same native graph as absent past.
            if slot >= 6 && shape[2] == 0 {
                continue;
            }
            let pointer = view.data_ptr::<u32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid(slot, "input"));
            }
            sources.push(pointer.cast::<c_void>());
        }
        let mut destinations = Vec::with_capacity(self.outputs.len());
        for (slot, expected) in self.outputs.iter().enumerate() {
            let Some(shape) = expected else {
                continue;
            };
            let output = outputs
                .get_mut(slot)
                .ok_or_else(|| invalid(slot, "output"))?;
            let pointer = output.data_ptr_mut::<f32>();
            if output.is_absent()
                || output.dtype != DataType::Float32
                || output.shape != shape
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
                || pointer.is_null()
                || !pointer.is_aligned()
            {
                return Err(invalid(slot, "output"));
            }
            destinations.push(pointer.cast());
        }
        let mut error = [0; 1024];
        // SAFETY: the validated dense buffers match the compiled graph ports and stay live.
        let status = unsafe { self.graph.handle.run(&sources, &destinations, &mut error) };
        if status != 0 {
            return Err(diagnostic("run MultiHeadAttention", &error));
        }
        Ok(())
    }
}

#[test]
fn visible_scores_require_the_masked_stage_and_exact_port_geometry() {
    use nxrt_ir::{Attribute, Graph, NodeId, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let mut value = |shape: Vec<usize>| g.create_value(DataType::Float32, static_shape(shape));
    let q = value(vec![1, 2, 4]);
    let k = value(vec![1, 3, 4]);
    let v = value(vec![1, 3, 6]);
    let y = value(vec![1, 2, 6]);
    let pk = value(vec![1, 2, 3, 2]);
    let pv = value(vec![1, 2, 3, 3]);
    let scores = value(vec![1, 2, 2, 3]);
    let mut n = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![y, pk, pv, scores],
    );
    for key in ["q_num_heads", "kv_num_heads", "qk_matmul_output_mode"] {
        n.attributes.insert(key.into(), Attribute::Int(2));
    }
    assert!(matches!(
        MultiHeadAttention::scores(&g, &n, 29),
        Some(VisibleScores::Static(_))
    ));
    for key in ["qk_matmul_output_mode", "kv_num_heads", "is_causal"] {
        let mut other = n.clone();
        other.attributes.insert(key.into(), Attribute::Int(1));
        assert!(MultiHeadAttention::scores(&g, &other, 29).is_none());
    }
    n.set_outputs(vec![Some(y), Some(pk), Some(pv), Some(pk)]);
    assert!(MultiHeadAttention::scores(&g, &n, 29).is_none());
}
