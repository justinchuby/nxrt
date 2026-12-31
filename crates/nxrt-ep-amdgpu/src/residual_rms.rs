use crate::closed::DOMAIN;
#[cfg(target_os = "linux")]
use crate::hip::{GraphApi, HipKernel, InvocationGraph, overlaps, ptr_arg};
use crate::{fp32_pair, rms_norm};
use nxrt_ep_api::Result;
#[cfg(target_os = "linux")]
use nxrt_ep_api::{
    Kernel, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel},
};
use nxrt_ir::DataType;
#[cfg(target_os = "linux")]
use nxrt_ir::DeviceId;
use nxrt_ir::{
    Graph, Node, ValueId,
    graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext},
    pattern::Pattern,
};
use std::sync::LazyLock;
#[cfg(target_os = "linux")]
use std::{ffi::c_void, sync::Arc};
pub(crate) const OP: &str = "ResidualRms";
#[cfg(target_os = "linux")]
pub(crate) const SOURCE: &str = concat!(
    "#define NXRT_RESIDUAL_RMS\n",
    include_str!("rms_norm.hip"),
    "\0"
);
#[cfg(target_os = "linux")]
const SHARED_BYTES: u32 = rms_norm::THREADS * size_of::<f32>() as u32;

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        r"
    (lhs, rhs, scale) => {
        residual = Add(lhs, rhs)
        normalized = RMSNormalization(residual, scale)
        return residual, normalized
    }",
    )
    .expect("AMD residual RMS pattern must compile")
});

#[derive(Clone, Copy, PartialEq, Eq)]
struct Slots {
    inputs: [ValueId; 3],
    outputs: [ValueId; 2],
}

pub(crate) struct Fuse;
impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-residual-rms"
    }
    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        // The strict adapter schedules closed multi-output replacements.
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        crate::closed::select(graph, &PATTERN, |matched| {
            let capture = |name| {
                matched.value(name).map(|v| {
                    v.expect("fixed ResidualRms pattern captures every slot")
                        .id()
                })
            };
            let inputs = [capture("lhs")?, capture("rhs")?, capture("scale")?];
            let outputs = [capture("residual")?, capture("normalized")?];
            let add = graph.node(
                graph
                    .value(outputs[0])
                    .producer()
                    .expect("pattern Add producer"),
            );
            let norm = graph.node(
                graph
                    .value(outputs[1])
                    .producer()
                    .expect("pattern RMS producer"),
            );
            if !add.is_default_domain()
                || add.op_type != "Add"
                || graph.effective_opset(add) != Some(crate::ONNX_OPSET)
                || !add.overload.is_empty()
                || !add.attributes.is_empty()
                || !matches!(add.inputs(), [Some(_), Some(_)])
                || add.outputs() != [Some(outputs[0])]
                || !observed(graph, outputs[0], Some(norm.id()))
                || !observed(graph, outputs[1], None)
            {
                return Ok(None);
            }
            let Ok(spec) = rms_norm::Spec::parse(norm, graph.effective_opset(norm).unwrap_or(0))
            else {
                return Ok(None);
            };
            if check_values(graph, Slots { inputs, outputs }, &spec).is_err() {
                return Ok(None);
            }
            let mut replacement = ResidualCall {
                lhs: inputs[0],
                rhs: inputs[1],
                scale: inputs[2],
                residual: outputs[0],
                normalized: outputs[1],
                epsilon: spec.epsilon,
            }
            .into_node();
            replacement.set_id(norm.id());
            Ok(Some(replacement))
        })
    }
}

fn observed(graph: &Graph, value: ValueId, internal: Option<nxrt_ir::NodeId>) -> bool {
    graph.value(value).is_graph_output()
        || graph
            .uses(value)
            .iter()
            .any(|&(user, _)| Some(user) != internal)
}

nxrt_ir::define_operator!(pub(crate) ResidualCall, DOMAIN,OP,1,
    inputs [lhs,rhs,scale], optional [], outputs [residual,normalized], optional [],
    attributes [epsilon:f32="epsilon"=>1e-5]);

struct DenseResidual;
impl nxrt_ep_api::registry::KernelSpec for DenseResidual {
    type Op<'g> = ResidualCall;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &ResidualCall, g: &Graph) -> bool {
        let slots = Slots {
            inputs: [op.lhs, op.rhs, op.scale],
            outputs: [op.residual, op.normalized],
        };
        op.epsilon.is_finite()
            && op.epsilon >= 0.
            && op.residual != op.normalized
            && slots.outputs.iter().all(|v| !slots.inputs.contains(v))
            && check_values(g, slots, &rms_norm::Spec::final_axis(op.epsilon)).is_ok()
    }
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == OP
}

fn unsupported(reason: impl std::fmt::Display) -> nxrt_ep_api::EpError {
    fp32_pair::unsupported(OP, reason)
}

fn check_values(graph: &Graph, slots: Slots, spec: &rms_norm::Spec) -> Result<()> {
    let [lhs, rhs, scale] = slots.inputs.map(|id| graph.value(id));
    for other in [
        rhs,
        graph.value(slots.outputs[0]),
        graph.value(slots.outputs[1]),
    ] {
        fp32_pair::check_values(OP, lhs, other)?;
    }
    spec.check_inputs(
        &[lhs.shape().to_vec(), scale.shape().to_vec()],
        &[lhs.dtype(), scale.dtype()],
        &[lhs.layout.clone(), scale.layout.clone()],
    )
}

pub(crate) fn check_node(graph: &Graph, node: &Node, opset: u64) -> Result<rms_norm::Spec> {
    if opset != 1
        || !matches(node)
        || graph.opset_import(DOMAIN) != Some(1)
        || !graph
            .try_node(node.id())
            .is_some_and(|n| std::ptr::eq(n, node))
    {
        return Err(unsupported(
            "bind a graph-owned revision 1 ResidualRms call before kernel selection",
        ));
    }
    let selected = nxrt_ep_api::registry::select_typed_node(&[DenseResidual],graph,node,graph)
        .ok_or_else(||unsupported(
            "bind three dense FP32 operands and two distinct equal-shape results with a final-axis scale and finite nonnegative epsilon",
        ))?;
    Ok(rms_norm::Spec::final_axis(selected.op.epsilon))
}

pub(crate) fn replay_spec(
    graph: &Graph,
    node: &Node,
    opset: u64,
) -> Result<(rms_norm::Spec, usize)> {
    let spec = check_node(graph, node, opset)?;
    let ([Some(lhs), Some(rhs), Some(scale)], [Some(residual), Some(norm)]) =
        (node.inputs(), node.outputs())
    else {
        return Err(unsupported(
            "bind the verified residual and normalized route",
        ));
    };
    if lhs == rhs
        || [lhs, rhs].iter().any(|id| {
            graph.inputs().contains(id)
                || graph.outputs().contains(id)
                || graph.value(**id).producer().is_none()
        })
        || [residual, norm]
            .iter()
            .any(|id| graph.outputs().contains(id) || graph.uses(**id).is_empty())
        || graph.inputs().contains(scale)
        || graph.initializer(*scale).is_none()
        || graph.value(*scale).producer().is_some()
    {
        return Err(unsupported(
            "retained ResidualRms needs two distinct certified scratch inputs, two live private outputs, and an immutable Compile-owned scale",
        ));
    }
    let width = graph
        .value(*lhs)
        .shape()
        .last()
        .and_then(|dim| dim.as_static())
        .ok_or_else(|| unsupported("bind the compile-known residual width"))?;
    Ok((spec, width))
}

#[cfg(target_os = "linux")]
pub(crate) struct ResidualRms {
    pub(crate) spec: rms_norm::Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) retained: Option<(GraphApi, usize)>,
}

#[cfg(target_os = "linux")]
impl ResidualRms {
    pub(crate) fn replay_width(&self) -> Option<usize> {
        self.retained
            .filter(|_| self.kernel.replay_supported())
            .map(|(_, width)| width)
    }

    fn check_replay_geometry(&self, width: usize, blocks: u32) -> Result<()> {
        if let Some((_, compiled_width)) = self.retained
            && (width != compiled_width || blocks == 0)
        {
            return Err(unsupported(format!(
                "bind nonempty residual rows with retained width {compiled_width}; got width {width}, rows {blocks}"
            )));
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Kernel for ResidualRms {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let [lhs, rhs, scale] = inputs else {
            return Err(unsupported("bind two residual inputs and one scale"));
        };
        if inputs
            .iter()
            .any(|v| !v.present || v.dtype != DataType::Float32)
            || lhs.shape != rhs.shape
        {
            return Err(unsupported(format!(
                "bind equal FP32 residual operands and FP32 scale; got {inputs:?}"
            )));
        }
        let (width, blocks) = self.spec.geometry(lhs.shape, scale.shape)?;
        self.check_replay_geometry(width, blocks)?;
        Ok(Some(vec![lhs.shape.to_vec(), lhs.shape.to_vec()]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.retained.map(|_| self as &dyn DeviceRecordingKernel)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.retained.is_some() {
            return Err(unsupported(
                "direct execution is disabled for retained ResidualRms",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

#[cfg(target_os = "linux")]
impl DeviceRecordingKernel for ResidualRms {
    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        let (api, _) = self
            .retained
            .ok_or_else(|| unsupported("ordinary ResidualRms cannot record"))?;
        InvocationGraph::for_partition(&self.kernel, api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        let recording = InvocationGraph::from_recording(recording)?;
        if self.retained.is_none() || !recording.is_retained() {
            return Err(unsupported(
                "use the certified Native retained ResidualRms route",
            ));
        }
        self.execute_bound(inputs, outputs, Some(recording))
    }
}

#[cfg(target_os = "linux")]
impl ResidualRms {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let ([lhs, rhs, scale], [residual, normalized]) = (inputs, outputs) else {
            return Err(unsupported(
                "bind lhs, rhs, scale, residual output and normalized output",
            ));
        };
        let (width, blocks) = self.spec.geometry(lhs.shape, scale.shape)?;
        self.check_replay_geometry(width, blocks)?;
        let shape = lhs.shape;
        if rhs.shape != shape || residual.shape != shape || normalized.shape != shape {
            return Err(unsupported(format!(
                "bind both operands and both outputs with shape {shape:?}"
            )));
        }
        for (i, v) in inputs.iter().enumerate() {
            v.validate()?;
            if v.dtype != DataType::Float32
                || v.device != self.device
                || !v.is_contiguous()
                || (v.is_absent() && (blocks != 0 || i == 2))
            {
                return Err(unsupported(format!(
                    "bind contiguous FP32 inputs on {:?}",
                    self.device
                )));
            }
        }
        for v in [&*residual, &*normalized] {
            v.validate()?;
            if v.dtype != DataType::Float32
                || v.device != self.device
                || !v.is_contiguous()
                || v.is_absent()
            {
                return Err(unsupported(format!(
                    "bind contiguous FP32 writable outputs on {:?}",
                    self.device
                )));
            }
        }
        if blocks == 0 {
            return Ok(());
        }
        let mut a = lhs.data_ptr::<c_void>();
        let mut b = rhs.data_ptr::<c_void>();
        let mut w = scale.data_ptr::<c_void>();
        let mut r = residual.data_ptr_mut::<c_void>();
        let mut y = normalized.data_ptr_mut::<c_void>();
        if [a.addr(), b.addr(), w.addr(), r.addr(), y.addr()]
            .iter()
            .any(|p| !p.is_multiple_of(align_of::<f32>()))
        {
            return Err(unsupported("bind naturally aligned FP32 buffers"));
        }
        let bytes = residual.byte_size();
        let reads = [
            (a.addr(), lhs.byte_size()),
            (b.addr(), rhs.byte_size()),
            (w.addr(), scale.byte_size()),
        ];
        if overlaps(r.addr(), bytes, y.addr(), bytes)
            || [r.addr(), y.addr()].into_iter().any(|out| {
                reads
                    .iter()
                    .any(|&(src, len)| overlaps(src, len, out, bytes))
            })
        {
            return Err(unsupported(
                "bind disjoint outputs outside every input buffer",
            ));
        }
        let mut width = width as u64;
        let mut epsilon = self.spec.epsilon;
        let mut args = [
            ptr_arg(&mut a),
            ptr_arg(&mut b),
            ptr_arg(&mut w),
            ptr_arg(&mut r),
            ptr_arg(&mut y),
            ptr_arg(&mut width),
            ptr_arg(&mut epsilon),
        ];
        if let Some(recording) = recording {
            // SAFETY: The original fused ABI and shared memory are unchanged.
            // Native pins every checked input and both outputs through its fence.
            return unsafe {
                self.kernel.record_graph_node_with_shared(
                    recording,
                    "retained ResidualRms",
                    blocks,
                    rms_norm::THREADS,
                    SHARED_BYTES,
                    &mut args,
                )
            };
        }
        // SAFETY: All buffers were checked for shape, device, extent, alignment and aliasing.
        unsafe {
            self.kernel
                .launch_with_shared(blocks, rms_norm::THREADS, SHARED_BYTES, &mut args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, Dim, NodeId, static_shape};

    #[test]
    fn reloaded_residual_preserves_both_live_slots_and_rechecks_metadata() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let s = Dim::Symbolic(graph.intern_symbol("s"));
        let shape = vec![1.into(), s, 17.into()];
        let [a, b, r, y] =
            std::array::from_fn(|_| graph.create_value(DataType::Float32, shape.clone()));
        let scale = graph.create_value(DataType::Float32, static_shape([17]));
        graph.set_inputs(vec![a, b, scale]);
        graph.set_outputs(vec![y, r]);
        let add = graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![r]));
        let mut norm = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(r), Some(scale)],
            vec![y],
        );
        norm.attributes
            .insert("epsilon".into(), Attribute::Float(1e-4));
        let norm = graph.insert_node(norm);
        #[cfg(feature = "fusion-ablation")]
        crate::closed::check_ablation(&graph, crate::fusion::Rules::AmdgpuFuseResidualRms, 1);
        let [proposal] = Fuse
            .closed_replacements(&graph)
            .unwrap()
            .try_into()
            .ok()
            .unwrap();
        assert_eq!(
            proposal.replacement.inputs(),
            [Some(a), Some(b), Some(scale)]
        );
        assert_eq!(proposal.replacement.outputs(), [Some(r), Some(y)]);
        assert!(check_node(&graph, &proposal.replacement, 1).is_err());
        graph.set_outputs(vec![y]);
        assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
        graph.set_outputs(vec![y, r]);
        let mut invalid = graph.clone();
        invalid
            .node_mut(norm)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(0));
        assert!(Fuse.closed_replacements(&invalid).unwrap().is_empty());
        invalid = graph.clone();
        invalid.value_mut(b).set_shape(static_shape([17]));
        assert!(Fuse.closed_replacements(&invalid).unwrap().is_empty());
        graph.ensure_opset_import(DOMAIN, 1);
        graph.replace_node(norm, proposal.replacement);
        graph.remove_node(add);
        graph.validate().unwrap();
        assert_eq!(graph.outputs(), [y, r]);
        assert_eq!(
            check_node(&graph, graph.node(norm), 1).unwrap().epsilon,
            1e-4
        );
        assert!(!graph.node(norm).has_runtime_artifact());
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
        drop(graph);
        let mut graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
        let id = graph.value(graph.outputs()[0]).producer().unwrap();
        let n = graph.node(id);
        assert_eq!(
            n.outputs(),
            [Some(graph.outputs()[1]), Some(graph.outputs()[0])]
        );
        assert_eq!(check_node(&graph, n, 1).unwrap().epsilon, 1e-4);
        assert!(check_node(&graph, n, 2).is_err());
        assert!(replay_spec(&graph, n, 1).is_err());
        let b = n.inputs()[1].unwrap();
        let shape = graph.value(b).shape().to_vec();
        graph.value_mut(b).set_shape(static_shape([17]));
        assert!(check_node(&graph, graph.node(id), 1).is_err());
        graph.value_mut(b).set_shape(shape);
        for bad in [
            Attribute::Float(-1.),
            Attribute::Float(f32::NAN),
            Attribute::Int(1),
        ] {
            graph
                .node_mut(id)
                .attributes_mut()
                .insert("epsilon".into(), bad);
            assert!(check_node(&graph, graph.node(id), 1).is_err());
        }
    }
}
