//! Last-axis FP32 RMS normalization followed by a sigmoid gate. A positive
//! group count swaps the two head axes before the sigmoid. Offsets are in
//! logical elements so the wire contract is independent of Metal packing.
use super::*;

nxrt_ir::define_operator!(pub(in crate::drift::graph) GatedNorm,crate::drift::DRIFT_DOMAIN,"GatedRMS",1,
    inputs [input,scale,gate], optional [], outputs [output], optional [],
    attributes [epsilon:f32="epsilon"=>1e-5,groups:i64="groups"=>0,offset:i64="offset"=>0]);

impl GatedNorm {
    pub(in crate::drift::graph) fn from_match(g: &Graph, m: &GatedRms) -> Option<Self> {
        let norm = g.node(m.norm);
        let epsilon = crate::layer_normalization::Spec::last_axis_rms_epsilon(
            norm,
            g.effective_opset(norm)?,
            logical_shape(g, m.input).ok()?.len(),
        )?;
        let op = Self {
            input: m.input,
            scale: m.scale,
            gate: m.gate,
            output: m.output,
            epsilon,
            groups: m.permuted.map_or(0, |dims| i64::from(dims[0])),
            offset: i64::from(m.gate_slice_offset) * 4,
        };
        op.layout(g)?;
        Some(op)
    }

    pub(in crate::drift::graph) fn layout(&self, g: &Graph) -> Option<GateLayout> {
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for id in [self.input, self.scale, self.gate, self.output] {
            if g.try_value(id)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, id).ok()?;
        }
        let shape = logical_shape(g, self.input).ok()?;
        let width = *shape.last()?;
        if !self.epsilon.is_finite()
            || self.epsilon < 0.
            || !(4..=2048).contains(&width)
            || width % 4 != 0
            || retained_axes(&shape).len() > 4
            || logical_shape(g, self.scale).ok()? != [width]
            || logical_shape(g, self.output).ok()? != shape
        {
            return None;
        }
        let gate = logical_shape(g, self.gate).ok()?;
        if self.groups == 0 {
            return (self.offset == 0 && gate == shape).then_some(GateLayout::Direct);
        }
        let groups = i32::try_from(self.groups).ok()?;
        let offset = i32::try_from(self.offset).ok()?;
        let [1, 1, heads, w] = tensor(g, self.input).ok()?.shape() else {
            return None;
        };
        if groups < 2 || heads % groups != 0 || heads / groups < 2 || offset < 0 || offset % 4 != 0
        {
            return None;
        }
        let channels = heads / groups;
        let end = offset.checked_add(heads.checked_mul(w)?)?;
        let grouped = gate == [1, 1, groups as usize, channels as usize, width];
        let [1, 1, 1, words] = tensor(g, self.gate).ok()?.shape() else {
            return (offset == 0 && grouped).then_some(GateLayout::Permuted {
                groups,
                channels,
                width: w,
                offset: 0,
            });
        };
        (gate.len() >= 2 && gate[..gate.len() - 1].iter().all(|&d| d == 1) && end <= words)
            .then_some(GateLayout::Permuted {
                groups,
                channels,
                width: w,
                offset,
            })
    }
}

#[derive(Clone, Copy)]
pub(in crate::drift::graph) enum GateLayout {
    Direct,
    Permuted {
        groups: i32,
        channels: i32,
        width: i32,
        offset: i32,
    },
}

pub(super) struct Normalize;
impl nxrt_ep_api::registry::KernelSpec for Normalize {
    type Op<'g> = GatedNorm;
    type Context = Graph;
    fn admits(&self, op: &GatedNorm, g: &Graph) -> bool {
        op.layout(g).is_some()
    }
}

// The source matcher verified each view and slice. Only their shape
// parameters are represented by the serialized head mapping and range.
pub(in crate::drift::graph) fn encoded_parameter(call: &Node, source: &Node, slot: usize) -> bool {
    call.op_type == "GatedRMS"
        && source.is_default_domain()
        && matches!(
            (source.op_type.as_str(), slot),
            ("Reshape", 1) | ("Slice", 1..=4)
        )
}
