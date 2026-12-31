//! Match a block-diagonal mask before the quadratic Equal is evaluated.
//! The segmented kernel reads cumulative boundaries directly.
use super::*;
pub(super) struct Fusion;

fn constant(g: &Graph, v: ValueId, ty: DataType, shape: &[Dim], bytes: &[u8]) -> Option<()> {
    let WeightRef::Inline(t) = g.initializer(v)? else {
        return None;
    };
    (g.is_constant_initializer(v)
        && t.dtype == ty
        && g.value(v).shape() == shape
        && t.data.as_ref() == bytes)
        .then_some(())
}

fn recognize(g: &Graph, id: NodeId) -> Option<(Vec<NodeId>, Node)> {
    let n = g.node(id);
    if n.op_type != "Squeeze" {
        return None;
    }
    let [Some(y)] = n.outputs() else { return None };
    let mut ids = vec![];
    let mut producer = |v: ValueId, op: &str| {
        let key = g.value(v).producer()?;
        let p = g.node(key);
        if !p.is_default_domain()
            || !p.overload.is_empty()
            || p.has_runtime_artifact()
            || g.effective_opset(p) != Some(29)
            || p.op_type != op
            || p.outputs() != [Some(v)]
        {
            return None;
        }
        if !matches!(op, "Attention" | "ReduceSum" | "Cast") && !p.attributes.is_empty() {
            return None;
        }
        if key != id && !ids.contains(&key) {
            ids.push(key)
        }
        Some(p)
    };
    let [Some(out), Some(z)] = producer(*y, "Squeeze")?.inputs() else {
        return None;
    };
    constant(
        g,
        *z,
        DataType::Int64,
        &[Dim::Static(1)],
        &0i64.to_le_bytes(),
    )?;
    let att = producer(*out, "Attention")?;
    let [Some(q), Some(k), Some(v), Some(mask)] = att.inputs() else {
        return None;
    };
    let h = att.attr("q_num_heads")?.as_int()?;
    if h <= 0
        || att.attr("kv_num_heads")?.as_int() != Some(h)
        || att
            .attributes
            .keys()
            .any(|a| !matches!(a.as_str(), "q_num_heads" | "kv_num_heads" | "scale"))
        || att
            .attr("scale")
            .is_some_and(|a| !matches!(a,Attribute::Float(f) if f.is_finite() && *f>0.))
    {
        return None;
    }
    let mut inputs = vec![];
    let mut geometry = None;
    for &x in [q, k, v] {
        let [Some(raw), Some(axis)] = producer(x, "Unsqueeze")?.inputs() else {
            return None;
        };
        let [tokens, Dim::Static(d)] = g.value(*raw).shape() else {
            return None;
        };
        if axis != z
            || *d == 0
            || !d.is_multiple_of(h as usize)
            || g.value(*raw).dtype() != g.value(*y).dtype()
        {
            return None;
        }
        if let Some((t, width)) = geometry {
            if t != tokens || (inputs.len() == 1 && width != d) {
                return None;
            }
        } else {
            geometry = Some((tokens, d))
        }
        inputs.push(Some(*raw));
    }
    let [Some(col), Some(segment)] = producer(*mask, "Equal")?.inputs() else {
        return None;
    };
    let [Some(s), Some(axis)] = producer(*col, "Unsqueeze")?.inputs() else {
        return None;
    };
    if s != segment {
        return None;
    }
    constant(
        g,
        *axis,
        DataType::Int64,
        &[Dim::Static(1)],
        &1i64.to_le_bytes(),
    )?;
    let reduce = producer(*s, "ReduceSum")?;
    let [Some(flags), Some(dim)] = reduce.inputs() else {
        return None;
    };
    if dim != axis || reduce.attributes.len() != 1 || reduce.attr("keepdims")?.as_int() != Some(0) {
        return None;
    }
    let cast = producer(*flags, "Cast")?;
    let [Some(test)] = cast.inputs() else {
        return None;
    };
    if cast.attributes.len() != 1
        || cast.attr("to")?.as_int() != Some(DataType::Int32.to_onnx().into())
    {
        return None;
    }
    let [Some(column), Some(cu)] = producer(*test, "Less")?.inputs() else {
        return None;
    };
    if g.value(*cu).dtype() != DataType::Int32 || g.value(*cu).shape().len() != 1 {
        return None;
    }
    let [Some(seq), Some(dim)] = producer(*column, "Unsqueeze")?.inputs() else {
        return None;
    };
    if dim != axis {
        return None;
    }
    let [Some(start), Some(count), Some(step)] = producer(*seq, "Range")?.inputs() else {
        return None;
    };
    constant(g, *start, DataType::Int32, &[], &0i32.to_le_bytes())?;
    constant(g, *step, DataType::Int32, &[], &1i32.to_le_bytes())?;
    let [Some(source), Some(last)] = producer(*count, "Gather")?.inputs() else {
        return None;
    };
    if source != cu {
        return None;
    }
    constant(g, *last, DataType::Int64, &[], &(-1i64).to_le_bytes())?;
    inputs.extend([Some(*cu), Some(*cu)]);
    let mut fused = n.clone();
    fused.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    fused.version = Some(1);
    fused.op_type = "PackedVarlenAttention".into();
    fused.set_inputs(inputs);
    fused
        .attributes
        .insert("num_heads".into(), Attribute::Int(h));
    if let Some(scale) = att.attr("scale") {
        fused.attributes.insert("scale".into(), scale.clone());
    }
    Some((ids, fused))
}
impl OptimizationPass for Fusion {
    fn name(&self) -> &str {
        "CpuSegmentedAttentionFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> OptimizerResult<()> {
        rewrite_closed(g, recognize)
    }
}
