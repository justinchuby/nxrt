//! Provider opt-in recovery of the standard external-cache attention region.
//! Discover candidate ports cheaply, then compare the full ONNX expansion
//! against those ports. No provenance, node names, or weight data are needed.
use crate::selection::{Candidate, Selection};
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext, Result};
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId, WeightRef};
use std::collections::{HashMap, HashSet};

pub struct GroupedAttentionFusion {
    pub domain: &'static str,
}
impl OptimizationPass for GroupedAttentionFusion {
    fn name(&self) -> &str {
        "GroupedAttentionFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> Result<()> {
        if g.opset_import(self.domain).is_some_and(|v| v != 1)
            || !g
                .nodes()
                .values()
                .any(|n| n.op_type == "Attention" && n.inputs().len() >= 4)
        {
            return Ok(());
        }
        let order = g.topological_order().map_err(|e| vec![e])?;
        let mut pick = Selection::new(g, &order);
        let mut used = HashSet::new();
        let mut groups = vec![];
        for &id in &order {
            let n = g.node(id);
            if !matches!(n.op_type.as_str(), "Identity" | "Cast") {
                continue;
            }
            let Some(candidate) = ports(g, n, self.domain) else {
                continue;
            };
            let Some(mut region) = prove(g, &candidate) else {
                continue;
            };
            region.remove(&id);
            let choice = Candidate::new(id, region.iter().copied())
                .publish(candidate.outputs()[1..].iter().flatten().copied());
            if pick.commit(choice, &mut used, || true) {
                region.insert(id);
                groups.push((region.into_iter().collect(), candidate));
            }
        }
        if !groups.is_empty() {
            g.ensure_opset_import(self.domain, 1);
            g.replace_node_groups(groups, &g.outputs().iter().copied().collect());
            g.validate()?;
        }
        Ok(())
    }
}

fn producer<'a>(g: &'a Graph, v: ValueId, op: &str) -> Option<&'a Node> {
    let n = g.node(g.value(v).producer()?);
    (n.op_type == op).then_some(n)
}
fn input(n: &Node, i: usize) -> Option<ValueId> {
    n.inputs().get(i).copied().flatten()
}
fn source(g: &Graph, v: ValueId, op: &str) -> Option<ValueId> {
    input(producer(g, v, op)?, 0)
}
fn integer(g: &Graph, v: ValueId) -> Option<i64> {
    let WeightRef::Inline(t) = g.initializer(v)? else {
        return None;
    };
    if !g.is_constant_initializer(v) || t.dtype != DataType::Int64 {
        return None;
    }
    Some(i64::from_le_bytes(t.data.as_ref().try_into().ok()?))
}
fn ports(g: &Graph, last: &Node, domain: &str) -> Option<Node> {
    let [Some(y)] = last.outputs() else {
        return None;
    };
    let att = producer(
        g,
        source(g, source(g, input(last, 0)?, "Reshape")?, "Transpose")?,
        "Attention",
    )?;
    let narrow = g.value(*y).dtype() != DataType::Float32;
    let native = |v| {
        if narrow {
            source(g, v, "Cast")
        } else {
            Some(v)
        }
    };
    let wide = |v| {
        source(g, v, "Cast")
            .filter(|&x| g.value(x).dtype() != DataType::Float32)
            .unwrap_or(v)
    };
    let mut args = vec![None; 12];
    let mut attrs = HashMap::new();
    let mut outputs = vec![Some(*y)];
    let mut kv = [input(att, 1)?, input(att, 2)?];
    if let Some(mask) = input(att, 3) {
        for x in &mut kv {
            *x = source(g, *x, "Pad")?;
        }
        let bias = producer(g, mask, "Concat")?;
        args[11] = Some(wide(source(
            g,
            source(g, input(bias, 1)?, "Expand")?,
            "Unsqueeze",
        )?));
        let valid = source(g, source(g, input(bias, 0)?, "Expand")?, "Where")?;
        if let Some(both) = producer(g, valid, "And") {
            let left = input(producer(g, input(both, 1)?, "Greater")?, 1)?;
            let w = integer(g, input(producer(g, left, "Sub")?, 1)?)?;
            attrs.insert("local_window_size".into(), Attribute::Int(w));
        }
    } else if let Some(left) = att.attr("left_window_size") {
        attrs.insert(
            "local_window_size".into(),
            Attribute::Int(left.as_int()?.checked_add(1)?),
        );
    }
    for key in ["scale", "softcap"] {
        if let Some(a) = att.attr(key) {
            attrs.insert(key.into(), a.clone());
        }
    }
    let cond = source(g, source(g, kv[0], "Where")?, "Unsqueeze")?;
    let lt = producer(g, cond, "Less")?;
    let totals = source(g, input(lt, 1)?, "Unsqueeze")?;
    let control = |v| wide(source(g, v, "Reshape").unwrap_or(v));
    args[5] = Some(control(source(g, totals, "Add")?));
    let cap = input(producer(g, input(lt, 0)?, "Range")?, 1)?;
    let mut heads = [input(att, 0)?, kv[0], kv[1]];
    for (i, v) in kv.into_iter().enumerate() {
        let end = g
            .consumers(v)
            .into_iter()
            .map(|id| g.node(id))
            .find(|n| n.op_type == last.op_type && input(n, 0) == Some(v));
        outputs.push(end.and_then(|n| n.outputs().first().copied().flatten()));
        let data = input(producer(g, v, "Where")?, 1)?;
        heads[i + 1] = if let Some(update) = producer(g, data, "TensorScatter") {
            args[i + 3] = Some(native(source(
                g,
                source(g, input(update, 0)?, "Slice")?,
                "Concat",
            )?)?);
            input(update, 1)?
        } else {
            data
        };
    }
    args[6] = Some(control(if args[3].is_some() {
        input(producer(g, cap, "Max")?, 1)?
    } else {
        cap
    }));
    for (i, v) in heads.into_iter().enumerate() {
        let view = producer(g, source(g, v, "Transpose")?, "Reshape")?;
        if i < 2 {
            let WeightRef::Inline(t) = g.initializer(input(view, 1)?)? else {
                return None;
            };
            let h = i64::from_le_bytes(t.data.get(16..24)?.try_into().ok()?);
            attrs.insert(
                if i == 0 { "num_heads" } else { "kv_num_heads" }.into(),
                Attribute::Int(h),
            );
        }
        let mut x = input(view, 0)?;
        if let Some(rope) = producer(g, x, "RotaryEmbedding") {
            if i == 0 {
                attrs.insert("do_rotary".into(), Attribute::Int(1));
                attrs.insert(
                    "rotary_interleaved".into(),
                    rope.attr("interleaved")?.clone(),
                );
                args[7] = Some(wide(input(rope, 1)?));
                args[8] = Some(wide(input(rope, 2)?));
                let pos = input(rope, 3)?;
                if source(g, pos, "Add")
                    .and_then(|v| source(g, v, "Unsqueeze"))
                    .and_then(|v| source(g, v, "Sub"))
                    != Some(totals)
                {
                    args[9] = Some(pos);
                }
            }
            x = input(rope, 0)?;
        }
        args[i] = Some(native(x)?);
    }
    if let Some(packed) = source(g, args[0]?, "Slice")
        && source(g, args[1]?, "Slice") == Some(packed)
        && source(g, args[2]?, "Slice") == Some(packed)
    {
        args[..3].copy_from_slice(&[Some(packed), None, None]);
    }
    while args.last() == Some(&None) {
        args.pop();
    }
    let mut candidate = last.clone();
    candidate.name = att.name.clone();
    candidate.op_type = "GroupQueryAttention".into();
    candidate.version = Some(1);
    candidate.set_domain(domain);
    candidate.set_inputs(args);
    while outputs.last() == Some(&None) {
        outputs.pop();
    }
    candidate.set_outputs(outputs);
    candidate.attributes = attrs;
    Some(candidate)
}

fn same_attr(a: &Attribute, b: &Attribute) -> bool {
    match (a, b) {
        (Attribute::Int(a), Attribute::Int(b)) => a == b,
        (Attribute::Ints(a), Attribute::Ints(b)) => a == b,
        (Attribute::Float(a), Attribute::Float(b)) => a.to_bits() == b.to_bits(),
        _ => false,
    }
}

// Build only a shape-only template for the candidate. Compare every live
// edge, including shared SSA values, output positions and literal bytes.
// Permit constant folding of Shape/Gather on a proven static dimension.
fn prove(g: &Graph, candidate: &Node) -> Option<HashSet<NodeId>> {
    let mut pattern = Graph::new();
    pattern.set_opset_import("", 29);
    let mut mapping = HashMap::new();
    let mut n = candidate.clone();
    n.set_inputs(
        candidate
            .inputs()
            .iter()
            .map(|x| {
                x.map(|v| {
                    let p = pattern.create_value(g.value(v).dtype(), g.value(v).shape().to_vec());
                    pattern.add_input(p);
                    mapping.insert(p, v);
                    p
                })
            })
            .collect(),
    );
    let mut work = vec![];
    n.set_outputs(
        candidate
            .outputs()
            .iter()
            .map(|x| {
                x.map(|v| {
                    let p = pattern.create_value(g.value(v).dtype(), g.value(v).shape().to_vec());
                    work.push((p, v));
                    p
                })
            })
            .collect(),
    );
    let id = pattern.insert_node(n);
    if !crate::microsoft_lowering::grouped::lower(
        &mut pattern,
        id,
        &HashSet::new(),
        &mut HashSet::new(),
    ) {
        return None;
    }
    let mut region = HashSet::new();
    while let Some((p, v)) = work.pop() {
        if let Some(old) = mapping.insert(p, v) {
            if old != v {
                return None;
            }
            continue;
        }
        if let Some(WeightRef::Inline(t)) = pattern.initializer(p) {
            let WeightRef::Inline(a) = g.initializer(v)? else {
                return None;
            };
            if !g.is_constant_initializer(v)
                || a.dtype != t.dtype
                || a.dims != t.dims
                || a.data.as_ref() != t.data.as_ref()
            {
                return None;
            }
            continue;
        }
        let op = pattern.node(pattern.value(p).producer()?);
        // Constant folding also turns a static query position ramp into
        // an initializer. Check every lane and the declared rank.
        if op.op_type == "Range"
            && let Some(WeightRef::Inline(t)) = g.initializer(v)
        {
            let extent = producer(&pattern, input(op, 1)?, "Gather")?;
            let x = source(&pattern, input(extent, 0)?, "Shape")?;
            let axis = usize::try_from(integer(&pattern, input(extent, 1)?)?).ok()?;
            let n = pattern.value(x).shape().get(axis)?.as_static()?;
            if !g.is_constant_initializer(v)
                || t.dtype != DataType::Int64
                || g.value(v).shape() != [nxrt_ir::Dim::Static(n)]
                || t.data.len() != n.checked_mul(8)?
                || !t
                    .data
                    .chunks_exact(8)
                    .enumerate()
                    .all(|(i, b)| b == (i as i64).to_le_bytes())
            {
                return None;
            }
            continue;
        }
        if op.op_type == "Gather" && g.initializer(v).is_some() {
            let x = source(&pattern, input(op, 0)?, "Shape")?;
            let axis = usize::try_from(integer(&pattern, input(op, 1)?)?).ok()?;
            let dim = pattern.value(x).shape().get(axis)?.as_static()?;
            if integer(g, v)? != i64::try_from(dim).ok()? || !g.value(v).shape().is_empty() {
                return None;
            }
            continue;
        }
        let id = g.value(v).producer()?;
        let actual = g.node(id);
        if !actual.is_default_domain()
            || g.effective_opset(actual) != Some(29)
            || !actual.overload.is_empty()
            || actual.has_runtime_artifact()
            || actual.op_type != op.op_type
            || actual.outputs() != [Some(v)]
            || actual.inputs().len() != op.inputs().len()
            || op.attributes.len() != actual.attributes.len()
            || op
                .attributes
                .iter()
                .any(|(key, val)| !actual.attr(key).is_some_and(|a| same_attr(val, a)))
        {
            return None;
        }
        region.insert(id);
        for (expected, actual) in op.inputs().iter().zip(actual.inputs()) {
            match (expected, actual) {
                (None, None) => {}
                (Some(a), Some(b)) => work.push((*a, *b)),
                _ => return None,
            }
        }
    }
    Some(region)
}
