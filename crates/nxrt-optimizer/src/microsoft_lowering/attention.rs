//! Lower packed, non-causal self attention to one batch with a block mask.
//! Count the boundaries strictly after each position. Repeated offsets (empty
//! segments) work because only equality of the resulting segment IDs matters.
use super::*;

pub(super) fn packed(
    g: &mut Graph,
    id: NodeId,
    _: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let n = g.node(id);
    let (
        [
            Some(q),
            Some(k),
            Some(v),
            None,
            Some(offset),
            Some(cu),
            tail @ ..,
        ],
        [Some(y)],
    ) = (n.inputs(), n.outputs())
    else {
        return false;
    };
    if !matches!(tail, [] | [None])
        || n.attributes
            .keys()
            .any(|k| !matches!(k.as_str(), "num_heads" | "scale"))
    {
        return false;
    }
    let Some(heads) = n
        .attr("num_heads")
        .and_then(Attribute::as_int)
        .filter(|&h| h > 0)
    else {
        return false;
    };
    let scale = match n.attr("scale") {
        None => None,
        Some(Attribute::Float(f)) if f.is_finite() => Some(*f).filter(|&s| s > 0.),
        _ => return false,
    };
    let (q, k, v, cu, y) = (*q, *k, *v, *cu, *y);
    let ty = g.value(q).dtype();
    let (
        [t, Dim::Static(d)],
        [tk, Dim::Static(dk)],
        [tv, Dim::Static(dv)],
        [batch, padded],
        [boundaries],
    ) = (
        g.value(q).shape(),
        g.value(k).shape(),
        g.value(v).shape(),
        g.value(*offset).shape(),
        g.value(cu).shape(),
    )
    else {
        return false;
    };
    if !matches!(
        ty,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32
    ) || g.value(k).dtype() != ty
        || g.value(v).dtype() != ty
        || g.value(*offset).dtype() != DataType::Int32
        || g.value(cu).dtype() != DataType::Int32
        || d != dk
        || *d == 0
        || *dv == 0
        || !d.is_multiple_of(heads as usize)
        || !dv.is_multiple_of(heads as usize)
        || [tk, tv]
            .iter()
            .any(|&&other| matches!((*t,other),(Dim::Static(a),Dim::Static(b)) if a!=b))
        || matches!((batch,boundaries),(Dim::Static(b),Dim::Static(m)) if b.checked_add(1)!=Some(*m))
        || matches!((batch,padded,t),(Dim::Static(b),Dim::Static(p),Dim::Static(t)) if b.saturating_mul(*p)<*t)
    {
        return false;
    }
    let (t, boundaries, dv, name) = (*t, *boundaries, *dv, n.name.clone());
    let mut b = Builder { g, emitted };
    let axis0 = b.ints(&[0]);
    let axis1 = b.ints(&[1]);
    let last = b.scalar(DataType::Int64, (-1i64).to_le_bytes().to_vec());
    let zero = b.scalar(DataType::Int32, 0i32.to_le_bytes().to_vec());
    let one = b.scalar(DataType::Int32, 1i32.to_le_bytes().to_vec());
    let count = b.op(
        "Gather",
        &[cu, last],
        DataType::Int32,
        vec![],
        HashMap::new(),
    );
    let positions = b.op(
        "Range",
        &[zero, count, one],
        DataType::Int32,
        vec![t],
        HashMap::new(),
    );
    let column = b.op(
        "Unsqueeze",
        &[positions, axis1],
        DataType::Int32,
        vec![t, Dim::Static(1)],
        HashMap::new(),
    );
    let flags = b.op(
        "Less",
        &[column, cu],
        DataType::Bool,
        vec![t, boundaries],
        HashMap::new(),
    );
    let integers = emit_cast(b.g, flags, DataType::Int32, String::new(), b.emitted);
    let ids = b.op(
        "ReduceSum",
        &[integers, axis1],
        DataType::Int32,
        vec![t],
        HashMap::from([("keepdims".into(), Attribute::Int(0))]),
    );
    let col = b.op(
        "Unsqueeze",
        &[ids, axis1],
        DataType::Int32,
        vec![t, Dim::Static(1)],
        HashMap::new(),
    );
    let mask = b.op(
        "Equal",
        &[col, ids],
        DataType::Bool,
        vec![t, t],
        HashMap::new(),
    );
    let mut attrs = HashMap::from([
        ("q_num_heads".into(), Attribute::Int(heads)),
        ("kv_num_heads".into(), Attribute::Int(heads)),
    ]);
    if let Some(s) = scale {
        attrs.insert("scale".into(), Attribute::Float(s));
    }
    let [q, k, v] = [q, k, v].map(|x| {
        let shape = vec![Dim::Static(1), t, b.g.value(x).shape()[1]];
        b.op("Unsqueeze", &[x, axis0], ty, shape, HashMap::new())
    });
    let out = b.op(
        "Attention",
        &[q, k, v, mask],
        ty,
        vec![Dim::Static(1), t, Dim::Static(dv)],
        attrs,
    );
    b.emitted.insert(b.g.replace_node(
        id,
        make_default_node(
            "Squeeze",
            vec![Some(out), Some(axis0)],
            vec![Some(y)],
            HashMap::new(),
            name,
        ),
    ));
    true
}
