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

use DataType::{Float32, Int64};
use Dim::Static as D;

impl Builder<'_> {
    pub(super) fn slice_channels(&mut self, x: ValueId, start: usize, len: usize) -> ValueId {
        let mut shape = self.g.value(x).shape().to_vec();
        let axis = self.ints(&[shape.len() - 1]);
        *shape.last_mut().unwrap() = D(len);
        let begin = self.ints(&[start]);
        let end = self.ints(&[start + len]);
        self.op(
            "Slice",
            &[x, begin, end, axis],
            self.g.value(x).dtype(),
            shape,
            HashMap::new(),
        )
    }
    pub(super) fn batch_axes(&mut self, x: ValueId, axes: &[usize]) -> ValueId {
        let mut shape = self.g.value(x).shape().to_vec();
        for &axis in axes {
            shape.insert(axis, D(1))
        }
        let a = self.ints(axes);
        self.op(
            "Unsqueeze",
            &[x, a],
            self.g.value(x).dtype(),
            shape,
            HashMap::new(),
        )
    }
    pub(super) fn flatten_heads(&mut self, x: ValueId, width: usize) -> ValueId {
        let shape = self.g.value(x).shape();
        let (b, h, t, d) = (shape[0], shape[1], shape[2], shape[3]);
        let x = self.op(
            "Transpose",
            &[x],
            Float32,
            vec![b, t, h, d],
            HashMap::from([("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]))]),
        );
        let dims = self.ints(&[0, 0, width]);
        self.op(
            "Reshape",
            &[x, dims],
            Float32,
            vec![b, t, D(width)],
            HashMap::new(),
        )
    }
    pub(super) fn extent(&mut self, x: ValueId, axis: usize) -> ValueId {
        let rank = self.g.value(x).shape().len();
        let shape = self.op("Shape", &[x], Int64, vec![D(rank)], HashMap::new());
        let index = self.scalar(Int64, (axis as i64).to_le_bytes().to_vec());
        self.op("Gather", &[shape, index], Int64, vec![], HashMap::new())
    }
    fn split_cache(&mut self, x: ValueId) -> [ValueId; 2] {
        [0i64, 1].map(|i| {
            let index = self.scalar(Int64, i.to_le_bytes().to_vec());
            self.op(
                "Gather",
                &[x, index],
                Float32,
                self.g.value(x).shape()[1..].to_vec(),
                HashMap::new(),
            )
        })
    }
    pub(super) fn ending(&mut self, x: ValueId, y: ValueId, ty: DataType) {
        let op = if ty == Float32 {
            make_default_node(
                "Identity",
                vec![Some(x)],
                vec![Some(y)],
                HashMap::new(),
                String::new(),
            )
        } else {
            cast_node(x, y, ty, String::new())
        };
        self.emitted.insert(self.g.insert_node(op));
    }
}

struct Padding {
    mask: ValueId,
    fill: f32,
    left: bool,
}

impl Padding {
    fn additive(
        self,
        b: &mut Builder<'_>,
        key: ValueId,
        past: Option<ValueId>,
        total: Dim,
    ) -> ValueId {
        let raw = self.mask;
        let dims = b.g.value(raw).shape().to_vec();
        let zero = b.scalar(Int64, 0i64.to_le_bytes().to_vec());
        let mask = if b.g.value(raw).dtype() == Int64 {
            raw
        } else {
            emit_cast(b.g, raw, Int64, String::new(), b.emitted)
        };
        let keep = if dims.len() == 1 {
            let batch = b.g.value(key).shape()[0];
            let length = b.extent(key, 1);
            let length = if let Some(p) = past {
                let history = b.extent(p, 2);
                b.op("Add", &[history, length], Int64, vec![], HashMap::new())
            } else {
                length
            };
            let step = b.scalar(Int64, 1i64.to_le_bytes().to_vec());
            let positions = b.op(
                "Range",
                &[zero, length, step],
                Int64,
                vec![total],
                HashMap::new(),
            );
            let end = if dims[0] == batch {
                mask
            } else {
                b.slice_channels(mask, 0, batch.as_static().unwrap())
            };
            let end = b.batch_axes(end, &[1]);
            let right = b.op(
                "Less",
                &[positions, end],
                DataType::Bool,
                vec![batch, total],
                HashMap::new(),
            );
            let inside = if self.left {
                let size = batch.as_static().unwrap();
                let start = b.slice_channels(mask, size, size);
                let start = b.batch_axes(start, &[1]);
                let left = b.op(
                    "GreaterOrEqual",
                    &[positions, start],
                    DataType::Bool,
                    vec![batch, total],
                    HashMap::new(),
                );
                b.op(
                    "And",
                    &[left, right],
                    DataType::Bool,
                    vec![batch, total],
                    HashMap::new(),
                )
            } else {
                right
            };
            b.batch_axes(inside, &[1, 2])
        } else {
            let axes: &[usize] = if dims.len() == 2 { &[1, 2] } else { &[1] };
            let valid = b.op(
                "Greater",
                &[mask, zero],
                DataType::Bool,
                dims,
                HashMap::new(),
            );
            b.batch_axes(valid, axes)
        };
        // ORT uses an additive, finite penalty even for a fully padded row.
        let zeros = b.scalar(Float32, 0f32.to_le_bytes().to_vec());
        let fill = b.scalar(Float32, self.fill.to_le_bytes().to_vec());
        b.op(
            "Where",
            &[keep, zeros, fill],
            Float32,
            b.g.value(keep).shape().to_vec(),
            HashMap::new(),
        )
    }
}

struct Dense {
    projected: bool,
    heads: usize,
    widths: [usize; 3],
    cross: bool,
    scale: Option<f32>,
    causal: bool,
    padding: Option<Padding>,
}
impl Dense {
    fn parse(g: &Graph, n: &Node) -> Option<Self> {
        let projected = n.op_type == "Attention";
        let input = |i: usize| n.inputs().get(i).copied().flatten();
        let max = if projected { 6 } else { 8 };
        if n.inputs().iter().skip(max).any(Option::is_some)
            || !matches!(n.outputs(), [Some(_), ..])
            || n.outputs().len() > if projected { 2 } else { 4 }
        {
            return None;
        }
        for (key, value) in &n.attributes {
            match (key.as_str(), value) {
                ("num_heads", Attribute::Int(1..)) | ("unidirectional", Attribute::Int(0 | 1)) => {}
                ("scale" | "mask_filter_value", Attribute::Float(x)) if !x.is_nan() => {}
                ("do_rotary" | "past_present_share_buffer", Attribute::Int(0))
                | ("qkv_hidden_sizes", Attribute::Ints(_))
                    if projected => {}
                _ => return None,
            }
        }
        let heads = usize::try_from(n.attr("num_heads")?.as_int()?).ok()?;
        let q = input(0)?;
        let k = input(1)?;
        let v = input(2)?;
        let [batch, _, _] = g.value(q).shape() else {
            return None;
        };
        let mask = input(if projected { 3 } else { 4 });
        if n.inputs()
            .iter()
            .flatten()
            .any(|&x| Some(x) != mask && !is_standard_compute_float(g.value(x).dtype()))
        {
            return None;
        }
        let cross = !projected && g.value(k).shape().len() == 4;
        let widths = if projected {
            let [_, D(total)] = g.value(k).shape() else {
                return None;
            };
            if g.value(v).shape() != [D(*total)] {
                return None;
            }
            if let Some(p) = input(4)
                && (input(5).is_some() || !matches!(g.value(p).shape(), [D(2), _, _, _, _]))
            {
                return None;
            }
            if let Some(attr) = n.attr("qkv_hidden_sizes") {
                let [q, k, v] = attr.as_ints()? else {
                    return None;
                };
                let sizes = [
                    usize::try_from(*q).ok()?,
                    usize::try_from(*k).ok()?,
                    usize::try_from(*v).ok()?,
                ];
                if sizes[0].checked_add(sizes[1])?.checked_add(sizes[2])? != *total {
                    return None;
                }
                sizes
            } else {
                if !total.is_multiple_of(3) {
                    return None;
                }
                [*total / 3; 3]
            }
        } else {
            if input(6).is_some() != input(7).is_some()
                || [input(6), input(7)]
                    .into_iter()
                    .flatten()
                    .any(|x| g.value(x).shape().len() != 4)
            {
                return None;
            }
            let width = |x: ValueId, transposed: bool| match (g.value(x).shape(), transposed) {
                ([_, _, D(width)], false) => Some(*width),
                ([_, D(h), _, D(d)], true) if *h == heads => h.checked_mul(*d),
                _ => None,
            };
            let sizes = [width(q, false)?, width(k, cross)?, width(v, cross)?];
            let total = sizes[0].checked_add(sizes[1])?.checked_add(sizes[2])?;
            if input(3).is_some_and(|x| g.value(x).shape() != [D(total)]) {
                return None;
            }
            sizes
        };
        if widths[0] != widths[1]
            || widths.iter().any(|&d| d == 0 || !d.is_multiple_of(heads))
            || (projected
                && (input(4).is_some() || n.outputs().get(1).is_some_and(Option::is_some))
                && widths[0] != widths[2])
        {
            return None;
        }
        let padding = if let Some(mask) = mask {
            if !matches!(g.value(mask).dtype(), DataType::Int32 | Int64) {
                return None;
            }
            let left = match g.value(mask).shape() {
                [_, _] | [_, _, _] => false,
                [length] if length == batch => false,
                [D(m)] => {
                    let b = batch.as_static()?;
                    if projected && *m == b.checked_mul(2)? {
                        true
                    } else if *m == b.checked_mul(3)?.checked_add(2)? {
                        !projected
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            Some(Padding {
                mask,
                left,
                fill: n
                    .attr("mask_filter_value")
                    .and_then(Attribute::as_float)
                    .unwrap_or(-10000.),
            })
        } else {
            None
        };
        Some(Self {
            projected,
            heads,
            widths,
            cross,
            scale: n
                .attr("scale")
                .and_then(Attribute::as_float)
                .filter(|&s| s > 0.),
            causal: n.attr("unidirectional").and_then(Attribute::as_int) == Some(1),
            padding,
        })
    }
}

pub(super) fn dense(
    g: &mut Graph,
    id: NodeId,
    _: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let n = g.node(id);
    let Some(spec) = Dense::parse(g, n) else {
        return false;
    };
    let Dense {
        projected,
        heads,
        widths,
        cross,
        scale,
        causal,
        padding,
    } = spec;
    let (inputs, outputs, name) = (n.inputs().to_vec(), n.outputs().to_vec(), n.name.clone());
    let input = |i: usize| inputs.get(i).copied().flatten();
    let output = |i: usize| outputs.get(i).copied().flatten();
    let dtype = g.value(input(0).unwrap()).dtype();
    let mut b = Builder { g, emitted };
    let [a, w, bias] = [0, 1, 2].map(|i| b.wide(input(i).unwrap()));
    let (batch, q_len) = (b.g.value(a).shape()[0], b.g.value(a).shape()[1]);
    let [q, k, v] = if projected {
        let shape = vec![batch, q_len, D(widths.iter().sum())];
        let mm = b.op("MatMul", &[a, w], Float32, shape.clone(), HashMap::new());
        let combined = b.op("Add", &[mm, bias], Float32, shape, HashMap::new());
        let mut start = 0;
        widths.map(|len| {
            let piece = b.slice_channels(combined, start, len);
            start += len;
            piece
        })
    } else {
        let bias_vec = input(3).map(|x| b.wide(x));
        let mut start = 0;
        let sources = [a, w, bias];
        [0, 1, 2].map(|i| {
            let src = sources[i];
            if cross && i != 0 {
                return b.flatten_heads(src, widths[i]);
            }
            let Some(bias_vec) = bias_vec else { return src };
            let add = b.slice_channels(bias_vec, start, widths[i]);
            start += widths[i];
            b.op(
                "Add",
                &[src, add],
                Float32,
                b.g.value(src).shape().to_vec(),
                HashMap::new(),
            )
        })
    };
    let past = if projected {
        input(4).map(|cache| {
            let x = b.wide(cache);
            b.split_cache(x)
        })
    } else {
        input(6).zip(input(7)).map(|(k, v)| [b.wide(k), b.wide(v)])
    };
    let current = b.g.value(k).shape()[1];
    let total = match past {
        None => current,
        Some([pk, _]) => match (b.g.value(pk).shape()[2], current) {
            (D(p), D(t)) if p.checked_add(t).is_some() => D(p + t),
            _ => Dim::Symbolic(b.g.create_symbol(None)),
        },
    };
    let mut mask = input(5).map(|x| b.wide(x));
    if let Some(pad) = padding {
        let fill = pad.additive(&mut b, k, past.map(|p| p[0]), total);
        mask = Some(if let Some(bias) = mask {
            let count = b.g.value(bias).shape().get(1).copied().unwrap_or(D(heads));
            b.op(
                "Add",
                &[bias, fill],
                Float32,
                vec![batch, count, q_len, total],
                HashMap::new(),
            )
        } else {
            fill
        });
    }
    let mut attrs = HashMap::from([
        ("q_num_heads".into(), Attribute::Int(heads as i64)),
        ("kv_num_heads".into(), Attribute::Int(heads as i64)),
    ]);
    if let Some(s) = scale {
        attrs.insert("scale".into(), Attribute::Float(s));
    }
    if causal && q_len != D(1) {
        if current == q_len {
            attrs.insert("is_causal".into(), Attribute::Int(1));
        } else {
            // A rectangular cross-attention query aligns to the start of
            // the current keys, whereas ONNX causal aligns to the end.
            let history = past.map(|p| b.extent(p[0], 2));
            let rows = b.extent(q, 1);
            let cols = b.extent(k, 1);
            let zero = b.scalar(Int64, 0i64.to_le_bytes().to_vec());
            let one = b.scalar(Int64, 1i64.to_le_bytes().to_vec());
            let cols = if let Some(p) = history {
                b.op("Add", &[p, cols], Int64, vec![], HashMap::new())
            } else {
                cols
            };
            let positions = b.op(
                "Range",
                &[zero, cols, one],
                Int64,
                vec![total],
                HashMap::new(),
            );
            let indices = b.op(
                "Range",
                &[zero, rows, one],
                Int64,
                vec![q_len],
                HashMap::new(),
            );
            let indices = if let Some(p) = history {
                b.op("Add", &[indices, p], Int64, vec![q_len], HashMap::new())
            } else {
                indices
            };
            let indices = b.batch_axes(indices, &[1]);
            let allowed = b.op(
                "LessOrEqual",
                &[positions, indices],
                DataType::Bool,
                vec![q_len, total],
                HashMap::new(),
            );
            let single = b.op(
                "Equal",
                &[rows, one],
                DataType::Bool,
                vec![],
                HashMap::new(),
            );
            let allowed = b.op(
                "Or",
                &[allowed, single],
                DataType::Bool,
                vec![q_len, total],
                HashMap::new(),
            );
            let penalty = b.scalar(Float32, f32::MIN.to_le_bytes().to_vec());
            let keep = mask.unwrap_or_else(|| b.scalar(Float32, 0f32.to_le_bytes().to_vec()));
            let mut dims = b.g.value(keep).shape().to_vec();
            dims.truncate(dims.len().saturating_sub(2));
            dims.extend([q_len, total]);
            mask = Some(b.op(
                "Where",
                &[allowed, keep, penalty],
                Float32,
                dims,
                HashMap::new(),
            ));
        }
    }
    let mut args = vec![Some(q), Some(k), Some(v), mask];
    if let Some([pk, pv]) = past {
        args.extend([Some(pk), Some(pv)]);
    }
    let mut results = vec![];
    let mut casts = vec![];
    let mut result = |b: &mut Builder<'_>, slot: usize, shape: Vec<Dim>| {
        let dest = output(slot);
        let ty = dest
            .map(|y| b.g.value(y).dtype())
            .filter(|&t| t != DataType::Undefined)
            .unwrap_or(dtype);
        if ty == Float32
            && let Some(y) = dest
        {
            return y;
        }
        let tmp = b.g.create_value(Float32, shape);
        if let Some(y) = dest {
            casts.push((tmp, y, ty));
        }
        tmp
    };
    results.push(Some(result(&mut b, 0, vec![batch, q_len, D(widths[2])])));
    let cache_shape = |i: usize| vec![batch, D(heads), total, D(widths[i] / heads)];
    if projected {
        if let Some(y) = output(1) {
            let [key, value] = [1, 2].map(|i| {
                let plane = b.g.create_value(Float32, cache_shape(i));
                results.push(Some(plane));
                b.batch_axes(plane, &[0])
            });
            let mut shape = vec![D(2)];
            shape.extend(cache_shape(1));
            let merged = b.op(
                "Concat",
                &[key, value],
                Float32,
                shape,
                HashMap::from([("axis".into(), Attribute::Int(0))]),
            );
            casts.push((merged, y, dtype));
        }
    } else {
        if let Some(last) = (1..=3).rev().find(|&i| output(i).is_some()) {
            for slot in 1..=last {
                let shape = if slot == 3 {
                    attrs.insert("qk_matmul_output_mode".into(), Attribute::Int(2));
                    vec![batch, D(heads), q_len, total]
                } else {
                    cache_shape(slot)
                };
                results.push(Some(result(&mut b, slot, shape)));
            }
        }
    }
    b.emitted.insert(b.g.replace_node(
        id,
        make_default_node("Attention", trim_trailing_none(args), results, attrs, name),
    ));
    for (x, y, t) in casts {
        b.ending(x, y, t)
    }
    true
}
