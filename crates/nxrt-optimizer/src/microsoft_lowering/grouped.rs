//! Express the external BNSH cache in ONNX. The input capacity, batch
//! cursors, and maximum logical length are independent quantities.
use super::*;
use DataType::{Bool, Float32, Int64};
use Dim::Static as D;
type Attrs = HashMap<String, Attribute>;
fn attr(key: &str, value: i64) -> Attrs {
    HashMap::from([(key.into(), Attribute::Int(value))])
}

struct Config {
    q: ValueId,
    kv: Option<[ValueId; 2]>,
    past: Option<[ValueId; 2]>,
    lengths: ValueId,
    total: ValueId,
    rotary: Option<(ValueId, ValueId, Option<ValueId>, usize, i64)>,
    sink: Option<ValueId>,
    heads: usize,
    groups: usize,
    d: usize,
    window: i64,
    attrs: Attrs,
}
impl Config {
    fn parse(g: &Graph, n: &Node) -> Option<Self> {
        let at = |i: usize| n.inputs().get(i).copied().flatten();
        let pair = |i| match (at(i), at(i + 1)) {
            (Some(a), Some(b)) => Some(Some([a, b])),
            (None, None) => Some(None),
            _ => None,
        };
        if !matches!(n.outputs(), [Some(_), ..])
            || n.outputs().len() > 3
            || at(10).is_some()
            || n.inputs().iter().skip(12).any(Option::is_some)
            || n.attributes.iter().any(|(k, v)| match k.as_str() {
                "qk_output" | "kv_cache_bit_width" => v.as_int() != Some(0),
                "k_quant_type" | "v_quant_type" => v.as_str() != Some("NONE"),
                "smooth_softmax" => !matches!(v.as_int(), Some(-1 | 0)),
                "num_heads" | "kv_num_heads" | "local_window_size" => v.as_int().is_none(),
                "do_rotary" | "rotary_interleaved" => !matches!(v.as_int(), Some(0 | 1)),
                "softcap" | "scale" => !v.as_float().is_some_and(|x| x.is_finite() && x >= 0.),
                _ => true,
            })
        {
            return None;
        }
        let int = |key: &str, d| n.attr(key).and_then(Attribute::as_int).unwrap_or(d);
        let q = at(0)?;
        let kv = pair(1)?;
        let past = pair(3)?;
        let heads = usize::try_from(int("num_heads", 0)).ok()?;
        let groups = usize::try_from(int("kv_num_heads", 0)).ok()?;
        let window = int("local_window_size", -1);
        let width = g.value(q).shape().last()?.as_static()?;
        let count = if kv.is_some() {
            heads
        } else {
            heads.checked_add(groups.checked_mul(2)?)?
        };
        if heads == 0
            || groups == 0
            || !heads.is_multiple_of(groups)
            || width == 0
            || !width.is_multiple_of(count)
            || window == 0
            || window < -1
        {
            return None;
        }
        let d = width / count;
        let ty = g.value(q).dtype();
        if !is_standard_compute_float(ty)
            || g.value(q).shape().len() != 3
            || kv.is_some_and(|kv| {
                kv.iter().any(|&v| {
                    g.value(v).dtype() != ty
                        || g.value(v).shape().len() != 3
                        || g.value(v).shape()[2]
                            .as_static()
                            .is_some_and(|w| w != groups * d)
                })
            })
            || past.is_some_and(|p| {
                p.iter()
                    .any(|&v| g.value(v).dtype() != ty || g.value(v).shape().len() != 4)
            })
        {
            return None;
        }
        let lengths = at(5)?;
        let total = at(6)?;
        if [lengths, total]
            .iter()
            .any(|&x| !matches!(g.value(x).dtype(), DataType::Int32 | Int64))
        {
            return None;
        }
        let rotary = if int("do_rotary", 0) == 1 {
            let [c, s] = pair(7)??;
            let [_, D(half)] = g.value(c).shape() else {
                return None;
            };
            if *half == 0 || *half > d / 2 || at(9).is_some_and(|p| g.value(p).dtype() != Int64) {
                return None;
            }
            Some((c, s, at(9), 2 * half, int("rotary_interleaved", 0)))
        } else {
            None
        };
        let sink = at(11);
        let mut attrs = attr("is_causal", i64::from(sink.is_none()));
        if window > 0 && sink.is_none() {
            attrs.insert("left_window_size".into(), Attribute::Int(window - 1));
        }
        for key in ["scale", "softcap"] {
            if let Some(v) = n
                .attr(key)
                .and_then(Attribute::as_float)
                .filter(|v| *v > 0.)
            {
                attrs.insert(key.into(), Attribute::Float(v));
            }
        }
        Some(Self {
            q,
            kv,
            past,
            lengths,
            total,
            rotary,
            sink,
            heads,
            groups,
            d,
            window,
            attrs,
        })
    }
}
impl Builder<'_> {
    fn index(&mut self, x: ValueId, dims: &[i64], shape: Vec<Dim>) -> ValueId {
        let x = if self.g.value(x).dtype() == Int64 {
            x
        } else {
            emit_cast(self.g, x, Int64, String::new(), self.emitted)
        };
        if self.g.value(x).shape() == shape {
            return x;
        }
        let dims = self.signed_ints(dims.iter().copied());
        self.op("Reshape", &[x, dims], Int64, shape, Attrs::new())
    }
    fn indices(&mut self, limit: ValueId, len: Dim) -> ValueId {
        let z = self.scalar(Int64, 0i64.to_le_bytes().to_vec());
        let o = self.scalar(Int64, 1i64.to_le_bytes().to_vec());
        self.op("Range", &[z, limit, o], Int64, vec![len], Attrs::new())
    }
    fn positions(&mut self, totals: ValueId, x: ValueId) -> ValueId {
        let b = self.g.value(x).shape()[0];
        let len = self.g.value(x).shape()[1];
        let n = self.extent(x, 1);
        let offsets = self.op("Sub", &[totals, n], Int64, vec![b], Attrs::new());
        let start = self.batch_axes(offsets, &[1]);
        let range = self.indices(n, len);
        self.op("Add", &[start, range], Int64, vec![b, len], Attrs::new())
    }
    fn heads(&mut self, x: ValueId, h: usize, d: usize) -> ValueId {
        let b = self.g.value(x).shape()[0];
        let len = self.g.value(x).shape()[1];
        let dims = self.ints(&[0, 0, h, d]);
        let view = self.op(
            "Reshape",
            &[x, dims],
            Float32,
            vec![b, len, D(h), D(d)],
            Attrs::new(),
        );
        self.op(
            "Transpose",
            &[view],
            Float32,
            vec![b, D(h), len, D(d)],
            HashMap::from([("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]))]),
        )
    }
    fn bnsh_cache(
        &mut self,
        old: Option<ValueId>,
        current: ValueId,
        capacity: ValueId,
        start: ValueId,
        valid: ValueId,
        shape: Vec<Dim>,
    ) -> ValueId {
        let data = if let Some(old) = old {
            let old = self.wide(old);
            let mut bound = shape.clone();
            bound[2] = Dim::Symbolic(self.g.create_symbol(None));
            let both = self.op("Concat", &[old, current], Float32, bound, attr("axis", 2));
            let zero = self.ints(&[0]);
            let end = self.batch_axes(capacity, &[0]);
            let axis = self.ints(&[2]);
            let base = self.op(
                "Slice",
                &[both, zero, end, axis],
                Float32,
                shape.clone(),
                Attrs::new(),
            );
            self.op(
                "TensorScatter",
                &[base, current, start],
                Float32,
                shape.clone(),
                attr("axis", 2),
            )
        } else {
            current
        };
        let zero = self.scalar(Float32, 0f32.to_le_bytes().to_vec());
        self.op("Where", &[valid, data, zero], Float32, shape, Attrs::new())
    }
}
pub(crate) fn lower(
    g: &mut Graph,
    id: NodeId,
    _: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let n = g.node(id);
    let Some(s) = Config::parse(g, n) else {
        return false;
    };
    let outputs = n.outputs().to_vec();
    let name = n.name.clone();
    let ty = g.value(s.q).dtype();
    let batch = g.value(s.q).shape()[0];
    let seq = g.value(s.q).shape()[1];
    let mut b = Builder { g, emitted };
    let (h, k, d) = (s.heads, s.groups, s.d);
    let (mut q, mut key, value) = if let Some([key, value]) = s.kv {
        (s.q, key, value)
    } else {
        (
            b.slice_channels(s.q, 0, h * d),
            b.slice_channels(s.q, h * d, k * d),
            b.slice_channels(s.q, (h + k) * d, k * d),
        )
    };
    let len = b.g.value(key).shape()[1];
    q = b.wide(q);
    key = b.wide(key);
    let value = b.wide(value);
    let l = b.index(s.lengths, &[-1], vec![batch]);
    let one = b.scalar(Int64, 1i64.to_le_bytes().to_vec());
    let totals = b.op("Add", &[l, one], Int64, vec![batch], Attrs::new());
    let total = b.index(s.total, &[], vec![]);
    let cap = if let Some([p, _]) = s.past {
        let size = b.extent(p, 2);
        b.op("Max", &[size, total], Int64, vec![], Attrs::new())
    } else {
        total
    };
    let length = b.extent(key, 1);
    let start = b.op("Sub", &[totals, length], Int64, vec![batch], Attrs::new());
    if let Some((cos, sin, ids, rot, inter)) = s.rotary {
        let (cos, sin) = (b.wide(cos), b.wide(sin));
        let qp = ids.unwrap_or_else(|| b.positions(totals, q));
        let kp = if ids.is_some() && seq == len {
            qp
        } else {
            b.positions(totals, key)
        };
        for (x, pos, heads) in [(&mut q, qp, h), (&mut key, kp, k)] {
            let mut attrs = attr("num_heads", heads as i64);
            attrs.insert("rotary_embedding_dim".into(), Attribute::Int(rot as i64));
            attrs.insert("interleaved".into(), Attribute::Int(inter));
            *x = b.op(
                "RotaryEmbedding",
                &[*x, cos, sin, pos],
                Float32,
                b.g.value(*x).shape().to_vec(),
                attrs,
            );
        }
    }
    let query = b.heads(q, h, d);
    let key = b.heads(key, k, d);
    let val = b.heads(value, k, d);
    let c = if s.past.is_some() {
        Dim::Symbolic(b.g.create_symbol(None))
    } else {
        len
    };
    let shape = vec![batch, D(k), c, D(d)];
    let range = b.indices(cap, c);
    let limits = b.batch_axes(totals, &[1]);
    let visible = b.op("Less", &[range, limits], Bool, vec![batch, c], Attrs::new());
    let valid = b.batch_axes(visible, &[1, 3]);
    let keys = b.bnsh_cache(s.past.map(|p| p[0]), key, cap, start, valid, shape.clone());
    let vals = b.bnsh_cache(s.past.map(|p| p[1]), val, cap, start, valid, shape);
    let args = if let Some(sink) = s.sink {
        b.sink_attention(&s, [query, keys, vals], sink, totals, q, range)
    } else {
        vec![
            Some(query),
            Some(keys),
            Some(vals),
            None,
            None,
            None,
            Some(totals),
        ]
    };
    let out = b.g.create_value(Float32, vec![batch, D(h), seq, D(d)]);
    b.emitted.insert(b.g.replace_node(
        id,
        make_default_node("Attention", args, vec![Some(out)], s.attrs, name),
    ));
    let flat = b.flatten_heads(out, h * d);
    for (x, y) in [flat, keys, vals].into_iter().zip(outputs) {
        if let Some(y) = y {
            b.ending(x, y, ty);
        }
    }
    true
}

impl Builder<'_> {
    // A zero K/V row adds exactly exp(head_sink) to the denominator.
    // The window applies only to actual tokens, never to that extra row.
    fn sink_attention(
        &mut self,
        s: &Config,
        [query, key, value]: [ValueId; 3],
        sink: ValueId,
        totals: ValueId,
        q: ValueId,
        range: ValueId,
    ) -> Vec<Option<ValueId>> {
        let (b, h, t, c) = (
            self.g.value(query).shape()[0],
            D(s.heads),
            self.g.value(query).shape()[2],
            self.g.value(key).shape()[2],
        );
        let extra = Dim::Symbolic(self.g.create_symbol(None));
        let pads = self.ints(&[0, 0, 0, 0, 0, 0, 1, 0]);
        let [key, value] = [key, value].map(|x| {
            self.op(
                "Pad",
                &[x, pads],
                Float32,
                vec![b, D(s.groups), extra, D(s.d)],
                Attrs::new(),
            )
        });
        let positions = self.positions(totals, q);
        let end = self.batch_axes(positions, &[1, 3]);
        let mut valid = self.op(
            "LessOrEqual",
            &[range, end],
            Bool,
            vec![b, D(1), t, c],
            Attrs::new(),
        );
        if s.window > 0 {
            let win = self.scalar(Int64, s.window.to_le_bytes().to_vec());
            let left = self.op(
                "Sub",
                &[end, win],
                Int64,
                vec![b, D(1), t, D(1)],
                Attrs::new(),
            );
            let keep = self.op(
                "Greater",
                &[range, left],
                Bool,
                vec![b, D(1), t, c],
                Attrs::new(),
            );
            valid = self.op(
                "And",
                &[valid, keep],
                Bool,
                vec![b, D(1), t, c],
                Attrs::new(),
            );
        }
        let zero = self.scalar(Float32, 0f32.to_le_bytes().to_vec());
        let inf = self.scalar(Float32, f32::NEG_INFINITY.to_le_bytes().to_vec());
        let scores = self.op(
            "Where",
            &[valid, zero, inf],
            Float32,
            vec![b, D(1), t, c],
            Attrs::new(),
        );
        let sink = self.wide(sink);
        let sink = self.batch_axes(sink, &[0, 2, 3]);
        let [sink, scores] = [(sink, D(1)), (scores, c)].map(|(x, width)| {
            let shape = vec![b, h, t, width];
            let dims = if let Some(exact) = nxrt_ir::as_static_shape(&shape) {
                self.ints(&exact)
            } else {
                let prefix = self.op("Shape", &[query], Int64, vec![D(3)], attr("end", 3));
                let suffix = if let D(n) = width {
                    self.ints(&[n])
                } else {
                    self.op("Shape", &[range], Int64, vec![D(1)], Attrs::new())
                };
                self.op(
                    "Concat",
                    &[prefix, suffix],
                    Int64,
                    vec![D(4)],
                    attr("axis", 0),
                )
            };
            self.op("Expand", &[x, dims], Float32, shape, Attrs::new())
        });
        let bias = self.op(
            "Concat",
            &[scores, sink],
            Float32,
            vec![b, h, t, extra],
            attr("axis", 3),
        );
        vec![Some(query), Some(key), Some(value), Some(bias)]
    }
}
