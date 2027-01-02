//! State operators carry their parent schema revision and concrete state
//! ports. Optional inputs keep their ONNX slot number, even across a gap.
use super::compound::{header, private};
use super::*;
use nxrt_ir::{Attribute, operator::Operator};
fn int(n: &mut Node, key: &str, value: i64) {
    n.attributes.insert(key.into(), Attribute::Int(value));
}
fn take(n: &mut Node, key: &str) -> Option<i64> {
    n.attributes.remove(key)?.as_int()
}
fn dims(n: &mut Node, key: &str, d: &[usize]) {
    n.attributes.insert(
        key.into(),
        Attribute::Ints(d.iter().map(|&x| x as i64).collect()),
    );
}
fn shape(n: &mut Node, key: &str) -> Option<Vec<usize>> {
    let d = n
        .attributes
        .remove(key)?
        .as_ints()?
        .iter()
        .map(|&x| usize::try_from(x).ok())
        .collect::<Option<Vec<_>>>()?;
    (!d.is_empty() && !d.contains(&0) && nxrt_ir::checked_numel(&d)? <= i32::MAX as usize)
        .then_some(d)
}
pub(in crate::drift::graph) fn base(g: &Graph, n: &Node, name: &str) -> Node {
    let mut op = private(n, name);
    let schema = if n.is_default_domain() {
        g.effective_opset(n).unwrap_or(0) as i64
    } else if n.domain() == nxrt_ir::RUNTIME_DOMAIN {
        -1
    } else {
        1
    };
    int(&mut op, "source_schema", schema);
    op
}
pub(in crate::drift::graph) fn parent(g: &Graph, n: &Node, name: &str) -> Option<(Node, u64)> {
    if !header(g, n) {
        return None;
    }
    let mut p = n.clone();
    let (domain, op, version) = match take(&mut p, "source_schema")? {
        -1 if name == "LinearAttention" => (
            nxrt_ir::RUNTIME_DOMAIN,
            nxrt_ir::linear_attention::READOUT_OP,
            1,
        ),
        1 if matches!(name, "CausalConvWithState" | "LinearAttention") => {
            ("com.microsoft", name, 1)
        }
        v @ 1..=29 => ("", name, v),
        _ => return None,
    };
    p.op_type = op.into();
    p.version = Some(version);
    Some((p.with_domain(domain), version as u64))
}
pub(in crate::drift::graph) struct Conv {
    pub parent: Node,
    pub spec: crate::causal_conv::Spec,
    pub shapes: Vec<Vec<usize>>,
    pub token: bool,
    pub token_parts: Option<[i32; 3]>,
    pub valid: Option<ValueId>,
    pub prefix: bool,
    pub parts: Option<[[i32; 2]; 3]>,
}
impl Conv {
    pub(in crate::drift::graph) fn token(g: &Graph, n: &Node, t: plan::TokenMajorConv) -> Node {
        let mut op = base(g, n, "TokenMajorConv");
        op.set_input(0, Some(t.src));
        let mut outputs = t
            .parts
            .map_or_else(|| vec![Some(t.out)], |v| v.map(Some).to_vec());
        let present = n.outputs().get(1).copied().flatten();
        if let Some((valid, target)) = t.valid_present {
            op.resize_inputs(4, None);
            op.push_input(Some(valid));
            outputs.push(Some(target));
        } else if let Some(v) = present
            && (g.outputs().contains(&v) || !g.uses(v).is_empty())
        {
            outputs.push(Some(v));
        }
        op.with_outputs(outputs)
    }
    // This is a physical shortcut between two fully decoded calls. Derive
    // it identically after reload. Any observable raw output needs the
    // ordinary, separate paired normalization shader.
    pub(in crate::drift::graph) fn paired_norms(
        &self,
        g: &Graph,
        n: &Node,
        subgroup: bool,
        info: &ffi::NxrtDriftDeviceInfo,
    ) -> Option<[u32; 2]> {
        let [[_, a], [_, b], _] = self.parts?;
        if !subgroup
            || a != crate::causal_conv::NORMALIZATION_HEAD_WIDTH
            || b != a
            || !crate::drift::builder::supports_x(info, crate::causal_conv::NORMALIZATION_WORKGROUP)
        {
            return None;
        }
        let reader = |slot: usize| {
            let v = n.outputs()[slot]?;
            let uses = g.uses(v);
            let [(id, port)] = uses.as_slice() else {
                return None;
            };
            (*port as usize == slot && !nxrt_optimizer::selection::observable(g, v)).then_some(*id)
        };
        let id = reader(0)?;
        if reader(1)? != id {
            return None;
        }
        let Kernel::State(state) = super::select(g, g.node(id))? else {
            return None;
        };
        state.convolution.is_none().then_some(state.pair)?
    }
    pub(in crate::drift::graph) fn packed(
        g: &Graph,
        n: &Node,
        prefix: Option<ValueId>,
        parts: Option<[(ValueId, [i32; 2]); 3]>,
    ) -> Node {
        let mut op = base(
            g,
            n,
            if parts.is_some() {
                "ConvChannelParts"
            } else {
                "ConvInputPrefix"
            },
        );
        if let Some(x) = prefix {
            op.set_input(0, Some(x));
        }
        int(&mut op, "input_prefix", i64::from(prefix.is_some()));
        if let Some(parts) = parts {
            let mut outputs = Vec::new();
            for (i, (v, d)) in parts.into_iter().enumerate() {
                outputs.push(Some(v));
                dims(&mut op, &format!("part_{i}"), &d.map(|x| x as usize));
            }
            outputs.extend(
                n.outputs().iter().skip(1).copied().filter(|v| {
                    v.is_some_and(|v| g.outputs().contains(&v) || !g.uses(v).is_empty())
                }),
            );
            op.set_outputs(outputs);
        }
        op
    }
}
impl Operator<'_> for Conv {
    fn decode(g: &Graph, n: &Node) -> Option<Self> {
        if !matches!(
            n.op_type.as_str(),
            "ConvChannelParts" | "ConvInputPrefix" | "TokenMajorConv"
        ) {
            return None;
        }
        let (mut p, version) = parent(g, n, "CausalConvWithState")?;
        let token = n.op_type == "TokenMajorConv";
        let token_parts = if token && matches!(p.outputs().len(), 3 | 4) {
            let [1, length, channels] = *logical_shape(g, p.inputs().first().copied().flatten()?)
                .ok()?
                .as_slice()
            else {
                return None;
            };
            let mut widths = [0; 3];
            let mut total = 0usize;
            for (slot, width) in widths.iter_mut().enumerate() {
                let [1, rows, c] = *logical_shape(g, p.outputs()[slot]?).ok()?.as_slice() else {
                    return None;
                };
                if rows != length
                    || c == 0
                    || !c.is_multiple_of(4)
                    || g.value(p.outputs()[slot]?).dtype() != DataType::Float32
                {
                    return None;
                }
                total = total.checked_add(c)?;
                *width = i32::try_from(c).ok()?;
            }
            if total != channels {
                return None;
            }
            // Parse the parent schema with one signal port followed by
            // optional history. The three physical ports were checked above.
            p.set_outputs(n.outputs()[2..].to_vec());
            Some(widths)
        } else {
            None
        };
        let prefix = !token
            && match take(&mut p, "input_prefix")? {
                0 => false,
                1 => true,
                _ => return None,
            };
        let valid = if token && p.inputs().len() == 5 {
            let v = p.inputs()[4]?;
            if g.value(v).dtype() != DataType::Int64
                || logical_shape(g, v).ok()? != [1]
                || p.outputs().len() != 2
            {
                return None;
            }
            p.resize_inputs(4, None);
            Some(v)
        } else {
            None
        };
        if p.input_values()
            .chain(p.output_values())
            .any(|v| g.value(v).dtype() != DataType::Float32)
            || p.outputs().iter().any(Option::is_none)
        {
            return None;
        }
        let mut shapes = p
            .inputs()
            .iter()
            .map(|slot| {
                slot.map(|v| logical_shape(g, v))
                    .transpose()
                    .map(Option::unwrap_or_default)
            })
            .collect::<Result<Vec<_>>>()
            .ok()?;
        let [c, 1, _] = *shapes.get(1)?.as_slice() else {
            return None;
        };
        let x = shapes.first_mut()?;
        if token {
            if x.len() != 3 {
                return None;
            }
            x.swap(1, 2);
        }
        if prefix {
            if !matches!(x.as_slice(),[1,1,full] if *full>c) {
                return None;
            }
            *x = vec![1, c, 1];
        }
        let parts = if n.op_type == "ConvChannelParts" {
            if !matches!(n.outputs().len(), 3 | 4) || *x != [1, c, 1] {
                return None;
            }
            let mut parts = [[0; 2]; 3];
            let mut total = 0;
            for (i, d) in parts.iter_mut().enumerate() {
                let [heads, width] = *shape(&mut p, &format!("part_{i}"))?.as_slice() else {
                    return None;
                };
                let out = logical_shape(g, n.outputs()[i]?).ok()?;
                if nxrt_ir::checked_numel(&out)? != heads * width || width % 4 != 0 {
                    return None;
                }
                total += heads * width;
                *d = [heads as i32, width as i32];
            }
            if total != c {
                return None;
            }
            p.set_outputs(n.outputs()[2..].to_vec());
            Some(parts)
        } else {
            if !(token || prefix) || !matches!(p.outputs().len(), 1 | 2) {
                return None;
            }
            None
        };
        let spec = crate::causal_conv::Spec::parse_lowered(&p, version).ok()?;
        let [b, channels, len, _, history, _] = spec
            .geometry(
                &shapes[0],
                &shapes[1],
                shapes.get(2).filter(|s| !s.is_empty()).map(Vec::as_slice),
                shapes.get(3).filter(|s| !s.is_empty()).map(Vec::as_slice),
            )
            .ok()?;
        if b != 1 || channels != c || (prefix && !spec.supports_single_token_prefix(shapes[1][2])) {
            return None;
        }
        if parts.is_none()
            && token_parts.is_none()
            && logical_shape(g, p.outputs()[0]?).ok()?
                != if token { [b, len, c] } else { [b, c, len] }
        {
            return None;
        }
        if let Some(Some(v)) = p.outputs().get(1)
            && logical_shape(g, *v).ok()? != [b, c, history]
        {
            return None;
        }
        Some(Self {
            parent: p,
            spec,
            shapes,
            token,
            token_parts,
            valid,
            prefix,
            parts,
        })
    }
}

pub(in crate::drift::graph) struct Readout {
    pub gate: ValueId,
    pub scale: ValueId,
    pub epsilon: f32,
    pub permuted: Option<[i32; 3]>,
    pub gate_slice_offset: i32,
}
pub(in crate::drift::graph) struct State {
    pub spec: crate::linear_attention::Spec,
    pub parent: Node,
    pub shapes: Vec<Vec<usize>>,
    pub output: Vec<usize>,
    pub pair: Option<[u32; 2]>,
    pub convolution: Option<plan::FusedConvLa>,
    pub gates: Option<GateInputs>,
    pub valid: Option<ValueId>,
    pub rms: Option<Readout>,
}
pub(in crate::drift::graph) struct GateInputs {
    pub offsets: [i32; 2],
    pub transpose: [Option<[i32; 2]>; 2],
    pub decay_params: Option<(ValueId, ValueId)>,
    pub beta_sigmoid: bool,
}
fn flag(p: &mut Node, key: &str) -> Option<bool> {
    match p.attributes.remove(key) {
        None => Some(false),
        Some(Attribute::Int(1)) => Some(true),
        _ => None,
    }
}
fn epsilon(bits: i64) -> Option<u32> {
    let x = u32::try_from(bits).ok()?;
    (f32::from_bits(x).is_finite() && f32::from_bits(x) >= 0.).then_some(x)
}
impl State {
    pub(in crate::drift::graph) fn encode(
        g: &Graph,
        n: &Node,
        r: plan::Recurrence,
    ) -> Option<Node> {
        let mut p = base(g, n, "LinearAttention");
        let mut outputs = n.outputs().to_vec();
        let slots = n.inputs().len();
        int(&mut p, "operand_count", slots as i64);
        let replace = |p: &mut Node, i: usize, v: ValueId| -> Option<()> {
            dims(
                p,
                &format!("logical_input_{i}"),
                &logical_shape(g, n.inputs()[i]?).ok()?,
            );
            p.set_input(i, Some(v));
            Some(())
        };
        if let Some(c) = r.fused_conv_la {
            for (i, v) in [c.conv_x, c.conv_w, c.conv_past].into_iter().enumerate() {
                replace(&mut p, i, v)?;
            }
            outputs.push(Some(c.conv_present));
            int(&mut p, "qkv_channels", i64::from(c.channels));
            int(&mut p, "q_epsilon_bits", c.q_eps_bits.into());
            int(&mut p, "k_epsilon_bits", c.k_eps_bits.into());
            if let Some((d, packed)) = c.value_view {
                dims(&mut p, "value_heads", &d.map(|x| x as usize));
                int(&mut p, "packed_value", packed.into());
            }
        } else if let Some([(q, a, _), (k, b, _)]) = r.paired_recurrent_l2 {
            replace(&mut p, 0, q)?;
            replace(&mut p, 1, k)?;
            int(&mut p, "q_epsilon_bits", a.into());
            int(&mut p, "k_epsilon_bits", b.into());
        }
        if let Some((v, d, b)) = r.la_valid_tokens {
            p.set_input(4, Some(d));
            p.set_input(5, Some(b));
            p.push_input(Some(v));
            int(&mut p, "valid_tokens", 1);
        }
        if let Some(f) = r.fused_recurrent_gates {
            for (j, (source, offset, view)) in [
                (f.decay_source, f.decay_offset, f.decay_transpose),
                (f.beta_source, f.beta_offset, f.beta_transpose),
            ]
            .into_iter()
            .enumerate()
            {
                if let Some(v) = source {
                    replace(&mut p, j + 4, v)?;
                }
                int(&mut p, &format!("gate_offset_{j}"), offset.into());
                if let Some(d) = view {
                    dims(&mut p, &format!("gate_heads_{j}"), &d.map(|x| x as usize));
                }
            }
            if let Some((a, b)) = f.decay_params {
                p.extend_inputs([Some(a), Some(b)]);
                int(&mut p, "decay_softplus", 1);
            }
            if f.beta_sigmoid {
                int(&mut p, "beta_sigmoid", 1);
            }
        }
        if let Some(f) = r.fused_la_gated_rms {
            let norm = g.node(f.norm);
            let eps = crate::layer_normalization::Spec::rms(
                norm,
                g.effective_opset(norm)?,
                logical_shape(g, f.input).ok()?.len(),
            )?
            .epsilon_value();
            dims(
                &mut p,
                "logical_output",
                &logical_shape(g, outputs[0]?).ok()?,
            );
            outputs[0] = Some(f.output);
            p.extend_inputs([Some(f.scale), Some(f.gate)]);
            int(&mut p, "rms_epsilon_bits", eps.to_bits().into());
            int(&mut p, "rms_offset", 4 * i64::from(f.gate_slice_offset));
            if let Some(d) = f.permuted {
                dims(&mut p, "rms_heads", &d.map(|x| x as usize));
            }
        }
        Some(p.with_outputs(outputs))
    }
}
fn view<const N: usize>(p: &mut Node, key: &str) -> Option<[i32; N]> {
    shape(p, key)?
        .into_iter()
        .map(i32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .ok()?
        .try_into()
        .ok()
}
impl Operator<'_> for State {
    fn decode(g: &Graph, n: &Node) -> Option<Self> {
        if n.op_type != "LinearAttention" {
            return None;
        }
        let (mut p, version) = parent(g, n, "LinearAttention")?;
        let slots = usize::try_from(take(&mut p, "operand_count")?).ok()?;
        if slots < 3 || n.outputs().is_empty() {
            return None;
        }
        let mut rest = nxrt_ir::operator::Ports::new(n.inputs());
        rest.slots(slots)?;
        p.resize_inputs(slots, None);
        let mut shapes = p
            .inputs()
            .iter()
            .map(|v| {
                v.map(|v| logical_shape(g, v))
                    .transpose()
                    .map(Option::unwrap_or_default)
            })
            .collect::<Result<Vec<_>>>()
            .ok()?;
        let num = |v| nxrt_ir::checked_numel(&logical_shape(g, v).ok()?);
        for (i, s) in shapes.iter_mut().enumerate() {
            let key = format!("logical_input_{i}");
            if p.attr(&key).is_some() {
                let transformed = match i {
                    0 | 1 => p.attr("q_epsilon_bits").is_some(),
                    2 => p.attr("qkv_channels").is_some(),
                    4 | 5 => p.attr("gate_offset_0").is_some(),
                    _ => false,
                };
                if !transformed {
                    return None;
                }
                *s = shape(&mut p, &key)?;
            }
        }
        let input = |i: usize| n.inputs().get(i).copied().flatten();
        let pair = if p.attr("q_epsilon_bits").is_some() {
            Some([
                epsilon(take(&mut p, "q_epsilon_bits")?)?,
                epsilon(take(&mut p, "k_epsilon_bits")?)?,
            ])
        } else {
            None
        };
        let convolution = if p.attr("qkv_channels").is_some() {
            let [q_eps_bits, k_eps_bits] = pair?;
            let c = usize::try_from(take(&mut p, "qkv_channels")?).ok()?;
            let [conv_x, conv_w, conv_past] = [input(0)?, input(1)?, input(2)?];
            let mut outs = p.outputs().to_vec();
            let conv_present = outs.pop()??;
            p.set_outputs(outs);
            let x = logical_shape(g, conv_x).ok()?;
            let prefix =
                matches!(x.as_slice(), [1, 1, full] if *full > c && i32::try_from(*full).is_ok());
            if c == 0
                || c % 4 != 0
                || c > i32::MAX as usize / 4
                || (!prefix && nxrt_ir::checked_numel(&x)? != c)
                || num(conv_w)? != 4 * c
                || num(conv_past)? != 3 * c
                || num(conv_present)? != 3 * c
                || shapes[..3]
                    .iter()
                    .map(|d| nxrt_ir::checked_numel(d))
                    .sum::<Option<usize>>()?
                    != c
            {
                return None;
            }
            let value_view = if p.attr("value_heads").is_some() {
                let d = view::<3>(&mut p, "value_heads")?;
                if d.iter().product::<i32>() as usize != nxrt_ir::checked_numel(&shapes[2])? {
                    return None;
                }
                Some((
                    d,
                    match take(&mut p, "packed_value")? {
                        0 => false,
                        1 => true,
                        _ => return None,
                    },
                ))
            } else {
                None
            };
            Some(plan::FusedConvLa {
                conv_x,
                conv_w,
                conv_past,
                conv_present,
                channels: c as i32,
                q_eps_bits,
                k_eps_bits,
                value_view,
            })
        } else {
            if pair.is_some() {
                let q = logical_shape(g, input(0)?).ok()?;
                if q != logical_shape(g, input(1)?).ok()?
                    || !matches!(q.as_slice(), [1, _, _, 128])
                    || nxrt_ir::checked_numel(&q) != nxrt_ir::checked_numel(&shapes[0])
                    || shapes[0] != shapes[1]
                {
                    return None;
                }
            }
            None
        };
        let valid = if flag(&mut p, "valid_tokens")? {
            let [v] = rest.required()?;
            if g.value(v).dtype() != DataType::Int64 || num(v)? != 1 {
                return None;
            }
            Some(v)
        } else {
            None
        };
        let gates = if p.attr("gate_offset_0").is_some() {
            let mut transpose = [None, None];
            let mut offsets = [0; 2];
            for j in 0..2 {
                let d = usize::try_from(take(&mut p, &format!("gate_offset_{j}"))?).ok()?;
                // Gate offsets are scalar channels within each token row.
                // Narrowing a total element count would let one row read the next.
                let actual = logical_shape(g, input(j + 4)?).ok()?;
                let logical = shapes.get(j + 4)?;
                if d != 0 || actual != *logical {
                    let (&width, rows) = logical.split_last()?;
                    let (&stride, source_rows) = actual.split_last()?;
                    if rows != source_rows
                        || d.checked_add(width)? > stride
                        || stride > i32::MAX as usize
                    {
                        return None;
                    }
                }
                offsets[j] = d.try_into().ok()?;
                let key = format!("gate_heads_{j}");
                if p.attr(&key).is_some() {
                    let [a, b] = view(&mut p, &key)?;
                    if Some((a * b) as usize) != shapes[j + 4].last().copied() {
                        return None;
                    }
                    transpose[j] = Some([a, b]);
                }
            }
            let decay_params = if flag(&mut p, "decay_softplus")? {
                let [scale, bias] = rest.required()?;
                Some((scale, bias))
            } else {
                None
            };
            Some(GateInputs {
                offsets,
                transpose,
                decay_params,
                beta_sigmoid: flag(&mut p, "beta_sigmoid")?,
            })
        } else {
            None
        };
        let y = p.outputs().first().copied().flatten()?;
        let mut output = logical_shape(g, y).ok()?;
        let rms = if p.attr("rms_epsilon_bits").is_some() {
            let [scale, gate] = rest.required()?;
            let epsilon = f32::from_bits(epsilon(take(&mut p, "rms_epsilon_bits")?)?);
            let offset = usize::try_from(take(&mut p, "rms_offset")?).ok()?;
            output = shape(&mut p, "logical_output")?;
            let [1, 1, h, w] = tensor(g, y).ok()?.shape() else {
                return None;
            };
            if w <= 0
                || w % 4 != 0
                || w > 128
                || num(scale)? != w as usize
                || num(y)? != nxrt_ir::checked_numel(&output)?
                || offset % 4 != 0
                || offset.checked_add(num(y)?)? > num(gate)?
            {
                return None;
            }
            let permuted = if p.attr("rms_heads").is_some() {
                let [a, b, d] = view(&mut p, "rms_heads")?;
                if a * b != h || d != w {
                    return None;
                }
                Some([a, b, d])
            } else {
                if offset != 0 {
                    return None;
                }
                None
            };
            Some(Readout {
                scale,
                gate,
                epsilon,
                permuted,
                gate_slice_offset: (offset / 4).try_into().ok()?,
            })
        } else {
            None
        };
        rest.finish()?;
        if n.input_values()
            .chain(n.output_values())
            .any(|v| Some(v) != valid && g.value(v).dtype() != DataType::Float32)
        {
            return None;
        }
        let spec = crate::linear_attention::Spec::parse(&p, version).ok()?;
        Some(Self {
            spec,
            parent: p,
            output,
            shapes,
            pair,
            convolution,
            valid,
            gates,
            rms,
        })
    }
}
