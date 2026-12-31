//! Revision 1 describes the writer on the wire. Shape roles reference
//! input slots so a shared initializer stays shared after ONNX reload.
use super::*;
use nxrt_ep_api::device_recording::OWNED_I64_SHAPE_OPERAND_LIMIT;

pub(super) fn roles(
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
) -> Option<Vec<(&'static str, Vec<i64>)>> {
    if hk == 0 || hv == 0 || dk == 0 || dv == 0 || !hv.is_multiple_of(hk) {
        return None;
    }
    let hki = static_i64(hk)?;
    let hvi = static_i64(hv)?;
    let dki = static_i64(dk)?;
    let dvi = static_i64(dv)?;
    let qwi = hki.checked_mul(dki)?;
    let vwi = hvi.checked_mul(dvi)?;
    let ci = qwi.checked_mul(2)?.checked_add(vwi)?;
    let repeat = hvi / hki;
    let mut readout_shapes = vec![
        ("q_start", vec![0]),
        ("q_end", vec![qwi]),
        ("q_axis", vec![-1]),
        ("k_start", vec![qwi]),
        ("k_end", vec![qwi.checked_mul(2)?]),
        ("k_axis", vec![-1]),
        ("v_start", vec![qwi.checked_mul(2)?]),
        ("v_end", vec![ci]),
        ("v_axis", vec![-1]),
    ];
    if hvi > hki {
        readout_shapes.extend([
            ("v_tile_shape", vec![0, 0, repeat, hki, dvi]),
            ("v_group_shape", vec![0, 0, vwi]),
        ]);
    }
    readout_shapes.extend([
        ("q_head_shape", vec![0, 0, hki, dki]),
        ("k_head_shape", vec![0, 0, hki, dki]),
        ("q_reduce_axes", vec![-1]),
        ("k_reduce_axes", vec![-1]),
        ("q_flat_shape", vec![0, 0, qwi]),
        ("k_flat_shape", vec![0, 0, qwi]),
        ("context_shape", vec![0, 0, hvi, dvi]),
    ]);
    Some(readout_shapes)
}

pub(super) fn replacement(
    id: NodeId,
    op: &str,
    source_nodes: Vec<NodeId>,
    implementation: Spec,
    mut inputs: Vec<Option<ValueId>>,
    outputs: [ValueId; 2],
    constants: Vec<(ValueId, Vec<i64>)>,
) -> Option<(ClosedReplacement, WriterCall)> {
    let mut shape_operands = Vec::<OwnedI64Shape>::new();
    let mut slots = Vec::with_capacity(constants.len());
    for (value, expected) in constants {
        let input = if let Some(previous) = shape_operands.iter().find(|entry| entry.value == value)
        {
            if previous.expected != expected {
                return None;
            }
            previous.input
        } else {
            let input = inputs.len();
            inputs.push(Some(value));
            shape_operands.push(OwnedI64Shape {
                input,
                value,
                expected,
            });
            input
        };
        slots.push(static_i64(input)?);
    }
    let mut replacement = Node::new(id, op, inputs, outputs.to_vec());
    replacement.set_domain(DOMAIN);
    replacement.version = Some(1);
    if let Spec::Readout {
        key_heads,
        scale,
        rms,
        ..
    } = implementation
    {
        replacement
            .attributes
            .insert("key_heads".into(), Attribute::Int(static_i64(key_heads)?));
        replacement
            .attributes
            .insert("scale".into(), Attribute::Float(scale));
        replacement
            .attributes
            .insert("shape_inputs".into(), Attribute::Ints(slots));
        if let Some(rms) = rms {
            replacement
                .attributes
                .insert("rms_epsilon".into(), Attribute::Float(rms.epsilon));
        }
    }
    Some((
        ClosedReplacement {
            source_nodes,
            replacement,
        },
        WriterCall {
            implementation,
            shape_operands,
        },
    ))
}

pub(super) struct DenseWriter;

impl nxrt_ep_api::registry::KernelSpec for DenseWriter {
    type Op<'g> = WriterCall;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, call: &WriterCall, graph: &Graph) -> bool {
        call.shape_operands.len() <= OWNED_I64_SHAPE_OPERAND_LIMIT
            && call
                .shape_operands
                .iter()
                .all(|literal| matches_ints(graph, literal.value, &literal.expected, true))
    }
}

impl nxrt_ir::operator::Operator<'_> for WriterCall {
    fn decode(g: &Graph, n: &Node) -> Option<Self> {
        if !matches(n)
            || n.has_runtime_artifact()
            || !n.overload.is_empty()
            || n.version.is_some_and(|v| v != 1)
            || g.effective_opset(n) != Some(1)
            || !g.subgraphs().is_empty()
        {
            return None;
        }
        let [Some(y), Some(next)] = n.outputs() else {
            return None;
        };
        let [Some(x), Some(w), _, Some(prior), ..] = n.inputs() else {
            return None;
        };
        if y == next || !carry(g, n, *prior, *next) {
            return None;
        }
        let &[
            Dim::Static(1),
            Dim::Static(channels),
            seq @ Dim::Symbolic(_),
        ] = g.value(*x).tensor_shape()?.as_slice()
        else {
            return None;
        };
        if channels == 0 || !dense(g, *x, F32, &[1.into(), channels.into(), seq]) {
            return None;
        }
        if n.op_type == CONV {
            let [_, _, None, _, Some(shape)] = n.inputs() else {
                return None;
            };
            let &[Dim::Static(c), Dim::Static(taps)] = g.value(*w).tensor_shape()?.as_slice()
            else {
                return None;
            };
            let history = taps.checked_sub(1)?;
            let state = nxrt_ir::static_shape([1, channels, history]);
            if c != channels
                || !n.attributes.is_empty()
                || !owns(g, *w)
                || !dense(g, *w, F32, &[c.into(), taps.into()])
                || !dense(g, *y, F32, g.value(*x).shape())
                || !dense(g, *prior, F32, &state)
                || !dense(g, *next, F32, &state)
                || !nxrt_optimizer::selection::private_use(g, *y).is_some_and(|(id, slot)| {
                    let reader = g.node(id);
                    slot == 0 && matches(reader) && reader.op_type == READOUT
                })
            {
                return None;
            }
            return Some(Self {
                implementation: Spec::Conv {
                    channels,
                    taps,
                    history,
                },
                shape_operands: vec![OwnedI64Shape {
                    input: 4,
                    value: *shape,
                    expected: vec![static_i64(c)?, 1, static_i64(taps)?],
                }],
            });
        }

        let [_, Some(decay), Some(beta), _, Some(qe), Some(ke), ..] = n.inputs() else {
            return None;
        };
        let producer = g.node(g.value(*x).producer()?);
        if !matches(producer)
            || producer.op_type != CONV
            || producer.outputs().first() != Some(&Some(*x))
            || n.attributes.keys().any(|k| {
                !matches!(
                    k.as_str(),
                    "scale" | "key_heads" | "shape_inputs" | "rms_epsilon"
                )
            })
        {
            return None;
        }
        let &[
            Dim::Static(1),
            Dim::Static(hv),
            Dim::Static(dk),
            Dim::Static(dv),
        ] = g.value(*prior).tensor_shape()?.as_slice()
        else {
            return None;
        };
        let hk = usize::try_from(n.attr("key_heads")?.as_int()?).ok()?;
        let scale = n
            .attr("scale")?
            .as_float()
            .filter(|v| v.is_finite() && *v > 0.)?;
        let expected = roles(hk, hv, dk, dv)?;
        let row = [1.into(), seq, hv.into()];
        let state = nxrt_ir::static_shape([1, hv, dk, dv]);
        if hk
            .checked_mul(dk)?
            .checked_mul(2)?
            .checked_add(hv.checked_mul(dv)?)?
            != channels
            || !dense(g, *y, F32, &[1.into(), seq, hv.into(), dv.into()])
            || !dense(g, *decay, F32, &row)
            || !dense(g, *beta, F32, &row)
            || !dense(g, *prior, F32, &state)
            || !dense(g, *next, F32, &state)
            || ![qe, ke]
                .iter()
                .all(|&&id| owns(g, id) && dense(g, id, F32, &[]))
        {
            return None;
        }
        let rms = if let Some(epsilon) = n.attr("rms_epsilon") {
            let weight = n.inputs().get(RMS_SCALE_INPUT).copied().flatten()?;
            if !owns(g, weight)
                || !dense(g, weight, F32, &[dv.into()])
                || !g.outputs().contains(y)
                || !g.uses(*y).is_empty()
            {
                return None;
            }
            Some(rms_norm::Spec::final_axis(
                epsilon.as_float().filter(|v| v.is_finite() && *v >= 0.)?,
            ))
        } else {
            None
        };
        let base = RMS_SCALE_INPUT + usize::from(rms.is_some());
        let shape_operands = decode_roles(n, base, expected.into_iter().map(|(_, v)| v))?;
        Some(Self {
            implementation: Spec::Readout {
                key_heads: hk,
                value_heads: hv,
                d_k: dk,
                d_v: dv,
                scale,
                rms,
            },
            shape_operands,
        })
    }
}

pub(super) fn decode_roles(
    n: &Node,
    base: usize,
    expected: impl ExactSizeIterator<Item = Vec<i64>>,
) -> Option<Vec<OwnedI64Shape>> {
    let slots = n.attr("shape_inputs")?.as_ints()?;
    if slots.len() != expected.len() {
        return None;
    }
    // Require canonical first-use order and full coverage. Repeated
    // roles may share a slot only if their required values agree.
    let mut ports = nxrt_ir::operator::Ports::new(n.inputs());
    ports.slots(base)?;
    let mut shape_operands = Vec::<OwnedI64Shape>::new();
    for (&slot, literal) in slots.iter().zip(expected) {
        let input = usize::try_from(slot).ok()?;
        let index = input.checked_sub(base)?;
        if index == shape_operands.len() {
            let [value] = ports.required()?;
            if shape_operands.iter().any(|item| item.value == value) {
                return None;
            }
            shape_operands.push(OwnedI64Shape {
                input,
                value,
                expected: literal,
            });
        } else if shape_operands.get(index)?.expected != literal {
            return None;
        }
    }
    ports.finish()?;
    Some(shape_operands)
}

#[cfg(test)]
mod tests;
