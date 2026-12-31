//! Arithmetic for GatedLinearAttention v1. Source revision 0 denotes the
//! contrib head layout. Standard 27–29 retain their own head and state rules.
use super::*;
use nxrt_ir::{Attribute, Dim, Shape};

pub(crate) const OP: &str = "GatedLinearAttention";
const SOURCE_REV: &str = "standard_opset";
pub(crate) const BETA: &str = "sigmoid_beta";
pub(crate) const DECAY: &str = "softplus_decay";
pub(crate) const LOG: &str = "log_coefficient";

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Gates {
    pub beta: bool,
    pub decay: bool,
    pub log: bool,
}

impl Gates {
    pub(crate) fn write(self, n: &mut Node, standard: Option<u64>) {
        n.attributes.insert(
            SOURCE_REV.into(),
            Attribute::Int(standard.unwrap_or(0) as i64),
        );
        for (key, enabled) in [(BETA, self.beta), (DECAY, self.decay), (LOG, self.log)] {
            if enabled {
                n.attributes.insert(key.into(), Attribute::Int(1));
            }
        }
    }

    pub(crate) fn read(n: &Node) -> Self {
        if n.domain() != crate::CUDA_DOMAIN || n.op_type != OP {
            return n.runtime_artifact::<Self>().copied().unwrap_or_default();
        }
        Self {
            beta: n.attr(BETA).is_some(),
            decay: n.attr(DECAY).is_some(),
            log: n.attr(LOG).is_some(),
        }
    }
}

pub(super) fn standard(n: &Node) -> Option<u64> {
    match n.domain() {
        crate::CUDA_DOMAIN => n
            .attr(SOURCE_REV)?
            .as_int()
            .and_then(|v| u64::try_from(v).ok())
            .filter(|&v| v != 0),
        "" | "ai.onnx" => Some(n.local_opset().unwrap_or(27)),
        _ => None,
    }
}

pub(crate) fn source_attributes(n: &Node, revision: Option<u64>) -> bool {
    n.attributes
        .iter()
        .all(|(key, a)| source_attribute(key, a, revision))
        && Heads::from_node(n, revision).is_ok()
}
fn source_attribute(key: &str, a: &Attribute, revision: Option<u64>) -> bool {
    match key {
        "scale" => a.as_float().is_some_and(f32::is_finite),
        "q_num_heads" | "kv_num_heads" => true,
        "v_num_heads" => revision == Some(29),
        "update_rule" => a.as_str() == Some("gated_delta"),
        _ => false,
    }
}

pub(crate) fn valid(n: &Node) -> bool {
    let gates = Gates::read(n);
    let rev = standard(n);
    matches!(
        n.attr(SOURCE_REV).and_then(Attribute::as_int),
        Some(0 | 27..=29)
    ) && (gates.beta || gates.decay)
        && (!gates.log || gates.decay)
        && n.inputs().len() == if gates.decay { 8 } else { 6 }
        && n.inputs()
            .iter()
            .enumerate()
            .all(|(i, v)| i == 3 || v.is_some())
        && n.attributes.iter().all(|(key, a)| match key.as_str() {
            SOURCE_REV => true,
            BETA | DECAY | LOG => a.as_int() == Some(1),
            _ => source_attribute(key, a, rev),
        })
        && Heads::from_node(n, rev).is_ok()
}

pub(crate) fn outputs(n: &Node, s: &[Shape], t: &[DataType]) -> Option<[(Shape, DataType); 2]> {
    let rev = standard(n);
    let heads = Heads::from_node(n, rev).ok()?;
    let past = n.inputs()[3].is_some();
    let compact = s.len() == n.input_values().count();
    if s.len() != t.len() || (!compact && s.len() != n.inputs().len()) {
        return None;
    }
    let gate = if compact && !past { 3 } else { 4 };
    let dtype = t[0];
    let float = |d| {
        matches!(
            d,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32
        )
    };
    if !float(dtype) || t[..3].iter().chain(&t[gate..]).any(|&d| d != dtype) {
        return None;
    }
    let state = if past { t[3] } else { dtype };
    if !float(state) || (rev.is_none() && state != dtype) {
        return None;
    }
    let [b, seq, _] = s[0].as_slice() else {
        return None;
    };
    let width = |i: usize| match s[i].as_slice() {
        [batch, time, Dim::Static(w)] if batch == b && time == seq && *w > 0 => Some(*w),
        _ => None,
    };
    // Symbolic batch and sequence are shared. Launch rechecks concrete
    // sizes and workspace bounds with the same geometry function.
    let shape = |i| {
        Some([
            b.as_static().unwrap_or(1),
            seq.as_static().unwrap_or(1),
            width(i)?,
        ])
    };
    let g = linear_attention_geometry(
        &shape(0)?,
        &shape(1)?,
        &shape(2)?,
        heads,
        rev.is_some(),
        rev.is_some_and(has_trajectory),
    )
    .ok()?;
    let decay = width(gate)?;
    let beta = width(gate + 1)?;
    if (decay != heads.state && decay != g.kv_key_width)
        || (beta != 1 && beta != heads.state)
        || s[gate + 2..].iter().any(|v| v != &[Dim::Static(decay)])
    {
        return None;
    }
    let present = vec![
        *b,
        Dim::Static(heads.state),
        Dim::Static(g.d_k),
        Dim::Static(g.d_v),
    ];
    if past && s[3] != present {
        return None;
    }
    Some([
        (vec![*b, *seq, Dim::Static(g.output_hidden)], dtype),
        (present, state),
    ])
}
