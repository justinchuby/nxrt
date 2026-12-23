//! A rank-four annotation alone cannot prove the length of an internal
//! projection. Follow shape-preserving axes to a concrete public input.
//! This proof grants no permission to remove or execute the producer.
use super::*;
use crate::{WeightRef, gemm::projection_trans_b, read_vec_le};

#[derive(Debug)]
pub(super) struct Projection {
    pub input: String,
    pub shape: [Dim; 3],
}

fn immutable(g: &Graph, id: ValueId) -> Option<&WeightRef> {
    let v = g.value(id);
    if v.is_graph_input() || v.producer().is_some() {
        return None;
    }
    g.initializers().get(&id)
}

fn node<'a>(g: &'a Graph, id: ValueId, op: &str) -> Option<&'a Node> {
    let value = g.value(id);
    if value.is_graph_input()
        || g.is_initializer(id)
        || value.tensor_dtype() != Some(DataType::Float32)
    {
        return None;
    }
    Some(g.node(producer(g, id, op).ok()?))
}

/// Prove [B,T,I] x W -> [B,T,H*D] -> [B,T,H,D] -> [B,H,T,D].
/// Require an immutable reshape vector. The two zeroes copy axes, so even
/// a legal reshape that trades rows for heads cannot inherit this guard.
pub(super) fn prove(g: &Graph, id: ValueId, shape: [Dim; 4]) -> Option<Projection> {
    let transpose = node(g, id, "Transpose")?;
    let [Some(split)] = transpose.inputs() else {
        return None;
    };
    if transpose.attributes.len() != 1 || transpose.attr("perm")?.as_ints()? != [0, 2, 1, 3] {
        return None;
    }
    let reshape = node(g, *split, "Reshape")?;
    let [Some(z), Some(dims)] = reshape.inputs() else {
        return None;
    };
    if !reshape
        .attributes
        .iter()
        .all(|(key, a)| key == "allowzero" && a.as_int() == Some(0))
    {
        return None;
    }
    let WeightRef::Inline(dims) = immutable(g, *dims)? else {
        return None;
    };
    if dims.dtype != DataType::Int64 || dims.dims != [4] || dims.data.len() != 32 {
        return None;
    }
    let [0, 0, h, d] = read_vec_le::<i64>(&dims.data).ok()?[..] else {
        return None;
    };
    let (h, d) = (usize::try_from(h).ok()?, usize::try_from(d).ok()?);
    let n = h.checked_mul(d)?;
    if n == 0 {
        return None;
    }
    let linear = if let Some(add) = node(g, *z, "Add") {
        let [Some(y), Some(bias)] = add.inputs() else {
            return None;
        };
        let bias = immutable(g, *bias)?;
        if !add.attributes.is_empty() || bias.dtype() != DataType::Float32 || bias.dims() != [n] {
            return None;
        }
        *y
    } else {
        *z
    };
    let gemm = node(g, linear, "Gemm")?;
    let transposed = projection_trans_b(g, gemm)?;
    let [Some(input), Some(w)] = gemm.inputs() else {
        return None;
    };
    let w = immutable(g, *w)?;
    let x = g.value(*input);
    let [b, t, i] = x.tensor_shape()?[..] else {
        return None;
    };
    let features = i.as_static()?;
    let expected = if transposed {
        [n, features]
    } else {
        [features, n]
    };
    if !x.is_graph_input()
        || x.producer().is_some()
        || x.tensor_dtype() != Some(DataType::Float32)
        || g.is_initializer(*input)
        || features == 0
        || w.dtype() != DataType::Float32
        || w.dims() != expected
        || shape != [b, Dim::Static(h), t, Dim::Static(d)]
    {
        return None;
    }
    Some(Projection {
        input: x.name.clone()?,
        shape: [b, t, i],
    })
}
