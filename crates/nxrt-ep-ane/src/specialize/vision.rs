//! Static inference signatures for convolutional graphs. Older opsets
//! are admitted only where the lowering preserves their semantics.
use super::*;

pub(super) fn supported_opset(g: &Graph, n: &Node) -> bool {
    match g.effective_opset(n) {
        Some(18) => true,
        // These FP32 signatures retain their opset-18 semantics. The common
        // lowering checks introduction versions for newer operators.
        Some(19..=29) => matches!(
            n.op_type.as_str(),
            "Gelu"
                | "Attention"
                | "Swish"
                | "MatMul"
                | "Add"
                | "Sub"
                | "Mul"
                | "Div"
                | "LayerNormalization"
                | "Tanh"
                | "Sigmoid"
                | "Relu"
                | "Softmax"
                | "Transpose"
        ),
        Some(7..=17) => {
            lower::stable_since_seven(n)
                || matches!(
                    n.op_type.as_str(),
                    "Reshape"
                        | "BatchNormalization"
                        | "GlobalAveragePool"
                        | "Flatten"
                        | "Gemm"
                        | "Dropout"
                )
        }
        _ => false,
    }
}

pub(super) fn batch_norm(g: &Graph, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    let [_, channels, _, _] = x.shape()[..] else {
        return Err("BatchNormalization requires NCHW".into());
    };
    let version = g
        .effective_opset(n)
        .ok_or("missing BatchNormalization opset")?;
    let mut epsilon = 1e-5;
    for (key, attr) in &n.attributes {
        match key.as_str() {
            "epsilon" => epsilon = attr.as_float().ok_or("invalid epsilon")?,
            "momentum" if attr.as_float().is_some() => {}
            "training_mode" if version >= 14 && attr.as_int() == Some(0) => {}
            "spatial" if version < 9 && attr.as_int() == Some(1) => {}
            _ => return Err("expected spatial inference BatchNormalization".into()),
        }
    }
    if n.inputs().len() != 5 || !epsilon.is_finite() || epsilon < 0. {
        return Err(
            "expected five BatchNormalization inputs and nonnegative finite epsilon".into(),
        );
    }
    let channel = |slot| -> Result<&[f32]> {
        let id = input(n, slot)?;
        if dims(g, id)? != [channels] {
            return Err("expected one normalization parameter per channel".into());
        }
        floats(g, id)
    };
    let (scale, offset, mean, var) = (channel(1)?, channel(2)?, channel(3)?, channel(4)?);
    let shape = [1, channels, 1, 1];
    let gain = |i: usize| scale[i] / (var[i] + epsilon).sqrt();
    let mul = embed(b, &shape, (0..channels).map(gain))?;
    let add = embed(
        b,
        &shape,
        (0..channels).map(|i| offset[i] - mean[i] * gain(i)),
    )?;
    Ok(b.addition(&b.multiplication(x, &mul)?, &add)?)
}

pub(super) fn gemm(g: &Graph, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    if x.shape().len() != 2
        || !(2..=3).contains(&n.inputs().len())
        || n.attr("transB").and_then(|a| a.as_int()) != Some(1)
        || !n.attributes.iter().all(|(k, a)| match k.as_str() {
            "transB" => true,
            "transA" => a.as_int() == Some(0),
            "alpha" | "beta" => a.as_float() == Some(1.),
            _ => false,
        })
    {
        return Err(
            "Gemm requires a matrix, transposed constant weights and unit coefficients".into(),
        );
    }
    let weight = input(n, 1)?;
    let [out, k] = dims(g, weight)?[..] else {
        return Err("expected Gemm weight matrix".into());
    };
    if x.shape()[1] != k {
        return Err("Gemm input width mismatch".into());
    }
    let w = embed(b, &[out, k], floats(g, weight)?.iter().copied())?;
    let bias = if n.inputs().len() == 3 {
        let id = input(n, 2)?;
        if dims(g, id)? != [out] {
            return Err("expected Gemm channel bias".into());
        }
        Some(embed(b, &[out], floats(g, id)?.iter().copied())?)
    } else {
        None
    };
    Ok(b.linear(x, &w, bias.as_ref())?)
}
