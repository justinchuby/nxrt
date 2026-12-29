//! Lower input-typed FP16 group statistics and affine application to MIL.

use super::{Builder, Node, Result, Tensor, error};
use nxrt_ep_ops::group_normalization::declared_stash_type;

pub(crate) fn lower(
    b: &Builder,
    node: &Node,
    opset: u64,
    args: &[Tensor],
    recover_mean: bool,
) -> Result<Tensor> {
    let per_channel = opset >= 21;
    if !(18..=29).contains(&opset)
        || !node.overload.is_empty()
        || node.attributes.keys().any(|key| {
            !matches!(key.as_str(), "num_groups" | "epsilon")
                && !(per_channel && key == "stash_type")
        })
    {
        return Err(error(
            "use the standard GroupNormalization schema at opsets 18 through 29",
        ));
    }
    if !matches!(
        declared_stash_type(node, opset).map_err(error)?,
        None | Some(10)
    ) {
        return Err(error(
            "ANE GroupNormalization requires input-typed FP16 statistics at opset 18-20 or stash_type=10 at opset 21+; select a provider preserving the model's declared stash",
        ));
    }
    let [x, scale, bias] = args else {
        return Err(error("GroupNormalization requires X, scale and bias"));
    };
    let [batch, channels, spatial @ ..] = x.shape() else {
        return Err(error(
            "GroupNormalization requires batch, channel and spatial axes",
        ));
    };
    if !matches!(spatial, [_] | [_, _]) {
        return Err(error(
            "GroupNormalization requires one or two static spatial axes on ANE",
        ));
    }
    let groups = node
        .attr("num_groups")
        .and_then(|a| a.as_int())
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n != 0 && channels.is_multiple_of(n))
        .ok_or_else(|| {
            error(format!(
                "GroupNormalization num_groups must positively divide channel count {channels}"
            ))
        })?;
    let affine_channels = if per_channel { *channels } else { groups };
    if scale.shape() != [affine_channels] || bias.shape() != [affine_channels] {
        return Err(error(format!(
            "GroupNormalization scale and bias must have shape [{affine_channels}]"
        )));
    }
    let spatial_width = nxrt_ir::checked_numel(spatial)
        .ok_or_else(|| error("GroupNormalization spatial extent overflows"))?;
    let width_for = |n: usize| {
        (*channels / n)
            .checked_mul(spatial_width)
            .filter(|&width| (1..=i32::MAX as usize).contains(&width))
            .ok_or_else(|| {
                error("GroupNormalization grouped extent must fit a positive MIL dimension")
            })
    };
    let epsilon = node.attr("epsilon").map_or(Ok(1e-5), |a| {
        a.as_float()
            .ok_or_else(|| error("GroupNormalization epsilon must be FLOAT"))
    })?;
    let epsilon = half::f16::from_f32(epsilon);
    if !epsilon.is_finite() {
        return Err(error(
            "GroupNormalization epsilon must round to a finite Float16 constant on ANE",
        ));
    }

    // Keep convolution activations rank four through normalization and
    // affine application. Flattening to rank three between convolutions
    // leaves the ANE compiler without a compatible dimension order.
    let grouped = |v: &Tensor, count| -> Result<Tensor> {
        let width = width_for(count)?;
        match spatial {
            [_, w] => b.reshape(v, [*batch, count, width / *w, *w]),
            _ => b.reshape(v, [*batch, count, width]),
        }
        .map_err(error)
    };
    let affine = |v: &Tensor| {
        match spatial {
            [_, _] => b.reshape(v, [1, affine_channels, 1, 1]),
            _ => b.reshape(v, [1, affine_channels, 1]),
        }
        .map_err(error)
    };
    let axes: &[i64] = if spatial.len() == 2 { &[-2, -1] } else { &[-1] };
    let x_grouped = grouped(x, groups)?;
    // A half-precision mean can round to one endpoint of a low-variance
    // group. Translate by that estimate so MIL computes the residual mean
    // near zero. Limit the extra reduction to short groups to keep large
    // spatial activations on the single-pass path.
    let x_grouped = if recover_mean && width_for(groups)? <= 32 {
        let offset = b.reduction_mean(&x_grouped, axes).map_err(error)?;
        b.subtraction(&x_grouped, &offset).map_err(error)?
    } else {
        x_grouped
    };
    let result = b
        .layer_norm(&x_grouped, axes, None, None, epsilon.to_f32())
        .map_err(error)?;
    let result = grouped(&result, affine_channels)?;
    let scale = affine(scale)?;
    let bias = affine(bias)?;
    let result = b
        .multiplication(&result, &scale)
        .and_then(|v| b.addition(&v, &bias))
        .map_err(error)?;
    match *x.shape() {
        [a, c, d] => b.reshape(&result, [a, c, d]),
        [a, c, d, e] => b.reshape(&result, [a, c, d, e]),
        _ => {
            return Err(error(
                "GroupNormalization output must have rank three or four",
            ));
        }
    }
    .map_err(error)
}
