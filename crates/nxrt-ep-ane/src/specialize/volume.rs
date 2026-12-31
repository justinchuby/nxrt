//! Keep NCTHW values dense between volume convolutions. Fold time into
//! height for pointwise math and recover it before spatial indexing.
use super::*;

// Only data edges propagate a layout. Shape operands, filters and
// channel vectors retain their original contracts.
fn carries_frames(n: &Node, slot: usize) -> bool {
    match n.op_type.as_str() {
        "Add" | "Sub" | "Mul" | "Concat" => true,
        "Pad" | "Conv" | "Clip" | "Div" | "ReduceL2" | "GroupNormalization" | "Swish" | "Slice"
        | "Resize" | "Gather" | "Transpose" => slot == 0,
        _ => false,
    }
}

pub(super) fn layouts(g: &Source, live: &HashSet<ValueId>) -> HashMap<ValueId, [usize; 4]> {
    let mut layouts = HashMap::new();
    let mut queue = live
        .iter()
        .copied()
        .filter(|&id| {
            g.value(id)
                .producer()
                .is_some_and(|p| g.node(p).op_type == "Conv")
                && g.value(id).tensor_shape().is_some_and(|s| s.len() == 5)
        })
        .collect::<Vec<_>>();
    while let Some(id) = queue.pop() {
        if layouts.contains_key(&id)
            || !live.contains(&id)
            || g.value(id).dtype() != DataType::Float32
            || g.is_constant_initializer(id)
        {
            continue;
        }
        let Ok(logical) = dims(g, id) else { continue };
        if logical.len() != 5 {
            continue;
        }
        let Some(shape) = dense_video_shape(&logical) else {
            continue;
        };
        layouts.insert(id, shape);
        if let Some(p) = g.value(id).producer() {
            let node = g.node(p);
            queue.extend(
                node.inputs()
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, &v)| v.filter(|_| carries_frames(node, slot))),
            );
        }
        for &(user, slot) in g.uses(id).iter() {
            let node = g.node(user);
            if carries_frames(node, slot as usize) {
                queue.extend(node.output_values());
            }
        }
    }
    layouts
}

pub(super) fn channel_norm(g: &Source, n: &Node, rank: usize) -> Result<bool> {
    let axes = input(n, 1)?;
    Ok(n.inputs().len() == 2
        && dims(g, axes)? == [1]
        && matches!(ints(g, axes)?.as_slice(), [axis] if nxrt_ir::try_resolve_axis(*axis, rank) == Some(1))
        && n.attributes.iter().all(|(k, v)| match k.as_str() {
            "keepdims" => v.as_int() == Some(1),
            "noop_with_empty_axes" => matches!(v.as_int(), Some(0 | 1)),
            _ => false,
        }))
}

impl Compiler<'_> {
    pub(super) fn volume(&mut self, n: &Node, out: ValueId, shape: [usize; 4]) -> Result<Tensor> {
        let g = self.g;
        let id = input(n, 0)?;
        let x = self.value(id)?;
        if n.op_type == "Reshape" {
            return reshape(&self.b, &x, &shape);
        }
        let [batch, c, t, h, w] = dims(g, id)?[..] else {
            return Err("expected volume input".into());
        };
        if x.shape() != [batch, c, t * h, w] {
            return Err("expected dense video input".into());
        }
        let target = dims(g, out)?;
        let axes = || movement::axis(n, 5);
        match n.op_type.as_str() {
            // Stacking time along height preserves the channel axis. Keep the
            // singleton channel so subsequent broadcasts retain this layout.
            "ReduceL2" if n.inputs().len() == 2 && target == [batch, 1, t, h, w] => {
                if !channel_norm(g, n, 5)? {
                    return Err("expected a retained channel axis for volume ReduceL2".into());
                }
                Ok(self.b.reduction_l2_norm(&x, &[1])?)
            }
            "Clip" if target == [batch, c, t, h, w] => self.node(n, out),
            "Pad" => movement::video_pad(g, &self.b, n, &x),
            "Conv" => vision::volume_conv(g, &self.b, n, &x, out),
            "Slice" => movement::slice(g, &self.b, n, &x),
            "Resize" => volume_resize(g, &self.b, n, &x, &target),
            "Gather"
                if n.inputs().len() == 2
                    && n.attr("axis").is_some()
                    && n.attributes.len() == 1
                    && axes()? == 2 =>
            {
                let indices = input(n, 1)?;
                if target != [batch, c, target[2], h, w] || dims(g, indices)? != [target[2]] {
                    return Err("invalid temporal Gather".into());
                }
                let planes = self.b.reshape(&x, [batch * c, t, h, w])?;
                // Doubling a long clip would otherwise require a separate MIL
                // slice per frame. Match only the exact repetition table.
                let length = target[2];
                let skip = t % 2;
                let y = if length == 2 * t - skip
                    && movement::fixed_indices(g, indices, t)?
                        .enumerate()
                        .all(|(i, x)| x.is_ok_and(|x| x == (i + skip) / 2))
                {
                    let doubled = self.b.concat(&[&planes, &planes], 1, true)?;
                    if skip == 0 {
                        doubled
                    } else {
                        self.b
                            .slice(&doubled, [0, 1, 0, 0], [batch * c, length, h, w])?
                    }
                } else {
                    movement::runs(g, &self.b, indices, planes, 1)?
                };
                Ok(self.b.reshape(&y, shape)?)
            }
            "Transpose"
                if n.attributes.len() == 1
                    && n.inputs().len() == 1
                    && n.attr("perm").and_then(|v| v.as_ints()) == Some(&[0, 2, 1, 3, 4][..])
                    && target == [batch, t, c, h, w] =>
            {
                let y = self.b.reshape(&x, [batch, c, t, h * w])?;
                let y = self.b.transpose(&y, [0, 2, 1, 3])?;
                Ok(self.b.reshape(&y, shape)?)
            }
            "Concat"
                if n.attr("axis").is_some()
                    && n.attributes.len() == 1
                    && axes()? == 2
                    && target == [batch, c, target[2], h, w] =>
            {
                let mut parts = Vec::new();
                for v in n.input_values() {
                    let [on, oc, ot, oh, ow] = dims(g, v)?[..] else {
                        return Err("expected volume".into());
                    };
                    let part = self.value(v)?;
                    if [on, oc, oh, ow] != [batch, c, h, w] || part.shape() != [on, oc, ot * h, w] {
                        return Err("expected aligned video windows".into());
                    }
                    parts.push(part);
                }
                Ok(self.b.concat(&parts.iter().collect::<Vec<_>>(), 2, false)?)
            }
            "GroupNormalization" | "Swish" | "Add" | "Sub" | "Mul"
                if target == [batch, c, t, h, w] =>
            {
                if matches!(n.op_type.as_str(), "Add" | "Sub" | "Mul") {
                    let rhs = dims(g, input(n, 1)?)?;
                    // Channel and time vectors address different axes even
                    // when C == T. Broadcast over a view with the matching
                    // axis exposed and restore the stacked frames afterwards.
                    if n.inputs().len() == 2 && n.attributes.is_empty() {
                        let view = if rhs == [c, 1, 1, 1] {
                            Some(([batch, c, t * h, w], c))
                        } else if rhs == [t, 1, 1] {
                            Some(([batch * c, t, h, w], t))
                        } else {
                            None
                        };
                        if let Some((layout, len)) = view {
                            let gain = self.value(input(n, 1)?)?;
                            let gain = reshape(&self.b, &gain, &[1, len, 1, 1])?;
                            let data = reshape(&self.b, &x, &layout)?;
                            let y = match n.op_type.as_str() {
                                "Mul" => self.b.multiplication(&data, &gain)?,
                                "Sub" => self.b.subtraction(&data, &gain)?,
                                _ => self.b.addition(&data, &gain)?,
                            };
                            return reshape(&self.b, &y, &shape);
                        }
                    }
                    if rhs != target && !rhs.is_empty() {
                        return Err(
                            "expected aligned volume, scalar, channel or frame operand".into()
                        );
                    }
                }
                self.standard_node(n)
            }
            _ => Err(format!("unsupported dense video operation {}", n.op_type).into()),
        }
    }
}

// Resize only the final two spatial axes, treating each frame as an
// independent image. ONNX scale/size operands stay in declared axis order.
fn volume_resize(
    g: &Source,
    b: &Builder,
    n: &Node,
    x: &Tensor,
    target: &[usize],
) -> Result<Tensor> {
    let [batch, c, t, h, w] = dims(g, input(n, 0)?)?[..] else {
        return Err("expected video resize input".into());
    };
    let [on, oc, ot, oh, ow] = *target else {
        return Err("expected video resize output".into());
    };
    if [on, oc, ot] != [batch, c, t] || x.shape() != [batch, c, t * h, w] {
        return Err("video resize must preserve leading axes".into());
    }
    let axes = n
        .attr("axes")
        .and_then(|a| a.as_ints())
        .ok_or("video resize requires spatial axes")?;
    let axes = nxrt_ir::squeeze::normalize_axes(axes, 5)?;
    if axes.is_empty() || axes.iter().any(|&a| a < 3) {
        return Err("expected spatial resize axes".into());
    }
    let mut spatial = n.clone();
    spatial.attributes.insert(
        "axes".into(),
        nxrt_ir::Attribute::Ints(axes.iter().map(|a| *a as i64 - 1).collect()),
    );
    let planes = b.reshape(x, [batch, c * t, h, w])?;
    let result = vision::resize(g, b, &spatial, &planes, &[batch, c * t, oh, ow])?;
    Ok(b.reshape(&result, [batch, c, t * oh, ow])?)
}
