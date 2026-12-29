//! Capacity-bucketed execution of append-only attention boundaries.
use super::*;
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{DeviceId, compute_contiguous_strides, static_shape};

use super::transfer::{HostCopy, Prefix, Tail, copy_host};

struct Port {
    input: usize,
    rows: usize,
    row_bytes: usize,
    input_stride: Vec<i64>,
    write: Option<Write>,
}

struct Write {
    output: usize,
    // Word-aligned scratch for one block of FP32 values or packed half pairs.
    dst: Vec<u32>,
    packed_heads: Option<usize>,
    output_stride: Vec<i64>,
}
pub(super) struct Bucket {
    ports: Vec<Port>,
    cap: usize,
    width: usize,
    positions: Vec<i64>,
    mask: Vec<i64>,
    populated: usize,

    pub(super) kernel: GraphKernel,
}

// Reserve room for at least one new token. Resolve the same physical
// geometry for a logical prefix on growth, rewind and independent requests.
// Otherwise a single long decode forces all subsequent shorter decodes to
// attend over its masked high-water mark.
fn history_capacity(past: usize) -> Option<usize> {
    if past == 0 {
        return None;
    }
    past.checked_add(1)?
        .checked_next_multiple_of(1024)
        .map(|n| n - 1)
        .filter(|&n| n < i32::MAX as usize)
}

// Keep long prompt processing on the exact-shape path. A short append
// reuses the same specialization as the history grows or rewinds.
pub(super) fn block_geometry(graph: &Graph) -> Option<(usize, usize)> {
    let n = graph
        .nodes()
        .values()
        .find(|n| n.is_default_domain() && n.op_type == "Attention")?;
    let past = *logical_shape(graph, n.inputs().get(4).copied().flatten()?)
        .ok()?
        .get(2)?;
    let shape = logical_shape(graph, n.inputs().first().copied().flatten()?).ok()?;
    let width = match shape.as_slice() {
        [_, q, _] | [_, _, q, _] => *q,
        _ => return None,
    };
    // Bound extra masked work to 32 query rows per head. Larger prompt
    // chunks retain their exact-length kernels.
    (past > 0 && (2..=32).contains(&width)).then_some((past, width))
}

// A private Concat along the history axis is equivalent to the past
// inputs of a read-only Attention. No cache writeback is observable.
fn split_history(g: &Graph, joined: ValueId) -> Option<(ValueId, ValueId)> {
    let concat = g.node(g.value(joined).producer()?);
    let [Some(history), Some(delta)] = concat.inputs() else {
        return None;
    };
    if !concat.is_default_domain()
        || concat.op_type != "Concat"
        || concat.attributes.len() != 1
        || !matches!(concat.attr("axis")?.as_int()?, 2 | -2)
        || g.uses(joined).len() != 1
        || g.outputs().contains(&joined)
        || !g.inputs().contains(history)
        || g.outputs().contains(history)
    {
        return None;
    }
    Some((*history, *delta))
}

pub(super) fn read_geometry(g: &Graph) -> Option<(usize, usize)> {
    let n = g.nodes().values().find(|n| half_attention::is_half(g, n))?;
    let (history, delta) = split_history(g, n.inputs().get(1).copied().flatten()?)?;
    let past = *logical_shape(g, history).ok()?.get(2)?;
    let width = *logical_shape(g, delta).ok()?.get(2)?;
    (past > 0 && (1..=32).contains(&width)).then_some((past, width))
}

// A length read may feed only a fixed-length position range. The
// scalar conversion can precede the addition or follow it on both arms.
fn positions_from_length(g: &Graph, shape: &Node, width: Option<usize>) -> Option<ValueId> {
    let private = |n: &Node, kind: &str, uses: usize| {
        let [Some(v)] = n.outputs() else { return None };
        (n.is_default_domain()
            && n.op_type == kind
            && !g.outputs().contains(v)
            && g.uses(*v).len() == uses)
            .then_some(*v)
    };
    if shape.attr("start")?.as_int()? != 2 || shape.attr("end")?.as_int()? != 3 {
        return None;
    }
    let scalar_first = width.is_some();
    let length = private(shape, "Shape", if scalar_first { 1 } else { 2 })?;
    let consumer = |v, kind: &str| {
        g.uses(v).iter().find_map(|&(id, slot)| {
            let node = g.node(id);
            (node.op_type == kind && slot == 0).then_some(node)
        })
    };
    let start = private(
        consumer(length, "Squeeze")?,
        "Squeeze",
        if scalar_first { 2 } else { 1 },
    )?;
    let add = g.node(
        g.uses(if scalar_first { start } else { length })
            .iter()
            .find(|(id, _)| g.node(*id).op_type == "Add")?
            .0,
    );
    let sum = private(add, "Add", 1)?;
    let (stop, count) = if let Some(width) = width {
        (sum, width)
    } else {
        let [count] = *constant_i64(g, add, 1).ok()?.as_slice() else {
            return None;
        };
        let count = usize::try_from(count).ok()?;
        if !(1..=32).contains(&count) || add.inputs()[0] != Some(length) {
            return None;
        }
        (private(consumer(sum, "Squeeze")?, "Squeeze", 1)?, count)
    };
    let range = consumer(start, "Range")?;
    let [Some(positions)] = range.outputs() else {
        return None;
    };
    (range.is_default_domain()
        && range.inputs().get(1) == Some(&Some(stop))
        && (count == 1 || constant_i64_tensor(g, range, 2, 0).ok()? == [1])
        && g.value(*positions).dtype() == DataType::Int64
        && !g.outputs().contains(positions)
        && logical_shape(g, *positions).ok()? == [count])
    .then_some(*positions)
}

// Only publish before dispatch when all live reads and other outputs are
// disjoint. Overlapping bindings keep the original stage-then-publish order.
fn disjoint_outputs(inputs: &[TensorView<'_>], outputs: &[TensorMut<'_>]) -> bool {
    let range = |addr: usize, len: Option<usize>| Some(addr..addr.checked_add(len?)?);
    let mut reads = Vec::with_capacity(inputs.len());
    for x in inputs {
        if x.is_absent() {
            continue;
        }
        if !x.is_contiguous() {
            return false;
        }
        let Some(r) = range(x.data_ptr::<u8>().addr(), x.checked_byte_size()) else {
            return false;
        };
        reads.push(r);
    }
    for y in outputs {
        if !y.is_contiguous() {
            return false;
        }
        let Some(r) = range(
            y.data.0.addr().wrapping_add(y.byte_offset),
            y.checked_byte_size(),
        ) else {
            return false;
        };
        if reads.iter().any(|a| a.start < r.end && r.start < a.end) {
            return false;
        }
        reads.push(r);
    }
    true
}

impl Bucket {
    pub(super) fn build(
        parent: &SymbolicGraph,
        graph: &Graph,
        past: usize,
        width: usize,
        cache: &Specializations,
    ) -> Result<Option<Self>> {
        if !parent.host_alias_pairs.is_empty() {
            return Ok(None);
        }
        let Some(cap) = history_capacity(past) else {
            return Ok(None);
        };
        let Some(total) = cap.checked_add(width).filter(|&n| n <= i32::MAX as usize) else {
            return Ok(None);
        };
        let mut g = graph.clone();
        let mask = g.create_value(DataType::Bool, static_shape([1, total]));
        let mut ports = vec![];
        let mut range = None;
        let mut result_ids = g.outputs().to_vec();
        for (id, node) in graph.nodes().iter() {
            if node.op_type != "Attention" || !node.is_default_domain() {
                continue;
            }
            if half_attention::is_half(graph, node) && node.inputs().len() == 3 {
                if !half_attention::admits(graph, node)
                    || !node
                        .attributes
                        .keys()
                        .all(|k| matches!(k.as_str(), "scale" | "softcap" | "softmax_precision"))
                {
                    return Ok(None);
                }
                let [Some(q), Some(k), Some(v)] = node.inputs() else {
                    return Ok(None);
                };
                let mut args = vec![Some(*q), None, None, Some(mask), None, None];
                for (slot, joined) in [(1, *k), (2, *v)] {
                    let Some((x, delta)) = split_history(graph, joined) else {
                        return Ok(None);
                    };
                    let shape = logical_shape(graph, x)?;
                    let &[b, h, t, d] = shape.as_slice() else {
                        return Ok(None);
                    };
                    if t != past
                        || shape.contains(&0)
                        || !d.is_multiple_of(2)
                        || !matches!(
                            parent.graph.value(x).shape().get(2),
                            Some(nxrt_ir::Dim::Symbolic(_))
                        )
                        || logical_shape(graph, delta)? != [b, h, width, d]
                        || logical_shape(graph, joined)? != [b, h, past + width, d]
                        || graph.value(x).dtype() != graph.value(joined).dtype()
                        || graph.value(delta).dtype() != graph.value(joined).dtype()
                        || b.checked_mul(h)
                            .and_then(|n| n.checked_mul(d))
                            .and_then(|n| n.checked_mul(total))
                            .is_none_or(|n| n > 32 * 1024 * 1024)
                    {
                        return Ok(None);
                    }
                    for (user, index) in graph.uses(x) {
                        if Some(user) == graph.value(joined).producer() && index == 0 {
                            continue;
                        }
                        let Some(pos) = positions_from_length(graph, graph.node(user), None) else {
                            return Ok(None);
                        };
                        if range.replace(pos).is_some() {
                            return Ok(None);
                        }
                    }
                    let input = graph
                        .inputs()
                        .iter()
                        .position(|&v| v == x)
                        .expect("matched graph input");
                    let xs = [b, h, cap, d];
                    g.value_mut(x).set_shape(static_shape(xs));
                    ports.push(Port {
                        input,
                        rows: b * h,
                        row_bytes: d * 2,
                        write: None,
                        input_stride: compute_contiguous_strides(&xs)
                            .map_err(|e| invalid(e.to_string()))?,
                    });
                    args[slot] = Some(delta);
                    args[slot + 3] = Some(x);
                }
                g.set_node_inputs(id, args);
                continue;
            }
            // Padding history to the bucket capacity shifts the local window
            // away from the actual append point.
            if node
                .attr("left_window_size")
                .is_some_and(|v| v.as_int() != Some(-1))
                || node
                    .attr("softcap")
                    .and_then(|x| x.as_float())
                    .unwrap_or(0.)
                    != 0.
                || !matches!(
                    node.inputs(),
                    [Some(_), Some(_), Some(_), None, Some(_), Some(_)]
                )
                || node.outputs().len() != 3
            {
                return Ok(None);
            }
            let query = logical_shape(graph, node.inputs()[0].expect("checked Attention inputs"))?;
            if query.iter().rev().nth(1) != Some(&width) {
                return Ok(None);
            }
            for (i, o) in [(4, 1), (5, 2)] {
                let Some(x) = node.inputs()[i] else {
                    return Ok(None);
                };
                let Some(y) = node.outputs()[o] else {
                    return Ok(None);
                };
                let Some(input) = g.inputs().iter().position(|&v| v == x) else {
                    return Ok(None);
                };
                let Some(output) = g.outputs().iter().position(|&v| v == y) else {
                    return Ok(None);
                };
                let dtype = g.value(x).dtype();
                let bytes = match dtype {
                    DataType::Float32 => 4,
                    DataType::Float16 | DataType::BFloat16 => 2,
                    _ => return Ok(None),
                };
                if graph.outputs().contains(&x)
                    || !g.uses(y).is_empty()
                    || g.value(y).dtype() != dtype
                    || !matches!(
                        parent.graph.value(x).shape().get(2),
                        Some(nxrt_ir::Dim::Symbolic(_))
                    )
                {
                    return Ok(None);
                }
                let shape = logical_shape(graph, x)?;
                let &[b, h, t, d] = shape.as_slice() else {
                    return Ok(None);
                };
                if t != past
                    || (bytes == 2 && !d.is_multiple_of(2))
                    || logical_shape(graph, y)? != [b, h, t + width, d]
                    || shape.contains(&0)
                {
                    return Ok(None);
                }
                for (user, slot) in graph.uses(x) {
                    if user == id && slot as usize == i {
                        continue;
                    }
                    let Some(pos) = positions_from_length(graph, graph.node(user), Some(width))
                    else {
                        return Ok(None);
                    };
                    if range.replace(pos).is_some() {
                        return Ok(None);
                    }
                }
                let xs = [b, h, cap, d];
                // Publish only the appended block. Packed BSH needs head-major
                // ordering when both the sequence and head axes are nontrivial.
                let Some(delta) = node.inputs()[o] else {
                    return Ok(None);
                };
                let ys = logical_shape(graph, delta)?;
                if (ys != [b, h, width, d] && ys != [b, width, h * d])
                    || graph.value(delta).dtype() != dtype
                    || result_ids.contains(&delta)
                    || graph.value(delta).producer().is_none()
                {
                    return Ok(None);
                }
                result_ids[output] = delta;
                g.value_mut(x).set_shape(static_shape(xs));

                let Some(_len) = b
                    .checked_mul(h)
                    .and_then(|n| n.checked_mul(d))
                    .and_then(|n| n.checked_mul(total))
                    .filter(|&n| n <= 32 * 1024 * 1024)
                else {
                    return Ok(None);
                };
                ports.push(Port {
                    input,
                    rows: b * h,
                    row_bytes: d * bytes,
                    input_stride: compute_contiguous_strides(&xs)
                        .map_err(|e| invalid(e.to_string()))?,
                    write: Some(Write {
                        output,
                        dst: vec![0; (b * h * width * d * bytes).div_ceil(4)],
                        packed_heads: (ys.len() == 3 && width > 1 && h > 1).then_some(h),
                        output_stride: compute_contiguous_strides(&ys)
                            .map_err(|e| invalid(e.to_string()))?,
                    }),
                });
            }
            let mut args = node.inputs().to_vec();
            args[3] = Some(mask);
            g.set_node_inputs(id, args);
            g.set_node_outputs(id, vec![node.outputs()[0]]);
        }
        if ports.is_empty() {
            return Ok(None);
        }
        let mut ins = g.inputs().to_vec();
        let indices = g.create_value(DataType::Int64, static_shape([1, total]));
        let pos = g.create_value(DataType::Int64, static_shape([1]));
        ins.extend([indices, pos]);
        g.insert_node(Node::new(
            NodeId(0),
            "Less",
            vec![Some(indices), Some(pos)],
            vec![mask],
        ));
        let mut positions = Vec::new();
        if let Some(old) = range {
            let count = logical_shape(graph, old)?[0];
            let replacement = if count == 1 {
                pos
            } else {
                positions.resize(count, 0);
                let ids = g.create_value(DataType::Int64, static_shape([count]));
                ins.push(ids);
                ids
            };
            g.replace_all_uses(old, replacement);
        }
        g.set_inputs(ins);
        g.set_outputs(result_ids);
        DeadNodeElimination
            .run(&mut g, &PassContext::new())
            .map_err(|e| invalid(e.to_string()))?;
        let device = cache.device(&parent.api)?;
        let mut kernel = prepare_graph_kernel(
            device,
            &g,
            parent.chunk_limit,
            &vec![false; g.outputs().len()],
            parent.row_compiler.as_ref(),
        )?;
        kernel.set_profile_constants(&parent.constants)?;
        if graph_timer().is_some() {
            eprintln!(
                "drift-graph-append past={past} width={width} capacity={cap} ports={}",
                ports.len()
            );
        }
        Ok(Some(Self {
            ports,
            cap,
            width,
            positions,
            mask: (0..cap as i64)
                .chain(std::iter::repeat_n(0, width))
                .collect(),
            populated: 0,

            kernel,
        }))
    }
    // Width changes affect the output delta, not padded history. Move the
    // scratch with its comparison bound. run still checks every live prefix.
    pub(super) fn take_history(&mut self, old: &mut Self) -> Result<()> {
        let compatible = self.cap == old.cap
            && self.ports.len() == old.ports.len()
            && self.ports.iter().zip(&old.ports).all(|(a, b)| {
                a.input == b.input
                    && self.kernel.input_shapes[a.input] == old.kernel.input_shapes[b.input]
            });
        let prior = old
            .kernel
            .execution
            .get_mut()
            .map_err(|_| invalid("Drift KV execution lock poisoned"))?;
        let next = self
            .kernel
            .execution
            .get_mut()
            .map_err(|_| invalid("Drift KV execution lock poisoned"))?;
        if compatible && std::rc::Rc::ptr_eq(&prior.device.0, &next.device.0) {
            next.history = std::mem::take(&mut prior.history);
            self.populated = old.populated;
        } else {
            prior.history.clear();
        }
        old.populated = 0;
        Ok(())
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.ports
            .iter()
            .fold(self.kernel.repack_bytes, |sum, port| {
                // Inactive profiles retain only the output delta.
                sum.saturating_add(port.write.as_ref().map_or(0, |w| w.dst.len() * 4))
            })
    }

    pub(super) fn matches(&self, inputs: &[TensorMetadata<'_>]) -> Option<usize> {
        let past = *inputs.get(self.ports[0].input)?.shape.get(2)?;
        if history_capacity(past)? != self.cap
            || inputs.len() + 2 + usize::from(!self.positions.is_empty())
                != self.kernel.input_shapes.len()
        {
            return None;
        }
        for (i, (x, (dt, s))) in inputs.iter().zip(&self.kernel.input_shapes).enumerate() {
            if !x.present || x.dtype != *dt {
                return None;
            }
            if self.ports.iter().any(|p| p.input == i) {
                if x.shape != [s[0], s[1], past, s[3]] {
                    return None;
                }
            } else if x.shape != s {
                return None;
            }
        }
        Some(past)
    }
    pub(super) fn shapes(&self, past: usize) -> Vec<Vec<usize>> {
        let mut out: Vec<_> = self
            .kernel
            .output_shapes
            .iter()
            .map(|(_, s)| s.clone())
            .collect();
        for p in &self.ports {
            if let Some(w) = &p.write {
                out[w.output] = self.kernel.input_shapes[p.input].1.clone();
                out[w.output][2] = past + self.width;
            }
        }
        out
    }
    pub(super) fn run(
        &mut self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        past: usize,
    ) -> Result<()> {
        let stage_start = graph_timer();
        let host = DeviceId::cpu();
        let shapes = self.shapes(past);
        if shapes.len() != outputs.len() || outputs.iter().any(|v| v.is_absent()) {
            return Err(invalid("Drift KV output count mismatch"));
        }
        let mut feeds = inputs.to_vec();
        let mut outs: Vec<_> = outputs
            .iter_mut()
            .map(|y| {
                TensorMut::new(y.data, y.dtype, y.shape, y.strides, y.device)
                    .with_byte_offset(y.byte_offset)
            })
            .collect();
        let mut copies = Vec::with_capacity(self.ports.len());
        let populated = self.populated;
        let mirror = populated != 0
            && self.ports.iter().any(|p| p.write.is_some())
            && disjoint_outputs(inputs, outputs);
        self.populated = self.cap;
        for p in &mut self.ports {
            let x = &inputs[p.input];
            let (dtype, shape) = &self.kernel.input_shapes[p.input];
            x.validate()?;
            if x.dtype != *dtype
                || x.is_absent()
                || x.shape != [shape[0], shape[1], past, shape[3]]
                || !x.is_contiguous()
                || !x.device.is_host_accessible()
            {
                return Err(invalid(
                    "Drift KV requires a dense host-accessible history matching the compiled dtype and logical length",
                ));
            }
            let mut prefix = Prefix::Copy;
            if let Some(w) = &mut p.write {
                let y = &mut outputs[w.output];
                y.validate()?;
                if !y.is_contiguous()
                    || !y.device.is_host_accessible()
                    || y.shape != shapes[w.output]
                    || y.dtype != *dtype
                    || y.is_absent()
                {
                    return Err(invalid(
                        "Drift KV requires a dense host present tensor matching the history dtype and appended length",
                    ));
                }
                if mirror {
                    prefix = Prefix::Mirror {
                        output: y.data_ptr_mut(),
                        stride: (past + self.width) * p.row_bytes,
                        populated: past.min(populated) * p.row_bytes,
                    };
                }
                outs[w.output] = TensorMut::new(
                    DevicePtrMut(w.dst.as_mut_ptr().cast()),
                    *dtype,
                    &self.kernel.output_shapes[w.output].1,
                    &w.output_stride,
                    host,
                );
            } else if populated != 0 {
                // Read-only history has no dense present to publish.
                prefix = Prefix::Refresh {
                    populated: past.min(populated) * p.row_bytes,
                };
            }
            // Use the device's host-visible allocation directly. Its address
            // stays registered with the Metal backend across decode calls.
            let exec = self
                .kernel
                .execution
                .get_mut()
                .map_err(|_| invalid("Drift KV execution lock poisoned"))?;
            let buffer = match exec.history.entry(p.input) {
                std::collections::hash_map::Entry::Occupied(v) => v.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let mut buffer = exec
                        .device
                        .allocate(p.rows * self.cap * p.row_bytes, true)?;
                    buffer.host_bytes()?.fill(0);
                    v.insert(buffer)
                }
            };
            let storage = buffer.host_bytes()?;
            for row in 0..p.rows {
                // Never let a masked value from a longer request poison a new
                // reduction with NaN, even when it has a zero attention score.
                if past < populated {
                    storage[(row * self.cap + past) * p.row_bytes
                        ..(row * self.cap + populated) * p.row_bytes]
                        .fill(0);
                }
            }
            let dst = storage.as_mut_ptr();
            copies.push(HostCopy {
                src: x.data_ptr(),
                dst,
                rows: p.rows,
                bytes: past * p.row_bytes,
                src_stride: past * p.row_bytes,
                dst_stride: self.cap * p.row_bytes,
                prefix,
                tail: None,
            });
            feeds[p.input] =
                TensorView::new(DevicePtr(dst.cast()), *dtype, shape, &p.input_stride, host);
        }
        // SAFETY: validated contiguous inputs and private padded history.
        // Even after a failed invocation or a bucket switch the entire
        // allocation is initialized. The previous length only bounds the
        // comparison, never proves that a prefix belongs to this request.
        // Each input has one port and each history allocation stays live.
        // Mirrored dense output rows were validated above and checked for
        // disjointness before any writes. Only the delta needs the kernel.
        unsafe { copy_host(&mut copies) };
        copies.clear();
        self.populated = past;

        let pos = [past as i64];
        let mask_shape = [1, self.cap + self.width];
        let stride = [mask_shape[1] as i64, 1];
        feeds.push(TensorView::new(
            DevicePtr(self.mask.as_ptr().cast()),
            DataType::Int64,
            &mask_shape,
            &stride,
            host,
        ));
        {
            feeds.push(TensorView::new(
                DevicePtr(pos.as_ptr().cast()),
                DataType::Int64,
                &[1],
                &[1],
                host,
            ));
        }
        let position_shape = [self.positions.len()];
        if !self.positions.is_empty() {
            for (offset, value) in self.positions.iter_mut().enumerate() {
                *value = (past + offset) as i64;
            }
            feeds.push(TensorView::new(
                DevicePtr(self.positions.as_ptr().cast()),
                DataType::Int64,
                &position_shape,
                &[1],
                host,
            ));
        }
        let run_start = graph_timer();
        self.kernel.execute(&feeds, &mut outs)?;
        let publish_start = graph_timer();
        for p in &self.ports {
            let Some(w) = &p.write else { continue };
            let data = w.dst.as_ptr().cast();
            let delta = match w.packed_heads {
                Some(heads) => Tail::Packed {
                    data,
                    heads,
                    tokens: self.width,
                },
                None => Tail::Contiguous(data),
            };
            let y = outputs[w.output].data_ptr_mut::<u8>();
            let storage = self
                .kernel
                .execution
                .get_mut()
                .map_err(|_| invalid("Drift KV execution lock poisoned"))?
                .history
                .get_mut(&p.input)
                .ok_or_else(|| invalid("missing staged Drift KV history"))?
                .host_bytes()?;
            copies.push(HostCopy {
                src: storage.as_ptr(),
                dst: y,
                rows: p.rows,
                bytes: past * p.row_bytes,
                src_stride: self.cap * p.row_bytes,
                dst_stride: (past + self.width) * p.row_bytes,
                prefix: if mirror {
                    Prefix::Published
                } else {
                    Prefix::Copy
                },
                tail: Some(delta),
            });
        }
        // SAFETY: the validated outputs do not alias the private history.
        unsafe { copy_host(&mut copies) };
        if let (Some(stage), Some(run), Some(publish)) = (stage_start, run_start, publish_start) {
            let history_bytes = self
                .ports
                .iter()
                .map(|p| p.rows * past * p.row_bytes)
                .sum::<usize>();
            eprintln!(
                "drift-append-run past={past} history_bytes={history_bytes} stage_us={} run_us={} publish_us={}",
                (run - stage).as_micros(),
                (publish - run).as_micros(),
                publish.elapsed().as_micros()
            );
        }
        Ok(())
    }
}

#[test]
fn block_geometry_only_selects_short_queries_with_history() {
    for (past, width, expected) in [
        (0, 3, None),
        (12, 1, None),
        (12, 3, Some((12, 3))),
        (12, 33, None),
    ] {
        for shape in [vec![1, width, 8], vec![1, 2, width, 4]] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let q = g.create_value(DataType::Float32, static_shape(shape));
            let cache = g.create_value(DataType::Float32, static_shape([1, 2, past, 4]));
            let output = g.create_value(DataType::Float32, static_shape([1, width, 8]));
            g.insert_node(Node::new(
                NodeId(0),
                "Attention",
                vec![Some(q), Some(q), Some(q), None, Some(cache), Some(cache)],
                vec![output],
            ));
            assert_eq!(block_geometry(&g), expected);
        }
    }
}

#[test]
fn history_capacity_accounts_for_append_and_rejects_overflow() {
    assert_eq!(history_capacity(0), None);
    assert_eq!(history_capacity(1), Some(1023));
    assert_eq!(history_capacity(1023), Some(1023));
    assert_eq!(history_capacity(1024), Some(2047));
    assert_eq!(history_capacity(2047), Some(2047));
    assert_eq!(history_capacity(i32::MAX as usize), None);
    assert_eq!(history_capacity(usize::MAX), None);
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_append_padding_keeps_logical_cache_and_resets() -> anyhow::Result<()> {
    for width in [1, 3, 5] {
        check_append(width)?;
    }
    Ok(())
}

#[cfg(test)]
fn check_append(width: usize) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, Dim};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let past = Dim::Symbolic(g.intern_symbol("past"));
    let total = Dim::Symbolic(g.intern_symbol("total"));
    let [q, x, k, v, out] = [(); 5].map(|_| g.create_value(f, static_shape([1, width, 8])));
    let [pk, pv, nk, nv] = [past, past, total, total]
        .map(|d| g.create_value(f, vec![Dim::Static(1), Dim::Static(2), d, Dim::Static(4)]));
    g.set_inputs(vec![q, x, pk, pv]);
    g.set_initializer(
        x,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                f,
                vec![1, width, 8],
                (1..=8 * width)
                    .flat_map(|i| (i as f32).to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    g.set_outputs(vec![out, nk, nv]);
    g.insert_node(Node::new(NodeId(0), "Add", vec![Some(q), Some(x)], vec![k]));
    g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![v]));
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![out, nk, nv],
    );
    for name in ["q_num_heads", "kv_num_heads"] {
        node.attributes.insert(name.into(), Attribute::Int(2));
    }
    node.attributes
        .insert("is_causal".into(), Attribute::Int(1));
    g.insert_node(node);
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut kernel = prepare(backend.primitive_api.clone(), &g)?;
    kernel.set_constant_inputs(&[false, true, false, false]);
    let mut constant_handle = None;
    let mut alternate_hits = 0;
    let symbolic = kernel
        .as_ref()
        .as_any()
        .downcast_ref::<SymbolicGraph>()
        .unwrap();
    for (step, (t, expected_cap)) in [
        (0, 0),
        (2, 1023),
        (1023, 1023),
        (1024, 2047),
        (1025, 2047),
        (4096, 5119),
        (0, 0),
        (3, 1023),
        (3, 1023),
        (1, 1023),
        (0, 0),
        (1024, 2047),
        (3, 1023),
        (1050, 2047),
        (1, 1023),
    ]
    .into_iter()
    .enumerate()
    {
        let one = [1, width, 8];
        let prev = [1, 2, t, 4];
        let next = [1, 2, t + width, 4];
        let stride = compute_contiguous_strides(&prev)?;
        let dst_stride = compute_contiguous_strides(&next)?;
        let row = compute_contiguous_strides(&one)?;
        // A rewind may also switch to a different prefix of the same length.
        let history = if step % 2 == 0 { 1.0 } else { -1.0 };
        // Probe a different key component magnitude per head and query.
        let query_at = |i: usize| {
            if width > 1 && i.is_multiple_of(4) {
                (i / 4 + 1) as f32 / 128.
            } else {
                0.
            }
        };
        let data = [
            (0..8 * width).map(query_at).collect::<Vec<_>>(),
            (1..=8 * width).map(|i| i as f32).collect(),
            vec![7.; t * 8],
            vec![history; t * 8],
        ];
        let feeds: Vec<_> = data
            .iter()
            .enumerate()
            .map(|(i, x)| {
                TensorView::new(
                    DevicePtr(x.as_ptr().cast()),
                    f,
                    if i < 2 { &one } else { &prev },
                    if i < 2 { &row } else { &stride },
                    DeviceId::cpu(),
                )
            })
            .collect();
        let mut dst = [
            vec![f32::NAN; 8 * width],
            vec![f32::NAN; (t + width) * 8],
            vec![f32::NAN; (t + width) * 8],
        ];
        let mut outs: Vec<_> = dst
            .iter_mut()
            .enumerate()
            .map(|(i, x)| {
                TensorMut::new(
                    DevicePtrMut(x.as_mut_ptr().cast()),
                    f,
                    if i == 0 { &one } else { &next },
                    if i == 0 { &row } else { &dst_stride },
                    DeviceId::cpu(),
                )
            })
            .collect();
        let metadata: Vec<_> = feeds
            .iter()
            .map(|x| TensorMetadata::new(x.dtype, x.shape, true))
            .collect();
        assert_eq!(
            kernel.resolve_output_shapes(&metadata)?.unwrap(),
            [one.to_vec(), next.to_vec(), next.to_vec()]
        );
        let alternate_handle = {
            let cache = symbolic.specializations.lock().unwrap();
            cache
                .alternates
                .iter()
                .find(|b| b.cap == expected_cap)
                .map(|b| {
                    let exec = b.kernel.execution.lock().unwrap();
                    assert!(exec.inputs.iter().all(Option::is_none));
                    assert!(exec.mappings.is_empty());
                    assert!(exec.history.is_empty());
                    exec.executable.handle.ptr()
                })
        };
        kernel.execute(&feeds, &mut outs)?;
        {
            let cache = symbolic.specializations.lock().unwrap();
            let active = if t == 0 {
                &cache.current.as_ref().unwrap().kernel
            } else {
                let bucket = cache.bucket.as_ref().unwrap();
                assert_eq!(bucket.cap, expected_cap, "past={t}");
                &bucket.kernel
            };
            let port = active
                .bindings
                .iter()
                .position(|(slot, _)| *slot == 1)
                .unwrap();
            let execution = active.execution.lock().unwrap();
            if let Some(handle) = alternate_handle {
                assert_eq!(execution.executable.handle.ptr(), handle);
                alternate_hits += 1;
            }
            assert!(execution.resident[port]);
            assert!(active.mapped_slots.contains(&1));
            if step > 0 {
                assert!(
                    !active.is_mapped_slot[1],
                    "resident input must win over a fresh import"
                );
            }
            let handle = execution.inputs[port].as_ref().unwrap().handle.ptr();
            assert_eq!(*constant_handle.get_or_insert(handle), handle, "past={t}");
        }
        for (source, output) in data[2..].iter().zip(&dst[1..]) {
            for (row, after) in output.chunks_exact((t + width) * 4).enumerate() {
                assert_eq!(&after[..t * 4], &source[row * t * 4..(row + 1) * t * 4]);
            }
        }
        for head in 0..2 {
            let offset = head * (t + width) * 4;
            for port in [1, 2] {
                assert_eq!(
                    &dst[port][offset..offset + t * 4],
                    &data[port + 1][head * t * 4..(head + 1) * t * 4],
                    "past={t} head={head} port={port} step={step}"
                );
            }
        }
        for token in 0..width {
            for i in 0..8 {
                let a = (token * 8 + i + 1) as f32;
                let head = i / 4 * 4;
                let query = query_at(token * 8 + head);
                // Normalize by the history weight. Each head has depth four.
                let mut sum = history * t as f32;
                let mut mass = t as f32;
                for j in 0..=token {
                    let k = j * 8 + head;
                    let weight = (((k + 1) as f32 + query_at(k) - 7.) * query * 0.5).exp();
                    sum += weight * 2. * (j * 8 + i + 1) as f32;
                    mass += weight;
                }
                let expected = sum / mass;
                let actual = dst[0][token * 8 + i];
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "past={t} token={token} i={i} {actual} vs {expected}"
                );
                let idx = (i / 4 * (t + width) + t + token) * 4 + i % 4;
                assert_eq!(dst[1][idx], a + query_at(token * 8 + i));
                assert_eq!(dst[2][idx], 2. * a);
            }
        }
    }
    assert_eq!(alternate_hits, 5);
    // Simulate a large pack without allocating it. The active bucket's
    // retained delta would push this over the shared inactive budget.
    let mut cache = symbolic.specializations.lock().unwrap();
    cache.bucket.as_mut().unwrap().kernel.repack_bytes = MAX_INACTIVE_PROFILE_BYTES;
    let next = cache.alternates.pop().unwrap();
    cache.activate_bucket(next)?;
    assert!(cache.alternates.is_empty());
    Ok(())
}

#[cfg(test)]
fn read_graph(dtype: DataType) -> Graph {
    use nxrt_ir::{Attribute, Dim};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let t = Dim::Symbolic(g.intern_symbol("past"));
    let total = Dim::Symbolic(g.intern_symbol("total"));
    let q = g.create_value(dtype, static_shape([2, 4, 3, 4]));
    let y = g.create_value(dtype, static_shape([2, 4, 3, 6]));
    let mut ins = vec![q];
    let mut args = vec![Some(q)];
    for depth in [4, 6] {
        let shape = |s| vec![Dim::Static(2), Dim::Static(2), s, Dim::Static(depth)];
        let past = g.create_value(dtype, shape(t));
        let delta = g.create_value(dtype, shape(Dim::Static(1)));
        let joined = g.create_value(dtype, shape(total));
        let mut concat = Node::new(
            NodeId(0),
            "Concat",
            vec![Some(past), Some(delta)],
            vec![joined],
        );
        concat.attributes.insert("axis".into(), Attribute::Int(2));
        g.insert_node(concat);
        ins.extend([past, delta]);
        args.push(Some(joined));
    }
    g.insert_node(Node::new(NodeId(0), "Attention", args, vec![y]));
    g.set_inputs(ins);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn only_private_history_concatenations_can_be_removed() {
    let mut g = read_graph(DataType::BFloat16);
    let past = g.inputs()[1];
    let delta = g.inputs()[2];
    let joined = g.node(g.uses(past)[0].0).outputs()[0].unwrap();
    assert_eq!(split_history(&g, joined), Some((past, delta)));
    g.add_output(joined);
    assert!(split_history(&g, joined).is_none());
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_read_only_half_history_preserves_heads_and_rewinds() -> anyhow::Result<()> {
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for dtype in [DataType::BFloat16, DataType::Float16] {
        let encode = |v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_bits()
            } else {
                half::bf16::from_f32(v).to_bits()
            }
        };
        let g = read_graph(dtype);
        let kernel = prepare(backend.primitive_api.clone(), &g)?;
        let symbolic = kernel
            .as_ref()
            .as_any()
            .downcast_ref::<SymbolicGraph>()
            .unwrap();
        let mut executable = None;
        // Switch to different values at the same length, then rewind.
        for (past, shift) in [
            (3, 0.),
            (15, 0.),
            (31, 0.),
            (32, 0.),
            (33, 0.),
            (1022, 0.),
            (1, 0.),
            (7, 0.),
            (7, 8.),
            (3, 0.),
        ] {
            let shapes = [
                [2, 4, 3, 4],
                [2, 2, past, 4],
                [2, 2, 1, 4],
                [2, 2, past, 6],
                [2, 2, 1, 6],
            ];
            let strides = shapes.map(|s| compute_contiguous_strides(&s).unwrap());
            let data = shapes
                .iter()
                .enumerate()
                .map(|(port, shape)| {
                    (0..shape.iter().product::<usize>())
                        .map(|i| {
                            let head = i / (shape[2] * shape[3]);
                            encode(match port {
                                3 => head as f32 + shift,
                                4 => head as f32 + 16.,
                                _ => 0.,
                            })
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let feeds = data
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    TensorView::new(
                        DevicePtr(v.as_ptr().cast()),
                        dtype,
                        &shapes[i],
                        &strides[i],
                        DeviceId::cpu(),
                    )
                })
                .collect::<Vec<_>>();
            let mut out = [0u16; 144];
            let output = TensorMut::new(
                DevicePtrMut(out.as_mut_ptr().cast()),
                dtype,
                &[2, 4, 3, 6],
                &[72, 18, 6, 1],
                DeviceId::cpu(),
            );
            kernel.execute(&feeds, &mut [output])?;
            for (i, v) in out.into_iter().enumerate() {
                let expected = (i / 36) as f32 + (16. + shift * past as f32) / (past + 1) as f32;
                assert_eq!(v, encode(expected), "{dtype:?} past {past} index {i}");
            }
            let cache = symbolic.specializations.lock().unwrap();
            let bucket = cache.bucket.as_ref().unwrap();
            let handle = bucket
                .kernel
                .execution
                .lock()
                .unwrap()
                .executable
                .handle
                .ptr();
            assert_eq!(*executable.get_or_insert(handle), handle);
        }
    }
    Ok(())
}

#[test]
fn early_publication_requires_disjoint_dense_views() {
    let mut backing = [0f32; 12];
    let ptr = backing.as_mut_ptr().cast();
    let input = TensorView::new(
        DevicePtr(ptr),
        DataType::Float32,
        &[4],
        &[1],
        DeviceId::cpu(),
    );
    let out = |offset| {
        TensorMut::new(
            DevicePtrMut(ptr),
            DataType::Float32,
            &[4],
            &[1],
            DeviceId::cpu(),
        )
        .with_byte_offset(offset)
    };
    assert!(disjoint_outputs(&[input], &[out(16), out(32)]));
    assert!(!disjoint_outputs(&[input], &[out(12)]));
    assert!(!disjoint_outputs(&[input], &[out(16), out(28)]));
    let strided = TensorView::new(
        DevicePtr(ptr),
        DataType::Float32,
        &[4],
        &[2],
        DeviceId::cpu(),
    );
    assert!(!disjoint_outputs(&[strided], &[out(16)]));
}

#[cfg(test)]
fn half_append_graph(dtype: DataType, width: Option<usize>, depth: usize) -> Graph {
    use nxrt_ir::{Attribute, Dim};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let past = Dim::Symbolic(g.intern_symbol("past"));
    let total = Dim::Symbolic(g.intern_symbol("total"));
    let width = width.map_or_else(|| Dim::Symbolic(g.intern_symbol("width")), Dim::Static);
    let [q, x, k, v, y] =
        [(); 5].map(|_| g.create_value(dtype, vec![Dim::Static(1), width, Dim::Static(2 * depth)]));
    let [pk, pv, nk, nv] = [past, past, total, total].map(|t| {
        g.create_value(
            dtype,
            vec![Dim::Static(1), Dim::Static(2), t, Dim::Static(depth)],
        )
    });
    g.set_inputs(vec![q, x, pk, pv]);
    g.set_outputs(vec![y, nk, nv]);
    g.insert_node(Node::new(NodeId(0), "Add", vec![Some(q), Some(q)], vec![k]));
    g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(q)], vec![v]));
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, nk, nv],
    );
    for name in ["q_num_heads", "kv_num_heads"] {
        node.attributes.insert(name.into(), Attribute::Int(2));
    }
    node.attributes
        .insert("is_causal".into(), Attribute::Int(1));
    // Keep the score gap constant across head widths.
    if depth != 4 {
        node.attributes
            .insert("scale".into(), Attribute::Float(2. / depth as f32));
    }
    g.insert_node(node);
    g
}

#[test]
fn half_append_checks_cache_precision_and_rank() {
    let mut g = half_append_graph(DataType::Float16, Some(3), 4);
    let id = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Attention")
        .unwrap()
        .id();
    assert!(half_attention::admits(&g, g.node(id)));
    let pk = g.inputs()[2];
    g.value_mut(pk).set_dtype(DataType::BFloat16);
    assert!(!half_attention::admits(&g, g.node(id)));
    g.value_mut(pk).set_dtype(DataType::Float16);
    g.value_mut(pk).set_shape(static_shape([1, 2, 4]));
    assert!(!half_attention::admits(&g, g.node(id)));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_half_append_causal_cache() -> anyhow::Result<()> {
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for f in [DataType::Float16, DataType::BFloat16] {
        let encode = |v| {
            if f == DataType::Float16 {
                half::f16::from_f32(v).to_bits()
            } else {
                half::bf16::from_f32(v).to_bits()
            }
        };
        for (fixed, depth) in [
            (Some(1), 4),
            (Some(3), 4),
            (Some(33), 4),
            (None, 4),
            (Some(1), 512),
        ] {
            let hidden = 2 * depth;
            let g = half_append_graph(f, fixed, depth);
            let kernel = prepare(backend.primitive_api.clone(), &g)?;
            let mut history = None;
            for (t, block) in [(0, 3), (2, 5), (7, 3), (1, 1), (4, 5), (1024, 3)] {
                let width = fixed.unwrap_or(block);
                let one = [1, width, hidden];
                let prev = [1, 2, t, depth];
                let next = [1, 2, t + width, depth];
                let stride = compute_contiguous_strides(&prev)?;
                let dst_stride = compute_contiguous_strides(&next)?;
                let row = compute_contiguous_strides(&one)?;
                let data = [
                    vec![encode(1.); hidden * width],
                    (1..=hidden * width)
                        .map(|i| encode((i % 61) as f32))
                        .collect(),
                    vec![encode(3.); t * hidden],
                    vec![encode(-1.); t * hidden],
                ];
                let feeds: Vec<_> = data
                    .iter()
                    .enumerate()
                    .map(|(i, x)| {
                        TensorView::new(
                            DevicePtr(x.as_ptr().cast()),
                            f,
                            if i < 2 { &one } else { &prev },
                            if i < 2 { &row } else { &stride },
                            DeviceId::cpu(),
                        )
                    })
                    .collect();
                let mut dst = [
                    vec![0xffffu16; hidden * width],
                    vec![0xffffu16; (t + width) * hidden],
                    vec![0xffffu16; (t + width) * hidden],
                ];
                let mut outs: Vec<_> = dst
                    .iter_mut()
                    .enumerate()
                    .map(|(i, x)| {
                        TensorMut::new(
                            DevicePtrMut(x.as_mut_ptr().cast()),
                            f,
                            if i == 0 { &one } else { &next },
                            if i == 0 { &row } else { &dst_stride },
                            DeviceId::cpu(),
                        )
                    })
                    .collect();
                kernel.execute(&feeds, &mut outs)?;
                for h in 0..2 {
                    for d in 0..depth {
                        // Scaled QK scores are 6 for past keys and 4 for new keys.
                        let mass = t as f32 * 2f32.exp();
                        let mut sum = -mass;
                        for j in 0..t + width {
                            let idx = (h * (t + width) + j) * depth + d;
                            if j < t {
                                assert_eq!(dst[1][idx], encode(3.));
                                assert_eq!(dst[2][idx], encode(-1.));
                            } else {
                                let i = (j - t) * hidden + h * depth + d;
                                let value = ((i + 1) % 61) as f32 + 1.;
                                sum += value;
                                assert_eq!(dst[1][idx], encode(2.));
                                assert_eq!(dst[2][idx], encode(value));
                                assert_eq!(
                                    dst[0][i],
                                    encode(sum / (mass + (j - t + 1) as f32)),
                                    "{f:?} t={t} width={width} i={i}"
                                );
                            }
                        }
                    }
                }
                if t > 0 && width <= 32 {
                    let symbolic = kernel
                        .as_ref()
                        .as_any()
                        .downcast_ref::<SymbolicGraph>()
                        .unwrap();
                    let cache = symbolic.specializations.lock().unwrap();
                    let bucket = cache.bucket.as_ref().unwrap();
                    if t < 1024 {
                        let mut exec = bucket.kernel.execution.lock().unwrap();
                        let address = exec.history.get_mut(&2).unwrap().host_bytes()?.as_ptr();
                        assert_eq!(*history.get_or_insert(address), address);
                        if fixed.is_none() && t == 4 {
                            assert_eq!(cache.alternates.len(), 2);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
