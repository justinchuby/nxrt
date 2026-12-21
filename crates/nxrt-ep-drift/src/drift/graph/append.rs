//! Capacity-bucketed execution of append-only attention boundaries.
use super::*;
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{DeviceId, compute_contiguous_strides, static_shape};

use super::transfer::{HostCopy, Tail, copy_host};

struct Port {
    input: usize,
    output: usize,
    rows: usize,
    depth: usize,
    dst: Vec<f32>,
    packed_heads: Option<usize>,
    input_stride: Vec<i64>,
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
                if graph.outputs().contains(&x)
                    || !g.uses(y).is_empty()
                    || g.value(x).dtype() != DataType::Float32
                    || g.value(y).dtype() != DataType::Float32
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
                    || logical_shape(graph, y)? != [b, h, t + width, d]
                    || shape.contains(&0)
                {
                    return Ok(None);
                }
                for (user, slot) in graph.uses(x) {
                    if user == id && slot as usize == i {
                        continue;
                    }
                    let s = graph.node(user);
                    if !s.is_default_domain()
                        || s.op_type != "Shape"
                        || s.attr("start").and_then(|a| a.as_int()) != Some(2)
                        || s.attr("end").and_then(|a| a.as_int()) != Some(3)
                    {
                        return Ok(None);
                    }
                    let Some(v) = s.outputs()[0] else {
                        return Ok(None);
                    };
                    let [(sq, 0)] = graph.uses(v)[..] else {
                        return Ok(None);
                    };
                    let squeeze = graph.node(sq);
                    if squeeze.op_type != "Squeeze" || !squeeze.is_default_domain() {
                        return Ok(None);
                    }
                    let Some(p) = squeeze.outputs()[0] else {
                        return Ok(None);
                    };
                    let uses = graph.uses(p);
                    if uses.len() != 2
                        || graph.outputs().contains(&p)
                        || graph.outputs().contains(&v)
                    {
                        return Ok(None);
                    }
                    let Some(&(r, 0)) =
                        uses.iter().find(|(n, _)| graph.node(*n).op_type == "Range")
                    else {
                        return Ok(None);
                    };
                    let Some(&(a, _)) = uses.iter().find(|(n, _)| graph.node(*n).op_type == "Add")
                    else {
                        return Ok(None);
                    };
                    let add = graph.node(a);
                    let rng = graph.node(r);
                    let Some(end) = add.outputs()[0] else {
                        return Ok(None);
                    };
                    let Some(pos) = rng.outputs()[0] else {
                        return Ok(None);
                    };
                    if !rng.is_default_domain()
                        || !add.is_default_domain()
                        || graph.uses(end).as_slice() != [(r, 1)]
                        || graph.outputs().contains(&end)
                        || graph.outputs().contains(&pos)
                        || logical_shape(graph, pos)? != [width]
                        || (width > 1
                            && constant_i64_tensor(graph, rng, 2, 0).ok().as_deref() != Some(&[1]))
                        || graph.value(pos).dtype() != DataType::Int64
                        || range.replace(pos).is_some()
                    {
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
                    || graph.value(delta).dtype() != DataType::Float32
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
                    output,
                    rows: b * h,
                    depth: d,
                    dst: vec![0.; b * h * width * d],
                    packed_heads: (ys.len() == 3 && width > 1 && h > 1).then_some(h),
                    input_stride: compute_contiguous_strides(&xs)
                        .map_err(|e| invalid(e.to_string()))?,
                    output_stride: compute_contiguous_strides(&ys)
                        .map_err(|e| invalid(e.to_string()))?,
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
            let replacement = if width == 1 {
                pos
            } else {
                positions.resize(width, 0);
                let ids = g.create_value(DataType::Int64, static_shape([width]));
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
    pub(super) fn retained_bytes(&self) -> usize {
        self.ports
            .iter()
            .fold(self.kernel.repack_bytes, |sum, port| {
                // Build checked this extent including the appended block.
                sum.saturating_add(port.rows * (self.cap + self.width) * port.depth * 4)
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
            out[p.output] = self.kernel.input_shapes[p.input].1.clone();
            out[p.output][2] = past + self.width;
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
        self.populated = self.cap;
        for p in &mut self.ports {
            let x = &inputs[p.input];
            let y = &outputs[p.output];
            x.validate()?;
            y.validate()?;
            let shape = &shapes[p.output];
            if x.dtype != DataType::Float32
                || x.is_absent()
                || x.shape != [shape[0], shape[1], past, p.depth]
                || !x.is_contiguous()
                || !x.device.is_host_accessible()
                || !y.is_contiguous()
                || !y.device.is_host_accessible()
                || y.shape != shapes[p.output]
                || y.dtype != DataType::Float32
                || y.is_absent()
            {
                return Err(invalid(
                    "Drift KV requires dense host FP32 past and present tensors",
                ));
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
                        .allocate(p.rows * self.cap * p.depth * 4, true)?;
                    buffer.host_bytes()?.fill(0);
                    v.insert(buffer)
                }
            };
            let storage = buffer.host_bytes()?;
            for row in 0..p.rows {
                // Never let a masked value from a longer request poison a new
                // reduction with NaN, even when it has a zero attention score.
                if past < populated {
                    storage[(row * self.cap + past) * p.depth * 4
                        ..(row * self.cap + populated) * p.depth * 4]
                        .fill(0);
                }
            }
            let dst = storage.as_mut_ptr();
            copies.push(HostCopy {
                src: x.data_ptr(),
                dst,
                rows: p.rows,
                bytes: past * p.depth * 4,
                src_stride: past * p.depth * 4,
                dst_stride: self.cap * p.depth * 4,
                tail: None,
            });
            feeds[p.input] = TensorView::new(
                DevicePtr(dst.cast()),
                DataType::Float32,
                &self.kernel.input_shapes[p.input].1,
                &p.input_stride,
                host,
            );
            outs[p.output] = TensorMut::new(
                DevicePtrMut(p.dst.as_mut_ptr().cast()),
                DataType::Float32,
                &self.kernel.output_shapes[p.output].1,
                &p.output_stride,
                host,
            );
        }
        // SAFETY: validated contiguous inputs and private padded history.
        // Each input has one port and each history allocation stays live.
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
        let position_shape = [self.width];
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
            let data = p.dst.as_ptr().cast();
            let delta = match p.packed_heads {
                Some(heads) => Tail::Packed {
                    data,
                    heads,
                    tokens: self.width,
                },
                None => Tail::Contiguous(data),
            };
            let y = outputs[p.output].data_ptr_mut::<u8>();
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
                bytes: past * p.depth * 4,
                src_stride: self.cap * p.depth * 4,
                dst_stride: (past + self.width) * p.depth * 4,
                tail: Some(delta),
            });
        }
        // SAFETY: the validated outputs do not alias the private history.
        unsafe { copy_host(&mut copies) };
        if let (Some(stage), Some(run), Some(publish)) = (stage_start, run_start, publish_start) {
            let history_bytes = self
                .ports
                .iter()
                .map(|p| p.rows * past * p.depth * 4)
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
    for width in [1, 3] {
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
        let data = [
            vec![0f32; 8 * width],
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
                .alternate
                .as_ref()
                .filter(|b| b.cap == expected_cap)
                .map(|b| {
                    let exec = b.kernel.execution.lock().unwrap();
                    assert!(exec.inputs.iter().all(Option::is_none));
                    assert!(exec.mappings.is_empty());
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
        for token in 0..width {
            for i in 0..8 {
                let a = (token * 8 + i + 1) as f32;
                let sum = (0..=token)
                    .map(|j| 2. * (j * 8 + i + 1) as f32)
                    .sum::<f32>();
                let expected = (history * t as f32 + sum) / (t + token + 1) as f32;
                let actual = dst[0][token * 8 + i];
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "past={t} token={token} i={i} {actual} vs {expected}"
                );
                let idx = (i / 4 * (t + width) + t + token) * 4 + i % 4;
                assert_eq!(dst[1][idx], a);
                assert_eq!(dst[2][idx], 2. * a);
            }
        }
    }
    assert_eq!(alternate_hits, 3);
    // Simulate a large pack without allocating it. The active bucket's
    // retained history would push this over the shared inactive budget.
    let mut cache = symbolic.specializations.lock().unwrap();
    cache.bucket.as_mut().unwrap().kernel.repack_bytes = MAX_INACTIVE_PROFILE_BYTES;
    let next = cache.alternate.take().unwrap();
    cache.activate_bucket(next)?;
    assert!(cache.alternate.is_none());
    Ok(())
}
