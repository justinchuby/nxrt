//! Capacity-bucketed execution of append-only attention boundaries.
use super::*;
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{DeviceId, compute_contiguous_strides, static_shape};

struct HistoryCopy {
    src: *const u8,
    dst: *mut u8,
    rows: usize,
    bytes: usize,
    src_stride: usize,
    dst_stride: usize,
    tail: Option<*const u8>,
}

impl HistoryCopy {
    // SAFETY: each source row and optional delta must be readable and
    // disjoint from its exclusively writable destination.
    unsafe fn run(&self) {
        for i in 0..self.rows {
            // SAFETY: the caller checked both row layouts and the delta extent.
            unsafe {
                let dst = self.dst.add(i * self.dst_stride);
                std::ptr::copy_nonoverlapping(self.src.add(i * self.src_stride), dst, self.bytes);
                if let Some(tail) = self.tail {
                    let n = self.dst_stride - self.bytes;
                    std::ptr::copy_nonoverlapping(tail.add(i * n), dst.add(self.bytes), n);
                }
            }
        }
    }
}

// The overlap check is quadratic, so keep very wide graphs on the ordered
// path. Below 4 MiB of history the scheduling cost can dominate a copy.
#[cfg(any(target_vendor = "apple", test))]
fn independent_transfers(copies: &[HistoryCopy]) -> bool {
    const MIN_PARALLEL_BYTES: u64 = 4 << 20;
    const MAX_CHECKED_PORTS: usize = 128;
    (2..=MAX_CHECKED_PORTS).contains(&copies.len())
        && copies
            .iter()
            .map(|r| (r.bytes * r.rows) as u64)
            .sum::<u64>()
            >= MIN_PARALLEL_BYTES
        && copies.iter().enumerate().all(|(i, job)| {
            copies[..i].iter().all(|prev| {
                let (a, b) = (prev.dst.addr(), job.dst.addr());
                a + prev.rows * prev.dst_stride <= b || b + job.rows * job.dst_stride <= a
            })
        })
}

// SAFETY: source and destination rows and optional tails must have their
// declared extents and stay live until return. All reads must be disjoint
// from all writes. Overlapping destinations preserve submission order.
unsafe fn copy_history(copies: &mut [HistoryCopy]) {
    #[cfg(target_vendor = "apple")]
    if independent_transfers(copies) {
        use std::ffi::c_void;
        unsafe extern "C-unwind" fn copy(ctx: *mut c_void, index: usize) {
            // SAFETY: dispatch_apply_f invokes every in-bounds index once.
            let job = unsafe { &*ctx.cast::<HistoryCopy>().add(index) };
            // SAFETY: the caller guarantees live regions and we checked
            // that no two workers write to the same bytes.
            unsafe { job.run() };
        }
        // SAFETY: synchronous dispatch joins all copies before returning.
        // Only the descriptors and disjoint host ranges cross threads.
        unsafe {
            dispatch2::DispatchQueue::apply_f(copies.len(), None, copies.as_mut_ptr().cast(), copy)
        };
        return;
    }
    for job in copies {
        // SAFETY: guaranteed by the caller.
        unsafe { job.run() };
    }
}

struct Port {
    input: usize,
    output: usize,
    rows: usize,
    depth: usize,
    dst: Vec<f32>,
    input_stride: Vec<i64>,
    output_stride: Vec<i64>,
}
pub(super) struct Bucket {
    ports: Vec<Port>,
    cap: usize,
    mask: Vec<i64>,
    populated: usize,

    pub(super) kernel: GraphKernel,
}

// Reserve the final position for the new token. Resolve the same physical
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

impl Bucket {
    pub(super) fn build(
        parent: &SymbolicGraph,
        graph: &Graph,
        past: usize,
        cache: &Specializations,
    ) -> Result<Option<Self>> {
        if !parent.host_alias_pairs.is_empty() {
            return Ok(None);
        }
        let Some(cap) = history_capacity(past) else {
            return Ok(None);
        };
        let mut g = graph.clone();
        let mask = g.create_value(DataType::Bool, static_shape([1, cap + 1]));
        let mut ports = vec![];
        let mut range = None;
        let mut result_ids = g.outputs().to_vec();
        for (id, node) in graph.nodes().iter() {
            if node.op_type != "Attention" || !node.is_default_domain() {
                continue;
            }
            if node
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
                if t != past || logical_shape(graph, y)? != [b, h, t + 1, d] || shape.contains(&0) {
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
                        || logical_shape(graph, pos)? != [1]
                        || graph.value(pos).dtype() != DataType::Int64
                        || range.replace(pos).is_some()
                    {
                        return Ok(None);
                    }
                }
                let xs = [b, h, cap, d];
                // Only publish the new token from the device. In a single-token
                // decode both BSH and BHSD have the same contiguous storage.
                let Some(delta) = node.inputs()[o] else {
                    return Ok(None);
                };
                let ys = logical_shape(graph, delta)?;
                if (ys != [b, h, 1, d] && ys != [b, 1, h * d])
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
                    .and_then(|n| n.checked_mul(cap + 1))
                    .filter(|&n| n <= 32 * 1024 * 1024)
                else {
                    return Ok(None);
                };
                ports.push(Port {
                    input,
                    output,
                    rows: b * h,
                    depth: d,
                    dst: vec![0.; b * h * d],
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
        let indices = g.create_value(DataType::Int64, static_shape([1, cap + 1]));
        let pos = g.create_value(DataType::Int64, static_shape([1]));
        ins.extend([indices, pos]);
        g.insert_node(Node::new(
            NodeId(0),
            "Less",
            vec![Some(indices), Some(pos)],
            vec![mask],
        ));
        if let Some(old) = range {
            g.replace_all_uses(old, pos);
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
                "drift-graph-append past={past} capacity={cap} ports={}",
                ports.len()
            );
        }
        Ok(Some(Self {
            ports,
            cap,
            mask: (0..cap as i64).chain([0]).collect(),
            populated: 0,

            kernel,
        }))
    }
    pub(super) fn matches(&self, inputs: &[TensorMetadata<'_>]) -> Option<usize> {
        let past = *inputs.get(self.ports[0].input)?.shape.get(2)?;
        if history_capacity(past)? != self.cap || inputs.len() + 2 != self.kernel.input_shapes.len()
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
            out[p.output][2] = past + 1;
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
            copies.push(HistoryCopy {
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
        unsafe { copy_history(&mut copies) };
        copies.clear();
        self.populated = past;

        let pos = [past as i64];
        let mask_shape = [1, self.cap + 1];
        let stride = [self.cap as i64 + 1, 1];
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
        let run_start = graph_timer();
        self.kernel.execute(&feeds, &mut outs)?;
        let publish_start = graph_timer();
        for p in &self.ports {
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
            copies.push(HistoryCopy {
                src: storage.as_ptr(),
                dst: y,
                rows: p.rows,
                bytes: past * p.depth * 4,
                src_stride: self.cap * p.depth * 4,
                dst_stride: (past + 1) * p.depth * 4,
                tail: Some(p.dst.as_ptr().cast()),
            });
        }
        // SAFETY: the validated outputs do not alias the private history.
        unsafe { copy_history(&mut copies) };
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
fn history_transfers_preserve_padding_and_append_per_head() {
    for width in [8, 1024 * 1024] {
        let stride = width + 12;
        let input: Vec<_> = (0..4 * width).map(|i| (i % 251) as u8).collect();
        let mut padded = vec![0xff; 4 * stride];
        let mut output = vec![0; 4 * (width + 4)];
        let tail = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let mut copies = Vec::new();
        for (src, dst) in input
            .chunks_exact(2 * width)
            .zip(padded.chunks_exact_mut(2 * stride))
        {
            copies.push(HistoryCopy {
                src: src.as_ptr(),
                dst: dst.as_mut_ptr(),
                rows: 2,
                bytes: width,
                src_stride: width,
                dst_stride: stride,
                tail: None,
            });
        }
        assert_eq!(independent_transfers(&copies), width == 1024 * 1024);
        // SAFETY: each pair of rows has its own chunk of padded storage.
        unsafe { copy_history(&mut copies) };
        copies.clear();
        for ((src, dst), delta) in padded
            .chunks_exact(2 * stride)
            .zip(output.chunks_exact_mut(2 * (width + 4)))
            .zip(tail.chunks_exact(8))
        {
            copies.push(HistoryCopy {
                src: src.as_ptr(),
                dst: dst.as_mut_ptr(),
                rows: 2,
                bytes: width,
                src_stride: stride,
                dst_stride: width + 4,
                tail: Some(delta.as_ptr()),
            });
        }
        assert_eq!(independent_transfers(&copies), width == 1024 * 1024);
        // SAFETY: four readable rows, each with a separate four-byte delta.
        unsafe { copy_history(&mut copies) };
        // A second transfer beginning inside the first transfer's final
        // delta must also be treated as an alias.
        copies[1].dst = copies[0].dst.wrapping_add(2 * (width + 4) - 1);
        assert!(!independent_transfers(&copies));
        for i in 0..4 {
            let row = &output[i * (width + 4)..(i + 1) * (width + 4)];
            assert_eq!(&row[..width], &input[i * width..(i + 1) * width]);
            assert_eq!(&row[width..], &tail[i * 4..(i + 1) * 4]);
            assert_eq!(&padded[i * stride + width..(i + 1) * stride], &[0xff; 12]);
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
    use nxrt_ir::{Attribute, Dim};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let f = DataType::Float32;
    let past = Dim::Symbolic(g.intern_symbol("past"));
    let total = Dim::Symbolic(g.intern_symbol("total"));
    let [q, x, k, v, out] = [(); 5].map(|_| g.create_value(f, static_shape([1, 1, 8])));
    let [pk, pv, nk, nv] = [past, past, total, total]
        .map(|d| g.create_value(f, vec![Dim::Static(1), Dim::Static(2), d, Dim::Static(4)]));
    g.set_inputs(vec![q, x, pk, pv]);
    g.set_initializer(
        x,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                f,
                vec![1, 1, 8],
                (1..=8).flat_map(|i| (i as f32).to_le_bytes()).collect(),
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
    ]
    .into_iter()
    .enumerate()
    {
        let one = [1, 1, 8];
        let prev = [1, 2, t, 4];
        let next = [1, 2, t + 1, 4];
        let stride = compute_contiguous_strides(&prev)?;
        let dst_stride = compute_contiguous_strides(&next)?;
        let row = [8, 8, 1];
        // A rewind may also switch to a different prefix of the same length.
        let history = if step % 2 == 0 { 1.0 } else { -1.0 };
        let data = [
            vec![0f32; 8],
            (1..=8).map(|i| i as f32).collect(),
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
            vec![f32::NAN; 8],
            vec![f32::NAN; (t + 1) * 8],
            vec![f32::NAN; (t + 1) * 8],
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
            for (row, after) in output.chunks_exact((t + 1) * 4).enumerate() {
                assert_eq!(&after[..t * 4], &source[row * t * 4..(row + 1) * t * 4]);
            }
        }
        for i in 0..8 {
            let a = (i + 1) as f32;
            assert!(
                (dst[0][i] - (history * t as f32 + 2. * a) / (t + 1) as f32).abs() < 1e-4,
                "{t} {i} {:?}",
                dst[0]
            );
            let idx = (i / 4 * (t + 1) + t) * 4 + i % 4;
            assert_eq!(dst[1][idx], a);
            assert_eq!(dst[2][idx], 2. * a);
        }
    }
    Ok(())
}
