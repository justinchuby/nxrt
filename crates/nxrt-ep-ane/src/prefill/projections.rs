use super::*;

pub(super) enum Boundary {
    Plain,
    Residual,
    Heads(heads::Heads),
    Attention(context::Attention),
    Normalized(norm::Norm),
}

pub(super) struct Projection {
    pub(super) region_staging: Option<Arc<AtomicUsize>>,
    pub(super) layouts: output_heads::Layouts,
    pub(super) boundary: Boundary,
    pub(super) post: Option<norm::Post>,
    pub(super) region: Region,
    pub(super) shared: Arc<SharedProgram>,
    pub(super) immutable: bool,
    pub(super) counters: Arc<Counters>,
}

impl Kernel for Projection {
    fn resolve_output_shapes(
        &self,
        inputs: &[ep::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        self.layouts.resolve(inputs)
    }
    fn can_run_in_place(&self, input_index: usize) -> bool {
        !matches!(self.region.op, Operation::Multi(_))
            && matches!(self.boundary, Boundary::Plain)
            && input_index == 0
            && self.region.k == self.region.n
            && self.region.rows <= self.shared.tile
    }
    fn set_constant_inputs(&mut self, flags: &[bool]) {
        self.immutable = (0..self.shared.banks.len())
            .all(|i| flags.get(self.region.op.weight_slot(i)) == Some(&true));
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            ep::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn workspace_requirement(
        &self,
        _: &[ep::TensorMetadata<'_>],
        _: &[ep::OutputMetadata<'_>],
    ) -> Result<ep::WorkspacePreparation> {
        let req = match &self.boundary {
            Boundary::Normalized(norm) => norm.requirement()?,
            Boundary::Attention(_) if self.region.rows > self.shared.tile => {
                let tmp = norm::activation(self.region.rows, self.region.k)?;
                ep::WorkspaceRequirement {
                    capacity: ep::CapacityRange::exact(tmp.size() as u64),
                    alignment: tmp.align(),
                    ..ep::WorkspaceRequirement::NONE
                }
            }
            _ => ep::WorkspaceRequirement::NONE,
        };
        Ok(ep::WorkspacePreparation::Ready(
            self.post.as_ref().map_or(req, |p| p.include(req)),
        ))
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: ep::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let (inputs, post) = norm::split(self.post.as_ref(), inputs)?;
        let (inputs, extra) =
            context::split(inputs, matches!(self.boundary, Boundary::Attention(_)))?;
        let (inputs, gate) = heads::split_gate(
            inputs,
            matches!(self.boundary, Boundary::Heads(h) if h.gated),
        )?;
        let (inputs, skip, normalization) = match (&self.boundary, inputs, &*outputs) {
            (Boundary::Plain, _, _) => (inputs, None, None),
            (
                Boundary::Residual | Boundary::Heads(_) | Boundary::Attention(_),
                [args @ .., skip],
                [out],
            ) => (args, Some(residual::skip(skip, out)?), None),
            (Boundary::Normalized(norm), [args @ .., scale], _)
                if norm.kind != norm::Kind::Residual =>
            {
                (args, None, Some((norm, *scale)))
            }
            (Boundary::Normalized(norm), [x, _, _, _, scale], [out]) => (
                &inputs[..4],
                Some(residual::skip(x, out)?),
                Some((norm, *scale)),
            ),
            _ => {
                return Err(error(
                    "projection residual needs a skip input and one output",
                ));
            }
        };
        let (inputs, cache) = self.layouts.bind(inputs)?;
        let [x, weights @ ..] = inputs else {
            return Err(error("ANE projection requires an activation"));
        };
        let r = &self.region;
        let widths = r.output_widths();
        if outputs.len() != widths.len() || !self.immutable {
            return Err(error(format!(
                "ANE projection requires immutable banks and {} outputs",
                widths.len()
            )));
        }
        if let Operation::Multi(group) = &r.op {
            group.validate(inputs, outputs)?;
        } else if matches!(r.op, Operation::Dense) && weights.len() == 2 {
            if weights[1].shape != [r.n] || weights[1].dtype != DataType::Float32 {
                return Err(error(
                    "dense projection needs one F32 bias per output channel",
                ));
            }
        } else {
            let count = self.shared.banks.len();
            if weights.len() < count || weights[count..].iter().any(|v| !v.is_absent()) {
                return Err(error(
                    "ANE projection requires the original weight slots without biases",
                ));
            }
        }
        let Some((&depth, prefix)) = x.shape.split_last() else {
            return Err(error("projection activation requires a feature axis"));
        };
        if let Boundary::Heads(layout) = self.boundary {
            layout.validate(x.shape)?;
        }
        if depth != r.k
            || prefix.iter().try_fold(1usize, |n, d| n.checked_mul(*d)) != Some(r.rows)
            || x.dtype != DataType::Float32
        {
            return Err(error(format!(
                "expected F32 activation [{},{}], got {:?} {:?}",
                r.rows, r.k, x.dtype, x.shape
            )));
        }
        for (y, n) in outputs.iter().zip(widths) {
            if y.shape.split_last() != Some((n, prefix))
                || y.dtype != DataType::Float32
                || (!y.is_contiguous()
                    && (r.rows > self.shared.tile
                        || matches!(r.op, Operation::Multi(_) | Operation::Dense)))
            {
                return Err(error(format!(
                    "expected dense F32 projection output [{},{n}], got {:?} {:?}",
                    r.rows, y.dtype, y.shape
                )));
            }
            host::validate_host_output("ANE projection", y)?;
        }
        let shared = &self.shared;
        let pairing = shared
            .pairing
            .as_ref()
            .filter(|p| {
                r.rows == 1 && normalization.is_some() && p.active.load(Ordering::Relaxed) > 1
            })
            .map(|p| p.wait);
        let mut guard = shared.programs.lock(pairing.is_some())?;
        if guard.value.is_none() {
            guard.value = Some(shared.bind_procedures(r, &self.counters)?);
        }
        if let (Some(wait), Some((norm, scale)), Some(skip)) = (pairing, normalization, skip) {
            let y = &mut outputs[0];
            let timing = self.counters.timing.get().map(|t| &t[1]);
            shared.programs.submit(
                guard,
                wait,
                |bank, row| {
                    let start = timing.map(|_| std::time::Instant::now());
                    let p = decode_program(bank, row + 1)?;
                    let mut dst = p.input.as_f32_slice_mut().map_err(error)?;
                    norm.write_surface(
                        skip,
                        scale,
                        &mut dst[row * r.k..(row + 1) * r.k],
                        ctx.for_workspace(ctx.workspace()),
                    )?;
                    drop(dst);
                    if let (Some(t), Some(start)) = (timing, start) {
                        t.input_ns
                            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    Ok(())
                },
                |bank, width| {
                    let p = decode_program(bank, width)?;
                    let start = timing.map(|_| std::time::Instant::now());
                    p.run().map_err(|e| {
                        error(format!(
                            "SwiGLU decode width {width}: {e}. Retry without pairing"
                        ))
                    })?;
                    if let (Some(t), Some(start)) = (timing, start) {
                        t.run_ns
                            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        t.calls.fetch_add(1, Ordering::Relaxed);
                    }
                    self.counters.calls.fetch_add(1, Ordering::Relaxed);
                    if width == 2 {
                        self.counters.paired.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(())
                },
                |bank, row| {
                    let start = timing.map(|_| std::time::Instant::now());
                    let result = decode_program(bank, row + 1)?.outputs[0]
                        .as_f32_slice()
                        .map_err(error)?;
                    norm::publish(
                        post,
                        y,
                        skip,
                        Some((0, &result[row * r.n..(row + 1) * r.n])),
                        ctx.for_workspace(ctx.workspace()),
                    )?;
                    drop(result);
                    if let (Some(t), Some(start)) = (timing, start) {
                        t.output_ns
                            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    Ok(())
                },
            )?;
            self.counters.rows.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let staged_attention = if let Boundary::Attention(a) = &self.boundary
            && r.rows > shared.tile
        {
            let [dst] = ep::WorkspaceLayout::new([norm::activation(r.rows, r.k)?])?
                .bind(ctx.workspace())?;
            a.run(x, extra, dst.ptr())?;
            // SAFETY: the prepared workspace is disjoint from the projection
            // operands and attention initialized all rows. This boundary has
            // no output normalization or other consumer of the workspace.
            Some(unsafe { std::slice::from_raw_parts(dst.ptr().0.cast::<f32>(), r.rows * r.k) })
        } else {
            None
        };
        let _surfaces = shared.lock_surfaces()?;
        let programs = guard
            .value
            .as_ref()
            .ok_or_else(|| error("missing compiled ANE program"))?;
        // The extra two-row view is reserved for paired decode only.
        let programs = &programs[..programs.len() - usize::from(shared.pairing.is_some())];
        let timing = self
            .counters
            .timing
            .get()
            .map(|t| &t[usize::from(r.rows == 1)]);
        let mut start = 0;
        let (counts, narrow_first) =
            if matches!(programs.first().map(|p| &p.path), Some(Path::Pipeline(_))) {
                let plan = pipeline::schedule(r, shared.tile);
                (plan.counts, plan.narrow_first)
            } else if let Some(shapes) = shared.exact_prefill {
                (shapes.schedule(r.rows).0, false)
            } else {
                (tiles::schedule(r.rows, shared.tile, shared.decode).0, false)
            };
        // Keep bindings widest-first for surface sharing. Only the order
        // of launches changes. The last launch owns any padded suffix.
        let mut groups = programs.iter().zip(counts);
        let mut schedule = std::iter::from_fn(|| {
            if narrow_first {
                groups.next_back()
            } else {
                groups.next()
            }
        })
        .flat_map(|(p, n)| std::iter::repeat_n(p, n))
        .enumerate()
        .peekable();
        while let Some((index, p)) = schedule.next() {
            let count = (r.rows - start).min(p.procedure.width);
            let values = count * r.k;
            let input_begin = timing.map(|_| std::time::Instant::now());
            let direct_bytes = if let Boundary::Attention(a) = &self.boundary
                && count == r.rows
                && count == p.procedure.width
            {
                a.direct(x, extra, &p.input)?
            } else {
                None
            };
            let stage = |p: &Program, start: usize| -> Result<()> {
                let count = (r.rows - start).min(p.procedure.width);
                let values = count * r.k;
                let src = match staged_attention {
                    Some(src) => src,
                    None => host::contiguous_f32_slice(x)?,
                };
                let mut dst = p.input.as_f32_slice_mut().map_err(error)?;
                if let Boundary::Attention(a) = &self.boundary
                    && staged_attention.is_none()
                {
                    a.run(
                        x,
                        extra,
                        ep::DevicePtrMut(dst[..values].as_mut_ptr().cast()),
                    )?;
                } else if let Boundary::Heads(layout) = self.boundary {
                    if let Some(gate) = gate {
                        layout.write_gated(
                            src,
                            gate,
                            start,
                            &mut dst[..values],
                            std::convert::identity,
                        )?;
                    } else {
                        layout.write(src, start, &mut dst[..values])?;
                    }
                } else if let Some((norm, scale)) = normalization {
                    let src = &src[start * r.k..start * r.k + values];
                    let dest = dst
                        .get_mut(..values)
                        .ok_or_else(|| error("ANE input surface shorter than its RMS tile"))?;
                    norm.write_surface(src, scale, dest, ctx.for_workspace(ctx.workspace()))?;
                } else {
                    dst[..values].copy_from_slice(&src[start * r.k..start * r.k + values]);
                }
                // A larger procedure may have written the same surface.
                dst[values..].fill(0.);
                Ok(())
            };
            let run_begin = if let Path::Pipeline(pipe) = &p.path {
                // Staging of the next tile overlaps the preceding down
                // projection and is included in the pipeline wall time.
                pipe.step(
                    (index, p),
                    schedule.peek().map(|&(_, next)| next),
                    stage,
                    start,
                    &self.counters,
                )?;
                input_begin
            } else {
                if direct_bytes.is_some() {
                    self.counters.calls.fetch_add(1, Ordering::Relaxed);
                    self.counters
                        .attention_calls
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    stage(p, start)?;
                }
                let begin = timing.map(|_| std::time::Instant::now());
                p.run().map_err(|e| {
                    error(format!(
                        "ANE projection rows {start}..{}: {e}",
                        start + count
                    ))
                })?;
                begin
            };
            let paired = match p.path {
                Path::Outputs(..) => Some(&self.counters.parallel_projection_pairs),
                Path::Contraction(..) => Some(&self.counters.contraction_pairs),
                _ => None,
            };
            if let Some(counter) = paired {
                counter.fetch_add(1, Ordering::Relaxed);
                self.counters.calls.fetch_add(1, Ordering::Relaxed);
            }
            let output_begin = timing.map(|_| std::time::Instant::now());
            let mut staged_output = 0;
            for (i, ((y, &n), surface)) in
                outputs.iter_mut().zip(widths).zip(&p.outputs).enumerate()
            {
                // Contraction slices are two physical outputs for one logical
                // tile. Never read or round the padded rows.
                let read;
                let mut reduced;
                let result: &[f32] = if matches!(p.path, Path::Contraction(..)) {
                    let right = p.outputs[1].as_f32_slice().map_err(error)?;
                    let len = count * n;
                    let mismatch = || {
                        error(format!(
                            "ANE contraction needs {len} values per partial. Recompile both branches for {count} rows of width {n}"
                        ))
                    };
                    if right.len() < len {
                        return Err(mismatch());
                    }
                    if post.is_none() && y.is_contiguous() {
                        let left = surface.as_f32_slice().map_err(error)?;
                        if left.len() != right.len() {
                            return Err(mismatch());
                        }
                        residual::contract(y, start * n, &left[..len], &right[..len], skip)?;
                        continue;
                    }
                    // Post RMS needs the full reduced input. Keep the first
                    // surface locked through normalization or strided scatter.
                    reduced = surface.as_f32_slice_mut().map_err(error)?;
                    if reduced.len() != right.len() {
                        return Err(mismatch());
                    }
                    residual::reduce_in_place(&mut reduced[..len], &right[..len])?;
                    &reduced
                } else {
                    read = surface.as_f32_slice().map_err(error)?;
                    &read
                };
                let split_columns = widths.len() == 1 && matches!(p.path, Path::Outputs(..));
                let valid = &result[..count * if split_columns { n / 2 } else { n }];
                if let Some(Some(layout)) = self.layouts.banks.get(i) {
                    let bias = multi::bias(inputs, i)
                        .map(host::contiguous_f32_slice)
                        .transpose()?;
                    layout.publish(y, start, valid, bias, cache)?;
                    if bias.is_none() && layout.mode.is_none() {
                        staged_output += valid.len();
                    }
                    continue;
                }
                if matches!(r.op, Operation::Multi(_) | Operation::Dense)
                    && let Some(bias) = multi::bias(inputs, i)
                {
                    if split_columns {
                        let second = p.outputs[1].as_f32_slice().map_err(error)?;
                        multi::publish_parts(y, start * n, &[valid, &second[..valid.len()]], bias)?;
                    } else {
                        multi::publish_parts(y, start * n, &[valid], bias)?;
                    }
                    continue;
                }
                if split_columns && matches!(r.op, Operation::Dense) {
                    let second = p.outputs[1].as_f32_slice().map_err(error)?;
                    multi::publish_columns(
                        y,
                        start * n,
                        n,
                        &[valid, &second[..valid.len()]],
                        None,
                    )?;
                    staged_output += 2 * valid.len();
                    continue;
                }
                if let Some(skip) = skip {
                    norm::publish(
                        post,
                        y,
                        skip,
                        Some((start * n, valid)),
                        ctx.for_workspace(ctx.workspace()),
                    )?;
                    continue;
                }
                staged_output += valid.len();
                if count == r.rows {
                    host::write_dense_f32(y, valid)?;
                } else {
                    let shape = [valid.len()];
                    let offset = y
                        .byte_offset
                        .checked_add(start * n * 4)
                        .ok_or_else(|| error("tiled ANE output offset overflow"))?;
                    let mut view = TensorMut::new(y.data, y.dtype, &shape, &[1], y.device)
                        .with_byte_offset(offset);
                    host::write_dense_f32(&mut view, valid)?;
                }
            }
            if let (Some(t), Some(a), Some(b), Some(c)) =
                (timing, input_begin, run_begin, output_begin)
            {
                let output_ns = c.elapsed().as_nanos() as u64;
                t.input_ns
                    .fetch_add((b - a).as_nanos() as u64, Ordering::Relaxed);
                t.run_ns
                    .fetch_add((c - b).as_nanos() as u64, Ordering::Relaxed);
                t.output_ns.fetch_add(output_ns, Ordering::Relaxed);
                t.calls.fetch_add(1, Ordering::Relaxed);
            }
            let direct = gate.is_some()
                || normalization.is_some()
                || (matches!(self.boundary, Boundary::Attention(_)) && staged_attention.is_none());
            let staged_input =
                direct_bytes.map_or(if direct { 0 } else { values }, |bytes| bytes / 4);
            if staged_input + staged_output > 0 {
                let bytes = (staged_input + staged_output) * 4;
                self.counters
                    .staged_bytes
                    .fetch_add(bytes, Ordering::Relaxed);
                if let Some(region) = &self.region_staging {
                    region.fetch_add(bytes, Ordering::Relaxed);
                }
            }
            if p.procedure.width > count {
                self.counters
                    .padding_rows
                    .fetch_add(p.procedure.width - count, Ordering::Relaxed);
            }
            self.counters.calls.fetch_add(1, Ordering::Relaxed);
            start += count;
        }
        if start != r.rows {
            return Err(error(format!(
                "ANE procedures covered {start} of {} projection rows. Rebuild the program bank for this tile cap",
                r.rows
            )));
        }
        self.counters.rows.fetch_add(r.rows, Ordering::Relaxed);
        Ok(())
    }
}
