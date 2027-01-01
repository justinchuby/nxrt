use super::*;

pub(in super::super) fn profile_suffix_to_keep(
    reserved: usize,
    limit: usize,
    newest_first: impl Iterator<Item = usize>,
) -> Option<usize> {
    let mut remaining = MAX_INACTIVE_PROFILE_BYTES.checked_sub(reserved)?;
    Some(
        newest_first
            .take(limit)
            .map_while(|bytes| {
                remaining = remaining.checked_sub(bytes)?;
                Some(())
            })
            .count(),
    )
}

#[derive(Default)]
pub(in super::super) struct Specializations {
    pub(in super::super) bucket: Option<append::Bucket>,
    pub(in super::super) alternates: Vec<append::Bucket>,
    pub(in super::super) current: Option<Specialization>,
    pub(in super::super) prefill: Vec<Specialization>,
    pub(in super::super) decode: Vec<Specialization>,
    pub(super) pending: Option<ResolvedGeometry>,
}

pub(super) struct ResolvedGeometry {
    pub(super) inputs: Vec<Vec<usize>>,
    pub(super) outputs: Vec<Vec<usize>>,
    pub(super) graph: Graph,
}

pub(super) fn same_geometry<'a>(
    saved: &[Vec<usize>],
    shapes: impl Iterator<Item = &'a [usize]>,
) -> bool {
    saved.iter().map(Vec::as_slice).eq(shapes)
}

pub(in super::super) struct Specialization {
    pub(in super::super) inputs: Vec<Vec<usize>>,
    pub(in super::super) aliased_outputs: Vec<bool>,
    // A populated value certifies a single-query attention or recurrent
    // geometry and records the maximum growing past length, if any.
    pub(in super::super) decode_past: Option<usize>,
    pub(in super::super) kernel: GraphKernel,
}

impl Specialization {
    pub(super) fn matches<'a>(
        &self,
        shapes: impl Iterator<Item = &'a [usize]>,
        aliased_outputs: &[bool],
    ) -> bool {
        self.aliased_outputs == aliased_outputs && same_geometry(&self.inputs, shapes)
    }
}

impl Specializations {
    pub(in super::super) fn device(&self, api: &Api) -> Result<Device> {
        let kernel = self
            .current
            .as_ref()
            .map(|c| &c.kernel)
            .or_else(|| self.bucket.as_ref().map(|b| &b.kernel));
        let Some(kernel) = kernel else {
            return Device::open_device(api.clone(), 0);
        };
        Ok(kernel
            .execution
            .lock()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?
            .device
            .clone())
    }

    // Prefer the newest append profiles within the budget left by prefill.
    // A short final block may visit several widths before the next request.
    pub(super) fn trim_alternates(&mut self) {
        let reserved = self
            .prefill
            .iter()
            .fold(0usize, |used, p| used.saturating_add(p.kernel.repack_bytes));
        let keep = profile_suffix_to_keep(
            reserved,
            MAX_CACHED_DECODE_SHAPES - 1,
            self.alternates
                .iter()
                .rev()
                .map(append::Bucket::retained_bytes),
        )
        .unwrap_or(0);
        self.alternates.drain(..self.alternates.len() - keep);
    }

    pub(in super::super) fn activate_bucket(&mut self, mut next: append::Bucket) -> Result<()> {
        if let Some(previous) = &mut self.bucket {
            next.kernel.take_resident_constants(&mut previous.kernel)?;
            previous.kernel.release_staging()?;
            next.take_history(previous)?;
        }
        if let Some(old) = self.bucket.replace(next) {
            self.alternates.push(old);
            self.trim_alternates();
        }
        Ok(())
    }

    // Only the active profile keeps staging. A bucket can remain compiled
    // while a prefill uses its weights, and reclaim them on the next token.
    pub(super) fn run_bucket(
        &mut self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        past: usize,
    ) -> Result<()> {
        if let Some(mut current) = self.current.take() {
            self.bucket
                .as_mut()
                .expect("selected append bucket")
                .kernel
                .take_resident_constants(&mut current.kernel)?;
            self.park(current)?;
        }
        self.bucket
            .as_mut()
            .expect("selected append bucket")
            .run(inputs, outputs, past)
    }

    pub(super) fn take(
        &mut self,
        inputs: &[TensorView<'_>],
        aliased_outputs: &[bool],
    ) -> Option<Specialization> {
        let matches = |profile: &Specialization| {
            profile.matches(inputs.iter().map(|input| input.shape), aliased_outputs)
        };
        if let Some(index) = self.prefill.iter().position(matches) {
            return Some(self.prefill.remove(index));
        }
        let index = self.decode.iter().position(matches)?;
        Some(self.decode.swap_remove(index))
    }

    pub(super) fn park(&mut self, mut profile: Specialization) -> Result<()> {
        profile.kernel.release_staging()?;
        self.retain(profile);
        Ok(())
    }

    pub(super) fn retain(&mut self, profile: Specialization) {
        let Some(past) = profile.decode_past else {
            let Some(keep) = profile_suffix_to_keep(
                profile.kernel.repack_bytes,
                MAX_CACHED_PREFILL_SHAPES - 1,
                self.prefill.iter().rev().map(|p| p.kernel.repack_bytes),
            ) else {
                return;
            };
            self.prefill.drain(..self.prefill.len() - keep);
            self.prefill.push(profile);
            self.trim_alternates();
            return;
        };
        if self.decode.len() < MAX_CACHED_DECODE_SHAPES {
            self.decode.push(profile);
        } else if let Some((index, largest)) = self
            .decode
            .iter()
            .enumerate()
            .max_by_key(|(_, entry)| entry.decode_past)
            && largest.decode_past.is_some_and(|length| length > past)
        {
            self.decode[index] = profile;
        }
    }
}

pub(in super::super) fn single_query_past(graph: &Graph) -> Option<usize> {
    let mut greatest = None;
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        let attention = crate::attention::AttentionSpec::parse(node, opset).is_some();
        let recurrent = crate::linear_attention::matches(node, opset);
        if !attention && !recurrent {
            continue;
        }
        let q = logical_shape(graph, node.inputs().first().copied().flatten()?).ok()?;
        if recurrent {
            if !matches!(q.as_slice(), [_, 1, _]) {
                return None;
            }
            // Recurrent state has no growing token axis. It can still
            // identify decode when sparse attention is expressed as primitives.
            greatest.get_or_insert(0);
            continue;
        }
        if !matches!(q.as_slice(), [_, 1, _] | [_, _, 1, _]) {
            return None;
        }
        let past = if let Some(id) = node.inputs().get(4).copied().flatten() {
            *logical_shape(graph, id).ok()?.get(2)?
        } else {
            0
        };
        greatest = Some(greatest.unwrap_or(0).max(past));
    }
    greatest
}

impl SymbolicGraph {
    pub(super) fn bindings(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<HashMap<nxrt_ir::SymbolId, usize>> {
        use nxrt_ir::Dim;

        if inputs.len() != self.graph.inputs().len() {
            return Err(invalid(
                "whole graph concrete input count differs from its declaration",
            ));
        }
        let mut bindings = HashMap::new();
        for (slot, (&id, actual)) in self.graph.inputs().iter().zip(inputs).enumerate() {
            let port = self.graph.value(id);
            let shape = port
                .tensor_shape()
                .filter(|shape| shape.len() == actual.shape.len())
                .ok_or_else(|| {
                    invalid(format!(
                        "whole graph input {slot} needs a declared rank matching {:?}",
                        actual.shape
                    ))
                })?;
            if !actual.present || actual.dtype != port.dtype() {
                return Err(invalid(format!(
                    "whole graph input {slot} requires a present {:?} tensor",
                    port.dtype()
                )));
            }
            for (&fact, &extent) in shape.iter().zip(actual.shape) {
                match fact {
                    Dim::Static(expected) if expected != extent => {
                        return Err(invalid(format!(
                            "whole graph input {slot} requires extent {expected}, got {extent}"
                        )));
                    }
                    Dim::Symbolic(symbol) => {
                        if self
                            .graph
                            .symbol_constraints
                            .get(&symbol)
                            .is_some_and(|constraint| !constraint.accepts(extent))
                            || bindings
                                .insert(symbol, extent)
                                .is_some_and(|prior| prior != extent)
                        {
                            return Err(invalid(format!(
                                "whole graph input {slot} has conflicting extent {extent} for {symbol:?}"
                            )));
                        }
                    }
                    Dim::Static(_) => {}
                }
            }
        }
        Ok(bindings)
    }

    pub(super) fn specialize(&self, bindings: &HashMap<nxrt_ir::SymbolId, usize>) -> Result<Graph> {
        let mut graph = self.graph.clone();
        for mut value in graph.values_mut() {
            value.map_shape_dims(|dim| match dim {
                nxrt_ir::Dim::Symbolic(symbol) => bindings
                    .get(&symbol)
                    .copied()
                    .map_or(dim, nxrt_ir::Dim::Static),
                other => other,
            });
        }
        if graph.values().values().any(|v| {
            v.tensor_shape()
                .is_none_or(|shape| shape.iter().any(|dim| !dim.is_static()))
        }) {
            infer_shapes(&mut graph)?;
            if has_symbolic_shapes(&graph) {
                let context = PassContext::new();
                for _ in 0..4 {
                    let before = graph.nodes().len();
                    ConstantFolding.run(&mut graph, &context).map_err(|error| {
                        invalid(format!(
                            "folding specialized Drift graph constants: {error}"
                        ))
                    })?;
                    infer_shapes(&mut graph)?;
                    if !has_symbolic_shapes(&graph) || graph.nodes().len() == before {
                        break;
                    }
                }
            }
        }
        Ok(graph)
    }
}

impl Kernel for SymbolicGraph {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.constants = constants.to_vec();
    }

    fn uses_workspace(&self) -> bool {
        false
    }

    fn mapped_input_slots(&self) -> &[usize] {
        &self.mapped_slots
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let mut cache = self
            .specializations
            .lock()
            .map_err(|_| invalid("whole graph specialization lock is poisoned"))?;
        for bucket in cache.bucket.iter().chain(&cache.alternates) {
            if let Some(past) = bucket.matches(inputs) {
                self.bindings(inputs)?;
                return Ok(Some(bucket.shapes(past)));
            }
        }
        if let Some(outputs) = cache
            .current
            .iter()
            .chain(cache.prefill.iter())
            .chain(&cache.decode)
            .find_map(|profile| {
                profile_outputs(
                    inputs,
                    &profile.kernel.input_shapes,
                    &profile.kernel.output_shapes,
                )
            })
        {
            return Ok(Some(outputs));
        }
        let bindings = self.bindings(inputs)?;
        if let Some(pending) = &cache.pending
            && same_geometry(&pending.inputs, inputs.iter().map(|input| input.shape))
        {
            return Ok(Some(pending.outputs.clone()));
        }
        let directly_bound = self
            .graph
            .outputs()
            .iter()
            .map(|&id| {
                self.graph
                    .value(id)
                    .tensor_shape()?
                    .iter()
                    .map(|dim| match dim {
                        nxrt_ir::Dim::Static(extent) => Some(*extent),
                        nxrt_ir::Dim::Symbolic(symbol) => bindings.get(symbol).copied(),
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>();
        if let Some(shapes) = directly_bound {
            return Ok(Some(shapes));
        }

        let graph = self.specialize(&bindings)?;
        let outputs = graph
            .outputs()
            .iter()
            .map(|&id| logical_shape(&graph, id))
            .collect::<Result<Vec<_>>>()?;
        cache.pending = Some(ResolvedGeometry {
            inputs: inputs.iter().map(|input| input.shape.to_vec()).collect(),
            outputs: outputs.clone(),
            graph,
        });
        Ok(Some(outputs))
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        // A pure side-effect-free subgraph whose every output tensor has zero
        // elements writes zero bytes; validate descriptors and symbolic input
        // bindings without compiling a 0-element GPU graph (for example unused
        // optional modality branches such as empty audio tokens in omnimodal
        // world models).
        if !outputs.is_empty() && outputs.iter().all(|out| out.shape.contains(&0)) {
            if inputs.len() != self.graph.inputs().len()
                || outputs.len() != self.graph.outputs().len()
            {
                return Err(invalid(
                    "whole graph boundary arity differs from the compiled model",
                ));
            }
            for input in inputs {
                input.validate()?;
            }
            for (slot, (output, &id)) in outputs.iter().zip(self.graph.outputs()).enumerate() {
                output.validate()?;
                let expected_dtype = self.graph.value(id).dtype();
                if output.dtype != expected_dtype {
                    return Err(invalid(format!(
                        "whole graph output {slot} requires {:?}, got {:?}",
                        expected_dtype, output.dtype
                    )));
                }
            }
            let metadata: Vec<_> = inputs
                .iter()
                .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
                .collect();
            let _ = self.bindings(&metadata)?;
            return Ok(());
        }
        let mut aliased_outputs = vec![false; outputs.len()];
        // Mirror `kMinBorrowableInputBytes` in `metal_backend.mm`: only outputs
        // of at least 4 KiB are registered as external zero-copy Metal ports.
        const MIN_EXTERNAL_PORT_BYTES: usize = 4 * 1024;
        for &(in_slot, out_slot, _) in &self.host_alias_pairs {
            if let (Some(inp), Some(out)) = (inputs.get(in_slot), outputs.get_mut(out_slot))
                && out.byte_size() >= MIN_EXTERNAL_PORT_BYTES
                && !has_half_word_padding(out.dtype, out.byte_size())
                && inp.byte_size() == out.byte_size()
                && std::ptr::eq(inp.data_ptr::<u8>(), out.data_ptr_mut::<u8>())
                && crate::shared_tensor::is_scratch_output(out)
            {
                aliased_outputs[out_slot] = true;
            }
        }
        let mut cache = self
            .specializations
            .lock()
            .map_err(|_| invalid("whole graph specialization lock is poisoned"))?;
        if let Some(b) = &mut cache.bucket {
            let md: Vec<_> = inputs
                .iter()
                .map(|x| TensorMetadata::new(x.dtype, x.shape, !x.is_absent()))
                .collect();
            if let Some(p) = b.matches(&md) {
                self.bindings(&md)?;
                return cache.run_bucket(inputs, outputs, p);
            }
            if let Some((index, past)) = cache
                .alternates
                .iter()
                .enumerate()
                .find_map(|(i, other)| other.matches(&md).map(|past| (i, past)))
            {
                self.bindings(&md)?;
                let alternate = cache.alternates.remove(index);
                cache.activate_bucket(alternate)?;
                return cache.run_bucket(inputs, outputs, past);
            }
        }
        if let Some(current) = cache.current.as_ref()
            && current.matches(inputs.iter().map(|input| input.shape), &aliased_outputs)
        {
            return current.kernel.execute_in_context(inputs, outputs, context);
        }

        let mut next = if let Some(next) = cache.take(inputs, &aliased_outputs) {
            if graph_timer().is_some() {
                eprintln!(
                    "drift-graph-cache-hit single_query={}",
                    next.decode_past.is_some()
                );
            }
            next
        } else {
            let metadata: Vec<_> = inputs
                .iter()
                .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
                .collect();
            let started = graph_timer();
            let bindings = self.bindings(&metadata)?;
            let graph = if let Some(pending) = cache.pending.take()
                && same_geometry(&pending.inputs, inputs.iter().map(|input| input.shape))
            {
                if graph_timer().is_some() {
                    eprintln!(
                        "drift-graph-reuse-resolved-geometry nodes={}",
                        pending.graph.nodes().len()
                    );
                }
                pending.graph
            } else {
                let graph = self.specialize(&bindings)?;
                if let Some(started) = started {
                    eprintln!(
                        "drift-graph-specialize nodes={} symbols={} infer_ms={:.3}",
                        graph.nodes().len(),
                        bindings.len(),
                        started.elapsed().as_secs_f64() * 1000.0,
                    );
                }
                graph
            };
            let decode_past = single_query_past(&graph);
            let append = decode_past
                .filter(|&p| p > 0)
                .map(|p| (p, 1))
                .or_else(|| append::block_geometry(&graph))
                .or_else(|| append::read_geometry(&graph));
            if let Some((p, width)) = append
                && p > 0
                && let Some(b) = append::Bucket::build(self, &graph, p, width, &cache)?
            {
                cache.activate_bucket(b)?;
                return cache.run_bucket(inputs, outputs, p);
            }
            if let Some(new_past) = decode_past
                && new_past > 0
                && !crate::allow_dynamic_kv()
                && (cache
                    .current
                    .as_ref()
                    .and_then(|prev| prev.decode_past)
                    .is_some_and(|prev_past| prev_past > 0 && prev_past != new_past)
                    || cache.decode.iter().any(|prev| {
                        prev.decode_past
                            .is_some_and(|prev_past| prev_past > 0 && prev_past != new_past)
                    }))
            {
                return Err(invalid(format!(
                    "ML Drift whole-graph compiler refused to recompile a growing dynamic KV cache (past sequence length changed to {new_past}). \
                     Export fixed-capacity in-place KV (ScatterElements along axis 2 with a LessOrEqual position mask) so the graph compiles once and updates KV in place; \
                     set NXRT_DRIFT_ALLOW_DYNAMIC_KV=1 only to debug legacy dynamic KV models."
                )));
            }
            let device = cache.device(&self.api)?;
            Specialization {
                inputs: inputs.iter().map(|input| input.shape.to_vec()).collect(),
                decode_past,
                kernel: {
                    let shifted = |slot: usize| {
                        self.constants.get(slot) == Some(&true)
                            && inputs.get(slot).is_some_and(can_shift_filter)
                    };
                    let mut kernel = prepare_with_filters(
                        device,
                        &graph,
                        self.chunk_limit,
                        &aliased_outputs,
                        self.row_compiler.as_ref(),
                        &shifted,
                    )?;
                    kernel.set_profile_constants(&self.constants)?;
                    kernel
                },
                aliased_outputs,
            }
        };
        if let Some(mut previous) = cache.current.take() {
            next.kernel.take_resident_constants(&mut previous.kernel)?;
            let prior = previous
                .kernel
                .execution
                .get_mut()
                .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
            let dest = next
                .kernel
                .execution
                .get_mut()
                .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
            // A cached profile carries only its executable. Transfer the sole
            // live request state and compatible staging.
            dest.recurrent = std::mem::take(&mut prior.recurrent);
            // Unmatched staging may be reused as storage only.
            reuse_staging(&mut prior.inputs, &mut dest.inputs, &dest.executable.inputs);
            reuse_staging(
                &mut prior.outputs,
                &mut dest.outputs,
                &dest.executable.outputs,
            );
            cache.park(previous)?;
        } else if let Some(bucket) = &mut cache.bucket {
            next.kernel.take_resident_constants(&mut bucket.kernel)?;
        }
        cache
            .current
            .insert(next)
            .kernel
            .execute_in_context(inputs, outputs, context)
    }
}
