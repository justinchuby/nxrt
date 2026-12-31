//! Shape specialization, physical ports and retained executable state.
use super::*;
pub(super) fn mapped_weight_slots(graph: &Graph) -> Vec<usize> {
    graph
        .inputs()
        .iter()
        .enumerate()
        .filter_map(|(slot, &id)| {
            (graph.initializers().contains_key(&id)
                || matches!(
                    graph.value(id).dtype(),
                    DataType::Uint8
                        | DataType::Uint32
                        | DataType::BFloat16
                        | DataType::Float16
                        | DataType::Float8E4M3FN
                ))
            .then_some(slot)
        })
        .collect()
}

/// Discover fixed-capacity axis-2 `ScatterElements` / `TensorScatter` state pairs
/// `(in_slot, out_slot, slot_input)` in the symbolic partition graph that are
/// safe for in-place host aliasing.
pub(super) fn discover_host_alias_pairs(graph: &Graph) -> Vec<(usize, usize, ValueId)> {
    let mut pairs = Vec::new();
    for (out_slot, &out_id) in graph.outputs().iter().enumerate() {
        let Some(prod_id) = graph.value(out_id).producer() else {
            continue;
        };
        let prod = graph.node(prod_id);
        let opset = graph.effective_opset(prod).unwrap_or(0);
        if !prod.overload.is_empty() || prod.has_runtime_artifact() {
            continue;
        }
        let is_tensor_scatter = crate::scatter::is_tensor_scatter(prod, opset);
        let is_elements = crate::scatter::is_scatter_elements(prod, opset)
            && !prod
                .attr("reduction")
                .and_then(|v| v.as_str())
                .is_some_and(|r| r != "none");
        if !is_tensor_scatter && !is_elements {
            continue;
        }
        let (data, indices, updates) = if is_tensor_scatter {
            let [Some(data), Some(updates), Some(write_indices)] = prod.inputs() else {
                continue;
            };
            (data, write_indices, updates)
        } else {
            let [Some(data), Some(indices), Some(updates)] = prod.inputs() else {
                continue;
            };
            (data, indices, updates)
        };
        let Some(in_slot) = graph.inputs().iter().position(|&id| id == *data) else {
            continue;
        };
        if graph.outputs().contains(data) || graph.uses(*data).as_slice() != [(prod_id, 0)] {
            continue;
        }
        let dtype = graph.value(*data).dtype();
        let align = match dtype {
            DataType::Float32 => 4usize,
            DataType::Float16 => 8,
            DataType::BFloat16 if is_tensor_scatter => 8,
            DataType::Float8E4M3FN => 16,
            _ => continue,
        };
        if graph.value(out_id).dtype() != dtype || graph.value(*updates).dtype() != dtype {
            continue;
        }
        let Some(shape) = graph.value(*data).tensor_shape() else {
            continue;
        };
        let axis_ok = if is_tensor_scatter {
            shape.len() == 4
                && matches!(
                    crate::scatter::tensor_scatter_axis_mode(prod, 4),
                    Some((2, _))
                )
        } else {
            shape.len() == 4 && crate::scatter::elements_axis(prod, 4) == Some(2)
        };
        if !axis_ok {
            continue;
        }
        if !shape[3]
            .as_static()
            .is_some_and(|w| w > 0 && w.is_multiple_of(align))
        {
            continue;
        }
        // Packed caches already have a flat storage descriptor. FP32 needs
        // a proven flat reader before the runtime can lend us the same buffer.
        if dtype == DataType::Float32
            && (shape[0].as_static() != Some(1) || !flat_attention_cache(graph, out_id))
        {
            continue;
        }
        // Trace `indices` back through shape/slice view ops to its root graph input.
        let mut cur = *indices;
        for _ in 0..6 {
            if graph.inputs().contains(&cur) {
                break;
            }
            let Some(pid) = graph.value(cur).producer() else {
                break;
            };
            let pn = graph.node(pid);
            let view_ok = if is_tensor_scatter {
                matches!(
                    pn.op_type.as_str(),
                    "Expand" | "Unsqueeze" | "Squeeze" | "Reshape" | "Slice" | "Gather"
                )
            } else {
                matches!(pn.op_type.as_str(), "Expand" | "Unsqueeze" | "Reshape")
            };
            if pn.is_default_domain()
                && view_ok
                && let Some(Some(src)) = pn.inputs().first()
            {
                cur = *src;
            } else {
                break;
            }
        }
        if graph.inputs().contains(&cur) {
            pairs.push((in_slot, out_slot, cur));
        }
    }
    pairs
}

pub(crate) struct SymbolicGraph {
    pub(super) constants: Vec<bool>,
    pub(super) mapped_slots: Vec<usize>,
    pub(super) host_alias_pairs: Vec<(usize, usize, ValueId)>,
    pub(super) api: Api,
    pub(super) graph: Graph,
    pub(super) chunk_limit: usize,
    pub(super) row_compiler: Option<RowIndexCompiler>,
    pub(super) specializations: Mutex<Specializations>,
}

impl SymbolicGraph {
    pub(crate) fn supports_host_alias(
        &self,
        input: &str,
        output: &str,
        slot: &str,
        axis: u32,
        rows: u32,
    ) -> bool {
        if !cfg!(all(target_os = "macos", target_arch = "aarch64"))
            || axis != 2
            || rows == 0
            || self.api.borrow_host_buffer.is_none()
        {
            return false;
        }
        self.host_alias_pairs
            .iter()
            .any(|&(in_slot, out_slot, slot_id)| {
                self.graph
                    .value(self.graph.inputs()[in_slot])
                    .name
                    .as_deref()
                    == Some(input)
                    && self
                        .graph
                        .value(self.graph.outputs()[out_slot])
                        .name
                        .as_deref()
                        == Some(output)
                    && self.graph.value(slot_id).name.as_deref() == Some(slot)
            })
    }
}

// Keep short decode geometries warm across requests. Never retain one
// executable for every KV length encountered during a long decode.
pub(super) const MAX_CACHED_DECODE_SHAPES: usize = 4;
pub(super) const MAX_CACHED_PREFILL_SHAPES: usize = 16;
// Per symbolic graph, bound inactive prefill and alternate append profiles
// by estimated private packed constants and retained output deltas.
// Scratch and driver allocations are opaque, so this is not an RSS limit.
pub(super) const MAX_INACTIVE_PROFILE_BYTES: usize = 2 << 30;

pub(super) fn profile_suffix_to_keep(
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
pub(super) struct Specializations {
    pub(super) bucket: Option<append::Bucket>,
    pub(super) alternates: Vec<append::Bucket>,
    pub(super) current: Option<Specialization>,
    pub(super) prefill: Vec<Specialization>,
    pub(super) decode: Vec<Specialization>,
    pending: Option<ResolvedGeometry>,
}

struct ResolvedGeometry {
    inputs: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    graph: Graph,
}

fn same_geometry<'a>(saved: &[Vec<usize>], shapes: impl Iterator<Item = &'a [usize]>) -> bool {
    saved.iter().map(Vec::as_slice).eq(shapes)
}

pub(super) struct Specialization {
    pub(super) inputs: Vec<Vec<usize>>,
    pub(super) aliased_outputs: Vec<bool>,
    // A populated value certifies a single-query attention or recurrent
    // geometry and records the maximum growing past length, if any.
    pub(super) decode_past: Option<usize>,
    pub(super) kernel: GraphKernel,
}

impl Specialization {
    fn matches<'a>(
        &self,
        shapes: impl Iterator<Item = &'a [usize]>,
        aliased_outputs: &[bool],
    ) -> bool {
        self.aliased_outputs == aliased_outputs && same_geometry(&self.inputs, shapes)
    }
}

impl Specializations {
    pub(super) fn device(&self, api: &Api) -> Result<Device> {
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
    fn trim_alternates(&mut self) {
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

    pub(super) fn activate_bucket(&mut self, mut next: append::Bucket) -> Result<()> {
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
    fn run_bucket(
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

    fn take(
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

    fn park(&mut self, mut profile: Specialization) -> Result<()> {
        profile.kernel.release_staging()?;
        self.retain(profile);
        Ok(())
    }

    fn retain(&mut self, profile: Specialization) {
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

pub(super) fn single_query_past(graph: &Graph) -> Option<usize> {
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
    fn bindings(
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

    fn specialize(&self, bindings: &HashMap<nxrt_ir::SymbolId, usize>) -> Result<Graph> {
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

pub(super) fn infer_shapes(graph: &mut Graph) -> Result<()> {
    use nxrt_shape_inference::{InferenceRegistry, MergePolicy};
    let opsets = graph.opset_imports().clone();
    InferenceRegistry::default_registry()
        .infer_graph(graph, &opsets, MergePolicy::Strict)
        .map_err(|error| invalid(format!("inferring specialized Drift graph shapes: {error}")))?;
    Ok(())
}

pub(super) fn prepare_concrete(
    api: Api,
    graph: &Graph,
    chunk_limit: usize,
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<Box<dyn Kernel>> {
    let device = Device::open_device(api, 0)?;
    Ok(Box::new(prepare_graph_kernel(
        device,
        graph,
        chunk_limit,
        &[],
        row_compiler,
    )?))
}

/// Prune zero-element outputs, zero-element `Concat` operands, and unreachable
/// producer nodes from a concrete specialized graph before ML Drift compilation.
///
/// Omnimodal models (e.g. Mixture-of-Transformers world models with optional
/// audio/action branches) routinely specialize a shared fused subgraph where
/// active modality outputs are non-empty while inactive modality inputs/outputs
/// have a zero dimension. Dropping dead zero-element outputs and simplifying
/// `Concat` avoids compiling 0-byte Metal buffers/dispatches while keeping the
/// outer `graph.inputs` slot numbering intact.
pub(super) fn prune_empty_branches(
    graph: &Graph,
    output_bytes: &[usize],
) -> Option<(Graph, Vec<usize>)> {
    let active_outputs: Vec<usize> = output_bytes
        .iter()
        .enumerate()
        .filter_map(|(slot, &bytes)| (bytes > 0).then_some(slot))
        .collect();
    let is_empty_value = |id: ValueId| {
        graph.value(id).tensor_shape().is_some_and(|shape| {
            shape
                .iter()
                .any(|dim| matches!(dim, nxrt_ir::Dim::Static(0)))
        })
    };
    let has_empty_concat_input = graph.nodes().values().any(|node| {
        node.is_default_domain()
            && node.op_type == "Concat"
            && node.inputs().iter().flatten().any(|&id| is_empty_value(id))
    });
    if active_outputs.len() == graph.outputs().len() && !has_empty_concat_input {
        return None;
    }

    let mut pruned = graph.clone();
    pruned.set_outputs(
        active_outputs
            .iter()
            .map(|&slot| graph.outputs()[slot])
            .collect(),
    );

    // Drop zero-element inputs from Concat nodes using `replace_node` so IR
    // producer/consumer link metadata stays consistent. A Concat with one
    // surviving non-empty input lowers cleanly as Identity without renumbering
    // output ValueIds.
    let concat_rewrites: Vec<(NodeId, Node)> = pruned
        .nodes()
        .iter()
        .filter_map(|(node_id, node)| {
            if !node.is_default_domain() || node.op_type != "Concat" {
                return None;
            }
            let surviving: Vec<Option<ValueId>> = node
                .inputs()
                .iter()
                .copied()
                .filter(|opt| opt.is_some_and(|id| !is_empty_value(id)))
                .collect();
            if surviving.len() < node.inputs().len() && !surviving.is_empty() {
                let mut updated = node.clone();
                if surviving.len() == 1 {
                    updated.op_type = "Identity".to_string();
                    updated.attributes.clear();
                }
                let updated = updated.with_inputs(surviving);
                Some((node_id, updated))
            } else {
                None
            }
        })
        .collect();
    for (node_id, updated) in concat_rewrites {
        pruned.replace_node(node_id, updated);
    }

    // Empty token batches have no recurrent updates. Once empty boundary
    // outputs are retired, the only live result can be the unchanged state.
    // Check the concrete contract before pruning its Q/K/V producers.
    let mut carries = Vec::new();
    for (id, node) in pruned.nodes().iter() {
        let version = pruned.effective_opset(node).unwrap_or(0);
        if !node.is_default_domain() || !crate::linear_attention::matches(node, version) {
            continue;
        }
        let Some(past) = node.inputs().get(3).copied().flatten() else {
            continue;
        };
        let Some(state) = node.outputs().get(1).copied().flatten() else {
            continue;
        };
        if node.outputs().iter().enumerate().any(|(slot, value)| {
            slot != 1
                && value.is_some_and(|v| {
                    !is_empty_value(v)
                        || !pruned.uses(v).is_empty()
                        || pruned.outputs().contains(&v)
                })
        }) || pruned.value(state).dtype() != pruned.value(past).dtype()
            || pruned.value(state).tensor_shape() != pruned.value(past).tensor_shape()
        {
            continue;
        }
        let Some(query) = node.inputs().first().copied().flatten() else {
            continue;
        };
        if pruned
            .value(query)
            .shape()
            .get(1)
            .and_then(|d| d.as_static())
            != Some(0)
        {
            continue;
        }
        let Ok(spec) = crate::linear_attention::Spec::parse(node, version) else {
            continue;
        };
        if node.inputs().iter().flatten().any(|&v| {
            pruned
                .value(v)
                .tensor_shape()
                .and_then(|s| nxrt_ir::as_static_shape(s))
                .is_none()
        }) {
            continue;
        }
        let mut shapes = Vec::new();
        let mut dtypes = Vec::new();
        for slot in node.inputs() {
            if let Some(v) = slot {
                let value = pruned.value(*v);
                shapes.push(value.shape().to_vec());
                dtypes.push(value.dtype());
            } else {
                shapes.push(Vec::new());
                dtypes.push(DataType::Undefined);
            }
        }
        if spec.validate(&shapes, &dtypes).is_ok() {
            carries.push((id, Node::new(id, "Identity", vec![Some(past)], vec![state])));
        }
    }
    for (id, carry) in carries {
        pruned.replace_node(id, carry);
    }

    // Backward reachability DCE from `pruned.outputs()`.
    let mut producer: HashMap<ValueId, NodeId> = HashMap::new();
    for (node_id, node) in pruned.nodes().iter() {
        for &out_id in node.outputs() {
            if let Some(out_id) = out_id {
                producer.insert(out_id, node_id);
            }
        }
    }
    let mut live_nodes: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    let mut worklist: Vec<ValueId> = pruned.outputs().to_vec();
    while let Some(val_id) = worklist.pop() {
        if let Some(&node_id) = producer.get(&val_id)
            && live_nodes.insert(node_id)
        {
            for &inp in pruned.node(node_id).inputs() {
                if let Some(inp_id) = inp {
                    worklist.push(inp_id);
                }
            }
        }
    }
    let dead: Vec<NodeId> = pruned
        .nodes()
        .keys()
        .filter(|id| !live_nodes.contains(id))
        .collect();
    // Preserve runtime index bounds validation: do not prune a dead indexing
    // node if its index operand is non-empty (it could still reject an invalid
    // runtime index even when the data/output tensor has zero elements).
    for &id in &dead {
        let node = pruned.node(id);
        let index_slot = if node.op_type == "RotaryEmbedding" {
            Some(3usize)
        } else if node.op_type == "TensorScatter" {
            Some(2usize)
        } else if matches!(
            node.op_type.as_str(),
            "Gather" | "GatherND" | "GatherElements" | "ScatterElements" | "ScatterND"
        ) || crate::packed_codecs::is_dequantize_gather(
            node,
            pruned.effective_opset(node).unwrap_or(0),
        ) {
            Some(1usize)
        } else {
            None
        };
        if let Some(slot) = index_slot
            && node
                .inputs()
                .get(slot)
                .copied()
                .flatten()
                .is_some_and(|idx| !is_empty_value(idx))
        {
            return None;
        }
    }
    if !dead.is_empty() {
        pruned.remove_nodes(&dead);
    }

    Some((pruned, active_outputs))
}

pub(super) fn prepare_graph_kernel(
    device: Device,
    graph: &Graph,
    chunk_limit: usize,
    aliased_outputs: &[bool],
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<GraphKernel> {
    prepare_with_filters(
        device,
        graph,
        chunk_limit,
        aliased_outputs,
        row_compiler,
        &|_| false,
    )
}

pub(super) fn prepare_with_filters(
    device: Device,
    graph: &Graph,
    chunk_limit: usize,
    aliased_outputs: &[bool],
    row_compiler: Option<&RowIndexCompiler>,
    shifted_filters: &dyn Fn(usize) -> bool,
) -> Result<GraphKernel> {
    let capabilities = device.info()?.capabilities;
    if !whole_graph_capable(capabilities) {
        return Err(invalid(
            "whole graph needs a transferable device with host-visible boundary buffers",
        ));
    }
    let shapes = |ports: &[ValueId]| {
        ports
            .iter()
            .map(|&id| {
                let dtype = graph.value(id).dtype();
                let shape = logical_shape(graph, id)?;
                let bytes = nxrt_ir::checked_expected_bytes(dtype, &shape)
                    .ok_or_else(|| invalid("whole graph boundary byte size overflows"))?;
                Ok((dtype, shape, bytes))
            })
            .collect::<Result<Vec<_>>>()
    };
    let input_meta = shapes(graph.inputs())?;
    let output_meta = shapes(graph.outputs())?;
    let input_bytes: Vec<usize> = input_meta.iter().map(|(_, _, b)| *b).collect();
    let output_bytes: Vec<usize> = output_meta.iter().map(|(_, _, b)| *b).collect();
    let input_shapes: Vec<(DataType, Vec<usize>)> =
        input_meta.into_iter().map(|(d, s, _)| (d, s)).collect();
    let output_shapes: Vec<(DataType, Vec<usize>)> =
        output_meta.into_iter().map(|(d, s, _)| (d, s)).collect();
    let pruned_storage;
    let active_outputs: Vec<usize>;
    let pruned_aliased: Vec<bool>;
    let (compile_target, compile_aliased) =
        if let Some((pruned, active)) = prune_empty_branches(graph, &output_bytes) {
            pruned_aliased = active
                .iter()
                .map(|&slot| aliased_outputs.get(slot).copied().unwrap_or(false))
                .collect();
            active_outputs = active;
            pruned_storage = pruned;
            (&pruned_storage, pruned_aliased.as_slice())
        } else {
            active_outputs = (0..output_shapes.len()).collect();
            (graph, aliased_outputs)
        };
    // A graph specialization fixes physical K capacity, never the live
    // per-batch lengths. Check each external vector once before submission,
    // even when many layers share it, and use the tightest capacity.
    let mut length_limits = std::collections::BTreeMap::<usize, usize>::new();
    for node in compile_target
        .nodes()
        .values()
        .filter(|n| n.is_default_domain() && n.op_type == "Attention")
    {
        let Some(lengths) = node.inputs().get(6).copied().flatten() else {
            continue;
        };
        let Some(slot) = compile_target.inputs().iter().position(|&v| v == lengths) else {
            continue;
        };
        let key = node
            .inputs()
            .get(1)
            .copied()
            .flatten()
            .ok_or_else(|| invalid("missing Attention key"))?;
        let capacity = match logical_shape(compile_target, key)?.as_slice() {
            [_, time, _] | [_, _, time, _] => *time,
            _ => return Err(invalid("Attention key must have rank 3 or 4")),
        };
        if compile_target.value(lengths).dtype() != DataType::Int64 {
            return Err(invalid("Attention lengths must be INT64"));
        }
        length_limits
            .entry(slot)
            .and_modify(|n| *n = (*n).min(capacity))
            .or_insert(capacity);
    }
    let (executable, index_status, bindings, row_bindings) = compile_graph(
        shifted_filters,
        &device,
        compile_target,
        chunk_limit,
        compile_aliased,
        row_compiler,
    )?;
    let mut staged_inputs: Vec<_> = input_shapes
        .iter()
        .zip(&input_bytes)
        .map(|((dtype, _), &bytes)| {
            *dtype == DataType::Bool || has_half_word_padding(*dtype, bytes)
        })
        .collect();
    for (port, (slot, range)) in bindings.iter().enumerate() {
        if row_bindings
            .iter()
            .any(|plan| port == plan.first_port || port == plan.first_port + 1)
        {
            continue;
        }

        let bytes = input_bytes[*slot];
        if input_shapes[*slot].0 == DataType::Bool {
            if range.start != 0 || bytes.checked_mul(4) != Some(range.end) {
                return Err(invalid(
                    "whole graph BOOL inputs require one word per element",
                ));
            }
            continue;
        }
        if executable.inputs[port].half_prefix {
            if range.start != 0
                || bytes.checked_add(16) != Some(range.end)
                || !bytes.is_multiple_of(16)
            {
                return Err(invalid(
                    "shifted half filter requires a padded full-vector port",
                ));
            }
            continue;
        }
        if range.end > bytes
            && !(staged_inputs[*slot]
                && range.start == 0
                && range.end.checked_sub(bytes) == Some(2))
        {
            return Err(invalid(format!(
                "whole graph input {slot} has {bytes} host bytes but needs wire range {range:?}; choose a compatible graph input layout"
            )));
        }
    }
    for (&slot, port) in active_outputs.iter().zip(&executable.outputs) {
        let bytes = output_bytes[slot];
        if port.bytes != bytes
            && !(has_half_word_padding(output_shapes[slot].0, bytes)
                && port.bytes.checked_sub(bytes) == Some(2))
        {
            return Err(invalid(format!(
                "whole graph output {slot} has {bytes} host bytes but needs {} wire bytes; choose a compatible graph output layout",
                port.bytes
            )));
        }
    }
    let import_host = capabilities & u64::from(ffi::NXRT_DRIFT_FFI_IMPORT_HOST) != 0;
    let mapped_slots = if import_host {
        mapped_weight_slots(compile_target)
            .into_iter()
            .filter(|slot| {
                !staged_inputs[*slot]
                    && bindings
                        .binary_search_by_key(slot, |(bound, _)| *bound)
                        .is_ok()
            })
            .collect()
    } else {
        Vec::new()
    };
    // If a mapped filter is rebound to plain host data the wire port
    // includes padding and must never borrow that shorter host slice.
    for ((slot, _), port) in bindings.iter().zip(&executable.inputs) {
        staged_inputs[*slot] |= port.half_prefix;
    }
    let weight_inputs = graph
        .inputs()
        .iter()
        .map(|&id| graph.initializers().contains_key(&id))
        .collect();
    let subgroup = capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0;
    let state_layouts = recurrent_boundary_layouts(compile_target, subgroup)?;
    let boundary_pair = |node: &Node, input_port, output_port| {
        let past = node.inputs().get(input_port).copied().flatten()?;
        let present = node.outputs().get(output_port).copied().flatten()?;
        let input = compile_target.inputs().iter().position(|&id| id == past)?;
        let exec_output = compile_target
            .outputs()
            .iter()
            .position(|&id| id == present)?;
        let outer_output = active_outputs[exec_output];
        Some((past, present, input, outer_output, exec_output))
    };
    let mut state_pairs = Vec::new();
    for node in compile_target.nodes().values() {
        let opset = compile_target.effective_opset(node).unwrap_or(0);
        let state_kind = if crate::linear_attention::matches(node, opset) {
            Some(StateKind::Recurrent)
        } else if crate::causal_conv::matches(node, opset) {
            Some(StateKind::Convolution)
        } else {
            None
        };
        if let Some(kind) = state_kind {
            if let Some((past, present, input, output, exec_output)) = boundary_pair(node, 3, 1)
                && let (Some(past_layout), Some(present_layout)) =
                    (state_layouts.get(&past), state_layouts.get(&present))
                && past_layout.shape() == present_layout.shape()
                && logical_shape(compile_target, past)? == logical_shape(compile_target, present)?
            {
                state_pairs.push(StatePair {
                    input,
                    output,
                    exec_output,
                    kind,
                });
            }
        } else if crate::attention::AttentionSpec::parse(node, opset).is_some() {
            for (input_port, output_port) in [(4, 1), (5, 2)] {
                if let Some((past, present, input, output, exec_output)) =
                    boundary_pair(node, input_port, output_port)
                    && compile_target.value(past).dtype() == DataType::Float32
                    && compile_target.value(present).dtype() == DataType::Float32
                    && let (Ok(past_shape), Ok(present_shape)) = (
                        logical_shape(compile_target, past),
                        logical_shape(compile_target, present),
                    )
                    && let ([pb, ph, pl, pw], [nb, nh, nl, nw]) =
                        (past_shape.as_slice(), present_shape.as_slice())
                    && (pb, ph, pw) == (nb, nh, nw)
                    && nl >= pl
                {
                    state_pairs.push(StatePair {
                        input,
                        output,
                        exec_output,
                        kind: StateKind::Attention,
                    });
                }
            }
        }
    }
    let inputs: Vec<_> = (0..executable.inputs.len()).map(|_| None).collect();
    let outputs = (0..executable.outputs.len()).map(|_| None).collect();
    let mut is_mapped_slot = vec![false; input_shapes.len()];
    for &slot in &mapped_slots {
        if let Some(flag) = is_mapped_slot.get_mut(slot) {
            *flag = true;
        }
    }
    let mut is_compact_bank = vec![false; input_shapes.len()];
    for plan in &row_bindings {
        if let Some(flag) = is_compact_bank.get_mut(plan.bank_slot) {
            *flag = true;
        }
    }
    Ok(GraphKernel {
        repack_bytes: 0,
        constants: vec![false; input_shapes.len()],
        input_shapes,
        input_bytes,
        staged_inputs,
        output_shapes,
        output_bytes,
        active_outputs,
        mapped_slots,
        is_mapped_slot,
        is_compact_bank,
        bindings,
        weight_inputs,
        state_pairs,
        index_status,
        length_limits: length_limits.into_iter().collect(),
        execution: Mutex::new(GraphExecution {
            history: HashMap::new(),
            device,
            executable,
            resident: vec![false; inputs.len()],
            inputs,
            outputs,
            row_bindings,
            recurrent: HashMap::new(),
            mappings: Vec::new(),
        }),
    })
}

fn reuse_staging(
    previous: &mut [Option<Buffer<'static>>],
    next: &mut [Option<Buffer<'static>>],
    ports: &[Tensor],
) {
    for ((previous, next), port) in previous.iter_mut().zip(next).zip(ports) {
        if next.is_none()
            && previous
                .as_ref()
                .is_some_and(|buffer| buffer.bytes == port.bytes)
        {
            *next = previous.take();
        }
    }
}

pub(super) struct StatePair {
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) exec_output: usize,
    kind: StateKind,
}

#[derive(Clone, Copy)]
enum StateKind {
    Attention,
    Convolution,
    Recurrent,
}

pub(super) struct GraphKernel {
    pub(super) repack_bytes: usize,
    pub(super) constants: Vec<bool>,
    pub(super) input_shapes: Vec<(DataType, Vec<usize>)>,
    pub(super) input_bytes: Vec<usize>,
    pub(super) staged_inputs: Vec<bool>,
    pub(super) output_shapes: Vec<(DataType, Vec<usize>)>,
    pub(super) output_bytes: Vec<usize>,
    pub(super) active_outputs: Vec<usize>,
    pub(super) mapped_slots: Vec<usize>,
    pub(super) is_mapped_slot: Vec<bool>,
    pub(super) is_compact_bank: Vec<bool>,
    pub(super) bindings: Vec<InputBinding>,
    pub(super) weight_inputs: Vec<bool>,
    pub(super) state_pairs: Vec<StatePair>,
    pub(super) index_status: GraphIndexStatus,
    length_limits: Vec<(usize, usize)>,
    pub(super) execution: Mutex<GraphExecution>,
}

pub(super) struct GraphExecution {
    // Owned by the same device and protected by the specialization lock.
    pub(super) history: HashMap<usize, Buffer<'static>>,
    pub(super) resident: Vec<bool>,
    pub(super) device: Device,
    pub(super) executable: Executable,
    pub(super) inputs: Vec<Option<Buffer<'static>>>,
    pub(super) outputs: Vec<Option<Buffer<'static>>>,
    pub(super) row_bindings: Vec<RowBinding>,
    pub(super) recurrent: HashMap<usize, Buffer<'static>>,
    pub(super) mappings: Vec<(u64, RetainedMapping)>,
}

pub(super) struct RetainedMapping {
    // The imported handle must be dropped before its host lease.
    pub(super) buffer: Buffer<'static>,
    pub(super) source: nxrt_ep_api::abi::resources::RetainedMappedSource,
}

// Host row bindings must satisfy Send independently of the device handles.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<RowBinding>();
};

// SAFETY: prepare checks the backend's thread-transfer capability. These handles
// and their Device references are confined to one owner under the execution mutex.
unsafe impl Send for GraphExecution {}

#[cfg(all(test, target_os = "macos"))]
pub(in crate::drift) fn import_input<'a>(
    device: &Device,
    backing: &'a [u8],
    data: *const u8,
    bytes: usize,
) -> Result<(Buffer<'a>, std::ops::Range<usize>)> {
    let range = imported_range(backing, data, bytes)?;
    Ok((device.import(backing)?, range))
}

pub(super) fn imported_range(
    backing: &[u8],
    data: *const u8,
    bytes: usize,
) -> Result<std::ops::Range<usize>> {
    (data as usize)
        .checked_sub(backing.as_ptr() as usize)
        .and_then(|offset| offset.checked_add(bytes).map(|end| offset..end))
        .filter(|range| range.end <= backing.len())
        .ok_or_else(|| invalid("whole-graph mapped input exceeds its certified backing"))
}

// Lowering can reorder or split input ports. Prefer the common unchanged
// order, but require the exact source slot and byte interval in either case.
fn matching_port(previous: &[InputBinding], port: usize, binding: &InputBinding) -> Option<usize> {
    if previous.get(port) == Some(binding) {
        Some(port)
    } else {
        previous.iter().position(|b| b == binding)
    }
}

#[test]
fn immutable_port_reuse_requires_exact_source_and_byte_interval() {
    let previous = [(2, 0..64), (2, 64..128), (3, 0..64)];
    assert_eq!(matching_port(&previous, 1, &(2, 64..128)), Some(1));
    assert_eq!(matching_port(&previous, 2, &(2, 0..64)), Some(0));
    assert_eq!(matching_port(&previous, 1, &(2, 32..96)), None);
    assert_eq!(matching_port(&previous, 0, &(4, 0..64)), None);
    assert_eq!(matching_port(&previous, 4, &(3, 0..32)), None);
}

// Channel slices in a BHWC buffer preserve the dense host order for a
// single vector or a single spatial position with no channel padding.
pub(super) fn direct_weight_layout([batch, height, width, channels]: [i32; 4]) -> bool {
    batch == 1 && (channels == 4 || (height == 1 && width == 1 && channels % 4 == 0))
}

impl GraphKernel {
    // Only the active profile may own staging or imported mappings. An
    // append bucket keeps its bounded scratch, validated against the supplied
    // past (including clearing the masked tail) on every invocation.
    fn release_staging(&mut self) -> Result<()> {
        let exec = self
            .execution
            .get_mut()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        exec.inputs.iter_mut().for_each(|slot| *slot = None);
        exec.outputs.iter_mut().for_each(|slot| *slot = None);
        exec.resident.fill(false);
        exec.recurrent.clear();
        exec.mappings.clear();
        Ok(())
    }

    pub(super) fn set_profile_constants(&mut self, constants: &[bool]) -> Result<()> {
        self.set_constant_inputs(constants);
        let exec = self
            .execution
            .get_mut()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        // A private matrix port can preserve dense row order even when the
        // ordinary BHWC port would reorder the channels. Keep the certified
        // mapping eligible only if every port for that slot can consume it.
        // The backend can still decline direct binding, so reserve the full
        // fallback repack cost against the inactive profile budget.
        // Half tensors already use flat word ports. Keep their existing import
        // eligibility, including the padding exclusion set at compilation.
        for ((slot, _), port) in self.bindings.iter().zip(&exec.executable.inputs) {
            if self.constants[*slot] && !direct_weight_layout(port.shape()) {
                if self.input_shapes[*slot].0 == DataType::Float32 && !port.matrix_import_candidate
                {
                    self.is_mapped_slot[*slot] = false;
                }
                let channels = port.shape()[3] as usize;
                let packed = (port.bytes / channels).saturating_mul(channels.next_multiple_of(4));
                self.repack_bytes = self.repack_bytes.saturating_add(packed);
            }
        }
        Ok(())
    }

    /// Called only between specializations of the same symbolic graph under
    /// its lock. A byte count alone does not identify immutable contents.
    fn take_resident_constants(&mut self, prior: &mut Self) -> Result<()> {
        let old = prior
            .execution
            .get_mut()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        let next = self
            .execution
            .get_mut()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        if !std::rc::Rc::ptr_eq(&old.device.0, &next.device.0) {
            return Ok(());
        }
        // Keep the imported handle and source lease together across prefill,
        // append and resize. Execution revalidates the identity, address and
        // range of each live input and releases mappings that are no longer used.
        next.mappings = std::mem::take(&mut old.mappings);
        for (j, binding @ (slot, _)) in self.bindings.iter().enumerate() {
            if !self.constants[*slot]
                || prior.constants.get(*slot) != Some(&true)
                || prior.input_shapes.get(*slot) != Some(&self.input_shapes[*slot])
            {
                continue;
            }
            if let Some(i) = matching_port(&prior.bindings, j, binding)
                && old.resident[i]
                && old.inputs[i]
                    .as_ref()
                    .is_some_and(|v| v.bytes == next.executable.inputs[j].bytes)
            {
                // A flat decode port can also accept the resident buffer.
                // Importing here would discard it and force another upload
                // when the next prefill needs the non-flat layout again.
                self.is_mapped_slot[*slot] = false;
                next.inputs[j] = old.inputs[i].take();
                next.resident[j] = true;
                old.resident[i] = false;
            }
        }
        Ok(())
    }
}

// Private folding can resolve every extent even when the Host graph still
// declares symbolic outputs. Use the same logical ports as a cached profile.
fn profile_outputs(
    inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    expected: &[(DataType, Vec<usize>)],
    outputs: &[(DataType, Vec<usize>)],
) -> Option<Vec<Vec<usize>>> {
    (inputs.len() == expected.len()
        && inputs.iter().zip(expected).all(|(actual, (dtype, shape))| {
            actual.present && actual.dtype == *dtype && actual.shape == shape.as_slice()
        }))
    .then(|| outputs.iter().map(|(_, shape)| shape.clone()).collect())
}

#[cfg(test)]
#[test]
fn fixed_profile_metadata_requires_exact_inputs_and_keeps_logical_output_order() {
    use nxrt_ep_api::TensorMetadata;
    let f = DataType::Float32;
    let h = DataType::Float16;
    let expected = [(f, vec![1, 3]), (h, vec![3, 5])];
    let outputs = [(h, vec![1, 5]), (f, vec![])];
    let a = TensorMetadata::new(f, &[1, 3], true);
    let b = TensorMetadata::new(h, &[3, 5], true);
    assert_eq!(
        profile_outputs(&[a, b], &expected, &outputs),
        Some(vec![vec![1, 5], vec![]])
    );
    assert!(profile_outputs(&[a], &expected, &outputs).is_none());
    for wrong in [
        TensorMetadata::new(f, &[3, 5], true),
        TensorMetadata::new(h, &[5, 3], true),
        TensorMetadata::new(h, &[3, 5], false),
    ] {
        assert!(profile_outputs(&[a, wrong], &expected, &outputs).is_none());
    }
}

impl Kernel for GraphKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        profile_outputs(inputs, &self.input_shapes, &self.output_shapes).map(Some).ok_or_else(|| invalid(format!(
            "compiled Drift partition expects {:?}, got {inputs:?}; bind the compiled input shapes and dtypes",
            self.input_shapes
        )))
    }

    fn set_constant_inputs(&mut self, constants: &[bool]) {
        // Only the host's immutable-input contract authorizes reuse. Initializer
        // metadata alone includes overridable graph inputs.
        for (slot, flag) in self.constants.iter_mut().enumerate() {
            *flag = constants.get(slot) == Some(&true)
                && matches!(
                    self.input_shapes[slot].0,
                    DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Uint32
                )
                && !self.is_compact_bank[slot];
        }
    }

    fn uses_workspace(&self) -> bool {
        false
    }

    fn mapped_input_slots(&self) -> &[usize] {
        &self.mapped_slots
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
        if inputs.len() != self.input_shapes.len() || outputs.len() != self.output_shapes.len() {
            return Err(invalid(
                "whole graph boundary arity differs from the compiled model",
            ));
        }
        for (slot, ((input, (dtype, shape)), &bytes)) in inputs
            .iter()
            .zip(&self.input_shapes)
            .zip(&self.input_bytes)
            .enumerate()
        {
            if input.dtype != *dtype
                || input.shape != shape
                || input.is_absent()
                || !input.is_contiguous()
                || !input.device.is_host_accessible()
            {
                return Err(invalid(format!(
                    "whole graph input {slot} must be dense host {dtype:?} {shape:?}"
                )));
            }
            if input.byte_offset != 0
                || (bytes > 0
                    && (input.data.0.is_null()
                        || bytes > isize::MAX as usize
                        || (input.data.0 as usize).checked_add(bytes).is_none()))
            {
                input.validate()?;
            }
        }
        for &(slot, limit) in &self.length_limits {
            let bytes = nxrt_ep_api::tensor::host::dense_bytes(&inputs[slot])?;
            for (index, word) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let length = i64::from_ne_bytes(*word);
                if !matches!(usize::try_from(length),Ok(n) if n<=limit) {
                    return Err(invalid(format!(
                        "ML Drift Attention nonpad_kv_seqlen[{index}]={length} must be in 0..={limit}"
                    )));
                }
            }
        }
        for (slot, ((output, (dtype, shape)), &bytes)) in outputs
            .iter()
            .zip(&self.output_shapes)
            .zip(&self.output_bytes)
            .enumerate()
        {
            if output.dtype != *dtype
                || output.shape != shape
                || output.is_absent()
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
            {
                return Err(invalid(format!(
                    "whole graph output {slot} must be dense host {dtype:?} {shape:?}"
                )));
            }
            if output.byte_offset != 0
                || (bytes > 0
                    && (output.data.0.is_null()
                        || bytes > isize::MAX as usize
                        || (output.data.0 as usize).checked_add(bytes).is_none()))
            {
                output.validate()?;
            }
        }
        let mut execution = self
            .execution
            .lock()
            .map_err(|_| invalid("whole graph execution lock is poisoned"))?;
        let GraphExecution {
            device,
            executable,
            resident: constant_resident,
            inputs: bound_inputs,
            outputs: bound_outputs,
            row_bindings,
            recurrent,
            mappings,
            ..
        } = &mut *execution;
        let input_started = graph_timer();
        let mut reusable_states = HashMap::new();
        let mut reused_state_bytes = 0;
        let mut reused_kv_bytes = 0;
        let mut reused_convolution_bytes = 0;
        if !recurrent.is_empty() {
            for pair in &self.state_pairs {
                let input = &inputs[pair.input];
                let bytes = input.byte_size();
                let Some(resident) = recurrent
                    .get_mut(&pair.output)
                    .filter(|buffer| buffer.bytes == bytes && bytes != 0)
                else {
                    continue;
                };
                // SAFETY: the dispatcher validated this dense host input. Comparing
                // the contents allows callers to reset or substitute state freely.
                let supplied = unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), bytes) };
                if resident.host_bytes()? == supplied {
                    reusable_states.insert(pair.input, pair.output);
                    reused_state_bytes += bytes;
                    match pair.kind {
                        StateKind::Attention => reused_kv_bytes += bytes,
                        StateKind::Convolution => reused_convolution_bytes += bytes,
                        StateKind::Recurrent => {}
                    }
                }
            }
        }
        let mut input_allocations = 0;
        let mut staged_input_bytes = 0;
        let mut staged_weight_bytes = 0;
        // Weight views share the retained backing across executions and graph
        // specializations. Each port still binds exactly its declared subrange.
        let mut compact_inputs = HashMap::new();
        if !row_bindings.is_empty() {
            for plan in row_bindings.iter_mut() {
                let [rows, identities] = plan.prepare(inputs, context)?;
                compact_inputs.insert(plan.first_port, rows);
                compact_inputs.insert(plan.first_port + 1, identities);
            }
        }
        let mut mapping_used = vec![false; mappings.len()];
        let mut last_mapping_idx = 0usize;
        let mut imported = Vec::with_capacity(inputs.len());
        for (slot, input) in inputs.iter().enumerate() {
            let entry = if self.is_mapped_slot[slot] && !self.is_compact_bank[slot] {
                if let Some(backing) = input.mapped_source() {
                    let range = imported_range(backing, input.data_ptr(), input.byte_size())?;
                    let key = input.mapped_source_identity().ok_or_else(|| {
                        invalid("whole graph mapped input has no certified source identity")
                    })?;
                    let idx = if let Some((cached_key, cached)) = mappings.get(last_mapping_idx)
                        && *cached_key == key
                    {
                        let retained = cached.source.bytes();
                        if retained.as_ptr() != backing.as_ptr() || retained.len() != backing.len()
                        {
                            return Err(invalid(
                                "whole graph mapped source identity changed its backing",
                            ));
                        }
                        last_mapping_idx
                    } else if let Some(idx) = mappings.iter().position(|(k, _)| *k == key) {
                        let retained = mappings[idx].1.source.bytes();
                        if retained.as_ptr() != backing.as_ptr() || retained.len() != backing.len()
                        {
                            return Err(invalid(
                                "whole graph mapped source identity changed its backing",
                            ));
                        }
                        last_mapping_idx = idx;
                        idx
                    } else {
                        let source = input.retain_mapped_source()?.ok_or_else(|| {
                            invalid("whole graph cannot retain the certified input mapping")
                        })?;
                        let bytes = source.bytes();
                        // SAFETY: the handle and source move together into
                        // RetainedMapping, whose handle is dropped first.
                        let bytes =
                            unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
                        // SAFETY: the retained host source certifies the
                        // readable import extent and owns it until drop.
                        let buffer =
                            unsafe { device.import_backing(bytes, source.import_backing_len())? };
                        let idx = mappings.len();
                        mappings.push((key, RetainedMapping { buffer, source }));
                        mapping_used.push(true);
                        last_mapping_idx = idx;
                        idx
                    };
                    mapping_used[idx] = true;
                    Some((idx, range))
                } else {
                    None
                }
            } else {
                None
            };
            imported.push(entry);
        }
        if mapping_used.iter().any(|&used| !used) {
            let mut remap = vec![0usize; mappings.len()];
            let mut write = 0usize;
            for (read, &used) in mapping_used.iter().enumerate() {
                if used {
                    remap[read] = write;
                    write += 1;
                }
            }
            let mut iter = mapping_used.iter();
            mappings.retain(|_| *iter.next().unwrap_or(&false));
            for slot in imported.iter_mut().flatten() {
                slot.0 = remap[slot.0];
            }
        }
        // Revalidate the physical window on every binding. A cached profile
        // can also run with a different mapping or an ordinary host slice.
        for ((slot, part), port) in self.bindings.iter().zip(&executable.inputs) {
            if let Some((idx, whole)) = &mut imported[*slot] {
                if port.half_prefix {
                    if let Some(window) =
                        filter_window(whole, mappings[*idx].1.source.bytes().len())
                    {
                        *whole = window;
                    } else {
                        imported[*slot] = None;
                    }
                } else if !(whole.start + part.start).is_multiple_of(port.element_bytes()) {
                    imported[*slot] = None;
                }
            }
        }
        let can_borrow_host = device.can_borrow_host();
        let has_reusable_states = !reusable_states.is_empty();
        let borrowed = inputs
            .iter()
            .zip(&imported)
            .enumerate()
            .map(|(slot, (input, imported))| {
                if !can_borrow_host
                    || self.constants[slot]
                    || imported.is_some()
                    || input.byte_size() == 0
                    || self.staged_inputs[slot]
                    || self.is_compact_bank[slot]
                    || self
                        .bindings
                        .binary_search_by_key(&slot, |(s, _)| *s)
                        .is_err()
                    || (has_reusable_states && reusable_states.contains_key(&slot))
                {
                    return Ok(None);
                }
                // SAFETY: validation established a live, dense host input.
                let bytes = unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                };
                device.borrow_input(bytes).map(Some)
            })
            .collect::<Result<Vec<_>>>()?;
        for (port, ((slot, range), staging)) in self
            .bindings
            .iter()
            .zip(bound_inputs.iter_mut())
            .enumerate()
        {
            if imported[*slot].is_some()
                || borrowed[*slot].is_some()
                || (has_reusable_states && reusable_states.contains_key(slot))
            {
                // This port already has live backing. Retaining a copy from a
                // staged call can keep an entire KV input allocation resident.
                *staging = None;
                constant_resident[port] = false;
                continue;
            }
            if constant_resident[port] && staging.is_some() {
                continue;
            }
            let prefix = usize::from(executable.inputs[port].half_prefix) * 2;
            let size = range.len();
            staged_input_bytes += size;
            if self.weight_inputs[*slot] {
                staged_weight_bytes += size;
            }
            if staging.is_none() {
                *staging = Some(device.allocate(size, true)?);
                input_allocations += 1;
            }
            let buffer = staging.as_mut().expect("staging buffer was allocated");
            let bytes = if let Some(prepared) = compact_inputs.get(&port) {
                prepared
            } else {
                let end = range.end.min(self.input_bytes[*slot]);
                // SAFETY: compilation validated the host range. Its only
                // wire expansions are half padding and BOOL widening.
                unsafe {
                    std::slice::from_raw_parts(
                        inputs[*slot].data_ptr::<u8>().add(range.start),
                        end - range.start,
                    )
                }
            };
            if self.input_shapes[*slot].0 == DataType::Bool {
                // Widen into the reusable device allocation directly. A
                // byte-addressed feed cannot be borrowed as an I32 port.
                for (dst, &v) in buffer.host_bytes()?.chunks_exact_mut(4).zip(bytes) {
                    dst.copy_from_slice(&bool_word(v));
                }
                constant_resident[port] = self.constants[*slot];
                continue;
            }
            let (start, rest) = buffer.host_bytes()?.split_at_mut(prefix);
            start.fill(0);
            let (data, padding) = rest.split_at_mut(bytes.len());
            if self.constants[*slot] && self.weight_inputs[*slot] {
                transfer::stage_weight(data, bytes);
            } else {
                data.copy_from_slice(bytes);
            }
            padding.fill(0);
            constant_resident[port] = self.constants[*slot] && !compact_inputs.contains_key(&port);
        }
        let input_spans = self
            .bindings
            .iter()
            .zip(bound_inputs.iter())
            .map(|((slot, part), staging)| match &imported[*slot] {
                Some((idx, whole)) => mappings[*idx]
                    .1
                    .buffer
                    .span(whole.start + part.start..whole.start + part.end),
                None => {
                    if has_reusable_states && let Some(output) = reusable_states.get(slot) {
                        recurrent[output].span(part.clone())
                    } else if let Some(buffer) = &borrowed[*slot] {
                        buffer.span(part.clone())
                    } else {
                        staging
                            .as_ref()
                            .expect("staging buffer was allocated")
                            .span(0..part.len())
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let active_count = self.active_outputs.len();
        if active_count == 0 {
            return Ok(());
        }
        // Ordinary outputs of checked graphs publish only after the device
        // status is valid. Explicit owner scratch is discardable on failure.
        let mut direct = if device.can_borrow_host() {
            if !self.index_status.checked && self.state_pairs.is_empty() {
                vec![true; active_count]
            } else {
                let all_scratch = crate::shared_tensor::scratch_outputs(outputs);
                self.active_outputs
                    .iter()
                    .map(|&outer| all_scratch[outer])
                    .collect()
            }
        } else {
            vec![false; active_count]
        };
        for ((direct, &outer), port) in direct
            .iter_mut()
            .zip(&self.active_outputs)
            .zip(&executable.outputs)
        {
            *direct &= self.output_bytes[outer] == port.bytes;
        }
        let mut active_exec_slot = vec![None; outputs.len()];
        for (exec_slot, &outer_slot) in self.active_outputs.iter().enumerate() {
            active_exec_slot[outer_slot] = Some(exec_slot);
        }
        let mut output_allocations = 0;
        for (slot, (staging, port)) in bound_outputs
            .iter_mut()
            .zip(&executable.outputs)
            .enumerate()
        {
            if direct.get(slot).copied().unwrap_or(false) {
                // The caller's shared scratch is the output allocation. A
                // previous staged call may have left a full state buffer here.
                *staging = None;
            } else if staging.is_none() {
                *staging = Some(device.allocate(port.bytes, true)?);
                output_allocations += 1;
            }
        }
        let run_started;
        {
            let mut borrowed: Vec<Option<Buffer<'_>>> = (0..active_count).map(|_| None).collect();
            for (outer_slot, output) in outputs.iter_mut().enumerate() {
                if let Some(exec_slot) = active_exec_slot[outer_slot]
                    && direct[exec_slot]
                {
                    // SAFETY: all outputs were validated as writable dense host
                    // tensors. The buffer cannot outlive this dispatch.
                    borrowed[exec_slot] = Some(unsafe { device.borrow_output(output) }?);
                }
            }
            let output_spans = bound_outputs
                .iter()
                .zip(&executable.outputs)
                .enumerate()
                .map(|(slot, (staging, port))| {
                    if let Some(buffer) = borrowed.get(slot).and_then(Option::as_ref) {
                        buffer.span(0..port.bytes)
                    } else {
                        staging
                            .as_ref()
                            .expect("output staging was allocated")
                            .span(0..port.bytes)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            run_started = graph_timer();
            device.execute(&[Dispatch {
                executable,
                inputs: &input_spans,
                outputs: &output_spans,
            }])?;
        }
        if self.index_status.checked {
            let status = bound_outputs[active_count]
                .as_mut()
                .expect("status staging was allocated")
                .host_bytes()?;
            self.index_status.validate(status, inputs)?;
        }
        let output_started = graph_timer();
        let mut copied_output_bytes = 0;
        let mut direct_output_bytes = 0;
        for (exec_slot, &outer_slot) in self.active_outputs.iter().enumerate() {
            let output = &mut outputs[outer_slot];
            if direct[exec_slot] {
                direct_output_bytes += output.byte_size();
                continue;
            }
            copied_output_bytes += output.byte_size();
            let src = &bound_outputs[exec_slot]
                .as_mut()
                .expect("output staging was allocated")
                .host_bytes()?[..self.output_bytes[outer_slot]];
            // SAFETY: the validated host destination is disjoint from staging
            // and covers exactly these logical bytes, excluding wire padding.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), output.data_ptr_mut::<u8>(), src.len());
            }
        }
        // Rotate only a successful staged state. A caller with explicit scratch
        // owns its own committed/scratch lifetime and never needs this copy.
        recurrent.retain(|outer_output, _| {
            self.state_pairs
                .iter()
                .find(|pair| pair.output == *outer_output)
                .is_some_and(|pair| !direct[pair.exec_output])
        });
        for pair in &self.state_pairs {
            if direct[pair.exec_output] {
                continue;
            }
            let produced = bound_outputs[pair.exec_output]
                .take()
                .expect("state staging was allocated");
            let previous = recurrent.insert(pair.output, produced);
            bound_outputs[pair.exec_output] = previous
                .filter(|buffer| buffer.bytes == executable.outputs[pair.exec_output].bytes);
        }
        if let Some(((input_started, run_started), output_started)) =
            input_started.zip(run_started).zip(output_started)
        {
            eprintln!(
                "drift-graph-run inputs={} outputs={} host_upload_bytes={} host_weight_upload_bytes={} host_download_bytes={} direct_output_bytes={} reused_state_bytes={} reused_kv_bytes={} reused_convolution_bytes={} imported_mappings={} staging_allocations={}/{} bind_ms={:.3} run_ms={:.3} publish_ms={:.3}",
                self.bindings.len(),
                outputs.len(),
                staged_input_bytes,
                staged_weight_bytes,
                copied_output_bytes,
                direct_output_bytes,
                reused_state_bytes,
                reused_kv_bytes,
                reused_convolution_bytes,
                mappings.len(),
                input_allocations,
                output_allocations,
                (run_started - input_started).as_secs_f64() * 1000.0,
                (output_started - run_started).as_secs_f64() * 1000.0,
                output_started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        Ok(())
    }
}
