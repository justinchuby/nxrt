use super::*;

impl<'a> TranslationContext<'a> {
    /// Handle a failed `mlx::eval` / `mlx_async_eval` (either mid-graph or at the boundary):
    /// synchronize or quarantine pinned inputs/handles, then prove stream synchronization before
    /// releasing any caller-owned buffers in `self.unowned_input_arena`.
    pub(crate) fn handle_failed_eval(
        &mut self,
        stream: mlxsys::mlx_stream,
        eval_handles: VectorArray,
        context: &str,
    ) {
        let pinned = std::mem::take(&mut self.input_arena);
        let unowned = std::mem::take(&mut self.unowned_input_arena);
        let sync_ok = if let Some(shadow) = self.shadow {
            shadow.sync_or_quarantine_failed_eval(stream, eval_handles, pinned, Vec::new())
        } else {
            crate::shadow::sync_or_quarantine_unowned_eval(stream, eval_handles, pinned, Vec::new())
        };
        crate::shadow::verify_unowned_sync_or_abort(stream, sync_ok, &unowned, context);
        drop(unowned);
    }

    /// Force `a` contiguous, evaluate it, and return `(kept handle, shape, dtype)` so a handler can
    /// read its host bytes mid-graph (the host-computed ops: Det / NonZero / Unique). The kept handle
    /// stays alive for the rest of the run.
    pub fn contiguous_eval(&mut self, a: mlxsys::mlx_array) -> Result<mlxsys::mlx_array, MlxError> {
        if self.in_general_trace {
            self.capture_deferral = Some(CaptureDeferral::HostData);
            // A host-computed op (Det/NonZero/Unique) needs the input's DATA, but in a general
            // compiled trace the inputs are shapeless tracer placeholders with no data. Fail the
            // trace so `try_compiled_general` falls back to the eager translator (which evals real
            // data). Never eval a tracer here — that would abort inside MLX.
            return Err("MLX: host eval not permitted in general compiled trace".to_string());
        }
        let r = self.contiguous(a)?;
        let mut v = VectorArray::new();
        v.append(r);
        if let Err(err) = mlx::eval(&v) {
            self.handle_failed_eval(self.stream, v, "mid-graph contiguous evaluation");
            return Err(err);
        }
        Ok(r)
    }

    /// Raw host byte pointer of an (evaluated) array — valid until the array is freed.
    pub fn host_ptr(&self, a: mlxsys::mlx_array) -> *const u8 {
        unsafe { mlxsys::mlx_array_data_uint8(a) }
    }

    /// Like [`Self::contiguous_eval`] but permitted inside a general trace. ONLY call when the array
    /// is provably shape-const (a `Shape`/`Size`-derived value or a chain over constants): it has no
    /// tracer dependency, so eval computes a genuine constant rather than aborting on a tracer.
    pub(super) fn contiguous_eval_const(
        &mut self,
        a: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let r = self.contiguous(a)?;
        let mut v = VectorArray::new();
        v.append(r);
        if let Err(err) = mlx::eval(&v) {
            self.handle_failed_eval(self.stream, v, "mid-graph constant evaluation");
            return Err(err);
        }
        Ok(r)
    }

    /// Read an int64 vector honoring the ref's SOURCE. Constant initializers / subgraph boundary
    /// inputs are read from host bytes (cheap). A dynamic intermediate is materialized by a mid-graph
    /// eval — permitted inside a general trace ONLY when the ref is `shape_const` (no tracer
    /// dependency); a data-dependent runtime value in a general trace fails so the plan falls back to
    /// eager (where real data exists).
    pub fn read_ints_eval(&mut self, r: &TensorRef) -> Result<Vec<i64>, MlxError> {
        if !matches!(r.source, Src::Intermediate) {
            return self.read_ints(r);
        }
        if self.in_general_trace && !r.shape_const {
            self.capture_deferral = Some(CaptureDeferral::HostData);
            return Err(
                "MLX: data-dependent runtime shape cannot be read in a general trace".to_string(),
            );
        }
        if let Some(values) = self.host_i64.get(&r.name) {
            return Ok(values.clone());
        }
        let a = self.resolve(r)?;
        if r.shape_const && self.host_shape_ops_enabled() && self.size_of(a) <= 64 {
            return self.with_shape_stream(|ctx| ctx.read_ints_array(a));
        }
        self.read_ints_array(a)
    }

    pub(super) fn read_ints_array(&mut self, a: mlxsys::mlx_array) -> Result<Vec<i64>, MlxError> {
        let a = self.astype(a, mlxsys::mlx_dtype__MLX_INT64)?;
        let a = self.contiguous_eval_const(a)?;
        let n = self.size_of(a);
        if n == 0 {
            return Ok(Vec::new());
        }
        let p = unsafe { mlxsys::mlx_array_data_int64(a) };
        if p.is_null() {
            return Ok(Vec::new());
        }
        Ok(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
    }

    /// Evaluate a 0-d/1-element integer array and read its scalar value host-side (int32 or int64).
    /// Used by the eager GQA path to recover `total_sequence_length` (an in-graph scalar) so the
    /// valid-past length becomes a known integer for static slice bounds. This forces a small
    /// mid-graph eval, mirroring the host-computed ops (Det/NonZero/Unique via `contiguous_eval`).
    pub fn read_scalar_i64(&mut self, a: mlxsys::mlx_array) -> Result<i64, MlxError> {
        let dt = self.dtype_of(a);
        let a = if dt == mlxsys::mlx_dtype__MLX_INT64 {
            a
        } else {
            self.astype(a, mlxsys::mlx_dtype__MLX_INT64)?
        };
        let a = self.contiguous_eval(a)?;
        let mut v: i64 = 0;
        let rc = unsafe { mlxsys::mlx_array_item_int64(&mut v, a) };
        if rc != 0 {
            return Err("mlx_array_item_int64 failed".to_string());
        }
        Ok(v)
    }

    /// In-place KV write: functional `slice_update` of `update` into `src` over `[start, stop)`
    /// (unit stride). Returns the full-shape updated buffer (the untouched region carries `src`'s
    /// data through), matching the runtime's fixed-capacity shared KV buffer contract.
    pub fn slice_update(
        &mut self,
        src: mlxsys::mlx_array,
        update: mlxsys::mlx_array,
        start: &[i32],
        stop: &[i32],
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let strides = vec![1i32; start.len()];
        self.emit(|res, s| unsafe {
            mlxsys::mlx_slice_update(
                res,
                src,
                update,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                s,
            )
        })
    }

    pub(crate) fn run_empty_scan_template(
        &mut self,
        body: &SubgraphDesc,
        inputs: &[mlxsys::mlx_array],
    ) -> Result<Vec<mlxsys::mlx_array>, MlxError> {
        let previous = std::mem::replace(&mut self.empty_scan_template, true);
        let result = self.run_subgraph(body, inputs);
        self.empty_scan_template = previous;
        result
    }

    /// Translate a control-flow body subgraph inline: bind its formal inputs to `inputs` (positional),
    /// dispatch every body node through the registry (implicit inputs fall through to the enclosing
    /// env), collect + return the arrays bound to the body's formal outputs, then restore the env.
    /// Faithful port of the C++ `TranslationContext::RunSubgraph`.
    pub fn run_subgraph(
        &mut self,
        sg: &SubgraphDesc,
        inputs: &[mlxsys::mlx_array],
    ) -> Result<Vec<mlxsys::mlx_array>, MlxError> {
        if inputs.len() != sg.input_names.len() {
            return Err(format!(
                "MLX RunSubgraph: input arity mismatch for body '{}'",
                sg.attr_name
            ));
        }
        // Names this body binds (formal inputs + every produced output); snapshot shadowed outer ones.
        let mut body_names: std::collections::HashSet<String> = std::collections::HashSet::new();
        for nm in &sg.input_names {
            if !nm.is_empty() {
                body_names.insert(nm.clone());
            }
        }
        for node in &sg.nodes {
            for o in &node.outputs {
                if !o.name.is_empty() {
                    body_names.insert(o.name.clone());
                }
            }
        }
        let mut saved: HashMap<String, mlxsys::mlx_array> = HashMap::new();
        for nm in &body_names {
            if let Some(&a) = self.env.get(nm) {
                saved.insert(nm.clone(), a);
            }
        }
        // Formal inputs shadow outer bindings and must not inherit frozen or host-int64 provenance.
        let mut saved_frozen = HashMap::new();
        let mut saved_host_i64 = HashMap::new();
        for name in &body_names {
            if let Some(key) = self.frozen_views.remove(name) {
                saved_frozen.insert(name.clone(), key);
            }
            if let Some(values) = self.host_i64.remove(name) {
                saved_host_i64.insert(name.clone(), values);
            }
        }
        // Bind formal inputs, then translate the body in topological order.
        for (i, nm) in sg.input_names.iter().enumerate() {
            if !nm.is_empty() {
                self.env.insert(nm.clone(), inputs[i]);
            }
        }
        self.subgraph_depth += 1;
        let body_result = (|| -> Result<Vec<mlxsys::mlx_array>, MlxError> {
            for node in &sg.nodes {
                crate::registry::translate(self, node)?;
            }
            // Collect the body's formal outputs (before restoring the env).
            let mut outs = Vec::with_capacity(sg.output_names.len());
            for on in &sg.output_names {
                match self.env.get(on) {
                    Some(&a) => outs.push(a),
                    None => {
                        return Err(format!(
                            "MLX RunSubgraph: body '{}' did not produce output {on}",
                            sg.attr_name
                        ));
                    }
                }
            }
            Ok(outs)
        })();
        self.subgraph_depth -= 1;
        // Restore the enclosing scope (even if a body node returned an error).
        for nm in &body_names {
            self.env.remove(nm);
            self.frozen_views.remove(nm);
            self.host_i64.remove(nm);
        }
        self.frozen_views.extend(saved_frozen);
        self.host_i64.extend(saved_host_i64);
        for (k, v) in saved {
            self.env.insert(k, v);
        }
        body_result
    }
}
