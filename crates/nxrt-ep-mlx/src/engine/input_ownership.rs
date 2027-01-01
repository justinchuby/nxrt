use super::*;

impl<'a> TranslationContext<'a> {
    pub(super) fn must_own_unregistered_inputs(&self) -> bool {
        self.shadow
            .is_some_and(crate::shadow::ShadowPipeline::is_run_active)
            && !self.plan.uses_synchronous_zero_copy_inputs()
    }

    pub(super) fn can_shadow_emit_inputs(&self) -> bool {
        self.must_own_unregistered_inputs()
            && !self.plan.narrow_shared_kv
            && !self.plan.uses_synchronous_zero_copy_inputs()
            && !self.plan.requires_cpu_stream
    }

    /// Prepare a zero-copy GPU destination array for a packed SSM output (state or capture).
    /// In a general compiled trace, reads the synthetic destination closure input supplied by
    /// `compiled::apply`. In eager execution, wraps ORT's page-aligned output tensor (reusing a
    /// persistent 2-slot VM wrap once warm) into `unowned_input_arena`.
    pub(crate) fn try_prepare_direct_output(
        &mut self,
        output: &OutRef,
        shape: &[i32],
        expected_otype: ort::ONNXTensorElementDataType,
        expected_mlx_dt: mlxsys::mlx_dtype,
    ) -> Result<Option<mlxsys::mlx_array>, MlxError> {
        if self.subgraph_depth != 0 || !self.plan.scatter_stats.can_direct_write_output(output) {
            return Ok(None);
        }
        if self.in_general_trace {
            let key = direct_gdn_dst_key(&output.name);
            let Some(dst) = self.env_get(&key) else {
                return Ok(None);
            };
            if self.dtype_of(dst) == expected_mlx_dt && self.shape_of(dst) == shape {
                self.direct_written_outputs
                    .insert(output.name.clone(), (0, 0));
                return Ok(Some(dst));
            }
            return Ok(None);
        }
        let shadow_active = self
            .shadow
            .is_some_and(crate::shadow::ShadowPipeline::may_shadow);
        if self.in_compiled_trace
            || self.ort_api.is_null()
            || self.kctx.is_null()
            || crate::device::enabled()
            || output.otype != expected_otype
            || (shadow_active
                && (!self
                    .plan
                    .graph_output_ctx_indices
                    .contains(&output.ctx_index)
                    || self
                        .plan
                        .output_consumer_counts
                        .get(&output.ctx_index)
                        .copied()
                        .unwrap_or(0)
                        != 0))
            || self.direct_written_outputs.contains_key(&output.name)
        {
            return Ok(None);
        }
        let Some(byte_len) = checked_i32_tensor_storage_bytes(shape, output.otype) else {
            return Ok(None);
        };
        if byte_len == 0 {
            return Ok(None);
        }
        let api = unsafe { &*self.ort_api };
        let shape64: Vec<i64> = shape.iter().map(|&d| i64::from(d)).collect();
        let mut out_val: *mut ort::OrtValue = std::ptr::null_mut();
        let st = unsafe {
            api.KernelContext_GetOutput.unwrap()(
                self.kctx,
                output.ctx_index,
                shape64.as_ptr(),
                shape64.len(),
                &mut out_val,
            )
        };
        if !st.is_null() {
            unsafe { api.ReleaseStatus.unwrap()(st) };
            return Ok(None);
        }
        let mut dst_ptr: *mut c_void = std::ptr::null_mut();
        let st = unsafe { api.GetTensorMutableData.unwrap()(out_val, &mut dst_ptr) };
        if !st.is_null() {
            unsafe { api.ReleaseStatus.unwrap()(st) };
            return Ok(None);
        }
        let dst_addr = dst_ptr as usize;
        let overlaps_direct =
            self.direct_written_outputs
                .values()
                .any(|&(other_addr, other_len)| {
                    other_len > 0
                        && crate::shadow::ranges_overlap(dst_addr, byte_len, other_addr, other_len)
                });
        if dst_ptr.is_null()
            || !dst_addr.is_multiple_of(16384)
            || self.direct_written_dst_ptrs.contains(&dst_addr)
            || overlaps_direct
        {
            return Ok(None);
        }
        // Never write directly into a buffer that overlaps any input of this subgraph.
        // Cache input address ranges once per Compute call to avoid O(layers * inputs) ORT FFI calls.
        let Some(ranges) = self.ensure_ctx_input_addr_ranges() else {
            return Ok(None);
        };
        if ranges.iter().any(|&(_, in_addr, in_bytes)| {
            crate::shadow::ranges_overlap(dst_addr, byte_len, in_addr, in_bytes.max(1))
        }) {
            return Ok(None);
        }
        // Invalidate/materialize any overlapping shadow entries BEFORE exposing the destination
        // buffer to the lazy primitive: an eager mid-graph consumer such as `NonZero` on output 0
        // can trigger evaluation during translation, before `finish_boundary` runs. Doing this only
        // at `finish_boundary` would allow a partial-overlap shadow materialization to clobber the
        // already-evaluated direct write.
        if let Some(shadow) = self.shadow {
            shadow.invalidate_overlap(dst_addr, byte_len)?;
        }
        let retained = if let Some((array, _)) = self.plan.output_wraps.unmanaged_slots(
            output.ctx_index,
            dst_ptr as *const c_void,
            shape,
            expected_mlx_dt,
            2,
        ) {
            array.retained()?
        } else {
            let arr = Array::from_data_managed(dst_ptr as *const c_void, shape, expected_mlx_dt);
            if !std::ptr::eq(arr.data_bytes().cast(), dst_ptr as *const c_void) {
                return Ok(None);
            }
            arr
        };
        let raw = self.retain_registered_input_wrap(
            dst_ptr as *const c_void,
            shape,
            output.otype,
            retained,
        );
        self.direct_written_outputs
            .insert(output.name.clone(), (dst_addr, byte_len));
        self.direct_written_dst_ptrs.insert(dst_addr);
        Ok(Some(raw))
    }

    pub(super) fn retain_initializers_for_shadow(&self) -> bool {
        self.shadow
            .is_some_and(crate::shadow::ShadowPipeline::may_shadow)
    }

    pub(super) fn record_unowned_borrow(&mut self, data: *const c_void, bytes: Option<usize>) {
        self.borrowed_runtime_inputs = true;
        match bytes {
            Some(byte_len) if !data.is_null() && byte_len > 0 => {
                let range = (data as usize, byte_len);
                if !self.unowned_borrowed_ranges.contains(&range) {
                    self.unowned_borrowed_ranges.push(range);
                }
            }
            Some(_) => {}
            None => {
                self.unowned_borrow_unknown_len = true;
            }
        }
    }

    pub(super) fn retain_registered_input_wrap(
        &mut self,
        data: *const c_void,
        ishape: &[i32],
        dtype: u32,
        retained: Array,
    ) -> mlxsys::mlx_array {
        let bytes = checked_i32_tensor_storage_bytes(ishape, dtype);
        let wrapped_ptr: *const c_void = retained.data_bytes().cast();
        let raw = retained.as_raw();
        // Synchronous caller-backed wraps stay in `unowned_input_arena` so failed
        // eval proves stream sync before returning to the caller and never
        // quarantines mutable buffers.
        self.record_unowned_borrow(data, bytes);
        if !wrapped_ptr.is_null() && !std::ptr::eq(wrapped_ptr, data) {
            self.record_unowned_borrow(wrapped_ptr, bytes);
        }
        self.unowned_input_arena.push(retained);
        raw
    }

    pub(super) fn keep_runtime_input(
        &mut self,
        data: *const c_void,
        shape: &[i32],
        dtype: u32,
    ) -> mlxsys::mlx_array {
        let bytes = checked_i32_tensor_storage_bytes(shape, dtype);
        // While a non-PagedAttention shadowed run is active, ALWAYS copy unregistered host inputs
        // into MLX-owned storage so async batches and failure quarantine never reference unowned
        // caller memory. PagedAttention plans stay synchronous (`!can_shadow_emit_inputs()`) and
        // keep large zero-copy KV buffers in `unowned_input_arena` (never quarantined).
        if self.must_own_unregistered_inputs() || bytes.is_some_and(|b| b <= 4096) {
            let arr = Array::from_data(data, shape, mlx_dtype_from_onnx(dtype));
            self.keep_input(arr)
        } else {
            let arr = Array::from_data_managed(data, shape, mlx_dtype_from_onnx(dtype));
            let raw = arr.as_raw();
            if !data.is_null() && std::ptr::eq(arr.data_bytes().cast(), data) {
                self.record_unowned_borrow(data, bytes);
                self.unowned_input_arena.push(arr);
            } else {
                self.input_arena.push(arr);
            }
            raw
        }
    }

    pub(crate) fn initializer_view(
        &mut self,
        input: &TensorRef,
        data: *const c_void,
        shape: &[i32],
        dtype: mlxsys::mlx_dtype,
    ) -> Result<Array, MlxError> {
        if input.source == Src::Initializer
            && let Some(init) = &input.init
            && let Some(shared) =
                crate::shared_initializers::get_view(init, shape, dtype, self.resources)?
        {
            let handle = shared.array.retained()?;
            self.plan.shared_initializers.push(shared);
            return Ok(handle);
        }
        let retain = self.retain_initializers_for_shadow();
        self.resources
            .with_scope(crate::resources::Class::Weights, || {
                Ok(initializer_array(input, data, shape, dtype, retain))
            })
    }

    pub(crate) fn derived_initializer_array(
        &mut self,
        input: &TensorRef,
        data: &[u8],
        shape: &[i32],
        dtype: u32,
    ) -> Result<Array, MlxError> {
        if input.source == Src::Initializer
            && let Some(shared) =
                crate::shared_initializers::get_derived(data, shape, dtype, self.resources)?
        {
            let handle = shared.array.retained()?;
            self.plan.shared_initializers.push(shared);
            return Ok(handle);
        }
        self.resources
            .with_scope(crate::resources::Class::Weights, || {
                Ok(Array::from_data(
                    data.as_ptr().cast(),
                    shape,
                    mlx_dtype_from_onnx(dtype),
                ))
            })
    }

    /// Borrow an arena-owned intermediate from this graph translation.
    pub fn temporary_get(&self, key: &str) -> Option<mlxsys::mlx_array> {
        self.temporary_arrays.get(key).copied()
    }

    /// Share an already arena-owned intermediate until the evaluation boundary.
    pub fn temporary_put(&mut self, key: String, value: mlxsys::mlx_array) {
        self.temporary_arrays.insert(key, value);
    }

    /// Bind a node output name to a produced MLX array (visible to downstream nodes and CopyOut).
    pub fn bind(&mut self, o: &OutRef, a: mlxsys::mlx_array) {
        self.env.insert(o.name.clone(), a);
        if let Some(format) = crate::ops::float8::Format::from_onnx(o.otype) {
            self.float8_formats.insert(o.name.clone(), format);
        } else {
            self.float8_formats.remove(&o.name);
        }
        self.frozen_views.remove(&o.name);
        self.host_i64.remove(&o.name);
    }

    /// Bind a node output name to a host-known int64 array and retain its host values so
    /// downstream shape ops (`Gather`, `Range`, etc.) avoid synchronous mid-graph MLX evals.
    pub fn bind_host_i64(&mut self, o: &OutRef, values: Vec<i64>, shape: &[i32]) {
        let out = self.from_host_i64(&values, shape);
        self.bind(o, out);
        if !o.name.is_empty() {
            self.host_i64.insert(o.name.clone(), values);
        }
    }

    /// Return cached host-known int64 values for an intermediate produced by `bind_host_i64`.
    pub fn host_i64(&self, r: &TensorRef) -> Option<&[i64]> {
        if matches!(r.source, Src::Intermediate) {
            self.host_i64.get(&r.name).map(Vec::as_slice)
        } else {
            None
        }
    }

    pub(super) fn boundary_array(
        &mut self,
        o: &OutRef,
        a: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        if let Some(format) = crate::ops::float8::Format::from_onnx(o.otype) {
            if self.float8_formats.get(&o.name) != Some(&format)
                || self.dtype_of(a) != mlxsys::mlx_dtype__MLX_UINT8
            {
                return Err(format!(
                    "MLX: FP8 output {} is not a matching byte payload; route encoded outputs through the FP8 quantizer",
                    o.name
                ));
            }
            Ok(a)
        } else {
            self.astype(a, mlx_dtype_from_onnx(o.otype))
        }
    }

    pub(crate) fn binary_scale_fact(&self, input: &TensorRef) -> Option<bool> {
        self.plan
            .binary_scale_facts
            .get(&input.binary_scale_binding_key()?)
            .copied()
    }

    pub(crate) fn remember_binary_scale_fact(&mut self, input: &TensorRef, value: bool) {
        if let Some(key) = input.binary_scale_binding_key() {
            self.plan.binary_scale_facts.insert(key, value);
        }
    }

    /// Validate the actual runtime storage before a handler borrows host bytes.
    pub(crate) fn validate_host_input_extent(
        &self,
        input: &TensorRef,
        expected: usize,
        operation: &str,
    ) -> Result<(), MlxError> {
        if input.source == Src::Initializer
            && let Some(storage) = input.init.as_ref().and_then(|init| init.owned.as_ref())
            && storage.len() != expected
        {
            return Err(format!(
                "{operation}: owned initializer {} has {} bytes, expected {expected}",
                input.name,
                storage.len()
            ));
        }
        if input.source == Src::CtxInput {
            let value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
            let api = unsafe { &*self.ort_api };
            let size = api.GetTensorSizeInBytes.ok_or_else(|| {
                format!("{operation}: live immutable inputs require GetTensorSizeInBytes")
            })?;
            let mut actual = 0;
            ort_status(api, unsafe { size(value, &mut actual) }, operation)?;
            if actual != expected {
                return Err(format!(
                    "{operation}: input {} has {actual} bytes, expected {expected}",
                    input.name
                ));
            }
        }
        Ok(())
    }

    /// Prove that a value comes from immutable initializer data, excluding shape-derived data.
    pub fn frozen_key(&self, input: &TensorRef) -> Option<String> {
        if input.is_constant_initializer() {
            Some(format!("leaf:{:?}", input.cache_key()))
        } else if input.source == Src::Intermediate {
            self.frozen_views.get(&input.name).cloned()
        } else {
            None
        }
    }

    /// Propagate only unary views with immutable data and fixed operator attributes.
    pub fn track_frozen_view(&mut self, node: &NodeDesc) {
        if !matches!(node.domain.as_str(), "" | "ai.onnx")
            || node.inputs.len() != 1
            || node.outputs.len() != 1
        {
            return;
        }
        if !matches!(node.op_type.as_str(), "Identity" | "Cast" | "Transpose") {
            return;
        }
        let Some(origin) = self.frozen_key(&node.inputs[0]) else {
            return;
        };
        let key = match node.op_type.as_str() {
            "Identity" => origin,
            "Cast" => format!("cast({origin},{})", node.outputs[0].otype),
            "Transpose" => format!("transpose({origin},{:?})", node.int_arrays.get("perm")),
            _ => unreachable!(),
        };
        self.frozen_views.insert(node.outputs[0].name.clone(), key);
    }

    /// Retain one contiguous layout of proven immutable data for repeated executions.
    pub fn cache_contiguous(
        &mut self,
        key: String,
        a: mlxsys::mlx_array,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        if let Some(cached) = self.cache_get(&key) {
            return Ok(cached);
        }
        self.build_cached(key, crate::resources::Class::Weights, |ctx| {
            let mut raw = unsafe { mlxsys::mlx_array_new() };
            let rc = unsafe { mlxsys::mlx_contiguous(&mut raw, a, false, ctx.stream) };
            let packed = Array::from_raw(raw);
            if rc != 0 {
                return Err("MLX frozen layout packing failed".into());
            }
            Ok(packed)
        })
    }
}
