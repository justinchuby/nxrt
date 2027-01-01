use super::*;

impl<'a> TranslationContext<'a> {
    pub fn write_back_input_rows(
        &mut self,
        input: &TensorRef,
        a: mlxsys::mlx_array,
        axis: usize,
        rows: &[usize],
        output: Option<&OutRef>,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let a = self.contiguous(a)?;
        self.env.insert(input.name.clone(), a);
        self.frozen_views.remove(&input.name);
        if input.source == Src::CtxInput {
            let value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
            let array = std::mem::ManuallyDrop::new(Array::from_raw(a));
            if crate::device::assign(unsafe { &*self.ort_api }, value, &array)? {
                return Ok(a);
            }
        }
        match input.source {
            Src::CtxInput => {
                let (data, shape, _) = self.read_ctx_input(input.ctx_index)?;
                let arr = std::mem::ManuallyDrop::new(Array::from_raw(a));
                let ranges = input_writeback_ranges(&shape, arr.itemsize(), axis, rows)?;
                if arr.shape() != shape {
                    return Err(format!(
                        "MLX: input writeback {} shape {:?} differs from input {shape:?}; preserve input geometry for in-place updates",
                        input.name,
                        arr.shape()
                    ));
                }
                if let Some(output) = output.filter(|out| !out.name.is_empty())
                    && !rows.is_empty()
                {
                    let axis_len = shape[axis] as usize;
                    let first = rows.iter().map(|row| row % axis_len).min().unwrap();
                    let last = rows.iter().map(|row| row % axis_len).max().unwrap();
                    // Copy the enclosing row interval in every slab only when ORT actually
                    // aliases this output to the input. All other rows are unchanged.
                    self.kv_deltas.insert(
                        output.name.clone(),
                        DeltaWrite {
                            axis,
                            offset: first as i64,
                            count: (last - first + 1) as i64,
                            alias_ptr: data as usize,
                            full_len: 0,
                        },
                    );
                }
                self.input_writebacks.push(InputWriteback {
                    destination: data as *mut c_void,
                    array: a,
                    copies: ranges.into_iter().map(|r| (r.clone(), r.start)).collect(),
                });
            }
            Src::Intermediate => {}
            _ => return Err("MLX: cannot write back an immutable input".to_string()),
        }
        Ok(a)
    }

    /// Publish small packed cache updates without rooting a full functional scatter.
    pub fn write_back_input_patches(
        &mut self,
        input: &TensorRef,
        updated: mlxsys::mlx_array,
        patches: mlxsys::mlx_array,
        rows: &[usize],
        output: Option<&OutRef>,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        self.env.insert(input.name.clone(), updated);
        self.frozen_views.remove(&input.name);
        if input.source == Src::Intermediate {
            return Ok(updated);
        }
        if input.source != Src::CtxInput {
            return Err("MLX: cache patches require a mutable runtime input".into());
        }
        let value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
        let array = std::mem::ManuallyDrop::new(Array::from_raw(updated));
        if crate::device::assign(unsafe { &*self.ort_api }, value, &array)? {
            return Ok(updated);
        }
        let (data, shape, dtype) = self.read_ctx_input(input.ctx_index)?;
        let patches = self.contiguous(patches)?;
        let array = std::mem::ManuallyDrop::new(Array::from_raw(patches));
        if shape.len() != 4 || array.dtype() != mlx_dtype_from_onnx(dtype) {
            return Err(
                "MLX: cache patches must preserve the rank-4 input dtype and geometry".into(),
            );
        }
        let row_bytes = (shape[2] as usize)
            .checked_mul(shape[3] as usize)
            .and_then(|v| v.checked_mul(array.itemsize()))
            .ok_or("MLX: cache patch row size exceeds address space")?;
        if rows.len().checked_mul(row_bytes) != Some(array.size() * array.itemsize()) {
            return Err("MLX: cache patch storage must contain one complete row per slot".into());
        }
        let slots = (shape[0] as usize)
            .checked_mul(shape[1] as usize)
            .ok_or("MLX: cache slot count exceeds address space")?;
        if rows.iter().any(|&r| r >= slots) {
            return Err("MLX: cache patch slot exceeds the input cache capacity".into());
        }
        if let Some(output) = output.filter(|o| o.external && !o.name.is_empty()) {
            let api = unsafe { &*self.ort_api };
            let mut value = std::ptr::null_mut();
            ort_status(
                api,
                unsafe {
                    (api.KernelContext_GetOutput.unwrap())(
                        self.kctx,
                        output.ctx_index,
                        shape.as_ptr(),
                        shape.len(),
                        &mut value,
                    )
                },
                "KernelContext_GetOutput for cache patches",
            )?;
            if value.is_null() {
                return Err(
                    "MLX: ORT returned no requested cache output; check output bindings".into(),
                );
            }
            let (destination, output_shape, output_dtype) = read_ort_tensor_raw(api, value)?;
            if output_shape != shape || output_dtype != dtype {
                return Err(
                    "MLX: cache output binding must preserve the input shape and dtype".into(),
                );
            }
            if destination == data {
                self.patched_alias_outputs.insert(output.name.clone());
            }
        }
        let copies = rows
            .iter()
            .enumerate()
            .map(|(i, &row)| (i * row_bytes..(i + 1) * row_bytes, row * row_bytes))
            .collect();
        self.input_writebacks.push(InputWriteback {
            destination: data as *mut c_void,
            array: patches,
            copies,
        });
        Ok(updated)
    }

    /// Return true when a `PagedAttention` KV cache input is exclusively consumed by this node
    /// and its sole output aliases the host input buffer, so `write_back_input_patches` will
    /// patch the host buffer directly and never read or copy out a full-cache `mlx_scatter_single`.
    pub fn can_skip_scattered_cache(
        &self,
        input: &TensorRef,
        output: Option<&OutRef>,
    ) -> Result<bool, MlxError> {
        if self.in_compiled_trace
            || self.in_general_trace
            || input.constant
            || self.ort_api.is_null()
            || self.kctx.is_null()
            || input.source != Src::CtxInput
        {
            return Ok(false);
        }
        let Some(output) = output.filter(|o| o.external && !o.name.is_empty()) else {
            return Ok(false);
        };
        let stats = &self.plan.scatter_stats;
        if stats.input_name_uses.get(&input.name).copied().unwrap_or(0) != 1
            || stats
                .ctx_input_uses
                .get(&input.ctx_index)
                .copied()
                .unwrap_or(0)
                != 1
            || stats
                .input_name_uses
                .get(&output.name)
                .copied()
                .unwrap_or(0)
                != 0
            || stats
                .ext_output_ctx_uses
                .get(&output.ctx_index)
                .copied()
                .unwrap_or(0)
                != 1
        {
            return Ok(false);
        }
        let api = unsafe { &*self.ort_api };
        let input_value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
        if crate::device::enabled() && crate::device::array(api, input_value)?.is_some() {
            return Ok(false);
        }
        let (data, shape, dtype) = self.read_ctx_input(input.ctx_index)?;
        if data.is_null() || shape.len() != 4 {
            return Ok(false);
        }
        let mut out_val = std::ptr::null_mut();
        ort_status(
            api,
            unsafe {
                (api.KernelContext_GetOutput.unwrap())(
                    self.kctx,
                    output.ctx_index,
                    shape.as_ptr(),
                    shape.len(),
                    &mut out_val,
                )
            },
            "KernelContext_GetOutput for cache scatter skip",
        )?;
        if out_val.is_null() {
            return Ok(false);
        }
        let (destination, output_shape, output_dtype) = read_ort_tensor_raw(api, out_val)?;
        Ok(destination == data && output_shape == shape && output_dtype == dtype)
    }

    /// Return true when an INT8 paged KV cache input is a zero-copy unified-memory view of its
    /// ORT host buffer and the corresponding output aliases that exact buffer, making an in-place
    /// GPU scatter (`ort_mlx_int8_scatter_kv`) sound without a host writeback.
    pub fn can_gpu_scatter_kv_inplace(
        &mut self,
        input: &TensorRef,
        array: mlxsys::mlx_array,
        rows: &[usize],
        output: Option<&OutRef>,
    ) -> Result<bool, MlxError> {
        if self.in_compiled_trace
            || self.in_general_trace
            || input.constant
            || self.ort_api.is_null()
            || self.kctx.is_null()
            || input.source != Src::CtxInput
            || rows.is_empty()
        {
            return Ok(false);
        }
        let Some(output) = output.filter(|o| o.external && !o.name.is_empty()) else {
            return Ok(false);
        };
        if self.patched_alias_outputs.contains(&output.name) {
            return Ok(false);
        }
        let stats = &self.plan.scatter_stats;
        let input_name_uses = stats.input_name_uses.get(&input.name).copied().unwrap_or(0);
        let ctx_input_uses = stats
            .ctx_input_uses
            .get(&input.ctx_index)
            .copied()
            .unwrap_or(0);
        let output_internal_uses = stats
            .input_name_uses
            .get(&output.name)
            .copied()
            .unwrap_or(0);
        let ext_output_uses = stats
            .ext_output_ctx_uses
            .get(&output.ctx_index)
            .copied()
            .unwrap_or(0);
        if input_name_uses != 1
            || ctx_input_uses != 1
            || output_internal_uses != 0
            || ext_output_uses != 1
        {
            return Ok(false);
        }
        let api = unsafe { &*self.ort_api };
        let input_value = read_ctx_input_value(self.ort_api, self.kctx, input.ctx_index)?;
        if crate::device::enabled() && crate::device::array(api, input_value)?.is_some() {
            return Ok(false);
        }
        let (data, shape, dtype) = self.read_ctx_input(input.ctx_index)?;
        if data.is_null()
            || !(data as usize).is_multiple_of(16)
            || shape.len() != 4
            || shape[0] <= 0
            || shape[1] != 256
            || shape[2] != 4
            || shape[3] != 256
            || dtype != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
            || self.dtype_of(array) != mlxsys::mlx_dtype__MLX_INT8
        {
            return Ok(false);
        }
        let mut available = false;
        let mut row_contiguous = false;
        if unsafe { mlxsys::_mlx_array_is_available(&mut available, array) } != 0
            || !available
            || unsafe { mlxsys::_mlx_array_is_row_contiguous(&mut row_contiguous, array) } != 0
            || !row_contiguous
        {
            return Ok(false);
        }
        let arr_ptr = unsafe { mlxsys::mlx_array_data_int8(array) as *const c_void };
        if arr_ptr != data {
            return Ok(false);
        }
        let Some(slots) = (shape[0] as usize).checked_mul(shape[1] as usize) else {
            return Ok(false);
        };
        if rows.iter().any(|&r| r >= slots) {
            return Ok(false);
        }
        let Some(input_bytes) = checked_tensor_storage_bytes(&shape, dtype) else {
            return Ok(false);
        };
        // Ensure no other ctx input in this partition aliases or overlaps the cache host buffer.
        let Some(ranges) = self.ensure_ctx_input_addr_ranges() else {
            return Ok(false);
        };
        if ranges
            .iter()
            .any(|&(other_ctx_idx, other_addr, other_bytes)| {
                other_ctx_idx != input.ctx_index
                    && other_bytes > 0
                    && crate::shadow::ranges_overlap(
                        data as usize,
                        input_bytes,
                        other_addr,
                        other_bytes,
                    )
            })
        {
            return Ok(false);
        }
        let api = unsafe { &*self.ort_api };
        let mut value = std::ptr::null_mut();
        ort_status(
            api,
            unsafe {
                (api.KernelContext_GetOutput.unwrap())(
                    self.kctx,
                    output.ctx_index,
                    shape.as_ptr(),
                    shape.len(),
                    &mut value,
                )
            },
            "KernelContext_GetOutput for GPU KV scatter",
        )?;
        if value.is_null() {
            return Ok(false);
        }
        let (destination, output_shape, output_dtype) = read_ort_tensor_raw(api, value)?;
        Ok(destination == data && output_shape == shape && output_dtype == dtype)
    }

    /// Record that `input` (and its aliased `output`) is being updated in place on the GPU by
    /// `root`, synchronizing shadow overlaps and tracking the borrowed host range.
    pub fn mark_gpu_scattered_kv(
        &mut self,
        input: &TensorRef,
        array: mlxsys::mlx_array,
        output: Option<&OutRef>,
        root: mlxsys::mlx_array,
    ) -> Result<(), MlxError> {
        self.env.insert(input.name.clone(), array);
        self.frozen_views.remove(&input.name);
        self.borrowed_runtime_inputs = true;
        if !self.gpu_scatter_roots.iter().any(|r| r.ctx == root.ctx) {
            self.gpu_scatter_roots.push(root);
        }
        let (data, shape, dtype) = self.read_ctx_input(input.ctx_index)?;
        let bytes = checked_tensor_storage_bytes(&shape, dtype);
        if let Some(byte_len) = bytes
            && !data.is_null()
            && byte_len > 0
            && let Some(shadow) = self.shadow
        {
            shadow.invalidate_overlap(data as usize, byte_len)?;
        }
        self.record_unowned_borrow(data, bytes);
        if let Some(output) = output.filter(|o| o.external && !o.name.is_empty()) {
            self.patched_alias_outputs.insert(output.name.clone());
            self.gpu_scattered_outputs.insert(output.name.clone());
        }
        Ok(())
    }
}
