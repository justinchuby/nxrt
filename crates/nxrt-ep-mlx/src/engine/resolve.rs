use super::*;

impl<'a> TranslationContext<'a> {
    /// Resolve a node input to a raw MLX array handle (intermediate env / wrapped ctx input /
    /// cached-or-wrapped initializer). Faithful port of `TranslationContext::Resolve`.
    pub fn resolve(&mut self, r: &TensorRef) -> Result<mlxsys::mlx_array, MlxError> {
        match r.source {
            Src::Intermediate => self
                .env
                .get(&r.name)
                .copied()
                .ok_or_else(|| format!("MLX: missing intermediate {}", r.name)),
            Src::CtxInput => {
                if r.constant
                    && let Some(a) = self.plan.cache.get(&r.name)
                {
                    return Ok(a.as_raw());
                }
                if let Some(a) = self.env.get(&r.name) {
                    return Ok(*a);
                }
                let value = read_ctx_input_value(self.ort_api, self.kctx, r.ctx_index)?;
                if let Some(array) = crate::device::array(unsafe { &*self.ort_api }, value)? {
                    if r.constant {
                        let raw = array.as_raw();
                        self.plan.cache.insert(r.name.clone(), array);
                        return Ok(raw);
                    }
                    let raw = self.keep_input(array);
                    self.env.insert(r.name.clone(), raw);
                    return Ok(raw);
                }
                let (data, shape, dtype) = self.read_ctx_input(r.ctx_index)?;
                if !crate::registry::is_movable(dtype) {
                    return Err(format!(
                        "MLX: tensor payload dtype {dtype} has no MLX representation"
                    ));
                }
                let ishape: Vec<i32> = shape
                    .iter()
                    .map(|&d| dim_i32(d))
                    .collect::<Result<_, _>>()?;
                if let Some(imported) = self.resources.try_import_immutable_input(
                    r.ctx_index,
                    &ishape,
                    mlx_dtype_from_onnx(dtype),
                    &mut self.plan.immutable_inputs,
                )? {
                    if r.constant {
                        // The ABI classified this boundary as an immutable
                        // initializer. Preserve the ordinary constant cache used
                        // by compiled prologues, retaining the imported owner
                        // rather than copying its payload or re-querying each run.
                        let borrowed = std::mem::ManuallyDrop::new(Array::from_raw(imported));
                        self.plan.cache.insert(r.name.clone(), borrowed.retained()?);
                    } else {
                        self.env.insert(r.name.clone(), imported);
                    }
                    return Ok(imported);
                }
                if r.constant {
                    if r.init.is_some() && !self.resources.has_native_scopes() {
                        let count = shape
                            .iter()
                            .try_fold(1usize, |count, &dim| {
                                usize::try_from(dim)
                                    .ok()
                                    .and_then(|dim| count.checked_mul(dim))
                            })
                            .ok_or("MLX: invalid immutable initializer shape")?;
                        let bytes = nxrt_ir::DataType::from_onnx(dtype as i32)
                            .and_then(|dtype| dtype.checked_storage_bytes(count))
                            .ok_or("MLX: immutable initializer storage size overflows")?;
                        if bytes != 0 && data.is_null() {
                            return Err("MLX: immutable initializer has null storage".into());
                        }
                        self.validate_host_input_extent(
                            r,
                            bytes,
                            "MLX immutable initializer storage",
                        )?;
                        let payload = if bytes == 0 {
                            &[][..]
                        } else {
                            unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) }
                        };
                        let owned = crate::shared_initializers::own(payload, dtype, &shape)?;
                        let init = InitData {
                            data: owned.as_ptr().cast(),
                            shape: shape.clone(),
                            dtype,
                            count,
                            owned: Some(owned),
                        };
                        if let Some(shared) =
                            crate::shared_initializers::get(&init, &ishape, self.resources)?
                        {
                            let handle = shared.array.retained()?;
                            let raw = handle.as_raw();
                            self.plan.shared_initializers.push(shared);
                            self.plan.cache.insert(r.name.clone(), handle);
                            return Ok(raw);
                        }
                    }
                    // Runtime ctx-input buffers are valid only for this Compute call. Keep the
                    // defensive copy for compatibility with plans built by older ORT behavior.
                    self.build_cached(r.name.clone(), crate::resources::Class::Weights, |_| {
                        Ok(Array::from_data(data, &ishape, mlx_dtype_from_onnx(dtype)))
                    })
                } else {
                    let byte_len = crate::shadow::tensor_byte_len_i32(&ishape, dtype);
                    let shadow_active = self
                        .shadow
                        .is_some_and(crate::shadow::ShadowPipeline::is_run_active);
                    if let Some(shadow) = self.shadow
                        && shadow_active
                    {
                        if let Some((arr, token)) = shadow.lookup(
                            data as usize,
                            byte_len,
                            &ishape,
                            mlx_dtype_from_onnx(dtype),
                        )? {
                            self.consumed_shadow_tokens.push(token);
                            self.consumed_shadow_ctx_indices.insert(r.ctx_index);
                            let raw = self.keep_input(arr);
                            self.env.insert(r.name.clone(), raw);
                            return Ok(raw);
                        }
                        shadow.materialize_if_present(data as usize, byte_len)?;
                    }
                    let wrap = if self.must_own_unregistered_inputs() {
                        // Mutable caller buffers (`InputOwner` guarantees lifetime, not
                        // immutability) must be copied into MLX-owned storage while shadow
                        // pipelining is active so async batches and failed-sync quarantine never
                        // read caller memory after `Session::Run` returns.
                        None
                    } else if self.resources.has_input_backing_api() {
                        self.plan.input_wraps.registered(
                            r.ctx_index,
                            data,
                            &ishape,
                            mlx_dtype_from_onnx(dtype),
                            self.resources,
                        )?
                    } else if self.plan.uses_synchronous_zero_copy_inputs()
                        && checked_i32_tensor_storage_bytes(&ishape, dtype)
                            .is_some_and(|b| b >= 16384)
                        && !data.is_null()
                        && (data as usize).is_multiple_of(16384)
                    {
                        self.plan.input_wraps.unmanaged_slots(
                            r.ctx_index,
                            data,
                            &ishape,
                            mlx_dtype_from_onnx(dtype),
                            2,
                        )
                    } else {
                        None
                    };
                    if self.resources.has_input_backing_api() {
                        crate::trace::tracer().record_input_wrap(
                            r.ctx_index,
                            wrap.as_ref().map(|&(_, created)| created),
                        );
                    }
                    if let Some((array, _)) = wrap {
                        let retained = array.retained()?;
                        let raw = self.retain_registered_input_wrap(data, &ishape, dtype, retained);
                        self.env.insert(r.name.clone(), raw);
                        return Ok(raw);
                    }
                    // Owned small inputs (and unregistered inputs while a shadowed run is active)
                    // can outlive Compute; unshadowed synchronous runs may borrow large inputs
                    // zero-copy inside `unowned_input_arena`.
                    let raw = self.keep_runtime_input(data, &ishape, dtype);
                    self.env.insert(r.name.clone(), raw);
                    Ok(raw)
                }
            }
            Src::Initializer => {
                let init = r
                    .init
                    .as_ref()
                    .ok_or_else(|| format!("MLX: initializer {} has no data", r.name))?;
                if !crate::registry::is_movable(init.dtype) {
                    return Err(format!(
                        "MLX: initializer payload dtype {} has no MLX representation",
                        init.dtype,
                    ));
                }
                // Body-local initializers may legally shadow an outer/other-branch name. Qualify
                // copied body constants by their stable owned allocation so branch specialization
                // cannot reuse a same-named constant from another scope.
                let cache_key = r.cache_key();
                if let Some(a) = self.plan.cache.get(&cache_key) {
                    return Ok(a.as_raw());
                }
                let ishape: Vec<i32> = init
                    .shape
                    .iter()
                    .map(|&d| dim_i32(d))
                    .collect::<Result<_, _>>()?;
                if let Some(shared) =
                    crate::shared_initializers::get(init, &ishape, self.resources)?
                {
                    let handle = shared.array.retained()?;
                    let raw = handle.as_raw();
                    self.plan.shared_initializers.push(shared);
                    self.plan.cache.insert(cache_key, handle);
                    return Ok(raw);
                }
                let retain = self.retain_initializers_for_shadow();
                self.build_cached(cache_key, crate::resources::Class::Weights, |_| {
                    Ok(initializer_array(
                        r,
                        init.data,
                        &ishape,
                        mlx_dtype_from_onnx(init.dtype),
                        retain,
                    ))
                })
            }
            Src::Absent => Err("MLX: absent input".to_string()),
        }
    }

    pub(crate) fn packed4_host(&self, r: &TensorRef) -> Result<Option<HostBytes>, MlxError> {
        if !matches!(r.source, Src::Initializer | Src::CtxInput) {
            return Ok(None);
        }
        if self.in_general_trace || self.in_compiled_trace {
            if r.init
                .as_ref()
                .is_some_and(|init| packed4_signed(init.dtype).is_some())
            {
                return Err("MLX: packed tensor transport cannot be captured".into());
            }
            return Ok(None);
        }
        let host = self.raw_host(r)?;
        Ok(packed4_signed(host.dtype).map(|_| host))
    }

    pub(crate) fn resolve_packed4(&mut self, r: &TensorRef) -> Result<Option<Packed4>, MlxError> {
        let Some(host) = self.packed4_host(r)? else {
            return Ok(None);
        };
        let Some(signed) = packed4_signed(host.dtype) else {
            return Err("MLX: packed tensor metadata lost its logical type".into());
        };
        let shape = host
            .shape
            .iter()
            .map(|&d| dim_i32(d))
            .collect::<Result<Vec<_>, _>>()?;
        let count = if shape.contains(&0) {
            0
        } else {
            shape.iter().try_fold(1usize, |n, &d| {
                n.checked_mul(d as usize)
                    .ok_or("MLX: packed tensor element count overflows")
            })?
        };
        if count != host.count || count > (i32::MAX - 1) as usize {
            return Err(
                "MLX: packed tensor logical count is inconsistent or exceeds int32 limits".into(),
            );
        }
        let bytes = nxrt_ir::DataType::from_onnx(host.dtype as i32)
            .and_then(|dtype| dtype.checked_storage_bytes(count))
            .ok_or("MLX: packed tensor byte count overflows")?;
        if r.source == Src::CtxInput {
            let value = read_ctx_input_value(self.ort_api, self.kctx, r.ctx_index)?;
            let api = unsafe { &*self.ort_api };
            let mut actual_bytes = 0;
            let size_in_bytes = api
                .GetTensorSizeInBytes
                .ok_or("MLX: packed tensors require ORT GetTensorSizeInBytes")?;
            ort_status(
                api,
                unsafe { size_in_bytes(value, &mut actual_bytes) },
                "GetTensorSizeInBytes",
            )?;
            if actual_bytes != bytes {
                return Err("MLX: packed ORT storage size does not match logical shape".into());
            }
        }
        if let Some(owned) = r.init.as_ref().and_then(|init| init.owned.as_ref())
            && owned.len() != bytes
        {
            return Err("MLX: packed initializer byte count does not match logical shape".into());
        }
        if bytes != 0 && host.data.is_null() {
            return Err("MLX: nonempty packed tensor has no payload".into());
        }
        let storage_shape = [bytes as i32];
        let cache_key = format!("{}\0packed4", r.cache_key());
        let data = if let Some(array) = self.plan.cache.get(&cache_key) {
            array.as_raw()
        } else if bytes == 0 {
            self.zeros(&storage_shape, mlxsys::mlx_dtype__MLX_UINT8)?
        } else if r.source == Src::Initializer || r.constant {
            self.build_cached(cache_key, crate::resources::Class::Weights, |_| {
                Ok(Array::from_data(
                    host.data,
                    &storage_shape,
                    mlxsys::mlx_dtype__MLX_UINT8,
                ))
            })?
        } else {
            self.keep_runtime_input(
                host.data,
                &storage_shape,
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
            )
        };
        Ok(Some(Packed4 {
            data,
            shape,
            signed,
        }))
    }

    /// FP8 payloads as uint8 bit patterns of the logical shape. Only decoders may consume them.
    pub(crate) fn resolve_float8(
        &mut self,
        r: &TensorRef,
    ) -> Result<Option<(mlxsys::mlx_array, crate::ops::float8::Format)>, MlxError> {
        if let Some(&format) = self.float8_formats.get(&r.name)
            && let Some(&array) = self.env.get(&r.name)
        {
            return Ok(Some((array, format)));
        }
        if !matches!(r.source, Src::Initializer | Src::CtxInput) {
            return Ok(None);
        }
        if self.in_general_trace || self.in_compiled_trace {
            if r.init
                .as_ref()
                .is_some_and(|init| crate::ops::float8::Format::from_onnx(init.dtype).is_some())
            {
                return Err("MLX: FP8 tensor transport cannot be captured".into());
            }
            return Ok(None);
        }
        let host = self.raw_host(r)?;
        let Some(format) = crate::ops::float8::Format::from_onnx(host.dtype) else {
            return Ok(None);
        };
        let shape = host
            .shape
            .iter()
            .map(|&d| dim_i32(d))
            .collect::<Result<Vec<_>, _>>()?;
        let count = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
            .ok_or("MLX: FP8 tensor element count overflows")?;
        if count != host.count
            || r.init
                .as_ref()
                .and_then(|init| init.owned.as_ref())
                .is_some_and(|owned| owned.len() != count)
        {
            return Err(format!(
                "MLX: FP8 tensor {} has {} payload bytes for shape {:?}; supply one byte per element",
                r.name, host.count, host.shape
            ));
        }
        if count != 0 && host.data.is_null() {
            return Err(format!(
                "MLX: nonempty FP8 tensor {} has a null data pointer; supply its FP8 bytes in the initializer or input buffer",
                r.name
            ));
        }
        let uint8 = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        // Fused FP8 kernels use vector loads; copy rare unaligned payloads into MLX storage.
        let misaligned = !(host.data as usize).is_multiple_of(16);
        let cache_key = format!("{}\0float8", r.cache_key());
        let data = if let Some(array) = self.plan.cache.get(&cache_key) {
            array.as_raw()
        } else if count == 0 {
            self.zeros(&shape, mlxsys::mlx_dtype__MLX_UINT8)?
        } else if r.source == Src::Initializer || r.constant {
            let retain = self.retain_initializers_for_shadow();
            self.build_cached(cache_key, crate::resources::Class::Weights, |_| {
                Ok(if r.source == Src::Initializer && !misaligned {
                    initializer_array(r, host.data, &shape, mlxsys::mlx_dtype__MLX_UINT8, retain)
                } else {
                    Array::from_data(host.data, &shape, mlxsys::mlx_dtype__MLX_UINT8)
                })
            })?
        } else if misaligned {
            let array = Array::from_data(host.data, &shape, mlxsys::mlx_dtype__MLX_UINT8);
            self.keep_input(array)
        } else {
            self.keep_runtime_input(host.data, &shape, uint8)
        };
        Ok(Some((data, format)))
    }

    /// Read a constant/parameter input's HOST bytes at translate time (shape/axes/indices operands).
    /// Handles both a compile-time `Initializer` and a constant/dynamic `CtxInput` (read live from
    /// the kernel context each run). Faithful port of `TranslationContext::RawHost`.
    pub fn raw_host(&self, r: &TensorRef) -> Result<HostBytes, MlxError> {
        match r.source {
            Src::Initializer => {
                let init = r
                    .init
                    .as_ref()
                    .ok_or_else(|| format!("MLX: initializer {} has no data", r.name))?;
                Ok(HostBytes {
                    data: init.data,
                    shape: init.shape.clone(),
                    count: init.count,
                    dtype: init.dtype,
                })
            }

            Src::CtxInput => {
                let (data, shape, dtype) = self.read_ctx_input(r.ctx_index)?;
                if let Some(shadow) = self.shadow {
                    let byte_len = crate::shadow::tensor_byte_len(&shape, dtype);
                    shadow.materialize_if_present(data as usize, byte_len)?;
                }
                if r.is_constant_initializer()
                    && let Some(metadata) = &r.init
                    && (metadata.dtype != dtype || metadata.shape != shape)
                {
                    return Err(format!(
                        "MLX: immutable initializer {} changed dtype/shape from {:?}/{} to {:?}/{}; keep initializer bindings immutable for the compiled plan",
                        r.name, metadata.shape, metadata.dtype, shape, dtype
                    ));
                }
                let count = if shape.contains(&0) {
                    0
                } else {
                    shape.iter().try_fold(1usize, |count, &dim| {
                        usize::try_from(dim)
                            .ok()
                            .and_then(|dim| count.checked_mul(dim))
                            .ok_or_else(|| "MLX: invalid host tensor element count".to_string())
                    })?
                };
                Ok(HostBytes {
                    data,
                    shape,
                    count,
                    dtype,
                })
            }
            _ => Err(format!("MLX: RawHost on non-constant input {}", r.name)),
        }
    }

    pub fn tensor_shape(&mut self, r: &TensorRef) -> Result<Vec<i64>, MlxError> {
        self.tensor_metadata(r).map(|(shape, _)| shape)
    }

    /// Metadata only: never wraps/copies a context payload or evaluates an array.
    pub(crate) fn tensor_metadata(
        &mut self,
        r: &TensorRef,
    ) -> Result<(Vec<i64>, TensorDtype), MlxError> {
        match r.source {
            Src::CtxInput => {
                if r.constant
                    && let Some(init) = &r.init
                {
                    return Ok((init.shape.clone(), TensorDtype::Onnx(init.dtype)));
                }
                if let Some(&array) = self.env.get(&r.name) {
                    return Ok((
                        self.shape_of(array).into_iter().map(i64::from).collect(),
                        TensorDtype::Mlx(self.dtype_of(array)),
                    ));
                }
                if self.in_general_trace || self.in_compiled_trace {
                    return Err(format!(
                        "MLX: missing traced tensor metadata input {}",
                        r.name
                    ));
                }
                let value = read_ctx_input_value(self.ort_api, self.kctx, r.ctx_index)?;
                let (shape, dtype) = read_ort_tensor_metadata(unsafe { &*self.ort_api }, value)?;
                Ok((shape, TensorDtype::Onnx(dtype)))
            }
            Src::Initializer => r
                .init
                .as_ref()
                .map(|init| (init.shape.clone(), TensorDtype::Onnx(init.dtype)))
                .ok_or_else(|| format!("MLX: initializer {} has no metadata", r.name)),
            Src::Intermediate => {
                let array = self.resolve(r)?;
                Ok((
                    self.shape_of(array).into_iter().map(i64::from).collect(),
                    TensorDtype::Mlx(self.dtype_of(array)),
                ))
            }
            Src::Absent => Err("MLX: absent tensor metadata input".into()),
        }
    }

    /// Whether an optional tensor reaches this fused node's input boundary.
    ///
    /// ORT 1.29 may return a non-null placeholder for an empty optional, so pointer-nullness alone
    /// is insufficient. Only a present optional(tensor) can yield tensor shape information.
    pub fn ctx_input_is_present(&self, index: usize) -> Result<bool, MlxError> {
        unsafe {
            let api = &*self.ort_api;
            let mut value: *const ort::OrtValue = std::ptr::null();
            let st = (api.KernelContext_GetInput.unwrap())(self.kctx, index, &mut value);
            if !st.is_null() {
                (api.ReleaseStatus.unwrap())(st);
                return Err(format!("MLX: KernelContext_GetInput({index}) failed"));
            }
            if value.is_null() {
                return Ok(false);
            }
            let mut info: *mut ort::OrtTensorTypeAndShapeInfo = std::ptr::null_mut();
            let st = (api.GetTensorTypeAndShape.unwrap())(value, &mut info);
            if !st.is_null() || info.is_null() {
                if !st.is_null() {
                    (api.ReleaseStatus.unwrap())(st);
                }
                return Ok(false);
            }
            (api.ReleaseTensorTypeAndShapeInfo.unwrap())(info);
            Ok(true)
        }
    }

    pub(super) fn sequence_input(&self, r: &TensorRef) -> Result<*const ort::OrtValue, MlxError> {
        if r.source != Src::CtxInput {
            return Err("MLX: sequence input must cross the ORT kernel boundary".into());
        }
        unsafe {
            let api = &*self.ort_api;
            let value = read_ctx_input_value(self.ort_api, self.kctx, r.ctx_index)?;
            let mut kind = 0;
            ort_status(
                api,
                (api.GetValueType.unwrap())(value, &mut kind),
                "GetValueType(sequence)",
            )?;
            if kind != ort::ONNX_TYPE_SEQUENCE {
                return Err("MLX: expected an ORT sequence input".into());
            }
            Ok(value)
        }
    }

    pub fn sequence_len(&self, r: &TensorRef) -> Result<usize, MlxError> {
        let value = self.sequence_input(r)?;
        unsafe {
            let api = &*self.ort_api;
            let mut count = 0;
            ort_status(
                api,
                (api.GetValueCount.unwrap())(value, &mut count),
                "GetValueCount(sequence)",
            )?;
            Ok(count)
        }
    }

    pub fn sequence_element(
        &mut self,
        r: &TensorRef,
        index: usize,
        expected_dtype: ort::ONNXTensorElementDataType,
    ) -> Result<mlxsys::mlx_array, MlxError> {
        let value = self.sequence_input(r)?;
        let index = i32::try_from(index)
            .map_err(|_| "MLX: sequence index exceeds the ORT GetValue range".to_string())?;
        unsafe {
            let api = &*self.ort_api;
            let mut allocator = std::ptr::null_mut();
            ort_status(
                api,
                (api.GetAllocatorWithDefaultOptions.unwrap())(&mut allocator),
                "GetAllocatorWithDefaultOptions",
            )?;
            if allocator.is_null() {
                return Err("MLX: ORT returned a null sequence allocator".into());
            }
            let mut element = std::ptr::null_mut();
            let result = ort_status(
                api,
                (api.GetValue.unwrap())(value, index, allocator, &mut element),
                "GetValue(sequence)",
            )
            .and_then(|()| {
                if element.is_null() {
                    return Err("MLX: ORT returned a null sequence element".into());
                }
                let (data, shape, dtype) = read_ort_tensor_raw(api, element)?;
                if dtype != expected_dtype {
                    return Err("MLX: sequence element dtype differs from the output dtype".into());
                }
                let shape = shape
                    .into_iter()
                    .map(dim_i32)
                    .collect::<Result<Vec<_>, _>>()?;
                // GetValue owns a temporary OrtValue: copy before releasing it, never borrow.
                Ok(Array::from_data(data, &shape, mlx_dtype_from_onnx(dtype)))
            });
            if !element.is_null() {
                (api.ReleaseValue.unwrap())(element);
            }
            result.map(|array| self.keep(array))
        }
    }

    /// Read an int32/int64 host parameter exactly, widening int32 values before use.
    pub fn read_ints(&self, r: &TensorRef) -> Result<Vec<i64>, MlxError> {
        let h = self.raw_host(r)?;
        if !matches!(
            h.dtype,
            ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 | ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
        ) {
            return Err(format!(
                "MLX: integer parameter {} must be int32/int64",
                r.name
            ));
        }
        if h.count == 0 {
            return Ok(Vec::new());
        }
        if h.data.is_null() {
            return Err(format!("MLX: integer parameter {} has null data", r.name));
        }
        if h.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 {
            return Ok(
                unsafe { std::slice::from_raw_parts(h.data as *const i32, h.count) }
                    .iter()
                    .map(|&value| i64::from(value))
                    .collect(),
            );
        }
        let p = h.data as *const i64;
        Ok(unsafe { std::slice::from_raw_parts(p, h.count) }.to_vec())
    }

    pub(super) fn read_ctx_input(
        &self,
        index: usize,
    ) -> Result<(*const c_void, Vec<i64>, ort::ONNXTensorElementDataType), MlxError> {
        read_ctx_input_raw(self.ort_api, self.kctx, index)
    }
}
