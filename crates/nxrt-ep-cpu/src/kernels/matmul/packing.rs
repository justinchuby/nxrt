use super::*;

/// Per-kernel policy over node-owned immutable MatMul preparation.
///
/// Contiguous f32 constants already have the ideal representation, so they stay
/// zero-copy and need no owned cache entry.
///
/// An Arc node owner keeps granted payloads shared across shape variants and
/// fused operators. Source identities are checked against the actual operand;
/// each prepared payload independently retains its grant through its readers.
pub(crate) struct MatMulPrepack {
    pub(super) retain_caches: bool,
    pub(super) constant_inputs: [bool; 2],
    pub(super) weight_memory: crate::DerivedWeightMemory,
    pub(super) weights: Arc<MatMulWeights>,
}

/// Mutable cache membership is shared by one session node's shape variants.
/// Kernel geometry and constant flags remain local to each compiled variant.
pub(super) struct MatMulWeights {
    /// Session-lifetime widened-f32 copy of a constant operand, governed by the
    /// memory plan (#1056): filled only under an admitting verdict, and reports
    /// its own held bytes via the caches' actual retained payload bytes. Only populated
    /// when the operand is not already contiguous f32 (see [`MatMulPrepack::dense`]).
    pub(super) dense: [WeightCache<MatMulCopyKey<4>>; 2],

    /// Lazily-computed transpose of the B weight matrix for the Accelerate
    /// column-parallel GEMV path, with the key it was computed for. Only
    /// populated for constant (model weight) inputs.
    #[cfg_attr(
        not(any(target_os = "macos", target_os = "ios")),
        allow(dead_code, reason = "consumed only by the Apple Accelerate paths")
    )]
    pub(super) transposed_b: WeightCache<F32TransposeKey>,
    // A weak last-hit slot avoids constructing/hashing the full layout key on
    // repeated decode. It owns no payload or quota and cannot block reclamation.
    pub(super) f32_transpose_hint: std::sync::Mutex<Option<F32TransposeHint>>,
    /// Reclaimable native-width half transposes keyed by original source,
    /// interpretation and matrix geometry. Executing readers keep their grant.
    #[cfg_attr(
        not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_os = "macos",
            target_os = "ios"
        )),
        allow(
            dead_code,
            reason = "native half GEMV consumes this on x86 or Apple; portable tests cover its ownership"
        )
    )]
    pub(super) half_transposes: WeightCache<HalfTransposeKey, Vec<u16>>,
    /// Lazily-computed contiguous f16 copy of B for non-contiguous weight
    /// matrices (e.g. lm_head vocab projection stored column-major in the ONNX
    /// model). Stores raw u16 bit patterns in row-major K×N layout. Only
    /// populated for constant Float16 inputs where the original is
    /// non-contiguous.
    #[cfg_attr(
        not(any(target_os = "macos", target_os = "ios")),
        allow(dead_code, reason = "consumed only by the Apple Accelerate paths")
    )]
    pub(super) contiguous_b_f16: WeightCache<MatMulCopyKey<2>, Vec<u16>>,
}

pub(super) struct SharedMatMulWeights {
    pub(super) weights: Arc<MatMulWeights>,
    pub(super) memory: crate::DerivedWeightMemory,
    pub(super) constant_inputs: [bool; 2],
}

impl Default for MatMulPrepack {
    fn default() -> Self {
        Self::new(CpuMemoryResources::default())
    }
}

impl MatMulPrepack {
    pub(crate) fn prepare_static_state(
        resources: &CpuMemoryResources,
        constant_inputs: &[bool],
        constants: &[Option<nxrt_ep_api::KernelConstantInput<'_>>],
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if resources.cache_retention().is_admitted() {
            let mut prepack = Self::new(resources.clone());
            prepack.set_constant_inputs(constant_inputs);
            if prepack.prepare_constants(constants)? {
                return Ok(prepack.shareable_constant_state());
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let _ = (resources, constant_inputs, constants);
        Ok(None)
    }

    /// Share the cache across shape specializations. Half weights retain their
    /// eager packed layout. FP32 projections only need a transpose for thin
    /// activations, whose row count is unknown at package load time.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(crate) fn prepare_constants(
        &mut self,
        constants: &[Option<nxrt_ep_api::KernelConstantInput<'_>>],
    ) -> Result<bool> {
        if self.retain_caches
            && self.constant_inputs[1]
            && let Some(Some(weight)) = constants.get(1)
            && weight.shape.len() == 2
        {
            let (k, n) = (weight.shape[0], weight.shape[1]);
            if k == 0 || n == 0 {
                return Ok(false);
            }
            let element_size = match weight.dtype {
                DataType::Float16 => 2,
                DataType::Float32
                    if (k as u64).saturating_mul(n as u64)
                        > accelerate_gemm::THIN_M_LARGE_B_THRESHOLD as u64 =>
                {
                    4
                }
                _ => return Ok(false),
            };
            if k.checked_mul(n)
                .and_then(|numel| numel.checked_mul(element_size))
                != Some(weight.bytes.len())
                || !(weight.bytes.as_ptr() as usize).is_multiple_of(element_size)
            {
                return Ok(false);
            }
            if weight.dtype == DataType::Float32 {
                // A wide GEMM consumes the original KxN storage directly. Publish
                // an empty owner now and let the first GEMV or thin GEMM populate
                // it once, under the same retention and funding policy.
                return Ok(true);
            }
            let Ok(n_stride) = i64::try_from(n) else {
                return Ok(false);
            };
            let strides = [n_stride, 1];
            let view = TensorView::new(
                nxrt_ep_api::DevicePtr(weight.bytes.as_ptr().cast()),
                weight.dtype,
                weight.shape,
                &strides,
                nxrt_ir::DeviceId::cpu(),
            );
            return Ok(self
                .transposed_b_half(&view, k, n, HalfFormat::F16)?
                .is_some());
        }
        Ok(false)
    }

    pub(crate) fn new(resources: CpuMemoryResources) -> Self {
        let retain_caches = resources.cache_retention().is_admitted();
        // Preserve the legacy family retention verdict. The block/NBits dense
        // expansion ceiling is not an implicit new limit on ordinary MatMul.
        let limit = if retain_caches { usize::MAX } else { 0 };
        Self {
            retain_caches,
            constant_inputs: [false; 2],
            weight_memory: resources.weight_memory().clone(),
            weights: Arc::new(MatMulWeights {
                dense: [
                    WeightCache::new(resources.weight_memory().clone(), limit),
                    WeightCache::new(resources.weight_memory().clone(), limit),
                ],

                transposed_b: WeightCache::new(resources.weight_memory().clone(), limit),
                f32_transpose_hint: std::sync::Mutex::new(None),
                half_transposes: WeightCache::new(resources.weight_memory().clone(), limit),
                contiguous_b_f16: WeightCache::new(resources.weight_memory().clone(), limit),
            }),
        }
    }
}

impl MatMulPrepack {
    pub(crate) fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        (self.retain_caches && self.constant_inputs.iter().any(|&constant| constant)).then(|| {
            Arc::new(SharedMatMulWeights {
                weights: self.weights.clone(),
                memory: self.weight_memory.clone(),
                constant_inputs: self.constant_inputs,
            }) as Arc<dyn std::any::Any + Send + Sync>
        })
    }

    pub(crate) fn adopt_shareable_constant_state(
        &mut self,
        state: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        let Ok(shared) = Arc::downcast::<SharedMatMulWeights>(state) else {
            return Ok(false);
        };
        if !self.retain_caches || !self.constant_inputs.iter().any(|&constant| constant) {
            return Ok(false);
        }
        if self.constant_inputs != shared.constant_inputs {
            return Err(EpError::KernelFailed(format!(
                "MatMul preparation cannot adopt constant flags {:?} into {:?}; construct shape variants with the same immutable operand flags",
                shared.constant_inputs, self.constant_inputs
            )));
        }
        if !self.weight_memory.shares_source_with(&shared.memory) {
            return Err(EpError::KernelFailed("MatMul preparation cannot adopt weights from a different derived-weight grant source; construct this node's shape variants from clones of the same CpuMemoryResources".into()));
        }
        self.weights = shared.weights.clone();
        Ok(true)
    }

    /// Total bytes the `dense` widened-f32 caches currently hold across both
    /// operand slots -- the figure a prediction is checked against (#1056).
    #[cfg(test)]
    pub(crate) fn dense_live_bytes(&self) -> u64 {
        self.weights
            .dense
            .iter()
            .map(|cache| cache.stats().1 as u64)
            .sum()
    }

    #[cfg(test)]
    pub(super) fn dense_payload(&self, index: usize) -> Option<Arc<GrantedWeight>> {
        self.weights.dense[index].test_first()
    }

    #[cfg(test)]
    pub(super) fn dense_is_filled(&self, index: usize) -> bool {
        self.weights.dense[index].stats().0 != 0
    }

    pub(crate) fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        for (index, is_constant) in self.constant_inputs.iter_mut().enumerate() {
            *is_constant = constant_inputs.get(index).copied().unwrap_or(false);
        }
    }

    pub(in super::super) fn retains_constant(&self, index: usize) -> bool {
        self.retain_caches && self.constant_inputs[index]
    }

    /// Borrow unchanged contiguous f32 storage. Materialized constants obtain
    /// their complete f32 payload grant before conversion, whether retained or
    /// call-owned. Dynamic activation conversion remains a separate scratch scope.
    pub(in super::super) fn dense<'a>(
        &self,
        index: usize,
        view: &'a TensorView<'_>,
    ) -> Result<DenseOperand<'a>> {
        if !self.constant_inputs[index] || (view.dtype == DataType::Float32 && view.is_contiguous())
        {
            return to_dense_f32_widen("MatMul", view)
                .map(|values| DenseOperand(DenseOperandStorage::Direct(values)));
        }
        validate_f32_widen_input("MatMul constant operand", view)?;
        if view.shape.contains(&0) {
            return Ok(DenseOperand::borrowed(&[]));
        }
        let key = MatMulCopyKey::<4>::from_view(view);
        if self.retain_caches
            && let Some(hit) = self.weights.dense[index].get(&key)
        {
            return Ok(DenseOperand(DenseOperandStorage::Funded(hit)));
        }
        let spec = if self.retain_caches {
            WeightSpec::cached(&key)?
        } else {
            WeightSpec::transient(key.weight_bytes()?)
        };
        match self.weights.dense[index].load_group(&[spec], |_, output| {
            to_dense_f32_widen_into("MatMul constant operand", view, output)
        })? {
            WeightLoad::Ready(mut loaded) => Ok(DenseOperand(DenseOperandStorage::Funded(
                loaded.weights.remove(0),
            ))),
            WeightLoad::Declined(source) => Err(EpError::Backend {
                operation: if index == 0 {
                    "MatMul constant A widening admission"
                } else {
                    "MatMul constant B widening admission"
                },
                source: Box::new(source),
            }),
        }
    }

    /// Optional node-owned f32 transpose, keyed by the complete original view
    /// and requested geometry. Conversion writes directly into admitted storage;
    /// the result needs no intermediate dense copy or source-payload owner.
    pub(in super::super) fn transposed_b(
        &self,
        source: &TensorView<'_>,
        k: usize,
        n: usize,
    ) -> Result<Option<Arc<GrantedWeight>>> {
        if !self.constant_inputs[1] || !self.retain_caches {
            return Ok(None);
        }
        validate_f32_widen_input("MatMul f32 transpose source", source)?;
        {
            let hint = self
                .weights
                .f32_transpose_hint
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(F32TransposeHint { key, reader }) = hint.as_ref()
                && key.k == k
                && key.n == n
                && key.source.source == source.data_ptr::<u8>() as usize
                && key.source.dtype == source.dtype
                && key.source.shape.as_slice() == source.shape
                && key.source.strides.as_slice() == source.strides
                && let Some(reader) = reader.upgrade()
            {
                return Ok(Some(reader));
            }
        }
        if !transpose_source_geometry(source, k, n) || k == 0 || n == 0 {
            return Ok(None);
        }
        let key = F32TransposeKey {
            source: MatMulCopyKey::from_view(source),
            k,
            n,
        };
        if let Some(hit) = self.weights.transposed_b.get(&key) {
            self.remember_f32_transpose(key, &hit);
            return Ok(Some(hit));
        }
        let loaded = self
            .weights
            .transposed_b
            .load_group(&[WeightSpec::cached(&key)?], |_, output| {
                transpose_source_into(source, k, n, output)
            })
            .map_err(|source| EpError::Backend {
                operation: "MatMul f32 transpose preparation",
                source: Box::new(source),
            })?;
        match loaded {
            WeightLoad::Ready(mut loaded) => {
                let reader = loaded.weights.remove(0);
                self.remember_f32_transpose(key, &reader);
                Ok(Some(reader))
            }
            WeightLoad::Declined(_) => Ok(None),
        }
    }

    pub(super) fn remember_f32_transpose(&self, key: F32TransposeKey, reader: &Arc<GrantedWeight>) {
        let mut hint = self
            .weights
            .f32_transpose_hint
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // With one entry, recency cannot affect victim choice. Multi-layout
        // nodes use the canonical map so every hit keeps its LRU metadata.
        *hint = (self.weights.transposed_b.has_single_entry()).then(|| F32TransposeHint {
            key,
            reader: Arc::downgrade(reader),
        });
    }

    /// Gemm's retained-B route requires an owned layout. Cache refusal still
    /// funds a call-owned copy before building; dynamic/nonretained operands
    /// instead use the execution workspace.
    pub(in super::super) fn required_transposed_b(
        &self,
        source: &TensorView<'_>,
        k: usize,
        n: usize,
    ) -> Result<Arc<GrantedWeight>> {
        if let Some(hit) = self.transposed_b(source, k, n)? {
            return Ok(hit);
        }
        validate_f32_widen_input("Gemm required B transpose", source)?;
        if !transpose_source_geometry(source, k, n) {
            return Err(EpError::KernelFailed(format!(
                "Gemm B transpose [{k}, {n}] disagrees with source shape {:?}; supply a matching matrix or promoted vector",
                source.shape
            )));
        }
        let bytes=k.checked_mul(n).and_then(|elements|elements.checked_mul(4)).ok_or_else(||EpError::KernelFailed(format!("Gemm B transpose [{k}, {n}] byte count overflows usize; use addressable matrix dimensions")))?;
        let loaded = self
            .weights
            .transposed_b
            .load_group(&[WeightSpec::transient(bytes)], |_, output| {
                transpose_source_into(source, k, n, output)
            })
            .map_err(|source| EpError::Backend {
                operation: "Gemm required B transpose preparation",
                source: Box::new(source),
            })?;
        match loaded {
            WeightLoad::Ready(mut loaded) => Ok(loaded.weights.remove(0)),
            WeightLoad::Declined(source) => Err(EpError::Backend {
                operation: "Gemm required B transpose admission",
                source: Box::new(source),
            }),
        }
    }

    #[cfg(test)]
    pub(in super::super) fn f32_transpose_stats(&self) -> (usize, usize) {
        self.weights.transposed_b.stats()
    }

    /// Cached native-width half transposes, owned once per node and reclaimable
    /// when idle. An executing Arc reader retains its own payload and grant.
    #[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
    pub(crate) fn retained_transpose_bytes(&self) -> u64 {
        self.weights.half_transposes.stats().1 as u64
    }

    /// The requested interpretation must match the source dtype. Only complete
    /// contiguous immutable matrices are eligible; refusal runs no builder and
    /// leaves the existing untransposed computation available.
    #[cfg_attr(
        not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_os = "macos",
            target_os = "ios"
        )),
        allow(
            dead_code,
            reason = "native half GEMV consumes this on x86 or Apple; portable tests cover its ownership"
        )
    )]
    pub(in super::super) fn transposed_b_half(
        &self,
        view: &TensorView,
        k: usize,
        n: usize,
        format: HalfFormat,
    ) -> Result<Option<Arc<GrantedWeight<Vec<u16>>>>> {
        let expected = match format {
            HalfFormat::F16 => DataType::Float16,
            HalfFormat::Bf16 => DataType::BFloat16,
        };
        if !self.constant_inputs[1]
            || !self.retain_caches
            || view.dtype != expected
            || !view.is_contiguous()
        {
            return Ok(None);
        }
        let Some(source) = half_source::contiguous("MatMul constant half transpose", view)? else {
            return Ok(None);
        };
        let Some(elements) = k.checked_mul(n) else {
            return Ok(None);
        };
        if elements == 0 || view.numel() != elements {
            return Ok(None);
        }
        let key = HalfTransposeKey {
            source: view.data_ptr::<u16>() as usize,
            dtype: view.dtype,
            k,
            n,
        };
        if let Some(hit) = self.weights.half_transposes.get(&key) {
            return Ok(Some(hit));
        }
        let loaded = self
            .weights
            .half_transposes
            .load_group(&[WeightSpec::cached(&key)?], |_, output| {
                weight_transpose::transpose_row_major_into(source, k, n, output)
            })
            .map_err(|source| EpError::Backend {
                operation: "MatMul constant half transpose preparation",
                source: Box::new(source),
            })?;
        match loaded {
            WeightLoad::Ready(mut loaded) => Ok(Some(loaded.weights.remove(0))),
            WeightLoad::Declined(_) => Ok(None),
        }
    }

    /// Returns a cached contiguous f16 copy of a non-contiguous B weight.
    ///
    /// When a model stores a weight matrix with non-row-major strides (e.g.
    /// the lm_head vocab projection stored column-major), `try_matmul_half_into`
    /// skips it because BNNS requires contiguous input.  This method
    /// materialises a contiguous K×N row-major copy. When retention is admitted,
    /// it caches that copy for the session; otherwise the caller owns a transient.
    /// Admitted subsequent prefill calls avoid both:
    ///   - the element-by-element `to_dense_f32_widen` (~1 s at 136 M elements)
    ///   - the 2× memory of f16→f32 widening
    ///
    /// Source address, dtype, shape and strides identify each logical view of
    /// immutable backing storage at this slot (#845). Both retained
    /// and transient copies hold a Host grant until their last reader drops.
    #[cfg_attr(
        not(any(target_os = "macos", target_os = "ios")),
        allow(dead_code, reason = "consumed only by the Apple Accelerate paths")
    )]
    pub(in super::super) fn contiguous_b_f16(
        &self,
        b_view: &TensorView,
    ) -> Result<Option<Arc<GrantedWeight<Vec<u16>>>>> {
        use nxrt_ir::DataType;
        if !self.constant_inputs[1] || b_view.dtype != DataType::Float16 || b_view.is_contiguous() {
            return Ok(None); // already contiguous or not cacheable
        }
        validate_f32_widen_input("MatMul constant f16 contiguous preparation", b_view)?;
        let key = MatMulCopyKey::<2>::from_view(b_view);
        if self.retain_caches
            && let Some(hit) = self.weights.contiguous_b_f16.get(&key)
        {
            return Ok(Some(hit));
        }
        let spec = if self.retain_caches {
            WeightSpec::cached(&key)?
        } else {
            WeightSpec::transient(key.weight_bytes()?)
        };
        let loaded = self
            .weights
            .contiguous_b_f16
            .load_group(&[spec], |_, out| {
                let shape = b_view.shape;
                let strides = b_view.strides;
                let base = b_view.data_ptr::<u16>();
                if out.is_empty() {
                    return Ok(());
                }

                // Optimised 2-D path (covers all weight matrices).
                if shape.len() == 2 {
                    let (rows, cols) = (shape[0], shape[1]);
                    let (sr, sc) = (strides[0] as isize, strides[1] as isize);
                    use rayon::prelude::*;
                    let threads = rayon::current_num_threads();
                    let rows_per_thread = rows.div_ceil(threads).max(1);
                    // SAFETY: `base` points into the model's mmap'd weight
                    // buffer which is immutable for the session lifetime.
                    // Concurrent source reads are immutable (strides may alias);
                    // each Rayon task writes a disjoint output chunk.
                    let base_usize = base as usize;
                    out.par_chunks_mut(rows_per_thread * cols)
                        .enumerate()
                        .for_each(|(t, chunk)| {
                            let base = base_usize as *const u16;
                            let i0 = t * rows_per_thread;
                            let i_end = (i0 + rows_per_thread).min(rows);
                            for i in i0..i_end {
                                let row_base = unsafe { base.offset(i as isize * sr) };
                                let dst = &mut chunk[(i - i0) * cols..(i - i0 + 1) * cols];
                                for (j, d) in dst.iter_mut().enumerate() {
                                    *d = unsafe {
                                        row_base.offset(j as isize * sc).read_unaligned()
                                    };
                                }
                            }
                        });
                } else {
                    // General N-D fallback (rare).
                    let mut idx = vec![0usize; shape.len()];
                    for o in out.iter_mut() {
                        let off: isize = idx
                            .iter()
                            .zip(strides.iter())
                            .map(|(&i, &s)| i as isize * s as isize)
                            .sum();
                        *o = unsafe { base.offset(off).read_unaligned() };
                        for d in (0..shape.len()).rev() {
                            idx[d] += 1;
                            if idx[d] < shape[d] {
                                break;
                            }
                            idx[d] = 0;
                        }
                    }
                }
                Ok(())
            })?;
        match loaded {
            WeightLoad::Ready(mut loaded) => Ok(Some(loaded.weights.remove(0))),
            WeightLoad::Declined(reason) => Err(EpError::Backend {
                operation: "MatMul constant f16 contiguous preparation admission",
                source: Box::new(reason),
            }),
        }
    }
}

/// f32 MatMul kernel with initializer-only operand prepacking.
pub struct MatMulKernel {
    pub(super) backend: CpuBackend,
    pub(super) prepack: MatMulPrepack,
    /// Structural FLOPs (`2*batch*M*N*K`) when both operand shapes were static
    /// at build time; `None` otherwise (issue #995 — never fabricated).
    pub(super) flops: Option<u64>,
}

impl Default for MatMulKernel {
    fn default() -> Self {
        Self::new(CpuMemoryResources::default(), None, CpuBackend::detect())
    }
}

/// Factory for [`MatMulKernel`] (no attributes).
pub struct MatMulFactory {
    pub(super) backend: CpuBackend,
    pub(super) resources: CpuMemoryResources,
}

impl MatMulFactory {
    pub fn new(resources: CpuMemoryResources, backend: CpuBackend) -> Self {
        Self { resources, backend }
    }
}
