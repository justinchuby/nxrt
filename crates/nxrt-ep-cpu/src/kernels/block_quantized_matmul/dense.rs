use super::*;

/// Stable identity for one immutable packed initializer slot in one kernel.
///
/// The session owns kernels per `(session, node, resolved shapes)` and keeps
/// initializer storage alive for the session. `Kernel::set_constant_inputs`
/// promises that a marked slot never changes. Therefore an opaque pointer is
/// only an identity-change prefilter: a same-pointer hit is accepted because of
/// the constant-slot ownership contract, not because an address alone proves
/// identity. External mmap inputs additionally carry a process-unique mapping
/// id. On any observable source/layout change, the generation advances and all
/// memoized content keys are discarded before the new payload is hashed.
#[derive(Default)]
pub(in super::super) struct DenseWeightIdentity {
    pub(super) inner: Mutex<DenseWeightIdentityState>,
}

#[derive(Default)]
pub(super) struct DenseWeightIdentityState {
    pub(super) generation: u64,
    pub(super) metadata: Option<DenseWeightTensorMetadata>,
    pub(super) keys: HashMap<DenseWeightSubKey, Arc<DenseWeightCacheKey>>,
    #[cfg(test)]
    pub(super) hashed_bytes: usize,
}

#[derive(Clone, Debug)]
pub(super) struct DenseWeightTensorMetadata {
    pub(super) dtype: DataType,
    pub(super) format: BlockFormat,
    pub(super) shape: Arc<[usize]>,
    pub(super) strides: Arc<[i64]>,
    pub(super) byte_len: usize,
    pub(super) source: DenseWeightSource,
}

impl DenseWeightTensorMetadata {
    pub(super) fn matches(
        &self,
        view: &TensorView,
        format: BlockFormat,
        source: DenseWeightSource,
    ) -> bool {
        self.dtype == view.dtype
            && self.format == format
            && self.shape.as_ref() == view.shape
            && self.strides.as_ref() == view.strides
            && self.byte_len == view.byte_size()
            && self.source == source
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct DenseWeightSubKey {
    pub(super) role: u8,
    pub(super) expert: Option<usize>,
    pub(super) in_features: usize,
    pub(super) out_features: usize,
}

impl DenseWeightIdentity {
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn resolve(
        &self,
        view: &TensorView<'_>,
        format: BlockFormat,
        in_features: usize,
        out_features: usize,
        role: u8,
        expert: Option<usize>,
        digest: impl FnOnce() -> Result<PackedByteDigest>,
    ) -> Result<Arc<DenseWeightCacheKey>> {
        crate::strided::validate_host_storage::<u8>(OP, "constant packed weight", view)?;
        let source = DenseWeightSource::from_tensor(view)?;
        let mut inner = self
            .inner
            .lock()
            .expect("BlockQuantized weight identity lock poisoned");
        let identity_changed = inner
            .metadata
            .as_ref()
            .is_none_or(|metadata| !metadata.matches(view, format, source));
        if identity_changed {
            inner.generation = inner
                .generation
                .checked_add(1)
                .ok_or_else(|| error("constant packed weight identity generation overflow"))?;
            inner.metadata = Some(DenseWeightTensorMetadata {
                dtype: view.dtype,
                format,
                shape: Arc::from(view.shape),
                strides: Arc::from(view.strides),
                byte_len: view.byte_size(),
                source,
            });
            inner.keys.clear();
        }

        let sub_key = DenseWeightSubKey {
            role,
            expert,
            in_features,
            out_features,
        };
        if let Some(key) = inner.keys.get(&sub_key) {
            return Ok(Arc::clone(key));
        }

        let digest = digest()?;
        // The hash is computed once for diagnostics/collision hardening, but it
        // is never the sole identity: the immutable kernel slot generation,
        // source provenance, role/expert, dtype, format, dimensions, and layout
        // all participate in equality.
        let content_hash = digest.hash;
        #[cfg(test)]
        {
            inner.hashed_bytes = inner.hashed_bytes.saturating_add(digest.bytes);
        }
        let metadata = inner
            .metadata
            .as_ref()
            .expect("constant packed weight metadata was just initialized");
        let key = Arc::new(DenseWeightCacheKey {
            identity_generation: inner.generation,
            dtype: metadata.dtype,
            format,
            in_features,
            out_features,
            role,
            expert,
            tensor_shape: Arc::clone(&metadata.shape),
            tensor_strides: Arc::clone(&metadata.strides),
            byte_len: digest.bytes,
            content_hash,
            source,
        });
        inner.keys.insert(sub_key, Arc::clone(&key));
        Ok(key)
    }

    #[cfg(test)]
    pub(in super::super) fn stats(&self) -> (usize, usize) {
        let inner = self.inner.lock().unwrap();
        (inner.keys.len(), inner.hashed_bytes)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(in super::super) struct DenseWeightCacheKey {
    pub(super) identity_generation: u64,
    pub(super) dtype: DataType,
    pub(super) format: BlockFormat,
    pub(super) in_features: usize,
    pub(super) out_features: usize,
    pub(super) role: u8,
    pub(super) expert: Option<usize>,
    pub(super) tensor_shape: Arc<[usize]>,
    pub(super) tensor_strides: Arc<[i64]>,
    pub(super) byte_len: usize,
    pub(super) content_hash: u64,
    pub(super) source: DenseWeightSource,
}

impl super::super::weight_cache::WeightCacheKey for DenseWeightCacheKey {
    fn weight_bytes(&self) -> Result<usize> {
        self.in_features
            .checked_mul(self.out_features)
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| EpError::KernelFailed(format!("dense cached weight byte count overflow for K={}, N={}; use addressable projection dimensions", self.in_features, self.out_features)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum DenseWeightSource {
    ExternalMmap {
        mapping_id: usize,
        offset: usize,
        mapped_len: usize,
        len: usize,
    },
    OpaqueConstant {
        base_ptr: usize,
        byte_offset: usize,
        len: usize,
    },
}

impl DenseWeightSource {
    pub(super) fn from_tensor(view: &TensorView) -> Result<Self> {
        Ok(match view.backing {
            TensorBacking::ExternalMmap(region) => Self::ExternalMmap {
                mapping_id: region.mapping_id,
                offset: region
                    .offset
                    .checked_add(view.byte_offset)
                    .ok_or_else(|| error("external packed weight byte offset overflow"))?,
                mapped_len: region.len,
                len: view.byte_size(),
            },
            TensorBacking::Opaque => Self::OpaqueConstant {
                base_ptr: view.data.0 as usize,
                byte_offset: view.byte_offset,
                len: view.byte_size(),
            },
            TensorBacking::Sealed { .. } => {
                return Err(error(
                    "provider-sealed device weights cannot be admitted by the CPU kernel",
                ));
            }
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(in super::super) enum DenseWeightLayout {
    Kn,
    Nk,
}

/// Fill an already allocated/granted dense buffer directly in its consumer's
/// layout. No full-size transpose or second dense allocation is needed.
pub(in super::super) fn decode_dense_weight_into(
    format: BlockFormat,
    k: usize,
    n: usize,
    packed: &[u8],
    output: &mut [f32],
    layout: DenseWeightLayout,
) -> Result<()> {
    let invalid = |reason: String| {
        EpError::KernelFailed(format!(
            "block {format:?} weight decoder K={k}, N={n}: {reason}"
        ))
    };
    if k == 0 || n == 0 {
        return Err(invalid(format!(
            "dense weight geometry requires positive K/N, got K={k}, N={n}"
        )));
    }
    let qk = format.qk();
    let block_bytes = format.block_bytes();
    let blocks = k.div_ceil(qk);
    let expected_bytes = n
        .checked_mul(blocks)
        .and_then(|value| value.checked_mul(block_bytes))
        .ok_or_else(|| {
            invalid("packed weight byte count overflow; use addressable dimensions".into())
        })?;
    if packed.len() != expected_bytes {
        return Err(invalid(format!(
            "packed weight requires exactly {expected_bytes} bytes, got {}",
            packed.len()
        )));
    }
    let elements = k.checked_mul(n).ok_or_else(|| {
        invalid("dense weight element count overflow; use addressable dimensions".into())
    })?;
    if output.len() != elements {
        return Err(invalid(format!(
            "dense weight K={k}, N={n} requires {elements} f32 output elements, got {}",
            output.len()
        )));
    }
    let decoder = format.decoder();
    match layout {
        DenseWeightLayout::Kn => {
            let block_row_elements = qk.min(k).checked_mul(n).ok_or_else(|| {
                invalid("dense block-row element count overflow; use addressable dimensions".into())
            })?;
            output
                .par_chunks_mut(block_row_elements)
                .enumerate()
                .for_each(|(block_index, rows)| {
                    let mut decoded = [0.0f32; IQ_SUPER_QK];
                    let valid = rows.len() / n;
                    for column in 0..n {
                        let start = (column * blocks + block_index) * block_bytes;
                        decoder(&packed[start..start + block_bytes], &mut decoded[..qk]);
                        for (offset, value) in decoded[..valid].iter().copied().enumerate() {
                            rows[offset * n + column] = value;
                        }
                    }
                });
        }
        DenseWeightLayout::Nk => {
            output
                .par_chunks_mut(k)
                .enumerate()
                .for_each(|(column, row)| {
                    let mut decoded = [0.0f32; IQ_SUPER_QK];
                    for block_index in 0..blocks {
                        let packed_start = (column * blocks + block_index) * block_bytes;
                        decoder(
                            &packed[packed_start..packed_start + block_bytes],
                            &mut decoded[..qk],
                        );
                        let start = block_index * qk;
                        let valid = (k - start).min(qk);
                        row[start..start + valid].copy_from_slice(&decoded[..valid]);
                    }
                });
        }
    }
    Ok(())
}

#[cfg(test)]
pub(in super::super) fn dequantize_weight_kn(
    format: BlockFormat,
    k: usize,
    n: usize,
    packed: &[u8],
) -> Result<Vec<f32>> {
    let elements = k
        .checked_mul(n)
        .ok_or_else(|| error("dense test weight element count overflow"))?;
    let mut output = vec![0.0; elements];
    decode_dense_weight_into(format, k, n, packed, &mut output, DenseWeightLayout::Kn)?;
    Ok(output)
}
