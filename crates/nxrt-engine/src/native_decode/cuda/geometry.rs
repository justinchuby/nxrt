use super::*;

impl DecodeCudaState {
    pub(crate) fn kv_bytes_per_token(
        session: &InferenceSession,
        present_to_past: &HashMap<String, String>,
        fixed_state_inputs: &HashSet<String>,
        csa_record_specs: &[CsaRecordBindingSpec],
    ) -> anyhow::Result<usize> {
        let mut bytes = std::mem::size_of::<i64>();
        let csa_record_inputs = csa_record_specs
            .iter()
            .map(|spec| spec.past.as_str())
            .collect::<HashSet<_>>();
        for past in present_to_past.values() {
            if fixed_state_inputs.contains(past) || csa_record_inputs.contains(past.as_str()) {
                continue;
            }
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == *past)
                .with_context(|| format!("missing CUDA KV input metadata for '{past}'"))?;
            if !matches!(
                meta.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ) || meta.shape.len() != 4
            {
                bail!(
                    "CUDA KV input '{past}' must be rank-4 f32, f16 or bf16, got {:?} {:?}",
                    meta.dtype,
                    meta.shape
                );
            }
            let mut elements_per_token = 1usize;
            for (axis, dim) in meta.shape.iter().copied().enumerate() {
                let dim = if axis == 0 || axis == 2 {
                    1
                } else if let Dim::Static(value) = dim {
                    value
                } else {
                    bail!(
                        "cannot infer CUDA KV dimension {axis} for '{past}' shape {:?}",
                        meta.shape
                    );
                };
                elements_per_token = elements_per_token.checked_mul(dim).with_context(|| {
                    format!(
                        "CUDA KV bytes-per-token overflow for '{past}' shape {:?}",
                        meta.shape
                    )
                })?;
            }
            bytes = bytes
                .checked_add(
                    meta.dtype
                        .checked_storage_bytes(elements_per_token)
                        .with_context(|| {
                            format!(
                                "CUDA KV bytes-per-token overflow for '{past}' shape {:?}",
                                meta.shape
                            )
                        })?,
                )
                .with_context(|| {
                    format!(
                        "CUDA KV bytes-per-token overflow for '{past}' shape {:?}",
                        meta.shape
                    )
                })?;
        }
        for spec in csa_record_specs {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == spec.past)
                .with_context(|| {
                    format!(
                        "missing CUDA CSA {:?} input metadata for '{}'",
                        spec.role, spec.past
                    )
                })?;
            let row_width = match meta.shape.as_slice() {
                [_, _, Dim::Static(width)] if *width > 0 => *width,
                _ => bail!(
                    "CUDA CSA {:?} input '{}' must be rank-3 [batch, records, static width], got \
                     {:?}",
                    spec.role,
                    spec.past,
                    meta.shape
                ),
            };
            let record_bytes = meta
                .dtype
                .checked_storage_bytes(row_width)
                .with_context(|| {
                    format!(
                        "CUDA CSA {:?} input '{}' record byte size overflows for dtype {:?} width \
                         {row_width}",
                        spec.role, spec.past, meta.dtype
                    )
                })?;
            bytes = bytes
                .checked_add(record_bytes.div_ceil(spec.ratio.tokens_per_record()))
                .with_context(|| {
                    format!(
                        "CUDA CSA {:?} input '{}' amortized bytes-per-token overflow",
                        spec.role, spec.past
                    )
                })?;
        }
        Ok(bytes)
    }

    /// Build the padded physical and initial logical shapes for a persistent KV
    /// (`fixed == false`) or recurrent-state (`fixed == true`) binding.
    ///
    /// The KV shape is always **BNSH** `[batch, kv_heads, max_len, head_dim]`,
    /// growing on axis 2, for *both* the head-major and seq-major layouts. The
    /// `batch` axis-0 extent is threaded from the caller (stage 2b-impl-1, #750)
    /// rather than hard-coded to `1`; every current caller passes `1`, so the
    /// emitted shape is unchanged. Threading `batch` must **not** disturb the
    /// axis order: the CUDA GQA node reads `present_capacity` from BNSH axis 2
    /// regardless of `kv_layout`, so axis 0 stays batch and axis 2 stays seq.
    /// This is deliberate and is the KV binding contract: the CUDA GQA node validates
    /// `past_key`/`past_value` as `[batch, kv_heads, seq, head_dim]` and reads
    /// `present_capacity` from axis 2 **regardless** of the `kv_layout`
    /// attribute (which only re-specializes the kernel's stride arithmetic). A
    /// seq-major binding therefore keeps this BNSH metadata shape; its BSNH
    /// physical byte layout — and the capacity-independent fixed per-token stride
    /// that lets it grow without moving data — is expressed by the growth/commit
    /// geometry (`kv_growth_byte_layout`, `apply_vmm_growth`,
    /// `build_grown_buffers`), not by permuting this shape.
    pub(crate) fn persistent_state_shapes(
        name: &str,
        dtype: DataType,
        shape: &[Dim],
        batch: usize,
        max_len: usize,
        fixed: bool,
    ) -> anyhow::Result<(Vec<usize>, Vec<usize>)> {
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            bail!(
                "CUDA decoder state input '{name}' must be f32, f16 or bf16, got {dtype:?} {shape:?}"
            );
        }
        if !fixed {
            if shape.len() != 4 {
                bail!(
                    "CUDA KV input '{name}' must be rank-4 f32, f16 or bf16, got {dtype:?} {shape:?}"
                );
            }
            let mut physical_shape = Vec::with_capacity(4);
            for (axis, dim) in shape.iter().copied().enumerate() {
                let value = if axis == 0 {
                    batch
                } else if axis == 2 {
                    max_len
                } else if let Dim::Static(value) = dim {
                    value
                } else {
                    bail!("cannot infer CUDA KV dimension {axis} for '{name}' shape {shape:?}");
                };
                physical_shape.push(value);
            }
            let mut logical_shape = physical_shape.clone();
            logical_shape[2] = 0;
            return Ok((physical_shape, logical_shape));
        }

        let physical_shape = shape
            .iter()
            .copied()
            .enumerate()
            .map(|(axis, dim)| {
                if axis == 0 {
                    Ok(batch)
                } else if let Dim::Static(value) = dim {
                    Ok(value)
                } else {
                    bail!(
                        "cannot allocate fixed CUDA decoder state '{name}': dimension {axis} in shape {shape:?} is symbolic; export a static recurrent-state geometry"
                    )
                }
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        checked_shape_bytes(&physical_shape, dtype).with_context(|| {
            format!(
                "fixed CUDA decoder state allocation size overflow for '{name}' shape {physical_shape:?}"
            )
        })?;
        Ok((physical_shape.clone(), physical_shape))
    }

    /// Collect the symbolic dimension ids that the native decoder structurally
    /// pins to `1` at decode time. Batch (axis 0 of every input) and query-seq
    /// (the remaining `input_ids` / `position_ids` axes, which are bound to a
    /// single token) are the only symbols that [`persistent_output_shape`] may
    /// safely collapse to `1`. `batch_only` restricts collection to axis 0 for
    /// inputs whose non-batch axes grow with the sequence (attention_mask and
    /// the past-KV tensors, whose total_seq axis is *not* a decode unit).
    pub(crate) fn collect_unit_symbols(
        shape: &[Dim],
        batch_only: bool,
        out: &mut HashSet<SymbolId>,
    ) {
        for (axis, dim) in shape.iter().enumerate() {
            if batch_only && axis != 0 {
                continue;
            }
            if let Dim::Symbolic(symbol) = dim {
                out.insert(*symbol);
            }
        }
    }

    /// First structurally-unresolved symbolic axis of an auxiliary output: a
    /// `Dim::Symbolic` that is *not* one of the decode-unit (batch / query-seq)
    /// symbols. Such a dimension is data-dependent (e.g. an accumulator indexed
    /// by total_seq / past+1), so collapsing it to `1` in a persistent device
    /// binding would under-allocate. Returns `(axis, symbol)` of the offender.
    pub(crate) fn unresolved_symbolic_axis(
        shape: &[Dim],
        unit_symbols: &HashSet<SymbolId>,
    ) -> Option<(usize, SymbolId)> {
        shape.iter().enumerate().find_map(|(axis, dim)| match dim {
            Dim::Symbolic(symbol) if !unit_symbols.contains(symbol) => Some((axis, *symbol)),
            _ => None,
        })
    }

    pub(crate) fn persistent_output_shape(
        name: &str,
        dtype: DataType,
        shape: &[Dim],
        batch: usize,
    ) -> anyhow::Result<Vec<usize>> {
        if matches!(dtype, DataType::Undefined | DataType::String) {
            bail!(
                "cannot bind auxiliary CUDA graph output '{name}' persistently: dtype {dtype:?} does not have fixed-size device tensor storage, but CUDA graph capture requires every declared graph output to use stable device storage; export this output as a numeric tensor or remove the unused graph output"
            );
        }
        // The batch axis (0) collapses to the threaded `batch` extent; every
        // other symbolic axis is a decode-unit (query-seq) that stays `1`. At
        // batch 1 (the only value any current caller passes) this is byte-
        // identical to the historical "collapse every symbolic dim to 1".
        let shape = shape
            .iter()
            .enumerate()
            .map(|(axis, dim)| match dim {
                Dim::Static(value) => *value,
                Dim::Symbolic(_) if axis == 0 => batch,
                Dim::Symbolic(_) => 1,
            })
            .collect::<Vec<_>>();
        let elements = shape.iter().try_fold(1usize, |product, &dim| {
            product.checked_mul(dim).with_context(|| {
                format!(
                    "cannot bind auxiliary CUDA graph output '{name}' persistently: shape {shape:?} overflows the device allocation size; export a bounded output shape or remove the unused graph output"
                )
            })
        })?;
        dtype.checked_storage_bytes(elements).with_context(|| {
            format!(
                "cannot bind auxiliary CUDA graph output '{name}' persistently: dtype {dtype:?} shape {shape:?} has no representable device allocation size; export a fixed-size numeric tensor or remove the unused graph output"
            )
        })?;
        Ok(shape)
    }

    pub(crate) fn validate_csa_binding_specs(
        session: &InferenceSession,
        records: &[CsaRecordBindingSpec],
        carries: &[CsaCarryBindingSpec],
    ) -> anyhow::Result<()> {
        let invalid =
            |message| anyhow::Error::new(CompressedStateLoadRefusal::InvalidRecordLayout(message));
        for spec in records {
            if spec.batch_axis != 0 || spec.sequence_axis != 1 {
                return Err(invalid(format!(
                    "CUDA compressed-attention record group '{}' role {:?} requires the operator \
                     ABI [batch, records, width] with batch_axis 0 and sequence_axis 1, got \
                     batch_axis {} and sequence_axis {}",
                    spec.group, spec.role, spec.batch_axis, spec.sequence_axis
                )));
            }
            let input = session
                .inputs()
                .iter()
                .find(|meta| meta.name == spec.past)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention record group '{}' is missing input '{}'",
                        spec.group, spec.past
                    ))
                })?;
            let output = session
                .outputs()
                .iter()
                .find(|meta| meta.name == spec.present)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention record group '{}' is missing output '{}'",
                        spec.group, spec.present
                    ))
                })?;
            if input.dtype != spec.dtype || output.dtype != spec.dtype {
                return Err(invalid(format!(
                    "CUDA compressed-attention record group '{}' role {:?} requires dtype {:?}, \
                     got input {:?} and output {:?}",
                    spec.group, spec.role, spec.dtype, input.dtype, output.dtype
                )));
            }
            let (input_width, output_width) =
                match (input.shape.as_slice(), output.shape.as_slice()) {
                    ([_, _, Dim::Static(input_width)], [_, _, Dim::Static(output_width)])
                        if *input_width > 0 && *output_width > 0 =>
                    {
                        (*input_width, *output_width)
                    }
                    _ => {
                        return Err(invalid(format!(
                            "CUDA compressed-attention record group '{}' role {:?} requires rank-3 \
                         [batch, records, static width] input/output tensors, got {:?} and {:?}",
                            spec.group, spec.role, input.shape, output.shape
                        )));
                    }
                };
            if input_width != output_width {
                return Err(invalid(format!(
                    "CUDA compressed-attention record group '{}' role {:?} changes record width \
                     from {input_width} to {output_width}",
                    spec.group, spec.role
                )));
            }
            let width_bytes = spec
                .dtype
                .checked_storage_bytes(input_width)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention record group '{}' role {:?} has no \
                         representable byte width for {:?}[{input_width}]",
                        spec.group, spec.role, spec.dtype
                    ))
                })?;
            if width_bytes != spec.record_width_bytes {
                return Err(invalid(format!(
                    "CUDA compressed-attention record group '{}' role {:?} resolved \
                     {width_bytes} bytes per record, metadata admission resolved {}",
                    spec.group, spec.role, spec.record_width_bytes
                )));
            }
        }
        for spec in carries {
            if spec.batch_axis != 0 {
                return Err(invalid(format!(
                    "CUDA compressed-attention carry group '{}' role {:?} requires a \
                     request-batch axis at position 0, got {}",
                    spec.group, spec.role, spec.batch_axis
                )));
            }
            let input = session
                .inputs()
                .iter()
                .find(|meta| meta.name == spec.past)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention carry group '{}' is missing input '{}'",
                        spec.group, spec.past
                    ))
                })?;
            let output = session
                .outputs()
                .iter()
                .find(|meta| meta.name == spec.present)
                .ok_or_else(|| {
                    invalid(format!(
                        "CUDA compressed-attention carry group '{}' is missing output '{}'",
                        spec.group, spec.present
                    ))
                })?;
            if input.dtype != spec.dtype || output.dtype != spec.dtype {
                return Err(invalid(format!(
                    "CUDA compressed-attention carry group '{}' role {:?} requires dtype {:?}, \
                     got input {:?} and output {:?}",
                    spec.group, spec.role, spec.dtype, input.dtype, output.dtype
                )));
            }
            if input.shape.len() != output.shape.len() || input.shape.is_empty() {
                return Err(invalid(format!(
                    "CUDA compressed-attention carry group '{}' role {:?} requires matching \
                     non-scalar input/output ranks, got {:?} and {:?}",
                    spec.group, spec.role, input.shape, output.shape
                )));
            }
            for (axis, (past, present)) in input
                .shape
                .iter()
                .copied()
                .zip(output.shape.iter().copied())
                .enumerate()
            {
                let valid = if axis == 0 {
                    matches!((past, present), (Dim::Symbolic(_), Dim::Symbolic(_)))
                        || matches!((past, present), (Dim::Static(a), Dim::Static(b)) if a == b)
                } else {
                    matches!((past, present), (Dim::Static(a), Dim::Static(b)) if a == b)
                };
                if !valid {
                    return Err(invalid(format!(
                        "CUDA compressed-attention carry group '{}' role {:?} axis {axis} must \
                         preserve one fixed extent outside request-batch axis 0, got {past:?} \
                         and {present:?}",
                        spec.group, spec.role
                    )));
                }
            }
        }
        Ok(())
    }
}
