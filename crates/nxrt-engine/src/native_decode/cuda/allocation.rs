use super::*;

impl DecodeCudaState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        session: &mut InferenceSession,
        io: DecodeCudaIo<'_>,
        present_to_past: &HashMap<String, String>,
        fixed_state_inputs: &HashSet<String>,
        csa_record_specs: &[CsaRecordBindingSpec],
        csa_carry_specs: &[CsaCarryBindingSpec],
        capacity: CudaKvCapacity,
        mut graph_capture: GraphCaptureDecision,
        position_rank: usize,
        kv_layout: KvCommitLayout,
        requested_batch: Option<usize>,
    ) -> anyhow::Result<Self> {
        Self::validate_csa_binding_specs(session, csa_record_specs, csa_carry_specs)?;
        let kv_commits_on_demand = session.commits_on_demand();
        // Stage 2b-impl-4 (#750): the persistent decode bindings are shaped for
        // `batch` sequences and batch-N is now turned ON. The batch extent comes
        // from `requested_batch` (how `--max-batch` reaches here) or, failing
        // that, `NXRT_NATIVE_DECODE_BATCH`, defaulting to `1`. It is pinned
        // for the whole session so CUDA-graph capture binds a stable batch shape
        // (capture requires stable shapes). At the default `batch == 1`
        // every emitted shape, IO binding, mask/token/position write, KV commit
        // geometry and device-argmax read-back is byte-identical to the previous
        // hard-coded `1`, so decode stays the #750 byte-identity reference.
        let batch = resolve_native_decode_batch(requested_batch)?;
        // Seq-major KV addressing is capacity-independent at batch index 0 (the
        // only index native decode uses): token `t` always lands at
        // `t * kv_heads * head_dim`, and the baked `cache_capacity` scalar only
        // scales the batch term (= 0 here). So a seq-major VMM binding can report
        // a *fixed* full-context physical stride while committing token stripes
        // on demand — growth then changes neither device pointer nor physical
        // shape nor addressing, and the captured decode graph survives it. Head-
        // major uses `cache_capacity` as the per-head stride, so its addressing
        // shifts on growth and it must keep the growing-bucket (re-capture) model.
        // The legacy realloc path (no VMM) also keeps the growing-bucket model.
        let seq_major_fixed = kv_commits_on_demand && kv_layout.is_seq_major();
        let initial_bucket_len = nxrt_kv::kv_capacity_bucket(0, capacity.max_len);
        // The VMM path reserves the full context's virtual address range up
        // front, so it needs a concrete `max_len`. A metadata-less model leaves
        // `capacity.max_len` at the `usize::MAX` sentinel, which cannot be
        // reserved (issue #1266); resolve it — only for the VMM reservation —
        // to the largest token count the device could ever hold. On the non-VMM
        // path (or a model that declares its max length) this is just
        // `capacity.max_len`, so behaviour there is unchanged.
        let vmm_reserved_max_len = if kv_commits_on_demand && capacity.max_len == usize::MAX {
            Self::vmm_unbounded_reservation_len(&capacity)?
        } else {
            capacity.max_len
        };
        // The capacity reported to the bindings (physical axis-2 / mask island).
        // Seq-major fixed stride pins this at the hard maximum from the start;
        // everything else starts at the initial bucket and grows it.
        let reported_len = if seq_major_fixed {
            vmm_reserved_max_len
        } else {
            initial_bucket_len
        };
        let max_len = reported_len;
        let mask = if let Some(attention_mask) = io.attention_mask {
            // The mask binding is `[batch, len]`, so its committed / reserved byte
            // extents span `batch` rows (stage 2b-impl-2, #750). Every current
            // caller constructs at `batch == 1`, so the emitted byte counts are
            // byte-identical to the previous single-row `len × i64` computation.
            let mask_bytes = batch
                .checked_mul(max_len)
                .and_then(|elements| elements.checked_mul(std::mem::size_of::<i64>()))
                .context("initial CUDA mask size overflow")?;
            let binding = if kv_commits_on_demand {
                // The VMM committed-range binding reserves the full logical mask
                // island (`batch × vmm_reserved_max_len`) up front and commits only
                // the initial bucket. `vmm_reserved_max_len` is the sentinel
                // resolved to a concrete device-memory bound for a metadata-less
                // model (issue #1266), so this reservation multiply is always
                // bounded on the VMM path. The non-VMM binding below never reserves
                // the full extent, so it must not compute this value at all
                // (computing it unconditionally overflowed and aborted construction
                // for any metadata-less model even though the non-VMM path never
                // uses it).
                let full_mask_bytes = batch
                    .checked_mul(vmm_reserved_max_len)
                    .and_then(|elements| elements.checked_mul(std::mem::size_of::<i64>()))
                    .context("full CUDA mask reservation size overflow")?;
                // Seq-major fixed stride commits the whole (tiny) mask at
                // construction so the mask island is shape-static at the hard max
                // and never grows; every other path commits only the initial mask
                // bucket and grows it in place.
                let mask_committed_bytes = if seq_major_fixed {
                    full_mask_bytes
                } else {
                    mask_bytes
                };
                let committed = std::iter::once(0..mask_committed_bytes).collect::<Vec<_>>();
                let binding = session.allocate_device_binding_committed(
                    attention_mask,
                    None::<String>,
                    DataType::Int64,
                    vec![batch, max_len],
                    vec![batch, max_len],
                    full_mask_bytes,
                    committed,
                )?;
                native_cuda_memset_zero(binding.device_ptr() as usize, mask_committed_bytes)?;
                binding
            } else {
                // The non-VMM binding allocates exactly `[batch, max_len]` and never
                // reserves the full logical extent, so it never touches
                // `capacity.max_len` (which is `usize::MAX` for a metadata-less
                // model). Its committed region is the whole `mask_bytes` allocation.
                let binding = session.allocate_device_binding(
                    attention_mask,
                    None::<String>,
                    DataType::Int64,
                    vec![batch, max_len],
                    vec![batch, max_len],
                )?;
                native_cuda_memset_zero(binding.device_ptr() as usize, mask_bytes)?;
                binding
            };
            Some(binding)
        } else {
            None
        };

        let mut pairs = present_to_past
            .iter()
            .map(|(present, past)| (present.clone(), past.clone()))
            .collect::<Vec<_>>();
        pairs.sort_unstable_by(|left, right| left.1.cmp(&right.1));
        pairs.sort_by_key(|(_, past)| fixed_state_inputs.contains(past));
        let csa_record_inputs = csa_record_specs
            .iter()
            .map(|spec| spec.past.as_str())
            .collect::<HashSet<_>>();
        let mut bindings = Vec::with_capacity(4 + pairs.len());
        let mask_binding = mask.map(|binding| {
            let index = bindings.len();
            bindings.push(binding);
            index
        });
        let kv_start = bindings.len();
        for (present, past) in pairs.iter().filter(|(_, past)| {
            !fixed_state_inputs.contains(past) && !csa_record_inputs.contains(past.as_str())
        }) {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == *past)
                .with_context(|| format!("missing CUDA KV input metadata for '{past}'"))?;
            let (physical_shape, logical_shape) = Self::persistent_state_shapes(
                past,
                meta.dtype,
                &meta.shape,
                batch,
                max_len,
                false,
            )?;
            let binding = if kv_commits_on_demand {
                let allocation_bytes = Self::full_vmm_kv_allocation_bytes(
                    &physical_shape,
                    meta.dtype,
                    vmm_reserved_max_len,
                )
                .with_context(|| {
                    format!("sizing full VMM-backed CUDA KV reservation for '{past}'")
                })?;
                let initial_range = if seq_major_fixed {
                    // Physical shape is pinned at the hard max, but only the
                    // initial dense token prefix is mapped; growth commits more
                    // stripes without ever changing the reported shape.
                    let mut initial_shape = physical_shape.clone();
                    initial_shape[2] = initial_bucket_len;
                    Self::initial_vmm_kv_committed_range(&initial_shape, meta.dtype).with_context(
                        || format!("sizing initial VMM-backed CUDA KV bucket for '{past}'"),
                    )?
                } else {
                    Self::initial_vmm_kv_committed_range(&physical_shape, meta.dtype).with_context(
                        || format!("sizing initial VMM-backed CUDA KV bucket for '{past}'"),
                    )?
                };
                session.allocate_device_binding_committed(
                    past.clone(),
                    Some(present.clone()),
                    meta.dtype,
                    physical_shape,
                    logical_shape,
                    allocation_bytes,
                    vec![initial_range],
                )?
            } else {
                session.allocate_device_binding(
                    past.clone(),
                    Some(present.clone()),
                    meta.dtype,
                    physical_shape,
                    logical_shape,
                )?
            };
            bindings.push(binding);
        }
        let kv_end = bindings.len();
        if kv_commits_on_demand {
            for binding in &mut bindings[kv_start..kv_end] {
                // Zero only the committed region. For seq-major fixed stride the
                // physical shape is the hard max but only `initial_bucket_len`
                // tokens are mapped, so zeroing the full shape would touch
                // uncommitted pages and fault.
                let mut committed_shape = binding.physical_shape().to_vec();
                if seq_major_fixed {
                    committed_shape[2] = initial_bucket_len;
                }
                let bytes =
                    checked_shape_bytes(&committed_shape, binding.dtype).with_context(|| {
                        format!(
                            "initial VMM-backed CUDA KV '{}' bucket size overflows for shape {:?}",
                            binding.input_name(),
                            committed_shape
                        )
                    })?;
                native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            }
        }
        let csa_record_start = bindings.len();
        let mut csa_record_layouts = Vec::with_capacity(csa_record_specs.len());
        let mut csa_initialization_fills = 0_u64;
        let mut csa_initialization_bytes = 0_u64;
        for spec in csa_record_specs {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == spec.past)
                .with_context(|| {
                    format!("missing CUDA CSA record input metadata for '{}'", spec.past)
                })?;
            if meta.shape.len() != 3 {
                bail!(
                    "CUDA CSA {:?} input '{}' must be rank 3 [batch, records, width], got {:?}",
                    spec.role,
                    spec.past,
                    meta.shape
                );
            }
            let row_width = match meta.shape[2] {
                Dim::Static(width) if width > 0 => width,
                _ => bail!(
                    "CUDA CSA {:?} input '{}' requires a static non-zero record width, got {:?}",
                    spec.role,
                    spec.past,
                    meta.shape
                ),
            };
            let ratio = spec.ratio.tokens_per_record();
            let capacity_records = vmm_reserved_max_len.div_ceil(ratio);
            let physical_shape = vec![batch, capacity_records, row_width];
            let logical_shape = vec![batch, 0, row_width];
            let binding_index = bindings.len();
            let binding = session.allocate_device_binding_fixed_strides(
                spec.past.clone(),
                spec.present.clone(),
                meta.dtype,
                physical_shape.clone(),
                logical_shape,
            )?;
            let bytes = checked_shape_bytes(&physical_shape, meta.dtype).with_context(|| {
                format!(
                    "CUDA CSA {:?} allocation size overflow for '{}' shape {physical_shape:?}",
                    spec.role, spec.past
                )
            })?;
            native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            csa_initialization_fills = csa_initialization_fills
                .checked_add(1)
                .context("CUDA compressed-state initialization count overflow")?;
            csa_initialization_bytes = csa_initialization_bytes
                .checked_add(
                    u64::try_from(bytes)
                        .context("CUDA compressed-state initialization byte count exceeds u64")?,
                )
                .context("CUDA compressed-state initialization byte census overflow")?;
            let element_bytes = meta.dtype.checked_storage_bytes(1).with_context(|| {
                format!(
                    "CUDA CSA {:?} input '{}' has unsupported dtype {:?}",
                    spec.role, spec.past, meta.dtype
                )
            })?;
            let layout = CsaRecordLayout {
                binding_index,
                role: spec.role,
                ratio,
                batch,
                capacity_records,
                row_width,
                element_bytes,
            };
            if batch > 1 && capacity_records > 1 {
                let first_last = layout.record_offset_bytes(0, capacity_records - 1)?;
                let second_first = layout.record_offset_bytes(1, 0)?;
                let record_bytes = row_width
                    .checked_mul(element_bytes)
                    .context("CSA record byte width overflow")?;
                if first_last
                    .checked_add(record_bytes)
                    .context("CSA record row end overflow")?
                    > second_first
                {
                    bail!(
                        "CUDA CSA {:?} layout aliases batch rows for '{}'",
                        spec.role,
                        spec.past
                    );
                }
            }
            bindings.push(binding);
            csa_record_layouts.push(layout);
        }
        let csa_record_end = bindings.len();
        let csa_carry_inputs = csa_carry_specs
            .iter()
            .map(|spec| spec.past.as_str())
            .collect::<HashSet<_>>();
        for (present, past) in pairs
            .iter()
            .filter(|(_, past)| fixed_state_inputs.contains(past))
        {
            let meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == *past)
                .with_context(|| format!("missing fixed CUDA state input metadata for '{past}'"))?;
            let (physical_shape, logical_shape) =
                Self::persistent_state_shapes(past, meta.dtype, &meta.shape, batch, max_len, true)?;
            let binding = session.allocate_device_binding(
                past.clone(),
                Some(present.clone()),
                meta.dtype,
                physical_shape.clone(),
                logical_shape,
            )?;
            let bytes = checked_shape_bytes(&physical_shape, meta.dtype).with_context(|| {
                    format!(
                        "fixed CUDA decoder state allocation size overflow for '{past}' shape {physical_shape:?}"
                    )
                })?;
            native_cuda_memset_zero(binding.device_ptr() as usize, bytes)?;
            if csa_carry_inputs.contains(past.as_str()) {
                csa_initialization_fills = csa_initialization_fills
                    .checked_add(1)
                    .context("CUDA compressed-state initialization count overflow")?;
                csa_initialization_bytes =
                    csa_initialization_bytes
                        .checked_add(u64::try_from(bytes).context(
                            "CUDA compressed-state initialization byte count exceeds u64",
                        )?)
                        .context("CUDA compressed-state initialization byte census overflow")?;
            }
            bindings.push(binding);
        }
        let fixed_state_end = bindings.len();
        let expected_csa_bindings = csa_record_specs
            .len()
            .checked_add(csa_carry_specs.len())
            .context("CUDA compressed-state binding count overflow")?;
        if usize::try_from(csa_initialization_fills).ok() != Some(expected_csa_bindings) {
            bail!(
                "CUDA compressed-state setup initialized {csa_initialization_fills} of \
                 {expected_csa_bindings} governed record/carry bindings"
            );
        }

        let logits_meta = session
            .outputs()
            .iter()
            .find(|meta| meta.name == io.logits)
            .with_context(|| format!("missing CUDA logits output metadata for '{}'", io.logits))?;
        if !matches!(
            logits_meta.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) || logits_meta.shape.is_empty()
        {
            bail!(
                "CUDA logits output '{}' must be non-scalar f32, f16 or bf16, got {:?} {:?}",
                io.logits,
                logits_meta.dtype,
                logits_meta.shape
            );
        }
        let logits_dtype = logits_meta.dtype;
        let logits_shape =
            Self::persistent_output_shape(io.logits, logits_dtype, &logits_meta.shape, batch)?;
        let logits_device_binding = session.allocate_device_output_binding(
            io.logits,
            logits_dtype,
            logits_shape.clone(),
            logits_shape.clone(),
        )?;

        let present_outputs = present_to_past.keys().cloned().collect::<HashSet<_>>();
        let auxiliary_meta = session
            .outputs()
            .iter()
            .filter(|meta| meta.name != io.logits && !present_outputs.contains(&meta.name))
            .cloned()
            .collect::<Vec<_>>();

        // Structural safe-collapse analysis for auxiliary outputs. The native
        // decoder pins batch and query-seq to `1` at decode, so a symbolic aux
        // dimension is only safe to collapse to `1` when it is one of those
        // structurally-unit axes. Gather every symbol the decoder binds to `1`:
        // input_ids / position_ids (bound to `[1, 1]`) on all axes, plus the
        // batch axis (axis 0) of attention_mask and each past-KV input. Any
        // other symbolic aux dim (e.g. one indexed by total_seq / past+1) is
        // data-dependent and must not be collapsed. See RULES.md §2 — this is a
        // purely structural signal, never a model-name gate.
        let mut unit_symbols: HashSet<SymbolId> = HashSet::new();
        let sequence_input_name = io
            .inputs_embeds
            .as_ref()
            .map(|embeds| embeds.name)
            .unwrap_or(io.input_ids);
        if let Some(meta) = session
            .inputs()
            .iter()
            .find(|meta| meta.name == sequence_input_name)
        {
            Self::collect_unit_symbols(&meta.shape, false, &mut unit_symbols);
        }
        if let Some(position_ids) = io.position_ids
            && let Some(meta) = session
                .inputs()
                .iter()
                .find(|meta| meta.name == position_ids)
        {
            Self::collect_unit_symbols(&meta.shape, false, &mut unit_symbols);
        }
        // Captured decode binds `logits_indices` to a single row (see its
        // persistent binding below), so its row symbol is a decode unit too.
        // `persistent_output_shape` sizes a symbolic axis 0 by `batch`, so this
        // holds only for single-sequence decode.
        if batch == 1
            && let Some(logits_indices) = io.logits_indices
            && let Some(meta) = session
                .inputs()
                .iter()
                .find(|meta| meta.name == logits_indices)
        {
            Self::collect_unit_symbols(&meta.shape, false, &mut unit_symbols);
        }
        if let Some(attention_mask) = io.attention_mask
            && let Some(meta) = session
                .inputs()
                .iter()
                .find(|meta| meta.name == attention_mask)
        {
            Self::collect_unit_symbols(&meta.shape, true, &mut unit_symbols);
        }
        for past in present_to_past.values() {
            if let Some(meta) = session.inputs().iter().find(|meta| &meta.name == past) {
                Self::collect_unit_symbols(&meta.shape, true, &mut unit_symbols);
            }
        }

        let auxiliary_start = bindings.len();
        let mut declined_auxiliary: Vec<String> = Vec::new();
        let mut csa_selected_indices_layouts = Vec::new();
        for meta in auxiliary_meta {
            let csa_selected_layout = CsaRecordLayout::csa_selected_indices_persistent_shape(
                session.graph(),
                &meta.name,
                batch,
            );
            if csa_selected_layout.is_none()
                && let Some((axis, symbol)) =
                    Self::unresolved_symbolic_axis(&meta.shape, &unit_symbols)
            {
                // The output's extent on this axis is data-dependent and not
                // structurally identifiable as batch or query-seq. Collapsing
                // it to `1` (as a persistent device binding requires) would
                // under-allocate, so we deliberately do NOT bind it. The eager
                // executor JIT-sizes and materializes this output every step,
                // so decode still works; only CUDA graph capture is forfeited
                // (capture demands a stable device address for every output).
                let symbol_label = session
                    .graph()
                    .symbol_constraints
                    .get(&symbol)
                    .and_then(|constraints| constraints.name.clone())
                    .unwrap_or_else(|| format!("symbol#{}", symbol.0));
                declined_auxiliary.push(format!(
                    "'{}' (axis {axis} is symbolic dim '{symbol_label}', not structurally batch or query-seq)",
                    meta.name
                ));
                continue;
            }
            // Batch-symbol pinning (stage 2b-impl-4, #750): auxiliary outputs
            // whose axis 0 is the batch symbol are bound at the pinned `batch`
            // extent, exactly like the logits binding, so CUDA-graph capture
            // admits a batch-N grid for every declared output rather than sizing
            // one output to `1` and mis-shaping the replay. `persistent_output_shape`
            // maps a symbolic axis 0 → `batch` and every other symbolic (decode-
            // unit) axis → `1`; the `unresolved_symbolic_axis` gate above has
            // already declined any output with a non-unit symbolic axis. At
            // `batch == 1` this is byte-identical to the historical collapse.
            match csa_selected_layout {
                Some(mut layout) => {
                    layout.binding_index = bindings.len();
                    let physical_shape = layout.physical_shape();
                    let logical_shape = layout.logical_shape(0);
                    bindings.push(
                        session
                            .allocate_device_binding_fixed_strides(
                                "",
                                &meta.name,
                                meta.dtype,
                                physical_shape,
                                logical_shape,
                            )
                            .with_context(|| {
                                format!(
                                    "failed to allocate fixed-stride CUDA device binding for \
                                     compressed-state auxiliary output '{}'",
                                    meta.name
                                )
                            })?,
                    );
                    csa_selected_indices_layouts.push(layout);
                }
                None => {
                    let shape =
                        Self::persistent_output_shape(&meta.name, meta.dtype, &meta.shape, batch)?;
                    bindings.push(
                        session
                            .allocate_device_output_binding(
                                &meta.name,
                                meta.dtype,
                                shape.clone(),
                                shape,
                            )
                            .with_context(|| {
                                format!(
                                    "failed to allocate persistent CUDA device binding for auxiliary graph output '{}'; CUDA graph capture requires every declared output to keep a stable device address",
                                    meta.name
                                )
                            })?,
                    );
                }
            }
        }
        let auxiliary_end = bindings.len();
        let base_binding_count = bindings.len();

        // If any auxiliary output could not be persistently bound, CUDA graph
        // capture is impossible (an unbound output would materialize on the
        // host mid-capture). Decline capture up front, with a clear structural
        // reason, and fall back to the eager device path — which still decodes
        // correctly by dynamically allocating the unbindable output each step.
        if !declined_auxiliary.is_empty() {
            if graph_capture.is_enabled() {
                graph_capture.decline_if_enabled(
                    "auxiliary_outputs_have_fixed_persistent_shapes",
                    format_args!(
                        "auxiliary output(s) {} carry unresolved symbolic dimensions",
                        declined_auxiliary.join(", ")
                    ),
                );
            } else {
                tracing::debug!(
                    "native CUDA decode leaving auxiliary output(s) {} unbound (unresolved symbolic dimensions); eager path allocates them dynamically",
                    declined_auxiliary.join(", ")
                );
            }
        }

        let input_ids_binding = bindings.len();
        if let Some(embeds) = &io.inputs_embeds {
            // Fused VLM decoder (Inc3a): the sequence input is a float
            // `[1, 1, hidden]` embedding, not an `Int64 [1, 1]` token id. This
            // persistent binding keeps the sequence-binding index valid; the
            // eager inputs_embeds decode path binds the per-step embedding as an
            // owned input rather than through this slot, so it is never the
            // captured token-write target.
            bindings.push(session.allocate_device_binding(
                embeds.name,
                None::<String>,
                embeds.dtype,
                vec![batch, 1, embeds.hidden],
                vec![batch, 1, embeds.hidden],
            )?);
        } else {
            bindings.push(session.allocate_device_binding(
                io.input_ids,
                None::<String>,
                DataType::Int64,
                vec![batch, 1],
                vec![batch, 1],
            )?);
        }
        let position_ids_binding = if let Some(position_ids) = io.position_ids {
            let index = bindings.len();
            // A rank-N mrope decoder declares `position_ids [N, B, S]`; the single
            // decode step collapses sequence to 1 → `[N, batch, 1]`. Rank 1 is
            // the conventional `[batch, 1]`. At `batch == 1` this is byte-
            // identical to the historical `[1, 1]` / `[N, 1, 1]`.
            let shape = if position_rank == 1 {
                vec![batch, 1]
            } else {
                vec![position_rank, batch, 1]
            };
            bindings.push(session.allocate_device_binding(
                position_ids,
                None::<String>,
                DataType::Int64,
                shape.clone(),
                shape,
            )?);
            Some(index)
        } else {
            None
        };
        let logits_indices_binding = if let Some(name) = io.logits_indices {
            let index = bindings.len();
            let mut binding = session.allocate_device_binding(
                name,
                None::<String>,
                DataType::Int64,
                vec![1],
                vec![1],
            )?;
            binding.write_bytes(0, &0i64.to_le_bytes())?;
            bindings.push(binding);
            Some(index)
        } else {
            None
        };
        // Inc3c capture: record the per-step supplied ports that get a persistent
        // device binding — the `inputs_embeds` sequence binding (already allocated
        // above as `input_ids_binding`) plus each routed port (allocated here).
        // The Inc3c capture path writes these each step then replays the captured
        // graph; the default eager path leaves them untouched.
        let mut captured_step_inputs = Vec::with_capacity(io.routed.len() + 1);
        if let Some(embeds) = &io.inputs_embeds {
            captured_step_inputs.push(CapturedStepInputBinding {
                name: embeds.name.to_string(),
                binding_index: input_ids_binding,
                byte_len: embeds.dtype.storage_bytes(embeds.hidden),
            });
        }
        for routed in &io.routed {
            let index = bindings.len();
            let elems: usize = routed.shape.iter().product();
            bindings.push(session.allocate_device_binding(
                routed.name,
                None::<String>,
                routed.dtype,
                routed.shape.clone(),
                routed.shape.clone(),
            )?);
            captured_step_inputs.push(CapturedStepInputBinding {
                name: routed.name.to_string(),
                binding_index: index,
                byte_len: routed.dtype.storage_bytes(elems),
            });
        }
        let logits_binding = bindings.len();
        bindings.push(logits_device_binding);

        #[cfg(feature = "native-cuda")]
        let argmax_words = {
            let vocab = *logits_shape
                .last()
                .context("CUDA logits shape has no vocabulary dimension")?;
            // The device-argmax result buffer holds a `2 × batch` header (a token
            // id + capture-error pair per sequence) plus per-sequence scratch
            // (stage 2b-impl-3, #750). At `batch == 1` this is byte-identical to
            // the previous `2 + scratch_words(vocab)` allocation.
            2 * batch + nxrt_ep_api::offload::device_argmax_scratch_words(vocab, batch)
        };
        #[cfg(not(feature = "native-cuda"))]
        let argmax_words = 2 * batch;
        let greedy_result = session.allocate_device_output_binding(
            "__native_greedy_argmax",
            DataType::Uint32,
            vec![argmax_words],
            vec![2 * batch],
        )?;

        // CSA record sessions use segmented capture: nodes whose geometry
        // depends on a growing logical prefix remain eager seams while stable
        // device islands capture. Preserve the historical whole-run decline for
        // every other decoder until it has an equivalent state contract.
        if graph_capture.is_enabled() && csa_record_specs.is_empty() {
            let dynamic_logical = bindings
                .iter()
                .filter(|binding| binding.has_dynamic_logical_input_shape())
                .map(|binding| binding.input_name())
                .collect::<Vec<_>>();
            if !dynamic_logical.is_empty() {
                graph_capture.decline_if_enabled(
                    "persistent_inputs_have_fixed_logical_shapes",
                    format_args!(
                        "input binding(s) {} expose a growing logical prefix instead of fixed capacity",
                        dynamic_logical.join(", ")
                    ),
                );
            }
        }
        // The attention-mask binding (bindings[0]) is allocated with the
        // consumer-scoped capacity policy: it exposes its logical valid length
        // whenever any consumer is not a padded-capacity-safe kernel (Shape /
        // ReduceSum). Such a mask cannot be frozen to physical `max_len` during
        // single-token decode — doing so leaks the padded width into that
        // consumer (e.g. GLM-5.2's indexer `Add`, which broadcasts the mask
        // against a logical-width score). At construction the mask's logical and
        // physical shapes are still equal (`max_len`), so it is not yet caught by
        // the `has_dynamic_logical_input_shape` scan above; recognise it here from
        // the static policy so decode drives it at the growing logical length and,
        // like any growing logical input, forfeits CUDA-graph capture.
        let mask_exposes_logical =
            mask_binding.is_some_and(|index| bindings[index].exposes_logical_input_shape());
        let mask_decode_freeze_safe =
            mask_binding.is_none_or(|index| bindings[index].mask_decode_freeze_safe());
        if graph_capture.is_enabled()
            && csa_record_specs.is_empty()
            && mask_exposes_logical
            && !mask_decode_freeze_safe
            && let Some(mask_index) = mask_binding
        {
            graph_capture.decline_if_enabled(
                "attention_mask_consumers_are_capacity_aware",
                format_args!(
                    "attention-mask binding '{}' exposes its logical valid length to a non-capacity-aware consumer",
                    bindings[mask_index].input_name()
                ),
            );
        }
        let graph_enabled = graph_capture.is_enabled();
        let graph_decline_reason = graph_capture.into_decline_reason();
        if let Some(reason) = &graph_decline_reason {
            tracing::warn!(
                "native CUDA decode graph capture disabled: {reason}; decode continues eagerly"
            );
        }

        // Inc3c: enable the captured per-step-input path when (a) graph capture
        // is structurally available (`graph_enabled`), (b) the decoder actually
        // has per-step supplied ports (embeds/routed), and (c) the opt-out env
        // `NXRT_NATIVE_DECODER_CAPTURE_STEP_INPUTS` is not falsy. This is
        // now **default-on**: a capture-eligible multi-component decoder reuses
        // the `run_bound_step` graph instead of the eager owned uploads. The
        // structural gates (a)/(b) still auto-decline ineligible decoders (a
        // growing-logical binding or a mask exposed to a non-capacity-aware
        // consumer clears `graph_enabled`), so default-on never captures a wrong
        // decoder; the eager owned path stays as the byte-identical fallback.
        let capture_step_inputs =
            graph_enabled && !captured_step_inputs.is_empty() && capture_step_inputs_enabled();

        // Pin the fixed-capacity KV sequence-axis symbols CONSTANT so CUDA-graph
        // capture ADMITS the GroupQueryAttention (and capacity-Attention) nodes
        // instead of vetoing each per-layer node as a growing-seq eager seam. The
        // runtime has just bound fixed-capacity, device-resident KV at physical
        // `[.., max_len, ..]` with the valid attended length read on-device, so
        // the attention kernels' launch grids are capacity-sized (constant within
        // a capture) and a captured replay is shape-static. Gated on
        // `graph_enabled`: a growing/paged KV decoder clears it and never pins,
        // preserving the classifier's growing-seq veto for those paths. KV growth
        // / capacity-bucket rebucket invalidates and re-captures the graph, so a
        // pinned symbol is never replayed against a stale grid.
        if graph_enabled {
            let pinned = session.pin_fixed_capacity_kv_capture_symbols();
            if pinned > 0 {
                tracing::debug!(
                    max_len,
                    pinned,
                    "native CUDA decode: pinned fixed-capacity KV seq symbol(s) for graph capture"
                );
            }
        }

        // Arm the device-resident token-feedback loop (opt-in) when the topology
        // is device-loopable: graph capture engaged, a single sequence, a rank-1
        // i64 `position_ids` binding, and an i64 attention mask frozen to
        // physical `max_len` (not logical-exposed). The scratch binding holds `k`
        // u32 token-log slots plus one u32 capture-error accumulator word; the
        // device token-writer folds each step's token straight into the
        // persistent `input_ids`/`position_ids`/mask bindings device-to-device.
        let device_token_loop_k_req = device_token_loop_k_from_env();
        let input_ids_is_i64 = bindings[input_ids_binding].dtype == DataType::Int64;
        let position_is_i64 =
            position_ids_binding.is_some_and(|index| bindings[index].dtype == DataType::Int64);
        let mask_is_i64 =
            mask_binding.is_some_and(|index| bindings[index].dtype == DataType::Int64);
        // When the model has a persistent position_ids binding it must be a
        // rank-1 i64 binding the writer can advance; when there is none, position
        // is derived from the mask alone (still byte-identical) and the writer
        // only folds the token id and mask bit.
        let position_topology_ok = match position_ids_binding {
            Some(_) => position_rank == 1 && position_is_i64,
            None => true,
        };
        let device_token_loop_write_position = position_ids_binding.is_some();
        let device_token_loop_ready = device_token_loop_k_req > 0
            && graph_enabled
            && !mask_exposes_logical
            && batch == 1
            && input_ids_is_i64
            && mask_is_i64
            && position_topology_ok;
        let device_token_loop_k = if device_token_loop_ready {
            device_token_loop_k_req
        } else {
            0
        };
        let device_token_loop_scratch = if device_token_loop_ready {
            let words = device_token_loop_k + 1;
            Some(session.allocate_device_output_binding(
                "__native_device_token_loop",
                DataType::Uint32,
                vec![words],
                vec![words],
            )?)
        } else {
            None
        };
        if device_token_loop_k_req > 0 {
            tracing::info!(
                requested_k = device_token_loop_k_req,
                armed = device_token_loop_ready,
                effective_k = device_token_loop_k,
                write_position = device_token_loop_write_position,
                "native CUDA device token loop configuration"
            );
        }
        let state_instance = CUDA_STATE_INSTANCE_IDS
            .try_update(
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
                |current| current.checked_add(1),
            )
            .map_err(|_| anyhow::anyhow!("native CUDA decoder instance identity exhausted"))?;

        Ok(Self {
            batch,
            logical_len: 0,
            row_lens: vec![0; batch],
            row_active: vec![true; batch],
            max_len,
            bindings,
            base_binding_count,
            kv_binding_range: kv_start..kv_end,
            csa_record_binding_range: csa_record_start..csa_record_end,
            csa_record_layouts,
            csa_selected_indices_layouts,
            csa_record_growth_events: 0,
            csa_initialization_fills,
            csa_initialization_bytes,
            fixed_state_binding_range: csa_record_end..fixed_state_end,
            state_restore_poison: None,
            state_identity: CudaStateIdentity {
                instance: state_instance,
                physical_generation: 1,
                logical: None,
            },
            scratch_journal_telemetry: Arc::new(CudaScratchJournalTelemetry::default()),
            auxiliary_binding_range: auxiliary_start..auxiliary_end,
            mask_binding,
            input_ids_binding,
            position_ids_binding,
            logits_indices_binding,
            position_rank,
            captured_step_inputs,
            capture_step_inputs,
            logits_binding,
            logits_shape,
            logits_dtype,
            greedy_result,
            graph_enabled,
            mask_exposes_logical,
            mask_decode_freeze_safe,
            graph_phase: GraphPhase::NeedsWarmup,
            inline_graph_phase: GraphPhase::NeedsWarmup,
            graph_captures: 0,
            graph_replays: 0,
            graph_fallbacks: 0,
            graph_invalidations: 0,
            cuda_decode_submissions: 0,
            kv_growth_events: 0,
            workspace_growth: WorkspaceGrowth::default(),
            kv_growth_d2d_copy_bytes: 0,
            graph_growth_keeps: 0,
            // Seq-major fixed stride starts with only the initial dense token
            // prefix mapped; every other path reports its physical capacity as
            // fully committed (head-major grows the bucket, legacy reallocates).
            kv_committed_len: if seq_major_fixed {
                initial_bucket_len
            } else {
                reported_len
            },
            graph_growth_decision: None,
            capacity,
            kv_commits_on_demand,
            kv_layout,
            graph_decline_reason,
            graph_fallback_reason: None,
            graph_fallback_report: None,
            auxiliary_bind_declines: declined_auxiliary,
            retain_graph_on_rewind: false,
            // Dormant seam (default off): retaining the M=1 graph across a spec
            // verify+commit cycle is not capture-safe until the M=K verify is
            // itself captured with a pinned workspace. See the field docs and the
            // decision note for the GPU evidence.
            retain_decode_graph_across_spec: false,
            #[cfg(test)]
            padded_query_capacity: None,
            device_token_loop_k,
            device_token_loop_ready,
            device_token_loop_write_position,
            device_token_loop_scratch,
            device_token_loop_steps: 0,
            verify_width: None,
            verify_graph_phase: GraphPhase::NeedsWarmup,
            verify_token_binding: None,
            verify_position_binding: None,
            verify_logits_binding: None,
            verify_aux_bindings: Vec::new(),
            verify_graph_captures: 0,
            verify_graph_replays: 0,
            verify_graph_fallbacks: 0,
            verify_graph_invalidations: 0,
        })
    }
}
