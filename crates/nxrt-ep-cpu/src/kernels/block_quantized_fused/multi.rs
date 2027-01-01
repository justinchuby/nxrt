use super::*;

// ═════════════════════════════════════════════════════════════════════════════
// 1. BlockQuantizedMultiMatMul
// ═════════════════════════════════════════════════════════════════════════════

pub(super) struct MultiMatMulConfig {
    pub(super) k: usize,
    pub(super) ns: Vec<usize>,
    pub(super) formats: Vec<BlockFormat>,
    pub(super) integer: Vec<Option<IntegerRowDot>>,
}

pub(super) fn parse_multi_config(node: &Node) -> Result<MultiMatMulConfig> {
    let k = required_positive_attr(node, "K").map_err(|e| op_err(OP_MULTI, e))?;
    let ns_raw = node
        .attr("ns")
        .and_then(Attribute::as_ints)
        .ok_or_else(|| op_err(OP_MULTI, "missing required integer-list attribute 'ns'"))?;
    if !(2..=MAX_MULTI_BANKS).contains(&ns_raw.len()) {
        return Err(op_err(
            OP_MULTI,
            format!(
                "attribute 'ns' must contain 2..={MAX_MULTI_BANKS} output widths, got {}",
                ns_raw.len()
            ),
        ));
    }
    let mut ns = Vec::with_capacity(ns_raw.len());
    for (idx, &width) in ns_raw.iter().enumerate() {
        if width <= 0 {
            return Err(op_err(
                OP_MULTI,
                format!("attribute 'ns[{idx}]' must be positive, got {width}"),
            ));
        }
        ns.push(width as usize);
    }
    let formats = parse_formats_attr(OP_MULTI, node, ns.len())?;
    let (_, arithmetics) = parse_bank_arithmetics(OP_MULTI, node, ns.len())?;
    let integer = bank_integer_dots(OP_MULTI, &arithmetics, &formats)?;
    Ok(MultiMatMulConfig {
        k,
        ns,
        formats,
        integer,
    })
}

pub struct BlockQuantizedMultiMatMulKernel {
    pub(super) k: usize,
    pub(super) ns: Vec<usize>,
    pub(super) formats: Vec<BlockFormat>,
    /// Integer executor per bank (`None` = float32 bank).
    pub(super) integer: Vec<Option<IntegerRowDot>>,
    /// Governed persistent rows8 repack per bank (q8_k on Q4_K only).
    pub(super) rows8: Rows8Banks,
    pub(super) constant_inputs: Vec<bool>,
    pub(super) total_n: usize,
}

/// Fused factories hold the CPU EP's derived-weight memory so integer banks
/// can retain governed persistent rows8 repacks like standalone matmuls.
#[derive(Default)]
pub struct BlockQuantizedMultiMatMulFactory {
    pub(super) memory: crate::DerivedWeightMemory,
}

impl BlockQuantizedMultiMatMulFactory {
    pub(in super::super) fn new(memory: crate::DerivedWeightMemory) -> Self {
        Self { memory }
    }

    pub(super) fn build(&self, node: &Node) -> Result<BlockQuantizedMultiMatMulKernel> {
        let cfg = parse_multi_config(node)?;
        let total_n = cfg
            .ns
            .iter()
            .try_fold(0usize, |acc, &n| acc.checked_add(n))
            .ok_or_else(|| op_err(OP_MULTI, "sum of 'ns' output widths overflows usize"))?;
        let dims: Vec<_> = cfg.ns.iter().map(|&n| (cfg.k, n)).collect();
        let rows8 = rows8_banks(&self.memory, &cfg.integer, &cfg.formats, &dims);
        Ok(BlockQuantizedMultiMatMulKernel {
            k: cfg.k,
            ns: cfg.ns,
            formats: cfg.formats,
            integer: cfg.integer,
            rows8,
            constant_inputs: Vec::new(),
            total_n,
        })
    }
}

impl KernelFactory for BlockQuantizedMultiMatMulFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        parse_multi_config(node).err().map(|e| e.to_string())
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(self.build(node)?))
    }
}

impl BlockQuantizedMultiMatMulKernel {
    pub(super) fn workspace_for_rows(&self, rows: usize) -> Result<WorkspaceLayout<2>> {
        let elems = rows
            .checked_mul(self.total_n)
            .ok_or_else(|| op_err(OP_MULTI, "staging element count overflow"))?;
        let quantized = quantized_bytes(OP_MULTI, &self.integer, rows, self.k)?;
        WorkspaceLayout::new([
            layout_f32(OP_MULTI, "output_staging", elems)?,
            layout_bytes(OP_MULTI, "quantized_activations", quantized)?,
        ])
    }

    pub(super) fn execute_impl(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let num_banks = self.ns.len();
        let min_inputs = 2 * num_banks;
        let max_inputs = 1 + 2 * num_banks;
        check_arity(OP_MULTI, inputs, outputs, min_inputs, max_inputs, num_banks)?;
        if outputs.len() != num_banks {
            return Err(op_err(
                OP_MULTI,
                format!("expected {num_banks} outputs, got {}", outputs.len()),
            ));
        }

        let x_view = &inputs[0];
        require_compute_dtype(OP_MULTI, "x", x_view.dtype)?;
        let rows = checked_prefix_rows(OP_MULTI, x_view.shape, self.k)?;
        let prefix = &x_view.shape[..x_view.shape.len() - 1];

        for (b, (&n_b, out)) in self.ns.iter().zip(outputs.iter()).enumerate() {
            require_compute_dtype(OP_MULTI, "y", out.dtype)?;
            if out.dtype != x_view.dtype {
                return Err(op_err(
                    OP_MULTI,
                    format!(
                        "output[{b}] dtype {:?} must match x dtype {:?}",
                        out.dtype, x_view.dtype
                    ),
                ));
            }
            if out.shape.len() != x_view.shape.len()
                || &out.shape[..out.shape.len() - 1] != prefix
                || out.shape.last() != Some(&n_b)
            {
                return Err(op_err(
                    OP_MULTI,
                    format!(
                        "output[{b}] shape {:?} must match prefix {prefix:?} + N={n_b}",
                        out.shape
                    ),
                ));
            }
        }

        let x = to_dense_f32_widen(OP_MULTI, x_view)?;
        let mut weights = Vec::with_capacity(num_banks);
        let mut biases = Vec::with_capacity(num_banks);
        let mut read_ranges = Vec::with_capacity(1 + 2 * num_banks);
        read_ranges.push(slice_byte_range(&x));

        for b in 0..num_banks {
            let w_slot = 1 + 2 * b;
            let b_slot = 2 + 2 * b;
            let w_bytes = require_packed_weight(
                OP_MULTI,
                "packed_w",
                &inputs[w_slot],
                self.ns[b],
                self.k,
                self.formats[b],
            )?;
            read_ranges.push(slice_byte_range(&w_bytes));
            let bias =
                read_optional_bias(OP_MULTI, "bias", inputs, b_slot, x_view.dtype, self.ns[b])?;
            if let Some(ref bv) = bias {
                read_ranges.push(slice_byte_range(bv));
            }
            weights.push(w_bytes);
            biases.push(bias);
        }

        if rows == 0 {
            for out in outputs.iter_mut() {
                write_dense_f32_narrow(OP_MULTI, out, &[])?;
            }
            return Ok(());
        }

        let mut rows8_weights = Vec::with_capacity(num_banks);
        for b in 0..num_banks {
            rows8_weights.push(resolve_rows8(
                OP_MULTI,
                self.rows8[b].as_ref(),
                constant_slot(&self.constant_inputs, 1 + 2 * b),
                &inputs[1 + 2 * b],
                &weights[b],
            )?);
        }

        let mut rows_metas = Vec::with_capacity(num_banks);
        for b in 0..num_banks {
            rows_metas.push(match self.integer[b] {
                Some(_) => None,
                None => Some(PackedProjectionRows::new(
                    self.formats[b],
                    &weights[b],
                    &x,
                    rows,
                    self.k,
                    self.ns[b],
                    biases[b].as_deref(),
                )?),
            });
        }
        // On aarch64, standalone Float32 Q8_0 routes through `project_q8_0_f32_neon`
        // (split-byte SDOT8/SDOT4 reductions whose rounding depends on bank width and
        // chunk partition) whenever it does not take the dense weight cache
        // (`workspace.is_none()`, non-constant weights, or `K * N >= 16_384`).
        // Mirror that exact selection rule so fused multi-matmul preserves
        // standalone `BlockQuantizedMatMul` arithmetic bit for bit.
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut neon_bank = [false; MAX_MULTI_BANKS];
        #[cfg(target_arch = "aarch64")]
        for b in 0..num_banks {
            let weight_slot = 1 + 2 * b;
            let constant = workspace.is_some() && constant_slot(&self.constant_inputs, weight_slot);
            neon_bank[b] = self.integer[b].is_none()
                && if constant {
                    super::super::block_quantized_matmul::direct_q8_bank(
                        self.formats[b],
                        self.k,
                        self.ns[b],
                    )
                } else {
                    super::super::block_quantized_matmul::uses_q8_0_f32_neon(
                        self.formats[b],
                        self.k,
                    )
                };
        }

        // Reserve staging first for outputs that cannot be written directly.
        let mut direct_flags = [false; MAX_MULTI_BANKS];
        let mut staged_elems = 0usize;
        for b in 0..num_banks {
            let elems = rows * self.ns[b];
            if output_direct_write_eligible(&outputs[b], elems, &read_ranges) {
                direct_flags[b] = true;
            } else {
                staged_elems += elems;
            }
        }

        let ws_layout = self.workspace_for_rows(rows)?;
        let quantized_len = quantized_bytes(OP_MULTI, &self.integer, rows, self.k)?;
        let mut fallback_staging = Vec::new();
        let mut fallback_quantized = Vec::new();
        let shard_limit = current_shard_limit();
        // Lend complete four-column tiles from unused direct-output staging.
        // Workers without a slot keep the stack path and can still steal work.
        let width = super::super::block_quantized_matmul::strip_scratch_width(rows, self.k);
        let slot_count = if workspace.is_some()
            && width != 0
            && (0..num_banks).any(|b| rows_metas[b].is_some() && !neon_bank[b] && self.ns[b] >= 4)
        {
            shard_limit.min((rows * self.total_n - staged_elems) / width)
        } else {
            0
        };
        let (staging, quantized_storage): (&mut [f32], &mut [u8]) = if let Some(ws) = workspace {
            let [staging, quantized] = ws_layout.bind(Some(ws))?;
            // SAFETY: both regions are disjoint, exclusively owned for this call,
            // and hold rows * total_n floats and quantized_len bytes. Slot
            // count is bounded by the floats remaining after staged outputs.
            unsafe {
                (
                    init_workspace_f32(staging, staged_elems + width * slot_count),
                    init_workspace_bytes(quantized, quantized_len),
                )
            }
        } else {
            fallback_staging.resize(staged_elems, 0.0);
            fallback_quantized.resize(quantized_len, 0);
            (
                fallback_staging.as_mut_slice(),
                fallback_quantized.as_mut_slice(),
            )
        };
        let (outputs_stage, scratch) = staging.split_at_mut(staged_elems);
        let staging_base = outputs_stage.as_mut_ptr();
        let slots = crate::scoped_scratch::ScratchSlots::new(OP_MULTI, scratch, width, slot_count)?;
        let quantized = QuantizedActivations::new(
            OP_MULTI,
            &self.integer,
            &x,
            rows,
            self.k,
            quantized_storage,
        )?;

        let mut bank_ptrs = [SendMutPtr(std::ptr::null_mut()); MAX_MULTI_BANKS];
        let mut staged_cursor = 0usize;
        for b in 0..num_banks {
            let elems = rows * self.ns[b];
            bank_ptrs[b] = if direct_flags[b] {
                SendMutPtr(outputs[b].data_ptr_mut::<f32>())
            } else {
                // SAFETY: `staged_cursor + elems <= staged_elems` within `staging_base`.
                let ptr = unsafe { staging_base.add(staged_cursor) };
                staged_cursor += elems;
                SendMutPtr(ptr)
            };
        }

        // One bank column strip: float32 banks use the shared FP32 strip,
        // integer banks reuse the operator's quantize-once activation rows.
        let project_tile = |shard: usize, b: usize, col_start: usize, col_len: usize| {
            let ptr = bank_ptrs[b];
            match (self.integer[b], rows_metas[b]) {
                (Some(dot), _) => {
                    let (activations, activation_stride) = quantized.rows(dot.arithmetic());
                    let bank = IntegerBankWeights::new(
                        dot,
                        self.formats[b],
                        &weights[b],
                        rows8_weights[b].as_deref().map(|w| w.as_slice()),
                        self.k,
                        self.ns[b],
                    );
                    // SAFETY: every tile writes exclusively to its
                    // `col_start..col_start + col_len` strip of `bank_ptrs[b]`.
                    unsafe {
                        integer_col_strip(
                            bank,
                            activations,
                            activation_stride,
                            rows,
                            biases[b].as_deref(),
                            col_start,
                            col_len,
                            self.ns[b],
                            col_start,
                            ptr.0,
                        )
                    }
                }
                (None, Some(rows_meta)) => {
                    // SAFETY: Every `(b, col_start, col_len)` tile writes exclusively to
                    // `col_start..col_start + col_len` of `bank_ptrs[b]`, with interior
                    // boundaries aligned to 16 floats (64-byte cache lines).
                    let project = |scratch: &mut [f32]| unsafe {
                        project_col_strip_serial(
                            self.formats[b],
                            rows_meta,
                            &x,
                            rows,
                            false,
                            scratch,
                            biases[b].as_deref(),
                            col_start,
                            col_len,
                            self.ns[b],
                            col_start,
                            ptr.0,
                        )
                    };
                    if shard < slot_count {
                        // SAFETY: joined shards exclusively drain their tiles
                        // in sequence. Serial execution uses slot zero alone.
                        unsafe { slots.with_slot(shard, project) }
                    } else {
                        project(&mut [])
                    }
                }
                (None, None) => unreachable!("float32 banks always have projection rows"),
            }
        };

        #[cfg(target_arch = "aarch64")]
        for b in 0..num_banks {
            if neon_bank[b] {
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(bank_ptrs[b].0, rows * self.ns[b]) };
                unsafe {
                    super::super::block_quantized_matmul::project_q8_0_f32_neon(
                        &weights[b],
                        &x,
                        rows,
                        self.k,
                        self.ns[b],
                        biases[b].as_deref(),
                        out_slice,
                    );
                }
            }
        }

        let remaining_n: usize = (0..num_banks)
            .filter(|&b| !neon_bank[b])
            .map(|b| self.ns[b])
            .sum();
        let chunk_cols = if remaining_n > 0 {
            choose_fused_col_chunk(remaining_n, rows, self.k, shard_limit)
        } else {
            None
        };

        if let Some(tile_width) = chunk_cols {
            let mut tiles = Vec::with_capacity(remaining_n.div_ceil(tile_width) + num_banks);
            for (b, &n_b) in self.ns.iter().enumerate() {
                if neon_bank[b] {
                    continue;
                }
                let mut col = 0usize;
                while col < n_b {
                    let len = (n_b - col).min(tile_width);
                    tiles.push((b, col, len));
                    col += len;
                }
            }
            let failure = crate::scoped_scratch::DispatchFailure::new();
            super::super::block_quantized_matmul::run_indexed_tiles(
                shard_limit,
                tiles.len(),
                |shard, idx| {
                    let (b, col, len) = tiles[idx];
                    failure.record(project_tile(shard, b, col, len));
                },
            );
            failure.finish()?;
        } else {
            for (b, &n) in self.ns.iter().enumerate() {
                if neon_bank[b] {
                    continue;
                }
                project_tile(0, b, 0, n)?;
            }
        }
        if self.integer.iter().any(Option::is_some) {
            nxrt_ep_api::record_kernel_variant!(
                "block_quantized_fused.multi.integer",
                "per-bank arithmetics [{}] with quantize-once shared activations: rows={rows}, K={}, ns={:?}, formats={:?}, rows8 banks={:?}",
                self.integer
                    .iter()
                    .map(|dot| dot.map_or("float32", |dot| dot.arithmetic().name()))
                    .collect::<Vec<_>>()
                    .join(", "),
                self.k,
                self.ns,
                self.formats,
                rows8_weights
                    .iter()
                    .map(Option::is_some)
                    .collect::<Vec<_>>()
            );
        }
        for b in 0..num_banks {
            if !direct_flags[b] {
                let elems = rows * self.ns[b];
                // SAFETY: `bank_ptrs[b]` points to `elems` initialized floats in `staging_base`.
                let staged_slice = unsafe { std::slice::from_raw_parts(bank_ptrs[b].0, elems) };
                write_dense_f32_narrow(OP_MULTI, &mut outputs[b], staged_slice)?;
            }
        }
        Ok(())
    }
}

pub(super) fn projection_shapes(
    op: &str,
    inputs: &[TensorMetadata<'_>],
    k: usize,
    widths: &[usize],
) -> Result<Option<Vec<Vec<usize>>>> {
    let Some(a) = inputs.first().filter(|x| x.present) else {
        return Ok(None);
    };
    checked_prefix_rows(op, a.shape, k)?;
    Ok(Some(
        widths
            .iter()
            .map(|&n| {
                let mut shape = a.shape.to_vec();
                *shape.last_mut().expect("validated projection depth") = n;
                shape
            })
            .collect(),
    ))
}

impl Kernel for BlockQuantizedMultiMatMulKernel {
    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        projection_shapes(OP_MULTI, inputs, self.k, &self.ns)
    }
    fn shareable_constant_state(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        share_rows8(&self.rows8)
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        adopt_rows8(&mut self.rows8, state)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let Some(a) = inputs.first().filter(|m| m.present) else {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        };
        let rows = checked_prefix_rows(OP_MULTI, a.shape, self.k)?;
        let layout = self.workspace_for_rows(rows)?;
        Ok(WorkspacePreparation::Ready(requirement_from_layout(
            &layout,
        )?))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_impl(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.execute_impl(inputs, outputs, ctx.workspace())
    }

    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.constant_inputs = constant_inputs.to_vec();
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}
