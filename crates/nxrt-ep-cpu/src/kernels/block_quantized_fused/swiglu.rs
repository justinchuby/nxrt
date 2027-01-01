use super::*;

// ═════════════════════════════════════════════════════════════════════════════
// 2. BlockQuantizedSwiGLU
// ═════════════════════════════════════════════════════════════════════════════

pub(super) struct SwiGluConfig {
    pub(super) k: usize,
    pub(super) n_ff: usize,
    pub(super) n: usize,
    pub(super) has_down: bool,
    pub(super) formats: Vec<BlockFormat>,
    pub(super) integer: Vec<Option<IntegerRowDot>>,
}

pub(super) fn parse_swiglu_config(node: &Node) -> Result<SwiGluConfig> {
    let k = required_positive_attr(node, "K").map_err(|e| op_err(OP_SWIGLU, e))?;
    let n_ff = required_positive_attr(node, "N_ff").map_err(|e| op_err(OP_SWIGLU, e))?;
    let n = required_positive_attr(node, "N").map_err(|e| op_err(OP_SWIGLU, e))?;
    let has_down = match optional_int_attr(node, "has_down").map_err(|e| op_err(OP_SWIGLU, e))? {
        Some(0) => false,
        Some(1) | None => true,
        Some(other) => {
            return Err(op_err(
                OP_SWIGLU,
                format!("attribute 'has_down' must be 0 or 1, got {other}"),
            ));
        }
    };
    if !has_down && n != n_ff {
        return Err(op_err(
            OP_SWIGLU,
            format!("when has_down=0, N ({n}) must equal N_ff ({n_ff})"),
        ));
    }
    let expected_banks = if has_down { 3 } else { 2 };
    let formats = parse_formats_attr(OP_SWIGLU, node, expected_banks)?;
    let (_, arithmetics) = parse_bank_arithmetics(OP_SWIGLU, node, expected_banks)?;
    let integer = bank_integer_dots(OP_SWIGLU, &arithmetics, &formats)?;
    Ok(SwiGluConfig {
        k,
        n_ff,
        n,
        has_down,
        formats,
        integer,
    })
}

pub struct BlockQuantizedSwiGluKernel {
    pub(super) k: usize,
    pub(super) n_ff: usize,
    pub(super) n: usize,
    pub(super) has_down: bool,
    pub(super) fmt_gate: BlockFormat,
    pub(super) fmt_up: BlockFormat,
    pub(super) fmt_down: Option<BlockFormat>,
    /// Per-bank integer executors `[gate, up, down?]`; `None` = float32 bank.
    pub(super) integer: Vec<Option<IntegerRowDot>>,
    /// Governed persistent rows8 repack per bank `[gate, up, down?]`.
    pub(super) rows8: Rows8Banks,
    pub(super) constant_inputs: Vec<bool>,
}

#[derive(Default)]
pub struct BlockQuantizedSwiGluFactory {
    pub(super) memory: crate::DerivedWeightMemory,
}

impl BlockQuantizedSwiGluFactory {
    pub(in super::super) fn new(memory: crate::DerivedWeightMemory) -> Self {
        Self { memory }
    }
}

impl KernelFactory for BlockQuantizedSwiGluFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        parse_swiglu_config(node).err().map(|e| e.to_string())
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(self.build(node)?))
    }
}

impl BlockQuantizedSwiGluFactory {
    pub(super) fn build(&self, node: &Node) -> Result<BlockQuantizedSwiGluKernel> {
        let cfg = parse_swiglu_config(node)?;
        let dims = [(cfg.k, cfg.n_ff), (cfg.k, cfg.n_ff), (cfg.n_ff, cfg.n)];
        let rows8 = rows8_banks(
            &self.memory,
            &cfg.integer,
            &cfg.formats,
            &dims[..cfg.formats.len()],
        );
        Ok(BlockQuantizedSwiGluKernel {
            k: cfg.k,
            n_ff: cfg.n_ff,
            n: cfg.n,
            has_down: cfg.has_down,
            fmt_gate: cfg.formats[0],
            fmt_up: cfg.formats[1],
            fmt_down: if cfg.has_down {
                Some(cfg.formats[2])
            } else {
                None
            },
            integer: cfg.integer,
            rows8,
            constant_inputs: Vec::new(),
        })
    }
}

impl BlockQuantizedSwiGluKernel {
    /// One quantized region reused sequentially: `x` for gate/up, then the
    /// freshly produced hidden intermediate for an integer down bank.
    pub(super) fn quantized_bytes(&self, rows: usize) -> Result<usize> {
        let stage1 = quantized_bytes(OP_SWIGLU, &self.integer[..2], rows, self.k)?;
        let down = quantized_bytes(OP_SWIGLU, &self.integer[2..], rows, self.n_ff)?;
        Ok(stage1.max(down))
    }

    pub(super) fn workspace_for_rows(&self, rows: usize) -> Result<WorkspaceLayout<3>> {
        let hidden_elems = if self.has_down {
            rows.checked_mul(self.n_ff)
                .ok_or_else(|| op_err(OP_SWIGLU, "SwiGLU hidden element count overflow"))?
        } else {
            0
        };
        let out_elems = rows
            .checked_mul(self.n)
            .ok_or_else(|| op_err(OP_SWIGLU, "SwiGLU output element count overflow"))?;
        WorkspaceLayout::new([
            layout_f32(OP_SWIGLU, "hidden", hidden_elems)?,
            layout_f32(OP_SWIGLU, "output_staging", out_elems)?,
            layout_bytes(
                OP_SWIGLU,
                "quantized_activations",
                self.quantized_bytes(rows)?,
            )?,
        ])
    }

    pub(super) fn execute_impl(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let min_inputs = if self.has_down { 4 } else { 3 };
        check_arity(OP_SWIGLU, inputs, outputs, min_inputs, 7, 1)?;
        if outputs.len() != 1 {
            return Err(op_err(
                OP_SWIGLU,
                format!("expected 1 output, got {}", outputs.len()),
            ));
        }

        let x_view = &inputs[0];
        require_compute_dtype(OP_SWIGLU, "x", x_view.dtype)?;
        require_compute_dtype(OP_SWIGLU, "y", outputs[0].dtype)?;
        if outputs[0].dtype != x_view.dtype {
            return Err(op_err(
                OP_SWIGLU,
                format!(
                    "output dtype {:?} must match x dtype {:?}",
                    outputs[0].dtype, x_view.dtype
                ),
            ));
        }

        let rows = checked_prefix_rows(OP_SWIGLU, x_view.shape, self.k)?;
        nxrt_ep_api::record_kernel_variant_stage!(
            "projection",
            "block_quantized_fused.swiglu",
            "rows={rows}, K={}, Nff={}, N={}, formats={:?}/{:?}/{:?}, arithmetics=[{}]",
            self.k,
            self.n_ff,
            self.n,
            self.fmt_gate,
            self.fmt_up,
            self.fmt_down,
            self.integer
                .iter()
                .map(|dot| dot.map_or("float32", |dot| dot.arithmetic().name()))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let prefix = &x_view.shape[..x_view.shape.len() - 1];
        if outputs[0].shape.len() != x_view.shape.len()
            || &outputs[0].shape[..outputs[0].shape.len() - 1] != prefix
            || outputs[0].shape.last() != Some(&self.n)
        {
            return Err(op_err(
                OP_SWIGLU,
                format!(
                    "output shape {:?} must match prefix {prefix:?} + N={}",
                    outputs[0].shape, self.n
                ),
            ));
        }

        let x = to_dense_f32_widen(OP_SWIGLU, x_view)?;
        let w_gate = require_packed_weight(
            OP_SWIGLU,
            "w_gate",
            &inputs[1],
            self.n_ff,
            self.k,
            self.fmt_gate,
        )?;
        let w_up = require_packed_weight(
            OP_SWIGLU,
            "w_up",
            &inputs[2],
            self.n_ff,
            self.k,
            self.fmt_up,
        )?;
        let w_down = if let Some(fmt_down) = self.fmt_down {
            let view = inputs
                .get(3)
                .filter(|v| !v.is_absent())
                .ok_or_else(|| op_err(OP_SWIGLU, "has_down=1 requires w_down in slot 3"))?;
            Some(require_packed_weight(
                OP_SWIGLU, "w_down", view, self.n, self.n_ff, fmt_down,
            )?)
        } else {
            if inputs.get(3).is_some_and(|v| !v.is_absent()) {
                return Err(op_err(OP_SWIGLU, "has_down=0 forbids w_down in slot 3"));
            }
            None
        };

        let b_gate = read_optional_bias(OP_SWIGLU, "b_gate", inputs, 4, x_view.dtype, self.n_ff)?;
        let b_up = read_optional_bias(OP_SWIGLU, "b_up", inputs, 5, x_view.dtype, self.n_ff)?;
        let b_down = if self.has_down {
            read_optional_bias(OP_SWIGLU, "b_down", inputs, 6, x_view.dtype, self.n)?
        } else {
            if inputs.get(6).is_some_and(|v| !v.is_absent()) {
                return Err(op_err(OP_SWIGLU, "has_down=0 forbids b_down in slot 6"));
            }
            None
        };

        if rows == 0 {
            return write_dense_f32_narrow(OP_SWIGLU, &mut outputs[0], &[]);
        }

        let rows8_gate = resolve_rows8(
            OP_SWIGLU,
            self.rows8[0].as_ref(),
            constant_slot(&self.constant_inputs, 1),
            &inputs[1],
            &w_gate,
        )?;
        let rows8_up = resolve_rows8(
            OP_SWIGLU,
            self.rows8[1].as_ref(),
            constant_slot(&self.constant_inputs, 2),
            &inputs[2],
            &w_up,
        )?;
        let rows8_down = match w_down.as_deref() {
            Some(w_down) => resolve_rows8(
                OP_SWIGLU,
                self.rows8.get(2).and_then(Option::as_ref),
                constant_slot(&self.constant_inputs, 3),
                &inputs[3],
                w_down,
            )?,
            None => None,
        };

        let gate_meta = PackedProjectionRows::new(
            self.fmt_gate,
            &w_gate,
            &x,
            rows,
            self.k,
            self.n_ff,
            b_gate.as_deref(),
        )?;
        let up_meta = PackedProjectionRows::new(
            self.fmt_up,
            &w_up,
            &x,
            rows,
            self.k,
            self.n_ff,
            b_up.as_deref(),
        )?;

        let out_elems = rows * self.n;
        let mut read_ranges = Vec::with_capacity(7);
        read_ranges.push(slice_byte_range(&x));
        read_ranges.push(slice_byte_range(&w_gate));
        read_ranges.push(slice_byte_range(&w_up));
        if let Some(ref wd) = w_down {
            read_ranges.push(slice_byte_range(wd));
        }
        if let Some(ref bg) = b_gate {
            read_ranges.push(slice_byte_range(bg));
        }
        if let Some(ref bu) = b_up {
            read_ranges.push(slice_byte_range(bu));
        }
        if let Some(ref bd) = b_down {
            read_ranges.push(slice_byte_range(bd));
        }
        let direct_out = output_direct_write_eligible(&outputs[0], out_elems, &read_ranges);

        let ws_layout = self.workspace_for_rows(rows)?;
        let hidden_elems = if self.has_down { rows * self.n_ff } else { 0 };
        let quantized_len = self.quantized_bytes(rows)?;
        let mut fallback_hidden = Vec::new();
        let mut fallback_out = Vec::new();
        let mut fallback_quantized = Vec::new();
        // Reuse idle output staging for decoded strips. Both input banks
        // and the down projection run sequentially, with different K.
        let shard_limit = current_shard_limit();
        let width = |k| super::super::block_quantized_matmul::strip_scratch_width(rows, k);
        let gate_width = if self.integer[..2].iter().any(Option::is_none) {
            width(self.k)
        } else {
            0
        };
        let down_width = if self.has_down && self.integer[2].is_none() {
            width(self.n_ff)
        } else {
            0
        };
        let mut scratch: &mut [f32] = &mut [];
        // Stage 1 writes every element of `hidden_ptr` via raw pointer writes
        // before Stage 2 forms `&[f32]`, and Stage 2 writes every element of
        // `out_ptr` before reading it, avoiding multi-megabyte single-threaded
        // workspace zero-fills on every prefill layer.
        let (hidden_ptr, out_staging_ptr, quantized_storage): (
            *mut f32,
            Option<*mut f32>,
            &mut [u8],
        ) = if let Some(ws) = workspace {
            let [h_reg, o_reg, q_reg] = ws_layout.bind(Some(ws))?;
            let h = if hidden_elems > 0 {
                h_reg.ptr().0.cast::<f32>()
            } else {
                std::ptr::NonNull::<f32>::dangling().as_ptr()
            };
            let o = if direct_out {
                let needed = |w: usize| w * shard_limit.min(out_elems.checked_div(w).unwrap_or(0));
                let len = needed(gate_width).max(needed(down_width));
                // SAFETY: direct output never uses o_reg. Its exclusive
                // extent is out_elems floats, disjoint from h_reg and q_reg.
                scratch = unsafe { init_workspace_f32(o_reg, len) };
                None
            } else if self.has_down && rows == 1 && self.integer.get(2).copied().flatten().is_none()
            {
                // One-row float32 Stage 2 forms `&mut [f32]` on the destination;
                // pre-initialize this single-row staging slice (tiny, O(N)).
                Some(unsafe { init_workspace_f32(o_reg, out_elems) }.as_mut_ptr())
            } else {
                Some(o_reg.ptr().0.cast::<f32>())
            };
            // SAFETY: `q_reg` is disjoint and holds `quantized_len` bytes.
            let q = unsafe { init_workspace_bytes(q_reg, quantized_len) };
            (h, o, q)
        } else {
            if hidden_elems > 0 {
                fallback_hidden.resize(hidden_elems, 0.0);
            }
            if !direct_out {
                fallback_out.resize(out_elems, 0.0);
            }
            fallback_quantized.resize(quantized_len, 0);
            (
                fallback_hidden.as_mut_ptr(),
                (!direct_out).then_some(fallback_out.as_mut_ptr()),
                fallback_quantized.as_mut_slice(),
            )
        };

        let out_ptr = if direct_out {
            outputs[0].data_ptr_mut::<f32>()
        } else {
            out_staging_ptr.unwrap()
        };

        let stage1_dst_ptr = if self.has_down { hidden_ptr } else { out_ptr };
        let stage1_send = SendMutPtr(stage1_dst_ptr);

        // Stage 1: Fused `gate` + `up` + `SiLU(gate) * up` in L1-resident `32 x 64`
        // stack tiles (`24 KiB` total per worker), preserving exact 0-ULP order.
        const ROW_STEP: usize = 32;
        const SUB_COLS: usize = 64; // Multiple of `COL_ALIGN = 16` and `NC = 8`.
        let force_multirow = rows >= 3;
        let gate_int = self.integer[0];
        let up_int = self.integer[1];
        // `x` is quantized once per distinct arithmetic shared by gate and up.
        let x_quant = QuantizedActivations::new(
            OP_SWIGLU,
            &self.integer[..2],
            &x,
            rows,
            self.k,
            &mut *quantized_storage,
        )?;
        let gate_bank = gate_int.map(|dot| {
            IntegerBankWeights::new(
                dot,
                self.fmt_gate,
                &w_gate,
                rows8_gate.as_deref().map(|w| w.as_slice()),
                self.k,
                self.n_ff,
            )
        });
        let up_bank = up_int.map(|dot| {
            IntegerBankWeights::new(
                dot,
                self.fmt_up,
                &w_up,
                rows8_up.as_deref().map(|w| w.as_slice()),
                self.k,
                self.n_ff,
            )
        });
        // Writes one `mr x sub` gate/up tile from float32 or quantized `x` rows.
        let project_tile = |bank: Option<IntegerBankWeights<'_>>,
                            fmt: BlockFormat,
                            meta: PackedProjectionRows,
                            bias: Option<&[f32]>,
                            row_base: usize,
                            mr: usize,
                            c0: usize,
                            sub: usize,
                            tile: *mut f32,
                            scratch: &mut [f32]|
         -> Result<()> {
            match bank {
                Some(bank) => {
                    let (acts, stride) = x_quant.rows(bank.dot.arithmetic());
                    // SAFETY: `tile` holds `mr * sub` floats; row slice starts at `row_base`.
                    unsafe {
                        integer_col_strip(
                            bank,
                            &acts[row_base * stride..],
                            stride,
                            mr,
                            bias,
                            c0,
                            sub,
                            sub,
                            0,
                            tile,
                        )
                    }
                }
                None => {
                    let x_sub = &x[row_base * self.k..(row_base + mr) * self.k];
                    // SAFETY: `tile` holds `mr * sub` floats.
                    unsafe {
                        project_col_strip_serial(
                            fmt,
                            meta,
                            x_sub,
                            mr,
                            force_multirow,
                            scratch,
                            bias,
                            c0,
                            sub,
                            sub,
                            0,
                            tile,
                        )
                    }
                }
            }
        };

        let compute_swiglu_strip_m1 = |col_start: usize, col_len: usize| -> Result<()> {
            let ptr = stage1_send;
            if let (Some(gb), Some(ub)) = (gate_bank, up_bank)
                && let (Some(rg), Some(ru)) = (gb.rows8, ub.rows8)
                && gb.row_bytes == ub.row_bytes
            {
                let (acts, stride) = x_quant.rows(gb.dot.arithmetic());
                if gb.dot.try_swiglu_strip_m1_rows8(
                    ub.dot,
                    gb.packed,
                    rg,
                    ub.packed,
                    ru,
                    gb.row_bytes,
                    self.n_ff,
                    b_gate.as_deref(),
                    b_up.as_deref(),
                    acts,
                    stride,
                    col_start,
                    col_len,
                    ptr.0,
                )? {
                    return Ok(());
                }
            }
            let mut gate_tile = [0.0f32; SUB_COLS];
            let mut up_tile = [0.0f32; SUB_COLS];
            let mut silu_tile = [0.0f32; SUB_COLS];
            let mut c0 = col_start;
            let col_end = col_start + col_len;
            while c0 < col_end {
                let sub = (col_end - c0).min(SUB_COLS);
                project_tile(
                    gate_bank,
                    self.fmt_gate,
                    gate_meta,
                    b_gate.as_deref(),
                    0,
                    1,
                    c0,
                    sub,
                    gate_tile.as_mut_ptr(),
                    &mut [],
                )?;
                project_tile(
                    up_bank,
                    self.fmt_up,
                    up_meta,
                    b_up.as_deref(),
                    0,
                    1,
                    c0,
                    sub,
                    up_tile.as_mut_ptr(),
                    &mut [],
                )?;
                silu_f32_chunk(&gate_tile[..sub], &mut silu_tile[..sub]);
                // SAFETY: Each tile owns disjoint columns `c0..c0 + sub`.
                unsafe {
                    let dst = ptr.0.add(c0);
                    for c in 0..sub {
                        dst.add(c).write(silu_tile[c] * up_tile[c]);
                    }
                }
                c0 += sub;
            }
            Ok(())
        };

        let compute_swiglu_strip_multirow =
            |col_start: usize, col_len: usize, scratch: &mut [f32]| -> Result<()> {
                let mut gate_tile = [0.0f32; ROW_STEP * SUB_COLS];
                let mut up_tile = [0.0f32; ROW_STEP * SUB_COLS];
                let mut silu_tile = [0.0f32; ROW_STEP * SUB_COLS];
                let ptr = stage1_send;

                // Keep each `SUB_COLS`-wide weight strip of `w_gate` and `w_up` L2-resident
                // across all activation rows instead of re-streaming the full column chunk
                // from DRAM on every `ROW_STEP` tile during prefill.
                let mut c0 = col_start;
                let col_end = col_start + col_len;
                while c0 < col_end {
                    let sub = (col_end - c0).min(SUB_COLS);
                    for row_base in (0..rows).step_by(ROW_STEP) {
                        let mr = (rows - row_base).min(ROW_STEP);
                        let tile_elems = mr * sub;
                        // `gate_tile` and `up_tile` each hold `ROW_STEP * SUB_COLS >= mr * sub`.
                        project_tile(
                            gate_bank,
                            self.fmt_gate,
                            gate_meta,
                            b_gate.as_deref(),
                            row_base,
                            mr,
                            c0,
                            sub,
                            gate_tile.as_mut_ptr(),
                            scratch,
                        )?;
                        project_tile(
                            up_bank,
                            self.fmt_up,
                            up_meta,
                            b_up.as_deref(),
                            row_base,
                            mr,
                            c0,
                            sub,
                            up_tile.as_mut_ptr(),
                            scratch,
                        )?;
                        silu_f32_chunk(&gate_tile[..tile_elems], &mut silu_tile[..tile_elems]);
                        for r in 0..mr {
                            let s_row = &silu_tile[r * sub..(r + 1) * sub];
                            let u_row = &up_tile[r * sub..(r + 1) * sub];
                            let row_off = (row_base + r) * self.n_ff + c0;
                            // SAFETY: Each tile owns disjoint columns `c0..c0 + sub`
                            // in every row; raw pointer writes initialize every float
                            // without requiring pre-zeroing.
                            unsafe {
                                let dst = ptr.0.add(row_off);
                                for c in 0..sub {
                                    dst.add(c).write(s_row[c] * u_row[c]);
                                }
                            }
                        }
                    }
                    c0 += sub;
                }
                Ok(())
            };

        run_col_strips(
            self.n_ff,
            rows,
            self.k.saturating_mul(2),
            shard_limit,
            scratch,
            gate_width,
            |start, len, buf| {
                if rows == 1 {
                    compute_swiglu_strip_m1(start, len)
                } else {
                    compute_swiglu_strip_multirow(start, len, buf)
                }
            },
        )?;

        // Stage 2: Optional `down` projection directly from L2-hot `hidden_slice` into `out_ptr`.
        // SAFETY: Stage 1 above completed without error and initialized every
        // element of `0..hidden_elems` in `hidden_ptr`.
        let hidden_slice: &[f32] = if hidden_elems > 0 {
            unsafe { std::slice::from_raw_parts(hidden_ptr, hidden_elems) }
        } else {
            &[]
        };
        // An integer down bank quantizes the freshly produced hidden intermediate.
        if let (Some(fmt_down), Some(w_down_bytes), Some(Some(down_dot))) = (
            self.fmt_down,
            w_down.as_deref(),
            self.integer.get(2).copied(),
        ) {
            project_integer_bank(
                OP_SWIGLU,
                IntegerBankWeights::new(
                    down_dot,
                    fmt_down,
                    w_down_bytes,
                    rows8_down.as_deref().map(|w| w.as_slice()),
                    self.n_ff,
                    self.n,
                ),
                hidden_slice,
                rows,
                self.n_ff,
                b_down.as_deref(),
                quantized_storage,
                SendMutPtr(out_ptr),
                shard_limit,
            )?;
        } else if let (Some(fmt_down), Some(w_down_bytes)) = (self.fmt_down, w_down.as_deref()) {
            let down_meta = PackedProjectionRows::new(
                fmt_down,
                w_down_bytes,
                hidden_slice,
                rows,
                self.n_ff,
                self.n,
                b_down.as_deref(),
            )?;
            let out_send = SendMutPtr(out_ptr);
            run_col_strips(
                self.n,
                rows,
                self.n_ff,
                shard_limit,
                scratch,
                down_width,
                |start, len, buf| {
                    let ptr = out_send;
                    // SAFETY: the dispatch assigns disjoint columns in all rows.
                    unsafe {
                        project_col_strip_serial(
                            fmt_down,
                            down_meta,
                            hidden_slice,
                            rows,
                            false,
                            buf,
                            b_down.as_deref(),
                            start,
                            len,
                            self.n,
                            start,
                            ptr.0,
                        )
                    }
                },
            )?;
        }

        if let Some(staged_ptr) = out_staging_ptr {
            // SAFETY: Stage 1 (when `!has_down`) or Stage 2 (when `has_down`)
            // initialized every element of `0..out_elems` in `staged_ptr`.
            let staged = if out_elems > 0 {
                unsafe { std::slice::from_raw_parts(staged_ptr, out_elems) }
            } else {
                &[]
            };
            write_dense_f32_narrow(OP_SWIGLU, &mut outputs[0], staged)?;
        }
        Ok(())
    }
}

impl Kernel for BlockQuantizedSwiGluKernel {
    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        projection_shapes(
            OP_SWIGLU,
            inputs,
            self.k,
            &[if self.has_down { self.n } else { self.n_ff }],
        )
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
        let rows = checked_prefix_rows(OP_SWIGLU, a.shape, self.k)?;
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
