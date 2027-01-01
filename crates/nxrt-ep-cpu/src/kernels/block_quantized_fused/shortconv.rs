use super::*;

// ═════════════════════════════════════════════════════════════════════════════
// 3. BlockQuantizedShortConv
// ═════════════════════════════════════════════════════════════════════════════

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ShortConvActivation {
    None,
    Silu,
}

pub(super) struct ShortConvConfig {
    pub(super) k: usize,
    pub(super) n_out: usize,
    pub(super) gate: GatedConv,
    pub(super) has_out_proj: bool,
    pub(super) formats: Vec<BlockFormat>,
    pub(super) integer: Vec<Option<IntegerRowDot>>,
}

pub(super) fn parse_shortconv_config(node: &Node) -> Result<ShortConvConfig> {
    let k = required_positive_attr(node, "K").map_err(|e| op_err(OP_SHORTCONV, e))?;
    let gate = GatedConv::parse(node, OP_SHORTCONV)?;
    let n_out = required_positive_attr(node, "N_out").map_err(|e| op_err(OP_SHORTCONV, e))?;
    let has_out_proj =
        match optional_int_attr(node, "has_out_proj").map_err(|e| op_err(OP_SHORTCONV, e))? {
            Some(0) => false,
            Some(1) | None => true,
            Some(other) => {
                return Err(op_err(
                    OP_SHORTCONV,
                    format!("attribute 'has_out_proj' must be 0 or 1, got {other}"),
                ));
            }
        };
    if !has_out_proj && n_out != gate.h {
        return Err(op_err(
            OP_SHORTCONV,
            format!(
                "when has_out_proj=0, N_out ({n_out}) must equal H ({})",
                gate.h
            ),
        ));
    }

    let expected_banks = if has_out_proj { 2 } else { 1 };
    let formats = parse_formats_attr(OP_SHORTCONV, node, expected_banks)?;
    let (_, arithmetics) = parse_bank_arithmetics(OP_SHORTCONV, node, expected_banks)?;
    let integer = bank_integer_dots(OP_SHORTCONV, &arithmetics, &formats)?;

    Ok(ShortConvConfig {
        k,
        n_out,
        gate,
        has_out_proj,
        formats,
        integer,
    })
}

pub struct BlockQuantizedShortConvKernel {
    pub(super) k: usize,
    pub(super) n_out: usize,
    pub(super) gate: GatedConv,
    pub(super) has_out_proj: bool,
    pub(super) fmt_in: BlockFormat,
    pub(super) fmt_out: Option<BlockFormat>,
    /// Per-bank integer executors `[in, out?]`; `None` = float32 bank. The
    /// depthwise conv and recurrent state always stay float32.
    pub(super) integer: Vec<Option<IntegerRowDot>>,
    /// Governed persistent rows8 repack per bank `[in, out?]`.
    pub(super) rows8: Rows8Banks,
    pub(super) constant_inputs: Vec<bool>,
}

#[derive(Default)]
pub struct BlockQuantizedShortConvFactory {
    pub(super) memory: crate::DerivedWeightMemory,
}

impl BlockQuantizedShortConvFactory {
    pub(in super::super) fn new(memory: crate::DerivedWeightMemory) -> Self {
        Self { memory }
    }
}

impl KernelFactory for BlockQuantizedShortConvFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        parse_shortconv_config(node).err().map(|e| e.to_string())
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(self.build(node)?))
    }
}

impl BlockQuantizedShortConvFactory {
    pub(super) fn build(&self, node: &Node) -> Result<BlockQuantizedShortConvKernel> {
        let cfg = parse_shortconv_config(node)?;
        let three_h = cfg
            .gate
            .h
            .checked_mul(3)
            .ok_or_else(|| op_err(OP_SHORTCONV, "3 * H overflows usize"))?;
        let dims = [(cfg.k, three_h), (cfg.gate.h, cfg.n_out)];
        let rows8 = rows8_banks(
            &self.memory,
            &cfg.integer,
            &cfg.formats,
            &dims[..cfg.formats.len()],
        );
        Ok(BlockQuantizedShortConvKernel {
            k: cfg.k,
            n_out: cfg.n_out,
            gate: cfg.gate,
            has_out_proj: cfg.has_out_proj,
            fmt_in: cfg.formats[0],
            fmt_out: if cfg.has_out_proj {
                Some(cfg.formats[1])
            } else {
                None
            },
            integer: cfg.integer,
            rows8,
            constant_inputs: Vec::new(),
        })
    }
}

impl BlockQuantizedShortConvKernel {
    /// One quantized region reused sequentially: `x` for the in projection,
    /// then the freshly produced gated intermediate for an integer out bank.
    pub(super) fn quantized_bytes(&self, rows: usize) -> Result<usize> {
        let input = quantized_bytes(OP_SHORTCONV, &self.integer[..1], rows, self.k)?;
        let out = quantized_bytes(OP_SHORTCONV, &self.integer[1..], rows, self.gate.h)?;
        Ok(input.max(out))
    }

    pub(super) fn workspace_for_batch_seq(
        &self,
        batch: usize,
        seq_len: usize,
    ) -> Result<WorkspaceLayout<5>> {
        let rows = batch
            .checked_mul(seq_len)
            .ok_or_else(|| op_err(OP_SHORTCONV, "batch * seq_len overflow"))?;
        let three_h = self.gate.h * 3;
        let bcx_elems = rows
            .checked_mul(three_h)
            .ok_or_else(|| op_err(OP_SHORTCONV, "bcx workspace overflow"))?;
        let gated_elems = if self.has_out_proj {
            rows.checked_mul(self.gate.h)
                .ok_or_else(|| op_err(OP_SHORTCONV, "gated workspace overflow"))?
        } else {
            0
        };
        let out_elems = rows
            .checked_mul(self.n_out)
            .ok_or_else(|| op_err(OP_SHORTCONV, "output workspace overflow"))?;
        let state_elems = batch
            .checked_mul(self.gate.h)
            .and_then(|bh| bh.checked_mul(self.gate.pad))
            .ok_or_else(|| op_err(OP_SHORTCONV, "state workspace overflow"))?;

        WorkspaceLayout::new([
            layout_f32(OP_SHORTCONV, "bcx", bcx_elems)?,
            layout_f32(OP_SHORTCONV, "gated", gated_elems)?,
            layout_f32(OP_SHORTCONV, "y_staging", out_elems)?,
            layout_f32(OP_SHORTCONV, "present_staging", state_elems)?,
            layout_bytes(
                OP_SHORTCONV,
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
        let min_inputs = if self.has_out_proj { 5 } else { 3 };
        check_arity(OP_SHORTCONV, inputs, outputs, min_inputs, 8, 1)?;
        if outputs.len() > 2 {
            return Err(op_err(
                OP_SHORTCONV,
                format!("expected 1 or 2 outputs, got {}", outputs.len()),
            ));
        }

        let x_view = &inputs[0];
        require_compute_dtype(OP_SHORTCONV, "x", x_view.dtype)?;
        if x_view.shape.len() != 3 || x_view.shape[2] != self.k {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "x must have rank-3 shape [B, S, K={}], got {:?}",
                    self.k, x_view.shape
                ),
            ));
        }
        let (batch, seq_len) = (x_view.shape[0], x_view.shape[1]);
        if seq_len.checked_add(self.gate.pad).is_none() {
            return Err(op_err(OP_SHORTCONV, "seq_len + pad overflows usize"));
        }

        require_compute_dtype(OP_SHORTCONV, "y", outputs[0].dtype)?;
        if outputs[0].dtype != x_view.dtype {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "y dtype {:?} must match x dtype {:?}",
                    outputs[0].dtype, x_view.dtype
                ),
            ));
        }
        if outputs[0].shape != [batch, seq_len, self.n_out] {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "y must have shape [{batch}, {seq_len}, {}], got {:?}",
                    self.n_out, outputs[0].shape
                ),
            ));
        }

        let present_shape = [batch, self.gate.h, self.gate.pad];
        let want_present = outputs.get(1).is_some_and(|o| !o.is_absent());
        if want_present {
            require_compute_dtype(OP_SHORTCONV, "present_state", outputs[1].dtype)?;
            if outputs[1].shape != present_shape {
                return Err(op_err(
                    OP_SHORTCONV,
                    format!(
                        "present_state must have shape {present_shape:?}, got {:?}",
                        outputs[1].shape
                    ),
                ));
            }
        }

        let three_h = 3 * self.gate.h;
        let x = to_dense_f32_widen(OP_SHORTCONV, x_view)?;
        let w_in = require_packed_weight(
            OP_SHORTCONV,
            "w_in",
            &inputs[1],
            three_h,
            self.k,
            self.fmt_in,
        )?;

        let conv_w_view = &inputs[2];
        require_compute_dtype(OP_SHORTCONV, "conv_w", conv_w_view.dtype)?;
        let valid_conv_shape = conv_w_view.shape == [self.gate.h, 1, self.gate.conv_kernel]
            || conv_w_view.shape == [self.gate.h, self.gate.conv_kernel];
        if !valid_conv_shape {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "conv_w must have shape [{}, 1, {}] or [{}, {}], got {:?}",
                    self.gate.h,
                    self.gate.conv_kernel,
                    self.gate.h,
                    self.gate.conv_kernel,
                    conv_w_view.shape
                ),
            ));
        }
        let conv_w = to_dense_f32_widen(OP_SHORTCONV, conv_w_view)?;

        let past_state = if let Some(sv) = inputs.get(3).filter(|v| !v.is_absent()) {
            require_compute_dtype(OP_SHORTCONV, "past_state", sv.dtype)?;
            if sv.shape != present_shape {
                return Err(op_err(
                    OP_SHORTCONV,
                    format!(
                        "past_state must have shape {present_shape:?}, got {:?}",
                        sv.shape
                    ),
                ));
            }
            Some(to_dense_f32_widen(OP_SHORTCONV, sv)?)
        } else {
            None
        };

        let w_out = if let Some(fmt_out) = self.fmt_out {
            let view = inputs
                .get(4)
                .filter(|v| !v.is_absent())
                .ok_or_else(|| op_err(OP_SHORTCONV, "has_out_proj=1 requires w_out in slot 4"))?;
            Some(require_packed_weight(
                OP_SHORTCONV,
                "w_out",
                view,
                self.n_out,
                self.gate.h,
                fmt_out,
            )?)
        } else {
            if inputs.get(4).is_some_and(|v| !v.is_absent()) {
                return Err(op_err(
                    OP_SHORTCONV,
                    "has_out_proj=0 forbids w_out in slot 4",
                ));
            }
            None
        };

        let b_in = read_optional_bias(OP_SHORTCONV, "b_in", inputs, 5, x_view.dtype, three_h)?;
        let b_conv = if let Some(bv) = inputs.get(6).filter(|v| !v.is_absent()) {
            require_compute_dtype(OP_SHORTCONV, "b_conv", bv.dtype)?;
            if bv.shape != [self.gate.h] {
                return Err(op_err(
                    OP_SHORTCONV,
                    format!(
                        "b_conv must have shape [{}], got {:?}",
                        self.gate.h, bv.shape
                    ),
                ));
            }
            Some(to_dense_f32_widen(OP_SHORTCONV, bv)?)
        } else {
            None
        };
        let b_out = if self.has_out_proj {
            read_optional_bias(OP_SHORTCONV, "b_out", inputs, 7, x_view.dtype, self.n_out)?
        } else {
            if inputs.get(7).is_some_and(|v| !v.is_absent()) {
                return Err(op_err(
                    OP_SHORTCONV,
                    "has_out_proj=0 forbids b_out in slot 7",
                ));
            }
            None
        };

        let rows = batch * seq_len;
        let state_elems = batch * self.gate.h * self.gate.pad;
        if batch == 0 {
            write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[0], &[])?;
            if want_present {
                write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[1], &[])?;
            }
            return Ok(());
        }
        if seq_len == 0 {
            write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[0], &[])?;
            if want_present {
                if let Some(ref st) = past_state {
                    write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[1], st)?;
                } else {
                    let zeros = vec![0.0f32; state_elems];
                    write_dense_f32_narrow(OP_SHORTCONV, &mut outputs[1], &zeros)?;
                }
            }
            return Ok(());
        }

        let rows8_in = resolve_rows8(
            OP_SHORTCONV,
            self.rows8[0].as_ref(),
            constant_slot(&self.constant_inputs, 1),
            &inputs[1],
            &w_in,
        )?;
        let rows8_out = match w_out.as_deref() {
            Some(w_out) => resolve_rows8(
                OP_SHORTCONV,
                self.rows8.get(1).and_then(Option::as_ref),
                constant_slot(&self.constant_inputs, 4),
                &inputs[4],
                w_out,
            )?,
            None => None,
        };

        let mut read_ranges = Vec::with_capacity(8);
        read_ranges.push(slice_byte_range(&x));
        read_ranges.push(slice_byte_range(&w_in));
        read_ranges.push(slice_byte_range(&conv_w));
        if let Some(ref st) = past_state {
            read_ranges.push(slice_byte_range(st));
        }
        if let Some(ref wo) = w_out {
            read_ranges.push(slice_byte_range(wo));
        }
        if let Some(ref bi) = b_in {
            read_ranges.push(slice_byte_range(bi));
        }
        if let Some(ref bc) = b_conv {
            read_ranges.push(slice_byte_range(bc));
        }
        if let Some(ref bo) = b_out {
            read_ranges.push(slice_byte_range(bo));
        }

        let (primary_outs, present_outs) = outputs.split_at_mut(1);
        let out_elems = rows * self.n_out;
        let direct_y = output_direct_write_eligible(&primary_outs[0], out_elems, &read_ranges);
        let direct_present = want_present
            && state_elems != 0
            && output_direct_write_eligible(&present_outs[0], state_elems, &read_ranges);

        let ws_layout = self.workspace_for_batch_seq(batch, seq_len)?;
        let bcx_elems = rows * three_h;
        let gated_elems = if self.has_out_proj {
            rows * self.gate.h
        } else {
            0
        };

        let mut fb_bcx = Vec::new();
        let mut fb_gated = Vec::new();
        let mut fb_y = Vec::new();
        let mut fb_present = Vec::new();
        let quantized_len = self.quantized_bytes(rows)?;
        let mut fb_quantized = Vec::new();

        // Step 1 initializes every element of `bcx_ptr` and Step 2 initializes
        // every element of `gated_ptr` via raw-pointer writes before forming
        // `&[f32]`, avoiding multi-megabyte single-threaded workspace zero-fills
        // on every prefill layer. One-row float32 projection paths still form
        // `&mut [f32]` on their destination, so pre-zero those tiny 1-row regions.
        let (bcx_ptr, gated_ptr, y_staging_ptr, present_staging_opt, quantized_storage): (
            *mut f32,
            *mut f32,
            Option<*mut f32>,
            Option<&mut [f32]>,
            &mut [u8],
        ) = if let Some(ws) = workspace {
            let [r_bcx, r_gated, r_y, r_pres, r_quant] = ws_layout.bind(Some(ws))?;
            // SAFETY: `WorkspaceLayout::bind` guarantees disjoint aligned regions.
            let bcx = if bcx_elems == 0 {
                std::ptr::NonNull::<f32>::dangling().as_ptr()
            } else if rows == 1 && self.integer[0].is_none() {
                unsafe { init_workspace_f32(r_bcx, bcx_elems) }.as_mut_ptr()
            } else {
                r_bcx.ptr().0.cast::<f32>()
            };
            let gated = if gated_elems == 0 {
                std::ptr::NonNull::<f32>::dangling().as_ptr()
            } else {
                r_gated.ptr().0.cast::<f32>()
            };
            let y_st = if direct_y {
                None
            } else if self.has_out_proj
                && rows == 1
                && self.integer.get(1).copied().flatten().is_none()
            {
                Some(unsafe { init_workspace_f32(r_y, out_elems) }.as_mut_ptr())
            } else {
                Some(r_y.ptr().0.cast::<f32>())
            };
            let p_st = if want_present && !direct_present && state_elems > 0 {
                Some(unsafe { init_workspace_f32(r_pres, state_elems) })
            } else {
                None
            };
            // SAFETY: `r_quant` is disjoint and holds `quantized_len` bytes.
            let quant = unsafe { init_workspace_bytes(r_quant, quantized_len) };
            (bcx, gated, y_st, p_st, quant)
        } else {
            fb_bcx.resize(bcx_elems, 0.0);
            if gated_elems > 0 {
                fb_gated.resize(gated_elems, 0.0);
            }
            if !direct_y {
                fb_y.resize(out_elems, 0.0);
            }
            if want_present && !direct_present && state_elems > 0 {
                fb_present.resize(state_elems, 0.0);
            }
            fb_quantized.resize(quantized_len, 0);
            (
                fb_bcx.as_mut_ptr(),
                fb_gated.as_mut_ptr(),
                (!direct_y).then_some(fb_y.as_mut_ptr()),
                (want_present && !direct_present && state_elems > 0)
                    .then_some(fb_present.as_mut_slice()),
                fb_quantized.as_mut_slice(),
            )
        };

        let y_ptr = if direct_y {
            primary_outs[0].data_ptr_mut::<f32>()
        } else {
            y_staging_ptr.unwrap()
        };
        let present_ptr: Option<SendMutPtr> = if !want_present || state_elems == 0 {
            None
        } else if direct_present {
            Some(SendMutPtr(present_outs[0].data_ptr_mut::<f32>()))
        } else {
            Some(SendMutPtr(
                present_staging_opt.as_ref().unwrap().as_ptr().cast_mut(),
            ))
        };

        let shard_limit = current_shard_limit();

        // Step 1: Project `x [rows, K] -> bcx_ptr [rows, 3*H]` via bounded tiles.
        let in_meta = PackedProjectionRows::new(
            self.fmt_in,
            &w_in,
            &x,
            rows,
            self.k,
            three_h,
            b_in.as_deref(),
        )?;
        let bcx_send = SendMutPtr(bcx_ptr);
        if let Some(in_dot) = self.integer[0] {
            project_integer_bank(
                OP_SHORTCONV,
                IntegerBankWeights::new(
                    in_dot,
                    self.fmt_in,
                    &w_in,
                    rows8_in.as_deref().map(|w| w.as_slice()),
                    self.k,
                    three_h,
                ),
                &x,
                rows,
                self.k,
                b_in.as_deref(),
                &mut *quantized_storage,
                bcx_send,
                shard_limit,
            )?;
        } else if let Some(chunk_cols) = choose_fused_col_chunk(three_h, rows, self.k, shard_limit)
        {
            let num_tiles = three_h.div_ceil(chunk_cols);
            let err_slot = std::sync::Mutex::new(None::<EpError>);
            run_bounded_fused_tiles(shard_limit, num_tiles, |idx| {
                let ptr = bcx_send;
                let col_start = idx * chunk_cols;
                let col_len = (three_h - col_start).min(chunk_cols);
                // SAFETY: Disjoint 16-col-aligned strips in `bcx_slice`.
                let res = unsafe {
                    project_col_strip_serial(
                        self.fmt_in,
                        in_meta,
                        &x,
                        rows,
                        false,
                        &mut [],
                        b_in.as_deref(),
                        col_start,
                        col_len,
                        three_h,
                        col_start,
                        ptr.0,
                    )
                };
                if let Err(e) = res {
                    let mut guard = err_slot.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(e);
                    }
                }
            });
            if let Some(e) = err_slot.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            // SAFETY: `bcx_ptr` owns `rows * three_h` floats.
            unsafe {
                project_col_strip_serial(
                    self.fmt_in,
                    in_meta,
                    &x,
                    rows,
                    false,
                    &mut [],
                    b_in.as_deref(),
                    0,
                    three_h,
                    three_h,
                    0,
                    bcx_ptr,
                )?;
            }
        }

        // Step 2: Fused pre-gate (`pre_a * pre_b`), causal depthwise 1-D conv,
        // `present_state` update, and post-gate (`post * conv`) directly in `[B, S, H]`
        // row-major layout without materializing transposed `[B, H, S]` tensors.
        let gated_dst_ptr = if self.has_out_proj { gated_ptr } else { y_ptr };
        let gated_send = SendMutPtr(gated_dst_ptr);
        // SAFETY: Step 1 completed without error and initialized all `bcx_elems`.
        let bcx_ref: &[f32] = if bcx_elems > 0 {
            unsafe { std::slice::from_raw_parts(bcx_ptr, bcx_elems) }
        } else {
            &[]
        };
        // SAFETY: the checked projection and workspace layouts provide disjoint
        // row-major gate and optional channel-major state destinations.
        unsafe {
            self.gate.run(
                batch,
                seq_len,
                bcx_ref,
                &conv_w,
                b_conv.as_deref(),
                past_state.as_deref(),
                gated_send,
                present_ptr,
                shard_limit,
            );
        }

        // Step 3: Optional packed `out_proj` from L2-hot `gated_slice [rows, H]` into `y_ptr`.
        // SAFETY: Step 2 completed and initialized all `gated_elems` in `gated_ptr`.
        let gated_slice: &[f32] = if gated_elems > 0 {
            unsafe { std::slice::from_raw_parts(gated_ptr, gated_elems) }
        } else {
            &[]
        };
        // An integer out bank quantizes the freshly gated intermediate after step 2.
        if let (Some(fmt_out), Some(w_out_bytes), Some(Some(out_dot))) =
            (self.fmt_out, w_out.as_deref(), self.integer.get(1).copied())
        {
            project_integer_bank(
                OP_SHORTCONV,
                IntegerBankWeights::new(
                    out_dot,
                    fmt_out,
                    w_out_bytes,
                    rows8_out.as_deref().map(|w| w.as_slice()),
                    self.gate.h,
                    self.n_out,
                ),
                gated_slice,
                rows,
                self.gate.h,
                b_out.as_deref(),
                quantized_storage,
                SendMutPtr(y_ptr),
                shard_limit,
            )?;
        } else if let (Some(fmt_out), Some(w_out_bytes)) = (self.fmt_out, w_out.as_deref()) {
            let out_meta = PackedProjectionRows::new(
                fmt_out,
                w_out_bytes,
                gated_slice,
                rows,
                self.gate.h,
                self.n_out,
                b_out.as_deref(),
            )?;
            let y_send = SendMutPtr(y_ptr);
            if let Some(chunk_cols) =
                choose_fused_col_chunk(self.n_out, rows, self.gate.h, shard_limit)
            {
                let num_tiles = self.n_out.div_ceil(chunk_cols);
                let err_slot = std::sync::Mutex::new(None::<EpError>);
                run_bounded_fused_tiles(shard_limit, num_tiles, |idx| {
                    let ptr = y_send;
                    let col_start = idx * chunk_cols;
                    let col_len = (self.n_out - col_start).min(chunk_cols);
                    // SAFETY: Disjoint 16-col-aligned strips in `y_ptr`.
                    let res = unsafe {
                        project_col_strip_serial(
                            fmt_out,
                            out_meta,
                            gated_slice,
                            rows,
                            false,
                            &mut [],
                            b_out.as_deref(),
                            col_start,
                            col_len,
                            self.n_out,
                            col_start,
                            ptr.0,
                        )
                    };
                    if let Err(e) = res {
                        let mut guard = err_slot.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                    }
                });
                if let Some(e) = err_slot.into_inner().unwrap() {
                    return Err(e);
                }
            } else {
                // SAFETY: `y_ptr` owns `rows * self.n_out` floats.
                unsafe {
                    project_col_strip_serial(
                        fmt_out,
                        out_meta,
                        gated_slice,
                        rows,
                        false,
                        &mut [],
                        b_out.as_deref(),
                        0,
                        self.n_out,
                        self.n_out,
                        0,
                        y_ptr,
                    )?;
                }
            }
        }

        if let Some(y_staged_ptr) = y_staging_ptr {
            // SAFETY: Step 2 (when `!has_out_proj`) or Step 3 (when `has_out_proj`)
            // initialized every element of `0..out_elems` in `y_staged_ptr`.
            let y_staged = if out_elems > 0 {
                unsafe { std::slice::from_raw_parts(y_staged_ptr, out_elems) }
            } else {
                &[]
            };
            write_dense_f32_narrow(OP_SHORTCONV, &mut primary_outs[0], y_staged)?;
        }
        if want_present {
            if state_elems == 0 {
                write_dense_f32_narrow(OP_SHORTCONV, &mut present_outs[0], &[])?;
            } else if let Some(p_staged) = present_staging_opt {
                write_dense_f32_narrow(OP_SHORTCONV, &mut present_outs[0], p_staged)?;
            }
        }
        Ok(())
    }
}

impl Kernel for BlockQuantizedShortConvKernel {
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
        if a.shape.len() != 3 || a.shape[2] != self.k {
            return Err(op_err(
                OP_SHORTCONV,
                format!(
                    "x workspace metadata shape {:?} must be [B, S, K={}]",
                    a.shape, self.k
                ),
            ));
        }
        let layout = self.workspace_for_batch_seq(a.shape[0], a.shape[1])?;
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
