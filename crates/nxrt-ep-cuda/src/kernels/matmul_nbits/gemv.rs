use super::*;

impl MatMulNBitsKernel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_f16_gemv(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        scales_fp16: bool,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
    ) -> Result<()> {
        let selection = select_f16_gemv_variant(
            self.k,
            self.n,
            self.block_size,
            scales_fp16,
            zero_points.is_some(),
        );
        // Non-block-32 layouts are served by the model-agnostic general_bs
        // kernel; tag them distinctly so nsys/trace timelines can tell the
        // block-size-general decode GEMV apart from a tuned block-32 general one.
        let variant_name = if self.block_size != 32 {
            "gemv_f16_general_bs"
        } else {
            match selection.variant {
                F16GemvVariant::DownProjection => "gemv_f16_down_projection",
                F16GemvVariant::General => "gemv_f16_general",
            }
        };
        nxrt_ep_api::record_kernel_variant!(
            variant_name,
            "fp16-activation x int{} M==1 decode GEMV: block_size={}; zero_points={}; {}",
            self.bits,
            self.block_size,
            zero_points.is_some(),
            selection.reason
        );
        if bias.is_some() {
            if self.fold_bias_post_round {
                nxrt_ep_api::record_kernel_variant_stage!(
                    "bias",
                    "qkv_bias_fused",
                    "folded standalone Add(MatMulNBits, bias) into GEMV epilogue with \
                     fp16-after-round semantics fp16(fp16(acc)+bias) (token-identity preserved)"
                );
            } else {
                nxrt_ep_api::record_kernel_variant_stage!(
                    "bias",
                    "bias_native",
                    "native MatMulNBits bias: single-round epilogue fp16(acc+bias)"
                );
            }
        }
        self.launch_f16_gemv_variant(
            activation,
            packed,
            scales,
            scales_fp16,
            zero_points,
            bias,
            output,
            k_blocks,
            blob_size,
            zp_row_bytes,
            selection,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_f16_gemv_variant(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        scales_fp16: bool,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
        selection: F16GemvSelection,
    ) -> Result<()> {
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits fp16 GEMV")?;
        // Split-K routing for standalone block-32, scales-fp16 general GEMVs.
        // Both the asymmetric (zero-point) and symmetric paths now gate on the
        // live SM count: split-K only fires when the single-warp warp grid is too
        // narrow to fill the device, so grid-saturated large-N projections keep
        // the single-warp (pipe) path and smaller GPUs keep their current path.
        let capabilities = self.runtime.capabilities();
        let use_scales_f16_zp_splitk = self.block_size == 32
            && scales_fp16
            && zero_points.is_some()
            && matches!(selection.variant, F16GemvVariant::General)
            && self.k.is_multiple_of(256)
            // Split-K needs >= K_SPLIT warps/block; the small-shape path uses only
            // 64 threads (2 warps), so restrict to the 256-thread large path.
            && !(self.n <= GEMV_F16_SMALL_N_MAX && self.k <= GEMV_F16_SMALL_N_MAX)
            // Split-K helps for two independent reasons; this gate covers both.
            // See [`use_scales_f16_zp_splitk_gate`].
            && use_scales_f16_zp_splitk_gate(
                self.k,
                self.n,
                capabilities.multiprocessor_count(),
            );
        let scales_f16_zp_factor =
            scales_f16_zp_split_factor(self.n, capabilities.multiprocessor_count());
        let use_scales_f16_symmetric_splitk = self.block_size == 32
            && scales_fp16
            && zero_points.is_none()
            && matches!(selection.variant, F16GemvVariant::General)
            && use_f16_symmetric_splitk(
                self.k,
                self.n,
                capabilities.multiprocessor_count(),
                capabilities.max_threads_per_block(),
            );
        let use_scales_f16_splitk = use_scales_f16_zp_splitk || use_scales_f16_symmetric_splitk;
        // Prefetch-pipeline routing for the SINGLE-WARP block-32 scales-fp16 int4
        // GEMV (the entry taken when split-K is not selected). Byte-identical to
        // the original entry (same mapping/math/order) but keeps 2 weight loads
        // in flight per lane to hide the Long-Scoreboard latency that dominates
        // the grid-starved projections. Default-on; `NXRT_GEMV_PIPELINE=0`
        // forces the original entry.
        //
        // Occupancy gate: the pipe entry's extra registers are a net LOSS once
        // the launch already fills the SMs many waves over (the pipe kernel's
        // lower occupancy then outweighs its latency hiding). The wide LM-head
        // projection is the only such well-occupied block-32 GEMV here (measured
        // plain 85.0 µs vs pipe 98.8 µs, -14%), so it falls back to the plain
        // entry while the grid-starved q/gate/kv projections keep the pipe entry.
        // `pipe_columns_per_block` mirrors the launch's `columns_per_block`: the
        // pipe path always takes the 256-thread (8-warp) large launch unless BOTH
        // n and k are small.
        let use_scales_f16_pipeline = self.block_size == 32
            && scales_fp16
            && matches!(selection.variant, F16GemvVariant::General)
            && !use_scales_f16_splitk
            && scales_f16_pipeline_enabled();
        let pipe_columns_per_block =
            if self.n <= GEMV_F16_SMALL_N_MAX && self.k <= GEMV_F16_SMALL_N_MAX {
                (GEMV_F16_SMALL_THREADS / 32) as usize
            } else {
                (GEMV_F16_LARGE_THREADS / 32) as usize
            };
        let use_scales_f16_pipe = use_scales_f16_pipeline
            && !scales_f16_pipe_well_occupied(
                self.n,
                pipe_columns_per_block,
                self.runtime.capabilities().multiprocessor_count(),
            );
        // Down projection grid-fill: choose columns-per-CTA (8/4/2) from the
        // device SM count so a small-N (grid-starved) down launch splits enough
        // to fill the multiprocessors, bit-identically.
        let down_choice =
            select_down_columns(self.n, self.runtime.capabilities().multiprocessor_count());
        // Grid-fill split-K for the block!=32 int4 decode GEMV: the single-warp
        // general_bs launch under-fills the SMs on the medium/KV projections
        // (~0.5 waves), starving the latency-bound global loads. K_SPLIT warps
        // per column doubles the grid to fill the device; the wide gate_up GEMV
        // (already >3 waves) keeps the single-warp entry.
        let use_general_splitk = self.block_size != 32
            && use_general_bs_splitk(
                self.k,
                self.n,
                self.bits,
                self.runtime.capabilities().multiprocessor_count(),
            );
        let entry = if self.block_size != 32 {
            // Any non-block-32 layout uses the model-agnostic general kernel; the
            // tuned DownProjection / scales_f16 / general entries bake in the
            // block-32 lane→block mapping. `select_f16_gemv_variant` already
            // returns `General` for block_size != 32, so shape/thread selection
            // below (the `General` arm) applies unchanged. The general_bs kernel
            // dequantizes an optional asymmetric zero point per block, so it is
            // correct for both symmetric (zp==8) and asymmetric layouts.
            if use_general_splitk {
                if use_gemv_wideload(self.bits, self.block_size, self.k) {
                    // The multicol hybrid register-blocks WIDE_NC columns/warp,
                    // which lifts memory-level parallelism on the medium/large
                    // projections but collapses the launch grid on a narrow
                    // (grid-starved) projection. For those, fall back to the
                    // byte-identical single-column split-K wide entry, whose 4x
                    // larger grid fills the otherwise-idle SMs.
                    if !splitk_smalln_prefers_single_column(
                        self.n,
                        self.runtime.capabilities().multiprocessor_count(),
                    ) {
                        GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_ENTRY
                    } else {
                        GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY
                    }
                } else {
                    GEMV_F16_GENERAL_BS_SPLITK_ENTRY
                }
            } else if use_gemv_wideload(self.bits, self.block_size, self.k) {
                if use_gemv_wide_multicol() {
                    if use_gemv_fp16() {
                        GEMV_F16_GENERAL_BS_WIDE_MULTICOL_FP16_ENTRY
                    } else {
                        GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY
                    }
                } else {
                    GEMV_F16_GENERAL_BS_WIDE_ENTRY
                }
            } else {
                GEMV_F16_GENERAL_BS_ENTRY
            }
        } else {
            match selection.variant {
                F16GemvVariant::DownProjection => down_choice.1,
                // The vectorized `scales_f16` kernel is compiled in two
                // specializations: the symmetric entry (`HasZp == false`) folds
                // the subtrahend to the constant fp16 8.0 with zero extra memory
                // traffic (byte-identical PTX to the pre-zero-point path), while
                // the `_zp` entry reads the per-block asymmetric zero point.
                // Symmetric weights must take the constant path so the memory-
                // bound M=1 decode GEMV does not pay for an unused per-block load.
                F16GemvVariant::General if scales_fp16 => {
                    if zero_points.is_some() {
                        // Grid-starved standalone int4 zp GEMV: when K is a whole
                        // multiple of the 256-wide step, take the split-K entry
                        // (K_SPLIT warps/column, K_SPLIT x larger grid) to fill the
                        // SMs; otherwise the plain single-warp `_zp` entry (which
                        // handles the divergent K tail).
                        if use_scales_f16_zp_splitk {
                            if scales_f16_zp_factor == GEMV_F16_SCALES_F16_ZP_SPLITK8 {
                                GEMV_F16_SCALES_F16_ZP_SPLITK8_ENTRY
                            } else {
                                GEMV_F16_SCALES_F16_ZP_SPLITK_ENTRY
                            }
                        } else if use_scales_f16_pipe {
                            GEMV_F16_SCALES_F16_ZP_PIPE_ENTRY
                        } else {
                            GEMV_F16_SCALES_F16_ZP_ENTRY
                        }
                    } else {
                        if use_scales_f16_symmetric_splitk {
                            GEMV_F16_SCALES_F16_SPLITK_ENTRY
                        } else if use_scales_f16_pipe {
                            GEMV_F16_SCALES_F16_PIPE_ENTRY
                        } else {
                            GEMV_F16_SCALES_F16_ENTRY
                        }
                    }
                }
                F16GemvVariant::General => GEMV_F16_ENTRY,
            }
        };
        // Opt-in TRT-LLM interleaved + biased dequant lever. Keying off the
        // ALREADY-selected `entry` (rather than re-deriving the shape predicates)
        // guarantees each swap is a drop-in with identical launch geometry. The
        // wide multicol and the grid-starved split-K wide entries (block!=32,
        // fp32-accum) consume offline nibble-interleaved weights so runtime
        // dequant drops both the per-block `sub.f16x2` (folded -8 bias) and the
        // `prmt.b32` activation reorder; they swap the packed pointer for the
        // cached interleaved buffer AND route to the interleaved sibling kernel.
        // Byte-identical on symmetric weights.
        //
        // The block-32 `scales_f16` fp16-accum family was evaluated (a pure
        // bias-fold, no weight interleave) and measured a NO-GO: byte-identical
        // but no decode speedup on qwen2.5-14b-int4 (that kernel is not
        // issue-slot-bound the way the fp32 wide path is), so it is deliberately
        // NOT wired here. Any other entry (narrow single-warp, fp16-accum
        // multicol, asymmetric) is likewise left untouched.
        let interleaved_entry = if entry == GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY {
            Some(GEMV_F16_GENERAL_BS_WIDE_MULTICOL_INTERLEAVED_ENTRY)
        } else if entry == GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_ENTRY {
            Some(GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_INTERLEAVED_ENTRY)
        } else if entry == GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY {
            Some(GEMV_F16_GENERAL_BS_SPLITK_WIDE_INTERLEAVED_ENTRY)
        } else {
            None
        };
        let orig_packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        // Address-keyed conversion is sound only for immutable packed B and
        // sources whose retirement invalidates the cache. Dynamic inputs keep
        // the ordinary kernel even if a constant previously used this address.
        let interleave_on = interleave_dequant_enabled()
            && self.bits == 4
            && zero_points.is_none()
            && !self.runtime.weights_may_be_paged();
        let mut candidate = None;
        let source = if interleave_on && interleaved_entry.is_some() {
            let bytes = self
                .n
                .checked_mul(k_blocks)
                .and_then(|v| v.checked_mul(blob_size))
                .ok_or_else(|| {
                    error("immutable packed B byte length overflows usize; reduce N or K")
                })?;
            crate::interleave_cache::ImmutablePackedWeight::from_input(
                orig_packed_ptr,
                bytes,
                self.constant_inputs[1],
            )
        } else {
            None
        };
        let cached = source.map(|_| self.interleaved_weight.load());
        let (entry, packed_ptr) = if let (Some(target), Some(source)) = (interleaved_entry, source)
        {
            let (owner, warm) = if let Some(owner) =
                cached.as_ref().and_then(|guard| guard.as_ref())
                && owner.matches(source, self.runtime.runtime_id())
            {
                (owner, true)
            } else {
                let (prepared, warm) = self.runtime.prepare_interleaved_int4(source)?;
                (&*candidate.insert(prepared), warm)
            };
            // Actual driver capture status also catches externally begun
            // capture. Missing ownership is an error, never a silent fallback.
            if self.runtime.is_capturing()? {
                self.runtime.require_captured_address_owner(
                    crate::interleave_cache::InterleaveEntry::identity(owner),
                    "MatMulNBits immutable interleaved packed B",
                )?;
            }
            if !warm {
                self.last_call_capture_safe.store(false, Ordering::Relaxed);
            }
            nxrt_ep_api::record_kernel_variant_stage!(
                "dequant",
                "interleaved_biased",
                "TRT-LLM interleaved+biased int4 dequant over proven immutable packed B"
            );
            (target, owner.ptr())
        } else {
            (entry, orig_packed_ptr)
        };
        // Prefetch-pipelined split-K swap: the `_pf` entries are bit-identical
        // drop-ins (same K_SPLIT geometry, ABI and accumulation order) that keep
        // several weight-word loads in flight per lane to hide the weight-load
        // latency the plain split-K loop stalls on. Default-on;
        // `NXRT_ZP_SPLITK_PREFETCH=0` keeps the plain entry for A/B.
        let entry = if use_scales_f16_zp_splitk_pf() {
            if entry == GEMV_F16_SCALES_F16_ZP_SPLITK_ENTRY {
                GEMV_F16_SCALES_F16_ZP_SPLITK_PF_ENTRY
            } else if entry == GEMV_F16_SCALES_F16_SPLITK_ENTRY {
                GEMV_F16_SCALES_F16_SPLITK_PF_ENTRY
            } else if entry == GEMV_F16_SCALES_F16_ZP_SPLITK8_ENTRY {
                GEMV_F16_SCALES_F16_ZP_SPLITK8_PF_ENTRY
            } else {
                entry
            }
        } else {
            entry
        };
        let function = self
            .runtime
            .nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, entry)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        // These entries narrow their fp16 epilogue through
        // `matmul_nbits_store_narrowed`, so they can write a bf16 consumer
        // buffer directly and let `run_bf16` drop its per-node staging cast.
        // The prefetch `_pf` siblings share the identical narrowing epilogue.
        let bf16_direct_capable = entry == GEMV_F16_SCALES_F16_SPLITK_ENTRY
            || entry == GEMV_F16_SCALES_F16_ZP_SPLITK_ENTRY
            || entry == GEMV_F16_SCALES_F16_SPLITK_PF_ENTRY
            || entry == GEMV_F16_SCALES_F16_ZP_SPLITK_PF_ENTRY
            || entry == GEMV_F16_SCALES_F16_ZP_SPLITK8_ENTRY
            || entry == GEMV_F16_SCALES_F16_ZP_SPLITK8_PF_ENTRY;
        let staging_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let direct_bf16_ptr = bf16_direct_capable
            .then(|| take_bf16_direct_out(staging_ptr, self.n))
            .flatten();
        let output_ptr = direct_bf16_ptr.unwrap_or(staging_ptr);
        let out_bf16_flag: i32 = direct_bf16_ptr.is_some() as i32;
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let block_size = as_i32("block_size", self.block_size)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let blob_size = as_i32("block blob size", blob_size)?;
        let zp_row_bytes = as_i32("zero-point row byte count", zp_row_bytes)?;
        let scales_fp16_flag: i32 = scales_fp16 as i32;
        let bias_post_round_flag: i32 = (self.fold_bias_post_round && bias.is_some()) as i32;
        let bits = as_i32("bits", self.bits)?;
        let (threads, columns_per_block, shared_mem_bytes) = match selection.variant {
            F16GemvVariant::DownProjection => (GEMV_F16_DOWN_THREADS, down_choice.0, 0),
            F16GemvVariant::General => {
                let threads = if self.n <= GEMV_F16_SMALL_N_MAX
                    && self.k <= GEMV_F16_SMALL_N_MAX
                    && !use_general_splitk
                {
                    GEMV_F16_SMALL_THREADS
                } else {
                    GEMV_F16_LARGE_THREADS
                };
                // Split-K assigns K_SPLIT warps per output column, so a block of
                // `threads/32` warps now covers `warps / K_SPLIT` columns and the
                // grid grows by K_SPLIT to fill the SMs. The block-32 scales_f16
                // split-K uses K_SPLIT = GEMV_F16_SCALES_F16_ZP_SPLITK; the
                // block!=32 general_bs split-K uses GENERAL_BS_SPLITK. Both force
                // the 256-thread path so `threads/32 >= K_SPLIT`.
                let columns_per_block = if use_general_splitk {
                    // Split-K covers `warps / K_SPLIT` column groups; the multicol
                    // hybrid register-blocks WIDE_NC output columns per group, so
                    // it covers that many more columns per block.
                    if entry == GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_ENTRY
                        || entry == GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_INTERLEAVED_ENTRY
                    {
                        (threads / 32) as usize / GENERAL_BS_SPLITK_MULTICOL
                            * GEMV_F16_WIDE_MULTICOL_NC
                    } else {
                        (threads / 32) as usize / GENERAL_BS_SPLITK
                    }
                } else if use_scales_f16_splitk {
                    // The symmetric split-K entry is always factor 2; only the
                    // asymmetric one deepens on a still-starved grid.
                    let factor = if use_scales_f16_zp_splitk {
                        scales_f16_zp_factor
                    } else {
                        GEMV_F16_SCALES_F16_ZP_SPLITK
                    };
                    (threads / 32) as usize / factor
                } else if entry == GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY
                    || entry == GEMV_F16_GENERAL_BS_WIDE_MULTICOL_FP16_ENTRY
                    || entry == GEMV_F16_GENERAL_BS_WIDE_MULTICOL_INTERLEAVED_ENTRY
                {
                    // Each warp emits WIDE_NC columns, so a `threads/32`-warp CTA
                    // covers `warps * WIDE_NC` output columns; the grid shrinks by
                    // WIDE_NC accordingly.
                    (threads / 32) as usize * GEMV_F16_WIDE_MULTICOL_NC
                } else {
                    (threads / 32) as usize
                };
                (threads, columns_per_block, 0)
            }
        };
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&block_size)
            .arg(&k_blocks)
            .arg(&blob_size)
            .arg(&zp_row_bytes)
            .arg(&scales_fp16_flag)
            .arg(&bias_post_round_flag);
        // The model-agnostic general-block-size GEMV takes one extra trailing
        // scalar (`bits`) to select the packed int4/int8 layout for any block
        // width; the tuned block-32 entries bake in their bit width and take none.
        // The general_bs split-K entry shares the same trailing `bits` ABI.
        if entry == GEMV_F16_GENERAL_BS_ENTRY
            || entry == GEMV_F16_GENERAL_BS_SPLITK_ENTRY
            || entry == GEMV_F16_GENERAL_BS_WIDE_ENTRY
            || entry == GEMV_F16_GENERAL_BS_SPLITK_WIDE_ENTRY
            || entry == GEMV_F16_GENERAL_BS_WIDE_MULTICOL_ENTRY
            || entry == GEMV_F16_GENERAL_BS_WIDE_MULTICOL_FP16_ENTRY
            || entry == GEMV_F16_GENERAL_BS_WIDE_MULTICOL_INTERLEAVED_ENTRY
            || entry == GEMV_F16_GENERAL_BS_SPLITK_WIDE_INTERLEAVED_ENTRY
            || entry == GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_ENTRY
            || entry == GEMV_F16_GENERAL_BS_SPLITK_WIDE_MULTICOL_INTERLEAVED_ENTRY
        {
            builder.arg(&bits);
        }
        // The block-32 split-K entries take one extra trailing scalar selecting
        // the fp16 or bf16 narrowing store in their epilogue.
        if bf16_direct_capable {
            builder.arg(&out_bf16_flag);
        }
        // SAFETY: M=1 fp16 inputs; all tensors were dtype/shape/contiguity
        // validated above, including the optional packed per-block zero-point
        // rows. Block-32 layouts use the tuned entries; any other (power-of-two,
        // >=16) block size routes to the general_bs entry, which derives the
        // scale/zero-point block index from `block_size`. The scalar ABI is
        // shared by all these entries. Every variant uses only registers and
        // launch-time shared memory (no per-call alloc or sync), so the launch
        // is legal to record into and replay from a CUDA graph.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n.div_ceil(columns_per_block) as u32, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes,
            })
        }
        .map(|_| ())
        .map_err(|err| {
            driver_err(
                &format!("launch MatMulNBits fp16 GEMV ({})", selection.reason),
                err,
            )
        })?;
        if let Some(owner) = candidate {
            self.interleaved_weight.store(Some(owner));
        }
        Ok(())
    }

    /// General fp16 GEMV whose input activation is RMS-normalized in-kernel
    /// (the [`GEMV_F16_SCALES_F16_RMSNORM_ENTRY`] entry). Bit-for-bit identical
    /// to the standalone `SkipSimplifiedLayerNormalization` residual output
    /// followed by the general `scales_f16` GEMV, so decode tokens are
    /// unchanged while the separate normalization launch is removed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_f16_gemv_rmsnorm(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        gamma: &TensorView,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
    ) -> Result<()> {
        self.runtime
            .require_nvrtc_half_headers("MatMulNBits fp16 RMS-norm-prologue GEMV")?;
        if bias.is_some() {
            if self.fold_bias_post_round {
                nxrt_ep_api::record_kernel_variant_stage!(
                    "bias",
                    "qkv_bias_fused",
                    "folded standalone Add(MatMulNBits, bias) into GEMV epilogue with \
                     fp16-after-round semantics fp16(fp16(acc)+bias) (token-identity preserved)"
                );
            } else {
                nxrt_ep_api::record_kernel_variant_stage!(
                    "bias",
                    "bias_native",
                    "native MatMulNBits bias: single-round epilogue fp16(acc+bias)"
                );
            }
        }
        let capabilities = self.runtime.capabilities();
        let use_splitk = zero_points.is_none()
            && use_f16_symmetric_splitk(
                self.k,
                self.n,
                capabilities.multiprocessor_count(),
                capabilities.max_threads_per_block(),
            );
        let entry = if zero_points.is_some() {
            GEMV_F16_SCALES_F16_RMSNORM_ZP_ENTRY
        } else if use_splitk {
            GEMV_F16_SCALES_F16_RMSNORM_SPLITK_ENTRY
        } else {
            GEMV_F16_SCALES_F16_RMSNORM_ENTRY
        };
        let function = self
            .runtime
            .nvrtc_function(GEMV_F16_MODULE, GEMV_F16_SRC, entry)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let blob_size = as_i32("block blob size", blob_size)?;
        let zp_row_bytes = as_i32("zero-point row byte count", zp_row_bytes)?;
        let bias_post_round_flag: i32 = (self.fold_bias_post_round && bias.is_some()) as i32;
        let gamma_is_half: i32 = (gamma.dtype == DataType::Float16) as i32;
        let epsilon = self.rmsnorm_epsilon;
        let threads = if self.n <= GEMV_F16_SMALL_N_MAX && self.k <= GEMV_F16_SMALL_N_MAX {
            GEMV_F16_SMALL_THREADS
        } else {
            GEMV_F16_LARGE_THREADS
        };
        let columns_per_block = (threads / 32) as usize
            / if use_splitk {
                GEMV_F16_SCALES_F16_ZP_SPLITK
            } else {
                1
            };
        let shared_mem_bytes = (self.k * std::mem::size_of::<half::f16>()) as u32;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&gamma_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks)
            .arg(&blob_size)
            .arg(&zp_row_bytes)
            .arg(&bias_post_round_flag)
            .arg(&gamma_is_half)
            .arg(&epsilon);
        // SAFETY: restricted to block-32 M=1 fp16 inputs with fp16 scales and no
        // zero_points, all dtype/shape/contiguity validated above. The kernel
        // stages the normalized activation in launch-time dynamic shared memory
        // (`K * sizeof(f16)`, bounded by the fusion's `K % 128 == 0` predicate)
        // and uses only registers, warp shuffles, and `__syncthreads` — no
        // per-call allocation or host synchronization — so it is legal to record
        // into and replay from a CUDA graph.
        // Clamp the K-sized activation stage to the device's shared-memory
        // budget: opt into >48 KB when the card allows it, and fail loudly
        // (rather than launch-crash on a smaller consumer GPU) if K exceeds even
        // the opt-in ceiling.
        self.runtime
            .configure_dynamic_shared_memory(&function, shared_mem_bytes)?;
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n.div_ceil(columns_per_block) as u32, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits fp16 RMS-norm-prologue GEMV", err))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_int8_f32_gemv(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
    ) -> Result<()> {
        let function = self
            .runtime
            .nvrtc_function(GEMV_MODULE, GEMV_SRC, GEMV_INT8_F32_ENTRY)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks);
        // SAFETY: dense tensors were validated for the one-byte-per-weight
        // block-32 layout. This fixed-geometry launch uses no dynamic allocation,
        // host synchronization, or architecture-specific instructions, so it is
        // CUDA-graph-capturable and portable across supported SM versions.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits int8 f32 GEMV", err))
    }

    /// Specialized asymmetric int4 / `block_size == 128` fp32-activation decode
    /// GEMV. The fixed layout makes `blob_size == 64` and
    /// `zp_row_bytes == ceil(k_blocks / 2)`, so neither is passed at runtime.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_int4_f32_gemv_block128(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: &TensorView,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
    ) -> Result<()> {
        let function =
            self.runtime
                .nvrtc_function(GEMV_MODULE, GEMV_SRC, GEMV_INT4_F32_BLOCK128_ENTRY)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = cuptr(zero_points.data_ptr::<u8>() as *const c_void);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks);
        // SAFETY: validation guarantees the asymmetric int4 block-128 layout.
        // The fixed one-CTA-per-column launch has no allocation, synchronization,
        // or architecture-specific launch geometry, so it is capture-safe.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits int4 f32 block-128 GEMV", err))
    }

    /// Specialized int8 / `block_size == 128` / asymmetric fp32-activation decode
    /// GEMV. Structurally selected from [`Self::launch_f32_gemv`] and bit-for-bit
    /// identical to it; see [`GEMV_INT8_F32_BLOCK128_ENTRY`] for the kernel-level
    /// rationale. Only `k`, `n`, and `k_blocks` are passed because `block_size`,
    /// `blob_size`, `zp_row_bytes`, and `bits` are all fixed by the structural
    /// dispatch (128 / 128 / `k_blocks` / 8).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_int8_f32_gemv_block128(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
    ) -> Result<()> {
        let function =
            self.runtime
                .nvrtc_function(GEMV_MODULE, GEMV_SRC, GEMV_INT8_F32_BLOCK128_ENTRY)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&k_blocks);
        // SAFETY: dense tensors were validated for the one-byte-per-weight
        // block-128 layout (blob_size == 128). The launch geometry (one CTA per
        // column, BLOCK_THREADS lanes, no dynamic allocation, host sync, or
        // architecture-specific instructions) matches the generic f32 GEMV, so it
        // is CUDA-graph-capturable and portable across supported SM counts/CCs.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits int8 f32 block-128 GEMV", err))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_f32_gemv(
        &self,
        activation: &TensorView,
        packed: &TensorView,
        scales: &TensorView,
        zero_points: Option<&TensorView>,
        bias: Option<&TensorView>,
        output: &mut TensorMut,
        k_blocks: usize,
        blob_size: usize,
        zp_row_bytes: usize,
    ) -> Result<()> {
        let function = self
            .runtime
            .nvrtc_function(GEMV_MODULE, GEMV_SRC, GEMV_F32_ENTRY)?;
        let activation_ptr = cuptr(activation.data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(packed.data_ptr::<u8>() as *const c_void);
        let scales_ptr = cuptr(scales.data_ptr::<u8>() as *const c_void);
        let zero_points_ptr = zero_points
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let bias_ptr = bias
            .map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let block_size = as_i32("block_size", self.block_size)?;
        let k_blocks = as_i32("K block count", k_blocks)?;
        let blob_size = as_i32("block blob size", blob_size)?;
        let zp_row_bytes = as_i32("zero-point row size", zp_row_bytes)?;
        let bits = as_i32("bits", self.bits)?;
        let round_affine_weights = i32::from(self.round_affine_weights);
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&scales_ptr)
            .arg(&zero_points_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&k)
            .arg(&n)
            .arg(&block_size)
            .arg(&k_blocks)
            .arg(&blob_size)
            .arg(&zp_row_bytes)
            .arg(&bits)
            .arg(&round_affine_weights);
        // SAFETY: validated dense tensors cover the complete M=1 operation and
        // the scalar ABI matches `matmul_nbits_gemv_f32`.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.n as u32, 1, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(|err| driver_err("launch MatMulNBits f32 GEMV", err))
    }
}
