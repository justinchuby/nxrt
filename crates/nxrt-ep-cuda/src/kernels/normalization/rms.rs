use super::*;

impl RmsNormKernel {
    pub(super) fn run(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        let op = "RMSNormalization";
        if inputs.len() != 2 || outputs.is_empty() || outputs.len() > 2 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: expected 2 inputs (X, Scale) and 1-2 outputs \
                 (Y[, InvStdDev]), got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        if self.stash != RmsNormStash::Float32 && outputs.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: stash_type={} supports only the schema-defined Y output; remove the extra InvStdDev output or use the default FLOAT stash",
                self.stash.onnx_value()
            )));
        }
        let x = &inputs[0];
        let scale = &inputs[1];
        require_float_storage(op, "X", x.dtype)?;
        if x.dtype == DataType::Float32 {
            require_f32(op, "Scale", scale.dtype)?;
        } else {
            require_param_for_activation(op, "Scale", x.dtype, scale.dtype)?;
        }
        if outputs[0].dtype != x.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: Y dtype {:?} must match X dtype {:?}",
                outputs[0].dtype, x.dtype
            )));
        }
        require_contiguous(op, "X", x.is_contiguous())?;
        require_contiguous(op, "Scale", scale.is_contiguous())?;
        require_contiguous(op, "Y", outputs[0].is_contiguous())?;

        let rank = x.shape.len();
        let axis = resolve_axis(op, self.axis, rank)?;
        let norm_size: usize = x.shape[axis..].iter().product();
        let num_groups: usize = x.shape[..axis].iter().product();
        if norm_size == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: empty normalization axis"
            )));
        }
        if scale.numel() != norm_size {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: Scale has {} elements, expected {norm_size}",
                scale.numel()
            )));
        }
        if outputs[0].shape != x.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: Y shape {:?} must equal X shape {:?}",
                outputs[0].shape, x.shape
            )));
        }
        if num_groups == 0 {
            return Ok(());
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let elements = x.numel() as u64;
            elements
                .saturating_mul(4)
                .saturating_add((num_groups as u64).saturating_mul(4))
        });

        let x_ptr = cuptr(x.data_ptr::<u8>() as *const c_void);
        let scale_ptr = cuptr(scale.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        // Only one optional stat output (InvStdDev) for the simplified norm.
        let invstd_ptr = match outputs.get_mut(1) {
            None => 0u64,
            Some(t) => {
                require_f32(op, "InvStdDev", t.dtype)?;
                if t.numel() != num_groups {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: InvStdDev has {} elements, expected {num_groups}",
                        t.numel()
                    )));
                }
                cuptr(t.data_ptr_mut::<u8>() as *const c_void)
            }
        };

        let (groups_u, norm_i) = (
            u32::try_from(num_groups).map_err(|_| dim_overflow(op, "num_groups", num_groups))?,
            i32::try_from(norm_size).map_err(|_| dim_overflow(op, "norm_size", norm_size))?,
        );
        let eps = self.epsilon;
        let signature = NormCaptureSignature::build(x.dtype, scale.dtype, None, x.shape, outputs);
        let capturing = self.runtime.is_capturing()?;
        let mut warmed_signature = self
            .warmed_signature
            .lock()
            .expect("cuda_ep RMSNormalization capture signature poisoned");
        if capturing && warmed_signature.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep RMSNormalization: dtype or shape changed during CUDA graph capture; warm the exact fixed-shape signature before capture"
                    .into(),
            ));
        }

        let entry = if self.stash == RmsNormStash::Float32 {
            rmsnorm_entry(x.dtype)
        } else {
            "rmsnorm_staged"
        };
        let func = self
            .runtime
            .nvrtc_function(RMSNORM_MODULE, RMSNORM_SRC, entry)?;
        let caps = self.runtime.capabilities();
        let cfg = self.runtime.reduction_launch_config(
            &func,
            groups_u,
            norm_block_threads(
                norm_size,
                groups_u as usize,
                caps.multiprocessor_count(),
                caps.max_threads_per_block(),
            ),
            if self.stash == RmsNormStash::Float32 {
                std::mem::size_of::<f32>() as u32
            } else {
                std::mem::size_of::<f64>() as u32
            },
        )?;
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        let groups_i = groups_u_i32(groups_u);
        let scale_is_half = i32::from(scale.dtype == DataType::Float16);
        let scale_is_bf16 = i32::from(scale.dtype == DataType::BFloat16);
        let x_dtype = rmsnorm_storage_code(x.dtype);
        let scale_dtype = rmsnorm_storage_code(scale.dtype);
        let stash_type = self.stash.onnx_value();
        if self.stash == RmsNormStash::Float32 {
            builder
                .arg(&x_ptr)
                .arg(&scale_ptr)
                .arg(&y_ptr)
                .arg(&invstd_ptr)
                .arg(&groups_i)
                .arg(&norm_i);
            match x.dtype {
                DataType::Float16 => {
                    builder.arg(&scale_is_half).arg(&eps);
                }
                DataType::BFloat16 => {
                    builder.arg(&scale_is_bf16).arg(&eps);
                }
                DataType::Float32 => {
                    builder.arg(&eps);
                }
                _ => unreachable!("RMSNormalization dtype validated above"),
            }
        } else {
            builder
                .arg(&x_ptr)
                .arg(&scale_ptr)
                .arg(&y_ptr)
                .arg(&groups_i)
                .arg(&norm_i)
                .arg(&x_dtype)
                .arg(&scale_dtype)
                .arg(&stash_type)
                .arg(&eps);
        }
        // SAFETY: `func` is the compiled rmsnorm entry; the argument list/ABI
        // match; pointers are live device allocations sized as validated.
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        if !capturing {
            *warmed_signature = Some(signature.clone());
        }
        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        Ok(())
    }
}

pub(crate) const FP32_RESIDUAL_RMS_OP: &str = "ResidualRMSNormalizationF32";

pub(in super::super) struct Fp32ResidualRmsFactory(pub Arc<CudaRuntime>);

impl KernelFactory for Fp32ResidualRmsFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        crate::optimizer::StandaloneCudaRewrite::validate(node)?;
        let epsilon = crate::optimizer::StandaloneCudaRewrite::epsilon(node)
            .filter(|value| value.is_finite() && *value >= 0.0)
            .ok_or_else(|| residual_rms_error("missing or unsupported sealed epsilon"))?;
        Ok(Box::new(Fp32ResidualRms {
            runtime: self.0.clone(),
            epsilon,
        }))
    }
}

pub(super) struct Fp32ResidualRms {
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) epsilon: f32,
}

pub(super) fn residual_rms_error(reason: &str) -> EpError {
    EpError::KernelFailed(format!(
        "CUDA {FP32_RESIDUAL_RMS_OP}: {reason}; use the original FP32 Add and RMSNormalization if the fusion contract cannot be met"
    ))
}

impl Kernel for Fp32ResidualRms {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if let [a, b, scale] = inputs
            && [a, b, scale]
                .into_iter()
                .all(|t| t.present && t.dtype == DataType::Float32)
            && a.shape == b.shape
            && let Some((&width, _)) = a.shape.split_last()
            && width > 0
            && scale.shape == [width]
        {
            return Ok(Some(vec![a.shape.to_vec(), a.shape.to_vec()]));
        }
        Err(residual_rms_error(
            "expected equal dense FP32 residual shapes and a scale vector matching the final axis",
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([a, b, scale], [y, sum]) = (inputs, outputs) else {
            return Err(residual_rms_error(
                "expected ordered ports (a, b, scale) → (normalized, sum)",
            ));
        };
        let Some((&width, leading)) = a.shape.split_last() else {
            return Err(residual_rms_error(
                "residual input has no normalization axis",
            ));
        };
        if width == 0
            || a.shape != b.shape
            || scale.shape != [width]
            || y.shape != a.shape
            || sum.shape != a.shape
            || inputs
                .iter()
                .any(|t| t.is_absent() || !t.is_contiguous() || t.dtype != DataType::Float32)
            || [&*y, &*sum]
                .into_iter()
                .any(|t| !t.is_contiguous() || t.dtype != DataType::Float32)
        {
            return Err(residual_rms_error(
                "ports must be dense FP32 with matching residual/output shapes and one scale per last-axis element",
            ));
        }
        let groups = skip_norm_elements(leading, "residual batch")?;
        if groups == 0 {
            return Ok(());
        }
        let data_len = groups
            .checked_mul(width)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| residual_rms_error("residual byte extent exceeds addressable size"))?;
        let groups = i32::try_from(groups)
            .map_err(|_| residual_rms_error("too many residual rows for CUDA RMS normalization"))?;
        let size = i32::try_from(width)
            .map_err(|_| residual_rms_error("normalization axis exceeds signed CUDA indexing"))?;
        let (a_ptr, b_ptr, scale_ptr, y_ptr, sum_ptr) = (
            cuptr(a.data_ptr::<u8>().cast()),
            cuptr(b.data_ptr::<u8>().cast()),
            cuptr(scale.data_ptr::<u8>().cast()),
            cuptr(y.data_ptr_mut::<u8>().cast_const().cast()),
            cuptr(sum.data_ptr_mut::<u8>().cast_const().cast()),
        );
        let span = |pointer: u64, bytes: usize| {
            pointer
                .checked_add(bytes as u64)
                .filter(|_| pointer != 0 && pointer.is_multiple_of(4))
                .map(|end| (pointer, end))
                .ok_or_else(|| residual_rms_error("unaligned or overflowing FP32 device range"))
        };
        let y_span = span(y_ptr, data_len)?;
        let sum_span = span(sum_ptr, data_len)?;
        let overlaps = |(a, b), (c, d)| a < d && c < b;
        if overlaps(y_span, sum_span)
            || [
                span(a_ptr, data_len)?,
                span(b_ptr, data_len)?,
                span(scale_ptr, width * 4)?,
            ]
            .into_iter()
            .any(|input| overlaps(y_span, input) || overlaps(sum_span, input))
        {
            return Err(residual_rms_error(
                "normalized and sum outputs must be disjoint from one another and the inputs",
            ));
        }
        let original = self
            .runtime
            .nvrtc_function(RMSNORM_MODULE, RMSNORM_SRC, "rmsnorm_f32")?;
        let fused = self.runtime.nvrtc_function(
            RMSNORM_MODULE,
            RMSNORM_SRC,
            "residual_rmsnorm_f32_exact",
        )?;
        let caps = self.runtime.capabilities();
        let config = self.runtime.reduction_launch_config(
            &original,
            groups as u32,
            norm_block_threads(
                width,
                groups as usize,
                caps.multiprocessor_count(),
                caps.max_threads_per_block(),
            ),
            4,
        )?;
        let mut builder = self.runtime.stream().launch_builder(&fused);
        builder
            .arg(&a_ptr)
            .arg(&b_ptr)
            .arg(&scale_ptr)
            .arg(&y_ptr)
            .arg(&sum_ptr)
            .arg(&groups)
            .arg(&size)
            .arg(&self.epsilon);
        // The layout and disjoint output spans above establish the kernel's dense ABI.
        unsafe { builder.launch(config) }
            .map_err(|error| driver_err("launch residual_rmsnorm_f32_exact", error))?;
        Ok(())
    }
}

impl Kernel for RmsNormKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs)
    }
    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        if self.last_call_capture_safe.load(Ordering::Relaxed) {
            nxrt_ep_api::CaptureSupport::Supported
        } else {
            nxrt_ep_api::CaptureSupport::unsupported(
                "SimplifiedLayerNormalization/RMSNorm shape/dtype signature does not match the warmed fixed-shape capture signature",
            )
        }
    }
}

// ───────────────────── SkipSimplifiedLayerNormalization ─────────────────────

/// Factory reading `epsilon` (default 1e-5) for the fused residual RMS norm.
pub struct SkipSimplifiedLayerNormFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for SkipSimplifiedLayerNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let private_rewrite = node.domain() == crate::CUDA_DOMAIN;
        if private_rewrite {
            crate::optimizer::StandaloneCudaRewrite::validate(node)?;
        }
        let epsilon = if private_rewrite {
            crate::optimizer::StandaloneCudaRewrite::epsilon(node).ok_or_else(|| {
                EpError::KernelFailed(
                    "CUDA private residual RMSNorm lacks its captured epsilon; rebuild from the original Add and RMSNormalization".into(),
                )
            })?
        } else {
            node.attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5)
        };
        Ok(Box::new(SkipSimplifiedLayerNormKernel {
            epsilon,
            private_rewrite,
            runtime: self.runtime.clone(),
            metadata: Mutex::new(SkipBroadcastMetadataCache::new(self.runtime.clone())),
            native_bf16_available: self
                .runtime
                .require_nvrtc_half_headers("SkipSimplifiedLayerNormalization")
                .is_ok(),
            last_call_capture_safe: AtomicBool::new(false),
        }))
    }
}

/// Fused f32 `SkipSimplifiedLayerNormalization` kernel (`com.microsoft`).
#[derive(Debug)]
pub struct SkipSimplifiedLayerNormKernel {
    pub(super) epsilon: f32,
    pub(super) private_rewrite: bool,
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) metadata: Mutex<SkipBroadcastMetadataCache>,
    /// Cold capability selection is shared by planning and execution. Missing
    /// native support must never cause a late, unadmitted staging allocation.
    pub(super) native_bf16_available: bool,
    pub(super) last_call_capture_safe: AtomicBool,
}

/// Fixed scratch partitioning, never independent region grants or owners.
// Keep this bounded layout on the stack: boxing it would add a heap
// allocation to every staged dispatch just to shrink the zero-scratch variants.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub(super) enum SkipNormRoute {
    Direct,
    Bf16Native,
    Bf16Staged(WorkspaceLayout<8>),
}

impl SkipNormRoute {
    pub(super) fn requirement(&self) -> WorkspaceRequirement {
        match self {
            Self::Bf16Staged(layout) if layout.bytes() != 0 => WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(layout.bytes() as u64),
                alignment: layout.alignment(),
                lifetime: WorkspaceLifetime::SessionPersistent,
            },
            _ => WorkspaceRequirement::NONE,
        }
    }
}

pub(super) fn skip_norm_elements(shape: &[usize], label: &str) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |count, &dimension| count.checked_mul(dimension)).ok_or_else(|| EpError::KernelFailed(format!("cuda_ep SkipSimplifiedLayerNormalization: {label} shape {shape:?} element count exceeds usize; reduce the shape")))
}
