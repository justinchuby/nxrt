use super::*;

pub(super) fn decode_gemv_loop_rows_aligned(k: usize) -> bool {
    k.is_multiple_of(GEMV_F16_ACTIVATION_VECTOR_ELEMENTS)
}

pub(super) fn checked_matmul_rows(shape: &[usize]) -> Result<usize> {
    let Some((_, prefix)) = shape.split_last() else {
        return Err(error(
            "A must have rank >= 1; provide a trailing K dimension",
        ));
    };
    if prefix.contains(&0) {
        return Ok(0);
    }
    prefix
        .iter()
        .try_fold(1usize, |rows, &dim| rows.checked_mul(dim))
        .ok_or_else(|| {
            error(
                "activation row count exceeds addressable capacity; reduce the batch/prefill shape",
            )
        })
}

pub(super) fn f16_decode_row_loop(
    m: usize,
    k: usize,
    gate_up: bool,
    rmsnorm: bool,
    decomposed_silu: bool,
    limit: usize,
) -> bool {
    m > 1
        && m <= limit
        && decode_gemv_loop_rows_aligned(k)
        && if gate_up { rmsnorm } else { !decomposed_silu }
}

#[derive(Clone, Copy)]
pub(super) struct MatMulPrefillGeometry {
    pub(super) dtype: DataType,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) gate_up: bool,
    pub(super) rmsnorm: bool,
    pub(super) decomposed_silu: bool,
}

impl MatMulPrefillGeometry {
    pub(super) fn regions(
        self,
        loop_limit: usize,
        blas_bytes: usize,
    ) -> Result<[std::alloc::Layout; 3]> {
        let fallback = matches!(self.dtype, DataType::Float16 | DataType::BFloat16)
            && self.m > 1
            && !f16_decode_row_loop(
                self.m,
                self.k,
                self.gate_up,
                self.rmsnorm,
                self.decomposed_silu,
                loop_limit,
            );
        let overflow = || {
            error(
                "prefill normalization/gate/BLAS workspace exceeds addressable capacity; reduce M, K or N",
            )
        };
        let half_region = |width, needed| {
            let bytes = if needed {
                self.m
                    .checked_mul(width)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(overflow)?
            } else {
                0
            };
            std::alloc::Layout::from_size_align(bytes, blas::WORKSPACE_ALIGNMENT)
                .map_err(|_| overflow())
        };
        Ok([
            half_region(self.k, fallback && self.rmsnorm)?,
            half_region(self.n, fallback && self.gate_up)?,
            std::alloc::Layout::from_size_align(blas_bytes, blas::WORKSPACE_ALIGNMENT)
                .map_err(|_| overflow())?,
        ])
    }
    #[cfg(test)]
    pub(super) fn layout(self, loop_limit: usize, blas_bytes: usize) -> Result<WorkspaceLayout<3>> {
        WorkspaceLayout::new(self.regions(loop_limit, blas_bytes)?)
    }
}

pub(super) fn caller_region_pointer(
    view: WorkspaceView,
    bytes: usize,
    name: &str,
) -> Result<CUdeviceptr> {
    if bytes > view.bytes() || (bytes != 0 && view.ptr().0.is_null()) {
        return Err(error(format!(
            "{name} requires {bytes} caller bytes but the bound region has {}; prepare the complete MatMulNBits composite before execution",
            view.bytes()
        )));
    }
    Ok(cuptr(view.ptr().0.cast_const()))
}

/// Extra half-prefill scratch. Gate/up projections consume the same dequantized
/// weight region serially on one stream; split-K gate/up reductions likewise
/// reuse one partials region. These are views in the root composite, never owners.
pub(super) fn accelerator_regions(
    m: usize,
    k: usize,
    n: usize,
    split_k: usize,
    dequantized: bool,
) -> Result<[std::alloc::Layout; 2]> {
    let region = |factors: &[usize]| {
        let bytes = factors.iter().try_fold(1usize, |bytes, factor| bytes.checked_mul(*factor))
            .ok_or_else(|| error("half-prefill accelerator workspace byte count overflows; reduce M, K, N or split-K"))?;
        std::alloc::Layout::from_size_align(bytes, blas::WORKSPACE_ALIGNMENT).map_err(|_| {
            error(
                "half-prefill accelerator workspace exceeds addressable capacity; reduce M, K or N",
            )
        })
    };
    Ok([
        region(&[usize::from(split_k > 1), split_k, m, n, 4])?,
        region(&[usize::from(dequantized), k, n, 2])?,
    ])
}

/// One route classification shared by planning and f32 execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum F32MatMulRoute {
    Empty,
    Gemv,
    QuantizedGemv,
    Accuracy4,
    Dequant,
}

pub(super) fn f32_matmul_route(
    m: usize,
    bits: usize,
    accuracy: i64,
    block: usize,
    group_indices: bool,
    round_affine_weights: bool,
) -> F32MatMulRoute {
    if m == 0 {
        F32MatMulRoute::Empty
    } else if m == 1 && !group_indices {
        if bits == 4 && accuracy == 4 && block == 32 && !round_affine_weights {
            F32MatMulRoute::QuantizedGemv
        } else {
            F32MatMulRoute::Gemv
        }
    } else if bits == 4 && accuracy == 4 && block == 32 && !group_indices {
        F32MatMulRoute::Accuracy4
    } else {
        F32MatMulRoute::Dequant
    }
}

/// Checked f32 matrix geometry; its weight prefix and BLAS suffix coexist.
pub(super) struct F32DequantGeometry {
    pub(super) weight: std::alloc::Layout,
    pub(super) activation_elements: usize,
}

impl F32DequantGeometry {
    pub(super) fn new(m: usize, k: usize, n: usize) -> Result<Self> {
        if m == 0 || k == 0 || n == 0 {
            return Err(error(format!(
                "f32 dequantization requires nonzero M, K and N, received M={m}, K={k}, N={n}"
            )));
        }
        let matrix = |rows: usize, columns: usize, name: &str| {
            let elements = rows.checked_mul(columns).ok_or_else(|| {
                error(format!(
                    "{name} element count overflows for {rows} by {columns}; reduce the MatMulNBits shape"
                ))
            })?;
            let bytes = elements.checked_mul(4).ok_or_else(|| {
                error(format!(
                    "{name} byte count overflows; reduce the MatMulNBits shape"
                ))
            })?;
            let layout = std::alloc::Layout::from_size_align(bytes, blas::WORKSPACE_ALIGNMENT)
                .map_err(|_| {
                    error(format!(
                        "{name} exceeds addressable capacity; reduce the MatMulNBits shape"
                    ))
                })?;
            Ok::<_, EpError>((elements, layout))
        };
        let (activation_elements, _) = matrix(m, k, "f32 activation")?;
        matrix(m, n, "f32 output")?;
        let (_, weight) = matrix(k, n, "f32 dequantized weight")?;
        Ok(Self {
            weight,
            activation_elements,
        })
    }

    /// The weight prefix is metadata-independent. Borrow the remaining capacity
    /// without another heuristic query; governed_gemm validates its own plan.
    pub(super) fn bind(
        &self,
        workspace: Option<WorkspaceView>,
    ) -> Result<(WorkspaceView, Option<WorkspaceView>)> {
        let boundary = std::alloc::Layout::from_size_align(0, blas::WORKSPACE_ALIGNMENT)
            .map_err(|_| error("invalid f32 BLAS alignment"))?;
        let prefix = WorkspaceLayout::new([self.weight, boundary])?;
        let [weight, tail] = prefix.bind(workspace).map_err(|cause| {
            error(format!(
                "cannot bind f32 dequantized weight/BLAS workspace: {cause}; prepare the complete MatMulNBits requirement"
            ))
        })?;
        let backing = workspace.ok_or_else(|| {
            error("f32 dequantization requires caller-owned weight workspace; prepare MatMulNBits before execution")
        })?;
        if (backing.ptr().0 as usize)
            .checked_add(backing.bytes())
            .is_none()
        {
            return Err(error(
                "f32 dequantization backing address span overflows; supply a valid caller workspace",
            ));
        }
        let remaining = backing.bytes() - prefix.bytes();
        Ok((
            weight,
            (remaining != 0).then_some(WorkspaceView::new(tail.ptr(), remaining)),
        ))
    }
}

pub(super) const MATMUL_MAX_INPUTS: usize = 8;

pub(super) const MATMUL_PREFILL_START: usize = 1;

pub(super) const MATMUL_ACCELERATOR_START: usize = MATMUL_PREFILL_START + 3;

pub(super) const MATMUL_STAGING_START: usize = MATMUL_ACCELERATOR_START + 2;

pub(super) const MATMUL_WORKSPACE_REGIONS: usize = MATMUL_STAGING_START + MATMUL_MAX_INPUTS + 1;

pub(super) const BF16_MAX_CACHED_SCALES: usize = bf16_scale_slots(true).len();

#[derive(Clone, Copy)]
pub(super) struct MatMulNBitsWorkspaceParts {
    pub(super) normalized: WorkspaceView,
    pub(super) gate: WorkspaceView,
    pub(super) blas: Option<WorkspaceView>,
    pub(super) partials: WorkspaceView,
    pub(super) dequantized: WorkspaceView,
}

impl MatMulNBitsWorkspaceParts {
    pub(super) const EMPTY: Self = Self {
        normalized: WorkspaceView::new(DevicePtrMut(std::ptr::null_mut()), 0),
        gate: WorkspaceView::new(DevicePtrMut(std::ptr::null_mut()), 0),
        blas: None,
        partials: WorkspaceView::new(DevicePtrMut(std::ptr::null_mut()), 0),
        dequantized: WorkspaceView::new(DevicePtrMut(std::ptr::null_mut()), 0),
    };
}

pub(super) struct MatMulNBitsWorkspaceBinding {
    pub(super) prefill: MatMulNBitsWorkspaceParts,
    pub(super) inputs: [Option<WorkspaceView>; MATMUL_MAX_INPUTS],
    pub(super) input_elements: [usize; MATMUL_MAX_INPUTS],
    pub(super) result: Option<WorkspaceView>,
    pub(super) used: Option<WorkspaceView>,
}

pub(super) struct MatMulNBitsWorkspaceLayout {
    pub(super) layout: WorkspaceLayout<MATMUL_WORKSPACE_REGIONS>,
    pub(super) staged: [bool; MATMUL_MAX_INPUTS],
    pub(super) input_elements: [usize; MATMUL_MAX_INPUTS],
    pub(super) bf16: bool,
}

pub(super) fn checked_staging_elements(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(|| error("BF16 staging element count overflows; reduce the input shape"))
}

impl MatMulNBitsWorkspaceLayout {
    pub(super) fn new(
        prefill: [std::alloc::Layout; 3],
        inputs: &[TensorMetadata<'_>],
        constants: &[bool],
        gate_up: bool,
        output_elements: usize,
        f32_scratch: std::alloc::Layout,
        accelerator: [std::alloc::Layout; 2],
    ) -> Result<Self> {
        if inputs.len() > MATMUL_MAX_INPUTS {
            return Err(error(
                "BF16 staging accepts at most eight positional inputs; use the declared fusion signature",
            ));
        }
        let empty = std::alloc::Layout::from_size_align(0, blas::WORKSPACE_ALIGNMENT)
            .map_err(|_| error("invalid BF16 workspace alignment"))?;
        let mut regions = [empty; MATMUL_WORKSPACE_REGIONS];
        regions[0] = f32_scratch;
        regions[MATMUL_PREFILL_START..MATMUL_ACCELERATOR_START].copy_from_slice(&prefill);
        regions[MATMUL_ACCELERATOR_START..MATMUL_STAGING_START].copy_from_slice(&accelerator);
        let mut staged = [false; MATMUL_MAX_INPUTS];
        let mut input_elements = [0; MATMUL_MAX_INPUTS];
        let bf16 = inputs
            .first()
            .is_some_and(|input| input.present && input.dtype == DataType::BFloat16);
        if bf16 {
            let region = |elements: usize| {
                let bytes = elements.checked_mul(2).ok_or_else(|| {
                    error("BF16 staging byte count overflows; reduce the input/output shape")
                })?;
                std::alloc::Layout::from_size_align(bytes, blas::WORKSPACE_ALIGNMENT)
                    .map_err(|_| error("BF16 staging exceeds addressable workspace capacity; reduce the input/output shape"))
            };
            for (index, input) in inputs.iter().enumerate() {
                // Presence precedes scalar geometry: absent optionals also carry [].
                if !input.present || input.dtype != DataType::BFloat16 {
                    continue;
                }
                input_elements[index] = checked_staging_elements(input.shape)?;
                let converted = region(input_elements[index])?;
                if !bf16_scale_input_is_cacheable(constants, gate_up, index, input.dtype) {
                    staged[index] = true;
                    regions[MATMUL_STAGING_START + index] = converted;
                }
            }
            regions[MATMUL_WORKSPACE_REGIONS - 1] = region(output_elements)?;
        }
        Ok(Self {
            layout: WorkspaceLayout::new(regions)?,
            staged,
            input_elements,
            bf16,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.layout.bytes()
    }

    pub(super) fn bind(
        &self,
        workspace: Option<WorkspaceView>,
    ) -> Result<MatMulNBitsWorkspaceBinding> {
        let views = self.layout.bind(workspace)?;
        Ok(MatMulNBitsWorkspaceBinding {
            prefill: MatMulNBitsWorkspaceParts {
                normalized: views[MATMUL_PREFILL_START],
                gate: views[MATMUL_PREFILL_START + 1],
                blas: (views[MATMUL_PREFILL_START + 2].bytes() != 0)
                    .then_some(views[MATMUL_PREFILL_START + 2]),
                partials: views[MATMUL_ACCELERATOR_START],
                dequantized: views[MATMUL_ACCELERATOR_START + 1],
            },
            inputs: std::array::from_fn(|index| {
                self.staged[index].then_some(views[MATMUL_STAGING_START + index])
            }),
            input_elements: self.input_elements,
            result: self.bf16.then_some(views[MATMUL_WORKSPACE_REGIONS - 1]),
            used: if self.bytes() == 0 {
                None
            } else {
                Some(WorkspaceView::new(
                    workspace.ok_or_else(|| error("nonempty staging borrow is missing; prepare workspace before execution"))?.ptr(),
                    self.bytes(),
                ))
            },
        })
    }
}

/// Only scale operands may use immutable BF16 conversion storage. Other
/// operands retain per-call staging even when a graph happens to freeze them.
pub(super) const fn bf16_scale_slots(gate_up_swiglu: bool) -> &'static [usize] {
    if gate_up_swiglu { &[2, 4] } else { &[2] }
}

pub(super) fn bf16_scale_input_is_cacheable(
    constant_inputs: &[bool],
    gate_up_swiglu: bool,
    index: usize,
    dtype: DataType,
) -> bool {
    dtype == DataType::BFloat16
        && bf16_scale_slots(gate_up_swiglu).contains(&index)
        && constant_inputs.get(index) == Some(&true)
}

pub(super) fn marlin_weight_inputs_are_constant(
    constant_inputs: &[bool],
    gate_up_swiglu: bool,
) -> bool {
    if gate_up_swiglu {
        constant_inputs.get(1) == Some(&true) && constant_inputs.get(3) == Some(&true)
    } else {
        constant_inputs.get(1) == Some(&true)
    }
}
