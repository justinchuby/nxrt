use super::*;

pub(super) trait EinsumElement:
    NumericElem<Acc: Send + Sync + 'static> + Send + Sync + 'static
{
    fn one() -> Self::Acc {
        Self::from_f32_scalar(1.0).to_acc()
    }

    fn write_accumulators(output: &mut TensorMut, data: &[Self::Acc]) -> Result<()>;
}

impl_einsum_float32_accumulator!(f32, half::f16, half::bf16);

impl EinsumElement for f64 {
    fn write_accumulators(output: &mut TensorMut, data: &[f64]) -> Result<()> {
        write_dense::<f64>(output, data)
    }
}

impl_einsum_integer!(i8, i16, i32, i64, u8, u16, u32, u64);

#[derive(Clone, Copy)]
pub(super) struct ReadPtr<T>(*const T);

impl<T> ReadPtr<T> {
    pub(super) fn get(self) -> *const T {
        self.0
    }
}

// SAFETY: GenericNative only constructs this wrapper from immutable TensorView
// inputs. The call owns no mutable reference to their storage until all
// parallel reads have completed; an aliased output is written only afterwards.
unsafe impl<T: Sync> Send for ReadPtr<T> {}

// SAFETY: See the `Send` implementation above.
unsafe impl<T: Sync> Sync for ReadPtr<T> {}

pub(super) struct PreparedGenericInput<T> {
    pub(super) origin: ReadPtr<T>,
    pub(super) iteration_strides: Vec<i128>,
}

impl<T: EinsumElement> PreparedGenericInput<T> {
    #[inline]
    pub(super) fn read(&self, coordinates: &[usize]) -> T::Acc {
        let offset = self
            .iteration_strides
            .iter()
            .zip(coordinates)
            .fold(0i128, |sum, (&stride, &index)| sum + stride * index as i128);
        // `prepare_generic_inputs` proves the complete addressed range fits
        // `isize`, and every coordinate here is inside that range.
        let offset = offset as isize;
        // SAFETY: the executor validates the backing view bounds before kernel
        // dispatch. `offset` is derived only from in-range coordinates and the
        // plan's physical-axis map, including diagonal stride summation and
        // ellipsis broadcast zero-strides. Reads are unaligned because
        // `byte_offset` need only satisfy dtype alignment, not Rust `T`.
        unsafe { self.origin.get().offset(offset).read_unaligned().to_acc() }
    }
}

pub(super) struct TreeLeaf<T> {
    pub(super) origin: ReadPtr<T>,
    pub(super) axes: Vec<EinsumAxis>,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<i128>,
}

pub(super) struct DenseTreeValue<A> {
    pub(super) axes: Vec<EinsumAxis>,
    pub(super) shape: Vec<usize>,
    pub(super) data: Vec<A>,
}

pub(super) enum TreeValue<T: EinsumElement> {
    Leaf(TreeLeaf<T>),
    Dense(DenseTreeValue<T::Acc>),
}

pub(super) enum TreeReadSource<T: EinsumElement> {
    Leaf(ReadPtr<T>),
    Accumulator(ReadPtr<T::Acc>),
}

pub(super) struct TreeAccessor<T: EinsumElement> {
    pub(super) source: TreeReadSource<T>,
    pub(super) iteration_strides: Vec<i128>,
}

impl<T: EinsumElement> TreeAccessor<T> {
    #[inline]
    pub(super) fn read(&self, coordinates: &[usize]) -> T::Acc {
        let offset = self
            .iteration_strides
            .iter()
            .zip(coordinates)
            .fold(0i128, |sum, (&stride, &index)| sum + stride * index as i128)
            as isize;
        // SAFETY: `prepare_tree_accessor` proves the complete addressed range
        // fits `isize`; the source leaf or temporary remains alive and
        // immutable until the blocking tile dispatch returns.
        unsafe {
            match self.source {
                TreeReadSource::Leaf(pointer) => {
                    pointer.get().offset(offset).read_unaligned().to_acc()
                }
                TreeReadSource::Accumulator(pointer) => {
                    pointer.get().offset(offset).read_unaligned()
                }
            }
        }
    }
}

pub(super) fn prepare_tree_leaf<T: EinsumElement>(
    equation: &str,
    input: &TensorView,
    operand: &EinsumOperandPlan,
) -> Result<TreeLeaf<T>> {
    if input.dtype != T::DTYPE {
        return Err(EpError::KernelFailed(format!(
            "Einsum `{equation}` contraction tree expected {:?}, but input #{} has {:?}",
            T::DTYPE,
            operand.input(),
            input.dtype
        )));
    }
    let mut axes = Vec::with_capacity(operand.unique_axes().len());
    let mut shape = Vec::with_capacity(operand.unique_axes().len());
    let mut strides = Vec::with_capacity(operand.unique_axes().len());
    for logical in operand.unique_axes() {
        let &first = logical.input_axes().first().ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Einsum `{equation}` input #{} has a logical axis with no physical source axis",
                operand.input()
            ))
        })?;
        let stride = logical
            .input_axes()
            .iter()
            .try_fold(0i128, |sum, &physical| {
                sum.checked_add(i128::from(input.strides[physical]))
            })
            .ok_or_else(|| geometry_overflow(equation, "contraction-tree diagonal stride"))?;
        axes.push(logical.axis());
        shape.push(input.shape[first]);
        strides.push(stride);
    }
    validate_iteration_address_range(equation, input, &shape, &strides)?;
    Ok(TreeLeaf {
        origin: ReadPtr(input.data_ptr::<T>()),
        axes,
        shape,
        strides,
    })
}

pub(super) fn value_at<'a, T: EinsumElement>(
    equation: &str,
    values: &'a [Option<TreeValue<T>>],
    id: EinsumValueId,
) -> Result<&'a TreeValue<T>> {
    values
        .get(id.index())
        .and_then(Option::as_ref)
        .ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Einsum `{equation}` contraction candidate referenced unavailable value {id}"
            ))
        })
}

pub(super) fn contraction_tree_workspace_bytes(
    equation: &str,
    plan: &EinsumShapePlan,
    candidate: &EinsumSupportedContractionTreeCandidate,
    output_shape: &[usize],
    accumulator_size: usize,
) -> Result<usize> {
    let output_elements = checked_numel("contraction-tree output", output_shape)?;
    let mut slot_elements = vec![0usize; candidate.cost().slot_count()];
    for temporary in candidate.temporaries() {
        let shape = axes_shape(plan, temporary.axes())?;
        let elements = checked_numel("contraction-tree retained temporary slot", &shape)?;
        let slot = slot_elements.get_mut(temporary.slot()).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Einsum `{equation}` contraction candidate references missing retained slot {}",
                temporary.slot()
            ))
        })?;
        *slot = (*slot).max(elements);
    }
    slot_elements
        .into_iter()
        .try_fold(output_elements, usize::checked_add)
        .and_then(|elements| elements.checked_mul(accumulator_size))
        .ok_or_else(|| geometry_overflow(equation, "contraction-tree retained workspace"))
}

pub(super) fn contraction_tree_capacity_bytes<T: EinsumElement>(
    equation: &str,
    final_value: &DenseTreeValue<T::Acc>,
    values: &[Option<TreeValue<T>>],
    slots: &[Option<Vec<T::Acc>>],
) -> Result<usize> {
    let mut elements = final_value.data.capacity();
    for value in values.iter().flatten() {
        if let TreeValue::Dense(value) = value {
            elements = elements.checked_add(value.data.capacity()).ok_or_else(|| {
                geometry_overflow(equation, "contraction-tree live value capacity")
            })?;
        }
    }
    for slot in slots.iter().flatten() {
        elements = elements.checked_add(slot.capacity()).ok_or_else(|| {
            geometry_overflow(equation, "contraction-tree retained slot capacity")
        })?;
    }
    elements
        .checked_mul(std::mem::size_of::<T::Acc>())
        .ok_or_else(|| geometry_overflow(equation, "contraction-tree accumulator capacity"))
}

pub(super) fn take_tree_output_buffer<A: Default>(
    equation: &str,
    output: EinsumValueId,
    output_axes: &[EinsumAxis],
    final_output: EinsumValueId,
    temporary_plans: &[Option<(usize, usize)>],
    slots: &mut [Option<Vec<A>>],
    plan: &EinsumShapePlan,
) -> Result<Vec<A>> {
    let shape = axes_shape(plan, output_axes)?;
    let len = checked_numel("contraction-tree temporary", &shape)?;
    let mut buffer = if output == final_output {
        Vec::new()
    } else {
        let (slot, _) = temporary_plans
            .get(output.index())
            .and_then(|entry| *entry)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{equation}` contraction candidate omitted storage for {output}"
                ))
            })?;
        slots
            .get_mut(slot)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{equation}` contraction candidate references missing slot {slot}"
                ))
            })?
            .take()
            .unwrap_or_default()
    };
    resize_scratch(&mut buffer, len)?;
    Ok(buffer)
}

pub(super) fn prepare_tree_accessor<T: EinsumElement>(
    equation: &str,
    value: &TreeValue<T>,
    iteration_axes: &[EinsumAxis],
    iteration_shape: &[usize],
) -> Result<TreeAccessor<T>> {
    let (source, axes, shape, source_strides): (
        TreeReadSource<T>,
        &[EinsumAxis],
        &[usize],
        Vec<i128>,
    ) = match value {
        TreeValue::Leaf(value) => (
            TreeReadSource::Leaf(value.origin),
            &value.axes,
            &value.shape,
            value.strides.clone(),
        ),
        TreeValue::Dense(value) => (
            TreeReadSource::Accumulator(ReadPtr(value.data.as_ptr())),
            &value.axes,
            &value.shape,
            compute_contiguous_strides(&value.shape)?
                .into_iter()
                .map(i128::from)
                .collect(),
        ),
    };
    if axes.len() != shape.len() || axes.len() != source_strides.len() {
        return Err(EpError::KernelFailed(format!(
            "Einsum `{equation}` contraction value has inconsistent axis/shape/stride ranks"
        )));
    }
    let mut iteration_strides = vec![0i128; iteration_axes.len()];
    for (source_axis, axis) in axes.iter().enumerate() {
        let iteration_axis = iteration_axes
            .iter()
            .position(|candidate| candidate == axis)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{equation}` contraction step omitted live {axis}"
                ))
            })?;
        iteration_strides[iteration_axis] =
            if shape[source_axis] == 1 && iteration_shape[iteration_axis] != 1 {
                0
            } else {
                source_strides[source_axis]
            };
    }
    validate_offset_range(
        equation,
        "contraction-tree value",
        iteration_shape,
        &iteration_strides,
    )?;
    Ok(TreeAccessor {
        source,
        iteration_strides,
    })
}

pub(super) fn execute_tree_unary<T: EinsumElement>(
    shape_plan: &EinsumShapePlan,
    unary: &EinsumUnaryReductionPlan,
    input: &TreeValue<T>,
    output: &mut [T::Acc],
) -> Result<()> {
    let mut iteration_axes = unary.output_axes().to_vec();
    iteration_axes.extend_from_slice(unary.reduction_axes());
    let iteration_shape = axes_shape(shape_plan, &iteration_axes)?;
    let output_rank = unary.output_axes().len();
    let accessor = prepare_tree_accessor(
        shape_plan.equation(),
        input,
        &iteration_axes,
        &iteration_shape,
    )?;
    evaluate_tree_product::<T>(
        output,
        &iteration_shape[..output_rank],
        &iteration_shape[output_rank..],
        &[accessor],
    )
}

pub(super) fn execute_tree_binary<T: EinsumElement>(
    shape_plan: &EinsumShapePlan,
    binary: &EinsumBinaryContractionPlan,
    left: &TreeValue<T>,
    right: &TreeValue<T>,
    output: &mut [T::Acc],
) -> Result<()> {
    let mut iteration_axes = binary.canonical_output_axes().to_vec();
    iteration_axes.extend_from_slice(binary.contract_axes());
    let iteration_shape = axes_shape(shape_plan, &iteration_axes)?;
    let output_rank = binary.canonical_output_axes().len();
    let left = prepare_tree_accessor(
        shape_plan.equation(),
        left,
        &iteration_axes,
        &iteration_shape,
    )?;
    let right = prepare_tree_accessor(
        shape_plan.equation(),
        right,
        &iteration_axes,
        &iteration_shape,
    )?;
    evaluate_tree_product::<T>(
        output,
        &iteration_shape[..output_rank],
        &iteration_shape[output_rank..],
        &[left, right],
    )
}

pub(super) fn evaluate_tree_product<T: EinsumElement>(
    output: &mut [T::Acc],
    output_shape: &[usize],
    reduction_shape: &[usize],
    inputs: &[TreeAccessor<T>],
) -> Result<()> {
    let output_len = checked_numel("contraction-tree output", output_shape)?;
    if output.len() != output_len {
        return Err(EpError::KernelFailed(format!(
            "Einsum contraction-tree output buffer has {} elements, expected {output_len}",
            output.len()
        )));
    }
    if output_len == 0 {
        return Ok(());
    }
    let reduction_len = checked_numel("contraction-tree reduction", reduction_shape)?;
    let iteration_rank = output_shape.len() + reduction_shape.len();
    let work = (output_len as u128)
        .checked_mul(reduction_len.max(1) as u128)
        .and_then(|value| value.checked_mul(inputs.len() as u128))
        .ok_or_else(|| EpError::KernelFailed("Einsum contraction-tree work overflowed".into()))?;
    let tile = generic_output_tile(reduction_len, inputs.len(), output_len);
    let evaluate = |first_tile: usize, destination: &mut [T::Acc]| {
        let first_output = first_tile * tile;
        let mut coordinates = vec![0usize; iteration_rank];
        for (local, value) in destination.iter_mut().enumerate() {
            decode_row_major(
                first_output + local,
                output_shape,
                &mut coordinates[..output_shape.len()],
            );
            let mut sum = T::Acc::default();
            for reduction_linear in 0..reduction_len {
                decode_row_major(
                    reduction_linear,
                    reduction_shape,
                    &mut coordinates[output_shape.len()..],
                );
                let mut product = T::one();
                for input in inputs {
                    product = product.c_mul(input.read(&coordinates));
                }
                sum = if reduction_linear == 0 {
                    product
                } else {
                    sum.c_add(product)
                };
            }
            *value = sum;
        }
    };
    const PARALLEL_TREE_WORK_ITEMS: u128 = 128 * 1024;
    if output_len > 1 && work >= PARALLEL_TREE_WORK_ITEMS {
        crate::task_runtime::chunk_runs_mut(output, tile, 1, evaluate);
    } else {
        evaluate(0, output);
    }
    Ok(())
}

pub(super) fn write_tree_output<T: EinsumElement>(
    equation: &str,
    plan: &EinsumShapePlan,
    final_value: &DenseTreeValue<T::Acc>,
    permutation: &[usize],
    output: &mut TensorMut,
) -> Result<()> {
    let requested_shape = axes_shape(plan, plan.output_axes())?;
    let requested_len = checked_numel("contraction-tree requested output", &requested_shape)?;
    if final_value.data.len() != requested_len {
        return Err(EpError::KernelFailed(format!(
            "Einsum `{equation}` contraction final element count mismatch: canonical={}, \
             output={requested_len}",
            final_value.data.len()
        )));
    }
    if final_value.axes == plan.output_axes()
        && (permutation.is_empty() || permutation.iter().copied().eq(0..permutation.len()))
    {
        return T::write_accumulators(output, &final_value.data);
    }
    if permutation.len() != requested_shape.len() || permutation.len() != final_value.shape.len() {
        return Err(EpError::KernelFailed(format!(
            "Einsum `{equation}` contraction final permutation rank {} does not match requested \
             rank {} and canonical rank {}",
            permutation.len(),
            requested_shape.len(),
            final_value.shape.len()
        )));
    }
    output.validate()?;
    if output.dtype != T::DTYPE {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Einsum `{equation}` expected {:?} output, got {:?}",
                T::DTYPE,
                output.dtype
            ),
        });
    }
    if output.shape != requested_shape {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Einsum `{equation}` expected output shape {requested_shape:?}, got {:?}",
                output.shape
            ),
        });
    }
    if requested_len == 0 {
        return Ok(());
    }
    let canonical_strides = compute_contiguous_strides(&final_value.shape)?;
    let mut requested_index = vec![0usize; requested_shape.len()];
    let output_origin = output.data_ptr_mut::<T>();
    for linear in 0..requested_len {
        decode_row_major(linear, &requested_shape, &mut requested_index);
        let mut canonical_offset = 0usize;
        for (requested_axis, &canonical_axis) in permutation.iter().enumerate() {
            let stride = usize::try_from(canonical_strides[canonical_axis]).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Einsum `{equation}` contraction final stride is negative"
                ))
            })?;
            canonical_offset = canonical_offset
                .checked_add(
                    requested_index[requested_axis]
                        .checked_mul(stride)
                        .ok_or_else(|| {
                            geometry_overflow(equation, "contraction final output offset")
                        })?,
                )
                .ok_or_else(|| geometry_overflow(equation, "contraction final output offset"))?;
        }
        let value = *final_value.data.get(canonical_offset).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Einsum `{equation}` contraction final offset {canonical_offset} exceeds {} \
                 canonical element(s)",
                final_value.data.len()
            ))
        })?;
        let output_offset = elem_offset(output.strides, &requested_index);
        // SAFETY: `output` is validated, `requested_index` is in shape, and the
        // row-major walk visits each logical output once. The final accumulator
        // is an independent allocation, so no source element aliases output.
        unsafe {
            output_origin
                .offset(output_offset)
                .write_unaligned(T::from_acc(value));
        }
    }
    Ok(())
}

pub(super) fn validate_offset_range(
    equation: &str,
    target: &str,
    shape: &[usize],
    strides: &[i128],
) -> Result<()> {
    let (mut minimum, mut maximum) = (0i128, 0i128);
    for (&extent, &stride) in shape.iter().zip(strides) {
        let span = i128::try_from(extent.saturating_sub(1))
            .ok()
            .and_then(|extent| extent.checked_mul(stride))
            .ok_or_else(|| geometry_overflow(equation, target))?;
        if span < 0 {
            minimum = minimum
                .checked_add(span)
                .ok_or_else(|| geometry_overflow(equation, target))?;
        } else {
            maximum = maximum
                .checked_add(span)
                .ok_or_else(|| geometry_overflow(equation, target))?;
        }
    }
    if minimum < isize::MIN as i128 || maximum > isize::MAX as i128 {
        return Err(geometry_overflow(equation, target));
    }
    Ok(())
}

pub(super) fn prepare_generic_inputs<T: EinsumElement>(
    equation: &str,
    inputs: &[TensorView],
    generic: &EinsumGenericNativePlan,
    iteration_shape: &[usize],
) -> Result<Vec<PreparedGenericInput<T>>> {
    let programs = generic.index_program().operands();
    if programs.len() != inputs.len() {
        return Err(EpError::KernelFailed(format!(
            "Einsum `{equation}` GenericNative program has {} operand map(s), but execution \
             supplied {} input(s)",
            programs.len(),
            inputs.len()
        )));
    }
    programs
        .iter()
        .map(|program| {
            let input = inputs.get(program.input()).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{equation}` GenericNative program references missing input #{}",
                    program.input()
                ))
            })?;
            if input.dtype != T::DTYPE {
                return Err(EpError::KernelFailed(format!(
                    "Einsum `{equation}` GenericNative typed dispatch expected {:?}, but input #{} \
                     has {:?}",
                    T::DTYPE,
                    program.input(),
                    input.dtype
                )));
            }
            let mappings = program.physical_axis_to_iteration_axis();
            let broadcasts = program.physical_axis_broadcasts_when_one();
            if mappings.len() != input.shape.len() || broadcasts.len() != input.shape.len() {
                return Err(EpError::KernelFailed(format!(
                    "Einsum `{equation}` GenericNative map for input #{} has {} axis entries and \
                     {} broadcast entries for runtime rank {}",
                    program.input(),
                    mappings.len(),
                    broadcasts.len(),
                    input.shape.len()
                )));
            }
            let mut iteration_strides = vec![0i128; iteration_shape.len()];
            for physical_axis in 0..input.shape.len() {
                let iteration_axis = mappings[physical_axis];
                let iteration_extent = *iteration_shape.get(iteration_axis).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "Einsum `{equation}` input #{} physical axis {physical_axis} maps to \
                         missing iteration axis {iteration_axis}",
                        program.input()
                    ))
                })?;
                let stride = if broadcasts[physical_axis]
                    && input.shape[physical_axis] == 1
                    && iteration_extent != 1
                {
                    0
                } else {
                    i128::from(input.strides[physical_axis])
                };
                iteration_strides[iteration_axis] = iteration_strides[iteration_axis]
                    .checked_add(stride)
                    .ok_or_else(|| geometry_overflow(equation, "GenericNative diagonal stride"))?;
            }
            validate_iteration_address_range(equation, input, iteration_shape, &iteration_strides)?;
            Ok(PreparedGenericInput {
                origin: ReadPtr(input.data_ptr::<T>()),
                iteration_strides,
            })
        })
        .collect()
}
