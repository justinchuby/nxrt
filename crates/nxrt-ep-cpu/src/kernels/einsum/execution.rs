use super::*;

impl EinsumKernel {
    pub(super) fn new(
        plan: EinsumShapePlan,
        matmul: MatMulKernel,
        mode: EinsumExecutionMode,
        input_shapes: &[&[usize]],
        flops: Option<u64>,
        backend: crate::backend::CpuBackend,
    ) -> Result<Self> {
        let output_shape = plan
            .resolve_concrete_output_shape(input_shapes)
            .map_err(|error| {
                EpError::KernelFailed(format!("Einsum workspace output planning failed: {error}"))
            })?;
        let output_len = checked_numel("compiled output", &output_shape)?;
        let tree_choices = std::array::from_fn(|width| {
            if mode == EinsumExecutionMode::Optimized
                && let EinsumPlanningClassification::ContractionTree(tree) =
                    plan.planning_classification()
            {
                select_tree_choice(&plan, tree, input_shapes, &output_shape, 1 << width)
                    .map_err(|error| error.to_string())
            } else {
                Ok(None)
            }
        });
        Ok(Self {
            backend,
            plan,
            matmul,
            mode,
            output_len,
            tree_choices,
            flops,
            last_workspace_bytes: AtomicUsize::new(0),
            #[cfg(test)]
            last_route: std::sync::atomic::AtomicU8::new(0),
        })
    }

    pub(super) fn validate_workspace_metadata(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<DataType> {
        let dtype = inputs.first().map(|input| input.dtype).ok_or_else(|| EpError::KernelFailed("Einsum workspace needs at least one present numeric input; provide the compiled operand metadata".into()))?;
        if inputs.len() != self.plan.operands().len()
            || !self.plan.schema().supports_native_dtype(dtype)
        {
            return Err(EpError::KernelFailed(format!(
                "Einsum `{}` workspace received {} operands with dtype {dtype:?}; supply {} homogeneous operands supported by {}",
                self.plan.equation(),
                inputs.len(),
                self.plan.operands().len(),
                self.plan.schema()
            )));
        }
        for (index, (input, operand)) in inputs.iter().zip(self.plan.operands()).enumerate() {
            if !input.present || input.dtype != dtype || input.shape.len() != operand.shape().len() || input.shape.iter().zip(operand.shape()).any(|(actual, planned)| !matches!(planned, EinsumDimension::Static(expected) if expected == actual)) {
                return Err(EpError::KernelFailed(format!("Einsum `{}` workspace input {index} has present={}, dtype={:?}, shape={:?}; provide the compiled homogeneous {dtype:?} operand shape {:?}", self.plan.equation(), input.present, input.dtype, input.shape, operand.shape())));
            }
        }
        Ok(dtype)
    }

    pub(super) fn tree_choice(&self, dtype: DataType) -> Result<Option<TreeChoice>> {
        let width = accumulator_element_size(dtype);
        if !width.is_power_of_two() || width > 8 {
            return Err(EpError::KernelFailed(format!(
                "Einsum `{}` cannot select a contraction tree for accumulator width {width}; use a supported numeric dtype",
                self.plan.equation()
            )));
        }
        self.tree_choices[width.trailing_zeros() as usize]
            .as_ref()
            .copied()
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "Einsum `{}` compiled tree selection failed for {dtype:?}: {error}",
                    self.plan.equation()
                ))
            })
    }

    pub(super) fn execute_with_route(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<EinsumRoute> {
        self.last_workspace_bytes.store(0, Ordering::Relaxed);
        self.validate_execution(inputs, outputs)?;
        if self.mode == EinsumExecutionMode::GenericNative {
            let _probe = ConcurrencyProbeGuard::enter(CONCURRENCY_GENERIC);
            self.execute_generic_native(inputs, outputs, workspace)?;
            return Ok(self.finish_route(EinsumRoute::GenericNative));
        }
        if self.mode == EinsumExecutionMode::Oracle {
            let _probe = ConcurrencyProbeGuard::enter(CONCURRENCY_GENERIC);
            if matches!(inputs[0].dtype, DataType::Float32 | DataType::Float16) {
                self.execute_oracle(inputs, outputs, workspace)?;
            } else {
                self.execute_generic_native(inputs, outputs, workspace)?;
            }
            return Ok(self.finish_route(EinsumRoute::Oracle));
        }

        match self.plan.planning_classification() {
            EinsumPlanningClassification::ViewOnlyPermutation(permutation)
            | EinsumPlanningClassification::DiagonalView(permutation) => {
                let _probe = ConcurrencyProbeGuard::enter(CONCURRENCY_VIEW);
                self.execute_view_copy(inputs, outputs, permutation)?;
                Ok(self.finish_route(EinsumRoute::ViewCopy))
            }
            EinsumPlanningClassification::ReductionOrElementwise(_) => {
                let _probe = ConcurrencyProbeGuard::enter(CONCURRENCY_REDUCTION);
                self.execute_generic_native(inputs, outputs, workspace)?;
                Ok(self.finish_route(EinsumRoute::Reduction))
            }
            EinsumPlanningClassification::Gemm(gemm)
                if matches!(
                    inputs[0].dtype,
                    DataType::Float16 | DataType::BFloat16 | DataType::Float32
                ) =>
            {
                let route = self.execute_gemm(inputs, outputs, workspace, gemm)?;
                Ok(self.finish_route(route))
            }
            EinsumPlanningClassification::Gemm(gemm) => {
                let _probe = ConcurrencyProbeGuard::enter(CONCURRENCY_GENERIC);
                crate::dispatch_arith!(inputs[0].dtype, "Einsum", T => {
                    self.execute_scalar_gemm_typed::<T>(inputs, outputs, gemm)
                })?;
                Ok(self.finish_route(EinsumRoute::MatMulScalar))
            }
            EinsumPlanningClassification::ContractionTree(tree) => {
                let _probe = ConcurrencyProbeGuard::enter(CONCURRENCY_GENERIC);
                let route =
                    self.execute_contraction_tree_or_generic(inputs, outputs, workspace, tree)?;
                Ok(self.finish_route(route))
            }
            _ => {
                let _probe = ConcurrencyProbeGuard::enter(CONCURRENCY_GENERIC);
                self.execute_generic_native(inputs, outputs, workspace)?;
                Ok(self.finish_route(EinsumRoute::GenericNative))
            }
        }
    }

    pub(super) fn finish_route(&self, route: EinsumRoute) -> EinsumRoute {
        EINSUM_ROUTE_COUNTS[route.telemetry_index()].fetch_add(1, Ordering::Relaxed);
        self.record_route(route);
        route
    }

    pub(super) fn validate_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
    ) -> Result<()> {
        check_arity(
            "Einsum",
            inputs,
            outputs,
            self.plan.operands().len(),
            self.plan.operands().len(),
            1,
        )?;
        for (index, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "Einsum `{}` input #{index} is on {:?}; the native CPU kernel requires \
                     host-accessible inputs. HOW: place or copy the tensor to CPU before this node.",
                    self.plan.equation(),
                    input.device
                )));
            }
            if !self.plan.schema().supports_native_dtype(input.dtype) {
                return Err(EpError::KernelFailed(format!(
                    "Einsum `{}` input #{index} has dtype {:?}, which the native runtime cannot \
                     execute under {}. HOW: use a homogeneous numeric dtype supported by the \
                     native Einsum kernel.",
                    self.plan.equation(),
                    input.dtype,
                    self.plan.schema()
                )));
            }
            if input.dtype != inputs[0].dtype {
                return Err(EpError::KernelFailed(format!(
                    "Einsum `{}` input #{index} has dtype {:?}, but input #0 has {:?}; ONNX \
                     Einsum operands must share one dtype",
                    self.plan.equation(),
                    input.dtype,
                    inputs[0].dtype
                )));
            }
        }
        outputs[0].validate()?;
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Einsum `{}` output is on {:?}; the native CPU kernel requires a host-accessible \
                 output",
                self.plan.equation(),
                outputs[0].device
            )));
        }
        if outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "Einsum `{}` output dtype {:?} must match input dtype {:?}",
                self.plan.equation(),
                outputs[0].dtype,
                inputs[0].dtype
            )));
        }
        let shapes: Vec<_> = inputs.iter().map(|input| input.shape).collect();
        let expected = self
            .plan
            .resolve_concrete_output_shape(&shapes)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "Einsum `{}` runtime shape validation failed: {error}",
                    self.plan.equation()
                ))
            })?;
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "Einsum `{}` output shape {:?} does not match canonical resolved shape \
                 {expected:?}",
                self.plan.equation(),
                outputs[0].shape
            )));
        }
        Ok(())
    }

    pub(super) fn execute_view_copy(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        permutation: &EinsumPermutationPlan,
    ) -> Result<()> {
        let input = &inputs[permutation.input()];
        let layout = permutation_layout(
            input,
            &self.plan.operands()[permutation.input()],
            permutation,
        )?;
        let view = TensorView::new(
            input.data,
            input.dtype,
            &layout.shape,
            &layout.strides,
            input.device,
        )
        .with_byte_offset(input.byte_offset);
        let dense = to_dense_bytes(&view)?;
        self.last_workspace_bytes
            .store(dense.len(), Ordering::Relaxed);
        write_dense_bytes(&mut outputs[0], &dense)
    }

    pub(super) fn execute_oracle(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let mut iteration_axes = self.plan.output_axes().to_vec();
        iteration_axes.extend_from_slice(self.plan.reduction_axes());
        let output_rank = self.plan.output_axes().len();
        let mappings: Vec<Vec<usize>> = self
            .plan
            .operands()
            .iter()
            .map(|operand| {
                operand
                    .unique_axes()
                    .iter()
                    .map(|operand_axis| {
                        iteration_axes
                            .iter()
                            .position(|axis| axis == &operand_axis.axis())
                            .expect("validated supported plan maps every operand axis")
                    })
                    .collect()
            })
            .collect();
        self.execute_generic(
            inputs,
            outputs,
            workspace,
            &iteration_axes,
            output_rank,
            &mappings,
            true,
        )
    }

    pub(super) fn execute_generic_native(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        crate::dispatch_arith!(inputs[0].dtype, "Einsum", T => {
            self.execute_generic_native_typed::<T>(
                inputs,
                outputs,
                workspace,
                self.plan.generic_native(),
            )
        })
    }

    pub(super) fn execute_generic_native_typed<T: EinsumElement>(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        generic: &EinsumGenericNativePlan,
    ) -> Result<()> {
        let program = generic.index_program();
        let iteration_shape = axes_shape(&self.plan, program.iteration_axes())?;
        let output_rank = program.output_rank();
        let output_shape = iteration_shape.get(..output_rank).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Einsum `{}` GenericNative output rank {output_rank} exceeds iteration rank {}",
                self.plan.equation(),
                iteration_shape.len()
            ))
        })?;
        let reduction_shape = &iteration_shape[output_rank..];
        let output_len = checked_numel("GenericNative output", output_shape)?;
        let reduction_len = checked_numel("GenericNative reduction", reduction_shape)?;
        if output_len == 0 {
            return Ok(());
        }
        let prepared =
            prepare_generic_inputs::<T>(self.plan.equation(), inputs, generic, &iteration_shape)?;
        let work = (output_len as u128)
            .checked_mul(reduction_len.max(1) as u128)
            .and_then(|value| value.checked_mul(prepared.len() as u128))
            .ok_or_else(|| {
                geometry_overflow(self.plan.equation(), "GenericNative work accounting")
            })?;
        let tile = generic_output_tile(reduction_len, prepared.len(), output_len);

        // SAFETY: CPU dispatch lends exclusive live workspace for this call;
        // the closure writes every element before exposing initialized values.
        unsafe {
            with_accumulator::<<T as NumericElem>::Acc, _>(workspace, output_len, |accumulators| {
                let evaluate =
                    |first_tile: usize, output: &mut [MaybeUninit<<T as NumericElem>::Acc>]| {
                        let first_output = first_tile * tile;
                        let mut coordinates = vec![0usize; iteration_shape.len()];
                        for (local, destination) in output.iter_mut().enumerate() {
                            let output_linear = first_output + local;
                            decode_row_major(
                                output_linear,
                                output_shape,
                                &mut coordinates[..output_rank],
                            );
                            let mut sum = <T as NumericElem>::Acc::default();
                            for reduction_linear in 0..reduction_len {
                                decode_row_major(
                                    reduction_linear,
                                    reduction_shape,
                                    &mut coordinates[output_rank..],
                                );
                                let mut product = T::one();
                                for input in &prepared {
                                    product = product.c_mul(input.read(&coordinates));
                                }
                                sum = if reduction_linear == 0 {
                                    product
                                } else {
                                    sum.c_add(product)
                                };
                            }
                            destination.write(sum);
                        }
                    };

                const PARALLEL_GENERIC_WORK_ITEMS: u128 = 128 * 1024;
                let is_float = matches!(
                    T::DTYPE,
                    DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
                );
                if output_len > 1
                    && work >= PARALLEL_GENERIC_WORK_ITEMS
                    && (!is_float || crate::task_runtime::caller_has_standard_fp_mode())
                {
                    crate::task_runtime::chunk_runs_mut(
                        accumulators,
                        tile,
                        1,
                        |start_tile, run| {
                            let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                            evaluate(start_tile, run);
                        },
                    );
                } else {
                    evaluate(0, accumulators);
                }
                self.last_workspace_bytes.store(
                    output_len.saturating_mul(std::mem::size_of::<T::Acc>()),
                    Ordering::Relaxed,
                );
                // Every output position above writes a final sum, including zero reduction.
                T::write_accumulators(&mut outputs[0], initialized(accumulators))
            })
        }
    }

    pub(super) fn execute_contraction_tree_or_generic(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        tree: &EinsumContractionTreePlan,
    ) -> Result<EinsumRoute> {
        let Some(choice) = self.tree_choice(inputs[0].dtype)? else {
            self.execute_generic_native(inputs, outputs, workspace)?;
            return Ok(EinsumRoute::GenericNative);
        };
        let candidate = tree.candidates()[choice.candidate]
            .supported()
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{}` compiled tree choice {} is unsupported; rebuild the kernel",
                    self.plan.equation(),
                    choice.candidate
                ))
            })?;
        let actual_workspace_bytes = crate::dispatch_arith!(inputs[0].dtype, "Einsum", T => {
            self.execute_contraction_tree_typed::<T>(
                inputs,
                outputs,
                candidate,
                choice.bytes,
                EINSUM_TREE_WORKSPACE_LIMIT,
            )
        })?;
        self.last_workspace_bytes
            .store(actual_workspace_bytes, Ordering::Relaxed);
        Ok(match tree.quality() {
            EinsumPlannerQuality::ExactSubsetDp => EinsumRoute::OptimizedDp,
            EinsumPlannerQuality::DeterministicGreedy => EinsumRoute::OptimizedHeuristic,
            EinsumPlannerQuality::GenericNativeFallback => unreachable!("handled above"),
        })
    }

    pub(super) fn execute_scalar_gemm_typed<T: EinsumElement>(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        gemm: &EinsumContractionPlan,
    ) -> Result<()> {
        let left = TreeValue::Leaf(prepare_tree_leaf::<T>(
            self.plan.equation(),
            &inputs[0],
            &self.plan.operands()[0],
        )?);
        let right = TreeValue::Leaf(prepare_tree_leaf::<T>(
            self.plan.equation(),
            &inputs[1],
            &self.plan.operands()[1],
        )?);
        let mut canonical_axes = Vec::new();
        canonical_axes.extend_from_slice(gemm.batch_axes());
        canonical_axes.extend_from_slice(gemm.left_free_axes());
        canonical_axes.extend_from_slice(gemm.right_free_axes());
        let mut iteration_axes = canonical_axes.clone();
        iteration_axes.extend_from_slice(gemm.contract_axes());
        let iteration_shape = axes_shape(&self.plan, &iteration_axes)?;
        let output_rank = canonical_axes.len();
        let canonical_shape = iteration_shape[..output_rank].to_vec();
        let canonical_len = checked_numel("scalar GEMM output", &canonical_shape)?;
        let mut canonical = Vec::new();
        resize_scratch(&mut canonical, canonical_len)?;
        let left = prepare_tree_accessor(
            self.plan.equation(),
            &left,
            &iteration_axes,
            &iteration_shape,
        )?;
        let right = prepare_tree_accessor(
            self.plan.equation(),
            &right,
            &iteration_axes,
            &iteration_shape,
        )?;
        evaluate_tree_product::<T>(
            &mut canonical,
            &iteration_shape[..output_rank],
            &iteration_shape[output_rank..],
            &[left, right],
        )?;
        let final_value = DenseTreeValue {
            axes: canonical_axes,
            shape: canonical_shape,
            data: canonical,
        };
        let workspace_bytes = final_value
            .data
            .capacity()
            .checked_mul(std::mem::size_of::<T::Acc>())
            .ok_or_else(|| geometry_overflow(self.plan.equation(), "scalar GEMM workspace"))?;
        self.last_workspace_bytes
            .store(workspace_bytes, Ordering::Relaxed);
        write_tree_output::<T>(
            self.plan.equation(),
            &self.plan,
            &final_value,
            gemm.output_permutation(),
            &mut outputs[0],
        )
    }

    pub(super) fn execute_contraction_tree_typed<T: EinsumElement>(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        candidate: &EinsumSupportedContractionTreeCandidate,
        admitted_workspace_bytes: usize,
        workspace_limit: usize,
    ) -> Result<usize> {
        let max_value = candidate
            .steps()
            .iter()
            .map(EinsumContractionTreeStep::output)
            .map(EinsumValueId::index)
            .chain(std::iter::once(candidate.final_output().index()))
            .max()
            .unwrap_or(inputs.len().saturating_sub(1));
        let mut values: Vec<Option<TreeValue<T>>> = (0..=max_value).map(|_| None).collect();
        for (input_index, input) in inputs.iter().enumerate() {
            let operand = self.plan.operands().get(input_index).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{}` contraction tree references missing input #{input_index}",
                    self.plan.equation()
                ))
            })?;
            values[input_index] = Some(TreeValue::Leaf(prepare_tree_leaf::<T>(
                self.plan.equation(),
                input,
                operand,
            )?));
        }

        let mut temporary_slots: Vec<Option<Vec<T::Acc>>> =
            (0..candidate.cost().slot_count()).map(|_| None).collect();
        let mut temporary_plans = vec![None; values.len()];
        for temporary in candidate.temporaries() {
            let value = temporary.value().index();
            if value >= temporary_plans.len() || temporary.slot() >= temporary_slots.len() {
                return Err(EpError::KernelFailed(format!(
                    "Einsum `{}` contraction candidate has an invalid temporary schedule for {}",
                    self.plan.equation(),
                    temporary.value()
                )));
            }
            temporary_plans[value] = Some((temporary.slot(), temporary.last_use_step()));
        }

        for (step_index, step) in candidate.steps().iter().enumerate() {
            let (output_id, output_axes, input_ids, mut buffer) = match step {
                EinsumContractionTreeStep::UnaryReduction(unary) => {
                    let output_id = unary.output();
                    let buffer = take_tree_output_buffer(
                        self.plan.equation(),
                        output_id,
                        unary.output_axes(),
                        candidate.final_output(),
                        &temporary_plans,
                        &mut temporary_slots,
                        &self.plan,
                    )?;
                    (output_id, unary.output_axes(), vec![unary.input()], buffer)
                }
                EinsumContractionTreeStep::BinaryContraction(binary) => {
                    let output_id = binary.output();
                    let buffer = take_tree_output_buffer(
                        self.plan.equation(),
                        output_id,
                        binary.canonical_output_axes(),
                        candidate.final_output(),
                        &temporary_plans,
                        &mut temporary_slots,
                        &self.plan,
                    )?;
                    (
                        output_id,
                        binary.canonical_output_axes(),
                        vec![binary.left(), binary.right()],
                        buffer,
                    )
                }
                _ => {
                    return Err(EpError::KernelFailed(format!(
                        "Einsum `{}` contraction candidate contains a newer unsupported step",
                        self.plan.equation()
                    )));
                }
            };
            if values.get(output_id.index()).is_some_and(Option::is_some) {
                return Err(EpError::KernelFailed(format!(
                    "Einsum `{}` contraction candidate produces {} more than once",
                    self.plan.equation(),
                    output_id
                )));
            }

            match step {
                EinsumContractionTreeStep::UnaryReduction(unary) => {
                    execute_tree_unary(
                        &self.plan,
                        unary,
                        value_at(self.plan.equation(), &values, unary.input())?,
                        &mut buffer,
                    )?;
                }
                EinsumContractionTreeStep::BinaryContraction(binary) => {
                    let left = value_at(self.plan.equation(), &values, binary.left())?;
                    let right = value_at(self.plan.equation(), &values, binary.right())?;
                    execute_tree_binary(&self.plan, binary, left, right, &mut buffer)?;
                }
                _ => {
                    return Err(EpError::KernelFailed(format!(
                        "Einsum `{}` contraction candidate contains a newer unsupported step",
                        self.plan.equation()
                    )));
                }
            }
            let shape = axes_shape(&self.plan, output_axes)?;
            values[output_id.index()] = Some(TreeValue::Dense(DenseTreeValue {
                axes: output_axes.to_vec(),
                shape,
                data: buffer,
            }));

            for input_id in input_ids {
                let index = input_id.index();
                if temporary_plans
                    .get(index)
                    .and_then(|plan| *plan)
                    .is_some_and(|(_, last_use)| last_use == step_index)
                    && let Some(TreeValue::Dense(value)) = values[index].take()
                {
                    let slot = temporary_plans[index]
                        .expect("temporary plan was checked above")
                        .0;
                    if temporary_slots[slot].is_some() {
                        return Err(EpError::KernelFailed(format!(
                            "Einsum `{}` contraction temporary slot {slot} was released twice at \
                             step {step_index}",
                            self.plan.equation()
                        )));
                    }
                    temporary_slots[slot] = Some(value.data);
                }
            }
        }

        let final_value = values
            .get_mut(candidate.final_output().index())
            .and_then(Option::take)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{}` contraction candidate did not produce final value {}",
                    self.plan.equation(),
                    candidate.final_output()
                ))
            })?;
        let TreeValue::Dense(final_value) = final_value else {
            return Err(EpError::KernelFailed(format!(
                "Einsum `{}` contraction candidate ended at an input leaf",
                self.plan.equation()
            )));
        };
        let actual_workspace_bytes = contraction_tree_capacity_bytes(
            self.plan.equation(),
            &final_value,
            &values,
            &temporary_slots,
        )?;
        if actual_workspace_bytes > admitted_workspace_bytes
            || actual_workspace_bytes > workspace_limit
        {
            return Err(EpError::KernelFailed(format!(
                "Einsum `{}` contraction-tree accumulator workspace retained \
                 {actual_workspace_bytes} bytes after admitting {admitted_workspace_bytes} bytes \
                 against the {workspace_limit}-byte limit. HOW: use the GenericNative route or \
                 reduce the output/intermediate extents.",
                self.plan.equation()
            )));
        }
        drop(values);
        drop(temporary_slots);
        write_tree_output::<T>(
            self.plan.equation(),
            &self.plan,
            &final_value,
            candidate.final_output_permutation(),
            &mut outputs[0],
        )?;
        Ok(actual_workspace_bytes)
    }

    pub(super) fn execute_generic(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        iteration_axes: &[EinsumAxis],
        output_rank: usize,
        mappings: &[Vec<usize>],
        high_precision: bool,
    ) -> Result<()> {
        let iteration_shape = axes_shape(&self.plan, iteration_axes)?;
        let output_shape = &iteration_shape[..output_rank];
        let reduction_shape = &iteration_shape[output_rank..];
        let output_len = checked_numel("output", output_shape)?;
        let reduction_len = checked_numel("reduction", reduction_shape)?;

        let layouts: Vec<_> = inputs
            .iter()
            .zip(self.plan.operands())
            .map(|(input, operand)| unique_operand_layout(input, operand))
            .collect::<Result<_>>()?;
        let views: Vec<_> = inputs
            .iter()
            .zip(&layouts)
            .map(|(input, layout)| {
                TensorView::new(
                    input.data,
                    input.dtype,
                    &layout.shape,
                    &layout.strides,
                    input.device,
                )
                .with_byte_offset(input.byte_offset)
            })
            .collect();
        let dense: Vec<Cow<'_, [f32]>> = views
            .iter()
            .map(|view| to_dense_f32_widen("Einsum", view))
            .collect::<Result<_>>()?;
        let operand_iteration_strides: Vec<Vec<usize>> = layouts
            .iter()
            .zip(mappings)
            .map(|(layout, mapping)| {
                let dense_strides = compute_contiguous_strides(&layout.shape)?;
                let mut strides = vec![0usize; iteration_axes.len()];
                for (unique_axis, &iteration_axis) in mapping.iter().enumerate() {
                    let iter_extent = iteration_shape[iteration_axis];
                    strides[iteration_axis] = if layout.shape[unique_axis] == 1 && iter_extent != 1
                    {
                        0
                    } else {
                        usize::try_from(dense_strides[unique_axis]).map_err(|_| {
                            EpError::KernelFailed(format!(
                                "Einsum `{}` produced a negative dense stride for operand axis \
                                 {unique_axis}",
                                self.plan.equation()
                            ))
                        })?
                    };
                }
                Ok(strides)
            })
            .collect::<Result<_>>()?;

        // SAFETY: this call exclusively borrows live CPU workspace. Initialize
        // before forming readable f32, as the original oracle also did.
        unsafe {
            with_zeroed_accumulator::<f32, _>(workspace, output_len, |f32_output| {
                if output_len != 0 && reduction_len != 0 {
                    let mut output_index = vec![0usize; output_rank];
                    for (output_offset, output) in
                        f32_output.iter_mut().enumerate().take(output_len)
                    {
                        let mut reduction_index = vec![0usize; reduction_shape.len()];
                        let mut first = true;
                        let mut sum_f32 = 0.0f32;
                        let mut sum_f64 = 0.0f64;
                        while first || next_index(reduction_shape, &mut reduction_index) {
                            first = false;
                            let mut product_f32 = 1.0f32;
                            let mut product_f64 = 1.0f64;
                            for ((data, strides), _operand) in dense
                                .iter()
                                .zip(&operand_iteration_strides)
                                .zip(self.plan.operands())
                            {
                                let mut offset = 0usize;
                                for axis in 0..iteration_axes.len() {
                                    let index = if axis < output_rank {
                                        output_index[axis]
                                    } else {
                                        reduction_index[axis - output_rank]
                                    };
                                    offset = offset
                                        .checked_add(index.checked_mul(strides[axis]).ok_or_else(
                                            || {
                                                geometry_overflow(
                                                    self.plan.equation(),
                                                    "operand offset",
                                                )
                                            },
                                        )?)
                                        .ok_or_else(|| {
                                            geometry_overflow(
                                                self.plan.equation(),
                                                "operand offset",
                                            )
                                        })?;
                                }
                                let value = *data.get(offset).ok_or_else(|| {
                                    EpError::KernelFailed(format!(
                                        "Einsum `{}` canonical operand offset {offset} exceeded a \
                                     dense operand with {} element(s)",
                                        self.plan.equation(),
                                        data.len()
                                    ))
                                })?;
                                product_f32 *= value;
                                product_f64 *= f64::from(value);
                            }
                            if high_precision {
                                sum_f64 += product_f64;
                            } else {
                                sum_f32 += product_f32;
                            }
                            if reduction_shape.is_empty() {
                                break;
                            }
                        }
                        *output = if high_precision {
                            sum_f64 as f32
                        } else {
                            sum_f32
                        };
                        if output_offset + 1 < output_len {
                            let advanced = next_index(output_shape, &mut output_index);
                            debug_assert!(advanced);
                        }
                    }
                }
                write_dense_f32_narrow("Einsum", &mut outputs[0], f32_output)
            })
        }
    }

    // Keep live sizing and execution on exactly the same collapsed-view route.
    // The callback cannot retain descriptors borrowing these local shape/stride tables.
    pub(super) fn with_direct_gemm<R>(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        gemm: &EinsumContractionPlan,
        left_ordered: &Layout,
        right_ordered: &Layout,
        run: impl FnOnce(&[TensorView<'_>], &mut [TensorMut<'_>]) -> Result<R>,
    ) -> Result<Option<R>> {
        let left = collapse_operand_layout(
            left_ordered,
            gemm.batch_axes().len(),
            gemm.left_free_axes().len(),
            gemm.contract_axes().len(),
        );
        let right = collapse_operand_layout(
            right_ordered,
            gemm.batch_axes().len(),
            gemm.contract_axes().len(),
            gemm.right_free_axes().len(),
        );
        let output = collapsed_output_layout(&self.plan, gemm, &outputs[0]);

        let output_aliases_input = inputs
            .iter()
            .any(|input| views_may_overlap(input, &outputs[0]));
        if output_aliases_input {
            return Ok(None);
        }
        let (Some(left), Some(right), Some(output)) = (left, right, output) else {
            return Ok(None);
        };
        let left_view = TensorView::new(
            inputs[0].data,
            inputs[0].dtype,
            &left.shape,
            &left.strides,
            inputs[0].device,
        )
        .with_byte_offset(inputs[0].byte_offset)
        .with_backing(inputs[0].backing);
        let right_view = TensorView::new(
            inputs[1].data,
            inputs[1].dtype,
            &right.shape,
            &right.strides,
            inputs[1].device,
        )
        .with_byte_offset(inputs[1].byte_offset)
        .with_backing(inputs[1].backing);
        let output_view = TensorMut::new(
            outputs[0].data,
            outputs[0].dtype,
            &output.shape,
            &output.strides,
            outputs[0].device,
        )
        .with_byte_offset(outputs[0].byte_offset);
        run(&[left_view, right_view], &mut [output_view]).map(Some)
    }

    pub(super) fn gemm_phase(&self, shapes: &[&[usize]]) -> Result<OperationPlan> {
        let geometry = self.plan.resolve_concrete_gemm_geometry(shapes)
            .map_err(|error| EpError::KernelFailed(format!("Einsum `{}` GEMM workspace geometry failed: {error}; provide matching concrete input shapes", self.plan.equation())))?
            .ok_or_else(|| EpError::KernelFailed(format!("Einsum `{}` has no GEMM workspace geometry; use the resolved GEMM classification", self.plan.equation())))?;
        OperationPlan::f32_shapes(
            &[geometry.m(), geometry.k()],
            &[geometry.k(), geometry.n()],
            self.backend,
        )
    }
    pub(super) fn execute_gemm(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        gemm: &EinsumContractionPlan,
    ) -> Result<EinsumRoute> {
        if self.output_len == 0 {
            return Ok(EinsumRoute::MatMulDirect);
        }
        let geometry = self
            .plan
            .resolve_concrete_gemm_geometry(
                &inputs.iter().map(|input| input.shape).collect::<Vec<_>>(),
            )
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "Einsum `{}` could not resolve GEMM geometry: {error}",
                    self.plan.equation()
                ))
            })?
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Einsum `{}` canonical classification changed before GEMM execution",
                    self.plan.equation()
                ))
            })?;
        let left_ordered =
            ordered_operand_layout(&inputs[0], &self.plan.operands()[0], gemm.left_axis_order())?;
        let right_ordered = ordered_operand_layout(
            &inputs[1],
            &self.plan.operands()[1],
            gemm.right_axis_order(),
        )?;
        if self
            .with_direct_gemm(
                inputs,
                outputs,
                gemm,
                &left_ordered,
                &right_ordered,
                |inputs, outputs| {
                    let used = self
                        .matmul
                        .execute_with_workspace_usage(inputs, outputs, workspace)?;
                    self.last_workspace_bytes
                        .store(used.unwrap_or(usize::MAX), Ordering::Relaxed);
                    Ok(())
                },
            )?
            .is_some()
        {
            return Ok(EinsumRoute::MatMulDirect);
        }
        let left_view = TensorView::new(
            inputs[0].data,
            inputs[0].dtype,
            &left_ordered.shape,
            &left_ordered.strides,
            inputs[0].device,
        )
        .with_byte_offset(inputs[0].byte_offset)
        .with_backing(inputs[0].backing);
        let right_view = TensorView::new(
            inputs[1].data,
            inputs[1].dtype,
            &right_ordered.shape,
            &right_ordered.strides,
            inputs[1].device,
        )
        .with_byte_offset(inputs[1].byte_offset)
        .with_backing(inputs[1].backing);
        let workspace_plan = GemmWorkspacePlan::new(
            self.output_len,
            self.gemm_phase(&inputs.iter().map(|v| v.shape).collect::<Vec<_>>())?,
        )?;
        let [accumulator, phase] = workspace_plan.bind(workspace)?;
        // SAFETY: checked composite regions do not overlap; this capability
        // cannot access the concurrently live canonical accumulator.
        let mut execution = unsafe { workspace_plan.phase.bind(Some(phase)) }?;
        let left_dense = self.matmul.prepare_operand(0, &left_view)?;
        let right_dense = self.matmul.prepare_operand(1, &right_view)?;
        let materialized_input_bytes = [&left_dense, &right_dense]
            .into_iter()
            .map(|data| data.scratch_bytes())
            .try_fold(0usize, |total, bytes| {
                bytes.and_then(|bytes| total.checked_add(bytes))
            })
            .ok_or_else(|| geometry_overflow(self.plan.equation(), "GEMM input workspace"))?;
        let batch_rank = gemm.batch_axes().len();
        let left_shape = flattened_gemm_shape(
            &left_ordered.shape[..batch_rank],
            geometry.m(),
            geometry.k(),
        );
        let right_shape = flattened_gemm_shape(
            &right_ordered.shape[..batch_rank],
            geometry.k(),
            geometry.n(),
        );
        let canonical_shape =
            flattened_gemm_shape(geometry.batch_shape(), geometry.m(), geometry.n());
        let canonical_len = checked_numel("GEMM output", &canonical_shape)?;
        let workspace_bytes = workspace_plan
            .selected_bytes(workspace)
            .checked_add(materialized_input_bytes)
            .ok_or_else(|| geometry_overflow(self.plan.equation(), "GEMM workspace"))?;
        self.last_workspace_bytes
            .store(workspace_bytes, Ordering::Relaxed);
        let _probe = ConcurrencyProbeGuard::enter(CONCURRENCY_MATERIALIZED_GEMM);
        // SAFETY: exclusive CPU workspace; MatMul currently forms initialized
        // f32 references, so its destination must be initialized before entry.
        unsafe {
            with_zeroed_accumulator::<f32, _>(Some(accumulator), canonical_len, |f32_output| {
                self.matmul.execute_prepared_operands(
                    &left_dense,
                    &left_shape,
                    &right_dense,
                    &right_shape,
                    f32_output,
                    &mut execution,
                )?;
                write_canonical_output(&self.plan, gemm, f32_output, &mut outputs[0])
            })
        }?;
        Ok(EinsumRoute::MatMulMaterialized)
    }

    #[cfg(test)]
    pub(super) fn record_route(&self, route: EinsumRoute) {
        self.last_route.store(
            u8::try_from(route.telemetry_index() + 1).expect("route index fits u8"),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    #[cfg(not(test))]
    pub(super) fn record_route(&self, _route: EinsumRoute) {}
}
