use super::*;

impl Kernel for EinsumKernel {
    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.matmul.set_constant_inputs(constant_inputs);
    }

    fn shareable_constant_state(&self) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        self.matmul.shareable_constant_state()
    }

    fn adopt_shareable_constant_state(
        &mut self,
        state: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        self.matmul
            .adopt_shareable_constant_state(state)
            .map_err(|source| EpError::Backend {
                operation: "Einsum lowered MatMul constant-state adoption",
                source: Box::new(source),
            })
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_with_route(inputs, outputs, None).map(|_| ())
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        let dtype = self.validate_workspace_metadata(inputs)?;
        if self.output_len != 0
            && self.mode == EinsumExecutionMode::Optimized
            && matches!(dtype, DataType::Float16 | DataType::BFloat16)
            && matches!(
                self.plan.planning_classification(),
                EinsumPlanningClassification::Gemm(_)
            )
        {
            return Ok(nxrt_ep_api::WorkspacePreparation::Deferred);
        }
        if self.output_len != 0
            && self.mode == EinsumExecutionMode::Optimized
            && dtype == DataType::Float32
            && matches!(
                self.plan.planning_classification(),
                EinsumPlanningClassification::Gemm(_)
            )
        {
            let phase = self.gemm_phase(&inputs.iter().map(|v| v.shape).collect::<Vec<_>>())?;
            return Ok(nxrt_ep_api::WorkspacePreparation::Ready(
                GemmWorkspacePlan::new(self.output_len, phase)?.requirement(),
            ));
        }
        let bytes_per_element = match self.mode {
            EinsumExecutionMode::GenericNative => accumulator_element_size(dtype),
            EinsumExecutionMode::Oracle
                if matches!(dtype, DataType::Float16 | DataType::Float32) =>
            {
                4
            }
            EinsumExecutionMode::Oracle => accumulator_element_size(dtype),
            EinsumExecutionMode::Optimized => match self.plan.planning_classification() {
                EinsumPlanningClassification::ViewOnlyPermutation(_)
                | EinsumPlanningClassification::DiagonalView(_) => {
                    return Ok(nxrt_ep_api::WorkspacePreparation::Ready(
                        WorkspaceRequirement::NONE,
                    ));
                }
                EinsumPlanningClassification::Gemm(_)
                    if matches!(
                        dtype,
                        DataType::Float16 | DataType::BFloat16 | DataType::Float32
                    ) =>
                {
                    4
                }
                EinsumPlanningClassification::Gemm(_) => {
                    return Ok(nxrt_ep_api::WorkspacePreparation::Ready(
                        WorkspaceRequirement::NONE,
                    ));
                }
                EinsumPlanningClassification::ContractionTree(_)
                    if self.tree_choice(dtype)?.is_some() =>
                {
                    return Ok(nxrt_ep_api::WorkspacePreparation::Ready(
                        WorkspaceRequirement::NONE,
                    ));
                }
                _ => accumulator_element_size(dtype),
            },
        };
        let bytes = self
            .output_len
            .checked_mul(bytes_per_element)
            .ok_or_else(|| geometry_overflow(self.plan.equation(), "accumulator workspace"))?;
        let layout = AllocationLayout::from_size_align(bytes, bytes_per_element).map_err(|_| {
            geometry_overflow(self.plan.equation(), "addressable accumulator workspace")
        })?;
        if bytes == 0 {
            return Ok(nxrt_ep_api::WorkspacePreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        }
        Ok(nxrt_ep_api::WorkspacePreparation::Ready(
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(layout.size() as u64),
                alignment: layout.align(),
                ..WorkspaceRequirement::NONE
            },
        ))
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        output_metadata: &[nxrt_ep_api::OutputMetadata<'_>],
        _cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let preparation = self.workspace_requirement(metadata, output_metadata)?;
        if let nxrt_ep_api::WorkspacePreparation::Ready(requirement) = preparation {
            return Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
                requirement,
            ));
        }
        self.validate_execution(inputs, outputs)?;
        let EinsumPlanningClassification::Gemm(gemm) = self.plan.planning_classification() else {
            unreachable!("only optimized half GEMM metadata is deferred");
        };
        let left_ordered =
            ordered_operand_layout(&inputs[0], &self.plan.operands()[0], gemm.left_axis_order())?;
        let right_ordered = ordered_operand_layout(
            &inputs[1],
            &self.plan.operands()[1],
            gemm.right_axis_order(),
        )?;
        if let Some(preparation) = self.with_direct_gemm(
            inputs,
            outputs,
            gemm,
            &left_ordered,
            &right_ordered,
            |inputs, outputs| {
                let metadata = inputs
                    .iter()
                    .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                    .collect::<Vec<_>>();
                let output_metadata = [nxrt_ep_api::OutputMetadata::tensor(
                    outputs[0].dtype,
                    outputs[0].shape,
                )];
                self.matmul.workspace_requirement_for_execution(
                    inputs,
                    outputs,
                    &metadata,
                    &output_metadata,
                    None,
                )
            },
        )? {
            return Ok(preparation);
        }
        let phase = self.gemm_phase(&inputs.iter().map(|v| v.shape).collect::<Vec<_>>())?;
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            GemmWorkspacePlan::new(self.output_len, phase)?.requirement(),
        ))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.execute_with_route(inputs, outputs, workspace)
            .map(|_| ())
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn may_produce_views(&self, _input_dtypes: &[DataType]) -> bool {
        self.mode == EinsumExecutionMode::Optimized
            && matches!(
                self.plan.planning_classification(),
                EinsumPlanningClassification::ViewOnlyPermutation(_)
                    | EinsumPlanningClassification::DiagonalView(_)
            )
    }

    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || output_shapes.len() != 1 {
            return None;
        }
        if self.mode != EinsumExecutionMode::Optimized {
            return None;
        }
        let dtype = inputs.first()?.dtype;
        if !self.plan.schema().supports_native_dtype(dtype)
            || inputs.iter().any(|input| input.dtype != dtype)
        {
            return None;
        }
        let permutation = match self.plan.planning_classification() {
            EinsumPlanningClassification::ViewOnlyPermutation(permutation)
            | EinsumPlanningClassification::DiagonalView(permutation) => permutation,
            _ => return None,
        };
        let input = inputs.get(permutation.input())?;
        if input.dtype.byte_size() == 0 {
            return None;
        }
        let shapes: Vec<_> = inputs.iter().map(|input| input.shape).collect();
        let resolved = self.plan.resolve_concrete_output_shape(&shapes).ok()?;
        if resolved != output_shapes[0] {
            return None;
        }
        let layout = permutation_layout(
            input,
            &self.plan.operands()[permutation.input()],
            permutation,
        )
        .ok()?;
        Some(vec![ViewOutput {
            input_index: permutation.input(),
            shape: layout.shape,
            strides: layout.strides,
            byte_offset: input.byte_offset,
        }])
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}
