//! ONNX MatMulInteger uses the same native products as QLinearMatMul,
//! without scales or a requantization epilogue.
use super::super::packed_bytes::PackedByteSource;
use super::quant_sources::ZeroLane;
use super::*;
use crate::strided::validate_host_storage;
use nxrt_ep_api::{CapacityRange, DevicePtr, WorkspaceExecutionPreparation, WorkspacePreparation};
use std::alloc::Layout;

pub(in crate::kernels) struct Factory;
struct Integer;

impl KernelFactory for Factory {
    fn unsupported_reason(
        &self,
        _: &Node,
        _: u64,
        shapes: &[Shape],
        types: &[DataType],
    ) -> Option<String> {
        if !types.is_empty()
            && (!(2..=4).contains(&types.len()) || !types[..2].iter().copied().all(is_quantized))
        {
            return Some(
                "MatMulInteger requires two Int8 or Uint8 operands and optional zero points".into(),
            );
        }
        if let [a, b, ..] = shapes
            && !a.is_empty()
            && !b.is_empty()
        {
            let ak = a[a.len() - 1];
            let bk = b[b.len().saturating_sub(2)];
            if matches!((ak,bk),(Dim::Static(m),Dim::Static(n)) if m!=n) {
                return Some("MatMulInteger: inner dimensions disagree".into());
            }
            let batches = a[..a.len().saturating_sub(2)]
                .iter()
                .rev()
                .zip(b[..b.len().saturating_sub(2)].iter().rev());
            for (&left, &right) in batches {
                if matches!((left, right), (Dim::Static(_), Dim::Static(_)))
                    && !dims_broadcastable(left, right)
                {
                    return Some("MatMulInteger: incompatible batch dimensions".into());
                }
            }
        }
        for (i, axis) in [QuantAxis::Row, QuantAxis::Column].into_iter().enumerate() {
            if let Some(&dtype) = types.get(i + 2)
                && dtype != DataType::Undefined
                && types[i] != dtype
            {
                return Some("MatMulInteger zero-point type must match its operand".into());
            }
            if let Some(shape) = shapes.get(i + 2)
                && !is_claim_scalar_shape(shape)
                && !shapes[i].is_empty()
                && shape
                    .iter()
                    .chain(&shapes[i])
                    .all(|x| matches!(x, Dim::Static(_)))
                && !is_claim_axis_shape(shape, &shapes[i], axis)
            {
                return Some(
                    "MatMulInteger requires scalar or matching per-axis zero points".into(),
                );
            }
        }
        None
    }

    fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Integer))
    }
}

struct Plan<'a> {
    g: Geometry,
    a: PackedByteSource<'a>,
    b: PackedByteSource<'a>,
    za: ZeroLane<'a>,
    zb: ZeroLane<'a>,
    native: qgemm_native::Plan,
    layout: WorkspaceLayout<6>,
}

impl<'a> Plan<'a> {
    fn new(inputs: &[TensorView<'a>], outputs: &[TensorMut]) -> Result<Self> {
        check_arity("MatMulInteger", inputs, outputs, 2, 4, 1)?;
        let g = Geometry::for_op("MatMulInteger", inputs[0].shape, inputs[1].shape)?;
        let output = &outputs[0];
        if output.dtype != DataType::Int32 || output.shape != g.output_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "MatMulInteger requires Int32 output {:?}",
                g.output_shape
            )));
        }
        let view = TensorView::new(
            DevicePtr(output.data.0.cast_const()),
            output.dtype,
            output.shape,
            output.strides,
            output.device,
        )
        .with_byte_offset(output.byte_offset);
        validate_host_storage::<i32>("MatMulInteger", "output", &view)?;
        let a = PackedByteSource::quantized("MatMulInteger", "A", &inputs[0])?;
        let b = PackedByteSource::quantized("MatMulInteger", "B", &inputs[1])?;
        let za = ZeroLane::new(&inputs[0], QuantAxis::Row, inputs.get(2))?;
        let zb = ZeroLane::new(&inputs[1], QuantAxis::Column, inputs.get(3))?;
        let empty = g.result_len == 0;
        let native = if empty {
            qgemm_native::Plan::new(0, 0, 0)?
        } else {
            qgemm_native::Plan::new(g.m, g.k, g.n)?
        };
        let overflow =
            |_| EpError::KernelFailed("MatMulInteger workspace exceeds addressable storage".into());
        let layout = WorkspaceLayout::new(if empty {
            [Layout::new::<()>(); 6]
        } else {
            [
                Layout::array::<u8>(a.copy_bytes()).map_err(overflow)?,
                Layout::array::<u8>(b.copy_bytes()).map_err(overflow)?,
                Layout::array::<i32>(g.m).map_err(overflow)?,
                Layout::array::<i32>(g.n).map_err(overflow)?,
                Layout::array::<i32>(g.result_len).map_err(overflow)?,
                native.allocation_layout(),
            ]
        })?;
        Ok(Self {
            g,
            a,
            b,
            za,
            zb,
            native,
            layout,
        })
    }
}

impl Kernel for Integer {
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }

    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[nxrt_ep_api::OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let layout = Plan::new(inputs, outputs)?.layout;
        Ok(WorkspaceExecutionPreparation::Ready(
            if layout.bytes() == 0 {
                WorkspaceRequirement::NONE
            } else {
                WorkspaceRequirement {
                    capacity: CapacityRange::exact(layout.bytes() as u64),
                    alignment: layout.alignment(),
                    ..WorkspaceRequirement::NONE
                }
            },
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.run(inputs, outputs, context.workspace())
    }
}

impl Integer {
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let plan = Plan::new(inputs, outputs)?;
        let g = &plan.g;
        if g.result_len == 0 {
            return Ok(());
        }
        let [a_copy, b_copy, za, zb, stage, native] =
            plan.layout
                .bind(workspace)
                .map_err(|source| EpError::Backend {
                    operation: "MatMulInteger workspace",
                    source: Box::new(source),
                })?;
        // SAFETY: the checked layout binds disjoint, aligned regions of the
        // executor's exclusive host loan. Products stay staged until all reads
        // complete, including when a later batch aliases the output.
        let (a, b, za, zb, products, mut gemm) = unsafe {
            (
                operand_bytes(&plan.a, workspace_region(a_copy))?,
                operand_bytes(&plan.b, workspace_region(b_copy))?,
                initialize_products(workspace_region(za)),
                initialize_products(workspace_region(zb)),
                initialize_products(workspace_region(stage)),
                plan.native.bind(native)?,
            )
        };
        let mut index = SmallVec::<usize, 4>::new();
        index.resize(g.batch_shape.len(), 0);
        for tile in products.chunks_exact_mut(g.tile_len) {
            let i = g.a_batch_offset(&index);
            let j = g.b_batch_offset(&index);
            plan.za.fill(i, za)?;
            plan.zb.fill(j, zb)?;
            let ao = i * g.a_matrix_len;
            let bo = j * g.b_matrix_len;
            gemm.run(
                qgemm_native::Operand {
                    bytes: &a[ao..ao + g.a_matrix_len],
                    signed: inputs[0].dtype == DataType::Int8,
                },
                qgemm_native::Operand {
                    bytes: &b[bo..bo + g.b_matrix_len],
                    signed: inputs[1].dtype == DataType::Int8,
                },
                za,
                zb,
                tile,
            )?;
            next_index(&g.batch_shape, &mut index);
        }
        // SAFETY: all i32 elements including empty reductions are initialized.
        let bytes = unsafe {
            std::slice::from_raw_parts(products.as_ptr().cast(), std::mem::size_of_val(products))
        };
        write_dense_bytes(&mut outputs[0], bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn signed(shape: &[usize], bytes: &[i8]) -> Owned {
        let mut t = Owned::u8(shape, &bytes.iter().map(|&x| x as u8).collect::<Vec<_>>());
        t.dtype = DataType::Int8;
        t
    }

    #[test]
    fn registered_integer_product_broadcasts_and_preserves_optional_holes() {
        let reg = crate::kernels::build_cpu_registry().unwrap();
        let node = Node::new(nxrt_ir::NodeId(0), "MatMulInteger", vec![], vec![]);
        let kernel = reg
            .lookup("MatMulInteger", "", 29)
            .unwrap()
            .create(&node, &[])
            .unwrap();
        let a = Owned::u8(&[2, 1, 2], &[3, 5, 8, 1]);
        let b = signed(&[2, 2], &[1, -2, 4, 3]);
        let zb = signed(&[2], &[-1, 2]);
        let mut y = Owned::i32(&[2, 1, 2], &[42; 4]);
        let inputs = [
            a.view(),
            b.view(),
            TensorView::absent(DataType::Undefined),
            zb.view(),
        ];
        kernel
            .execute_prepared(&inputs, &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_i32(), [31, -7, 21, -31]);
        kernel
            .execute_prepared(&inputs[..2], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_i32(), [23, 9, 12, -13]);
    }

    #[test]
    fn per_row_and_scalar_zero_points_with_strided_input_and_output() {
        let a = signed(&[2, 2], &[2, -1, 4, 3]).with_view(&[2, 2], &[1, 2]);
        let b = Owned::u8(&[2, 2], &[3, 5, 8, 1]);
        let za = signed(&[2], &[1, -2]);
        let zb = Owned::u8(&[], &[2]);
        let mut y = Owned::i32(&[2, 2], &[42; 4]).with_view(&[2, 2], &[1, 2]);
        let inputs = [a.view(), b.view(), za.view(), zb.view()];
        Integer
            .execute_prepared(&inputs, &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.bytes, [19_i32, 31, 0, -2].map(i32::to_le_bytes).concat());
    }

    #[test]
    fn promoted_vectors_accumulate_in_wrapping_i32_and_allow_empty_reductions() {
        for k in [0, 66_052] {
            let a = Owned::u8(&[k], &vec![255; k]);
            let mut y = Owned::i32(&[], &[42]);
            Integer
                .execute_prepared(&[a.view(), a.view()], &mut [y.view_mut()])
                .unwrap();
            assert_eq!(y.to_i32(), [(k as i32).wrapping_mul(65_025)]);
        }
    }

    #[test]
    fn claim_rejects_provably_invalid_inputs() {
        use nxrt_ir::static_shape;
        let node = Node::new(nxrt_ir::NodeId(0), "MatMulInteger", vec![], vec![]);
        let types = [DataType::Uint8, DataType::Int8, DataType::Uint8];
        let mut shapes = [
            static_shape([2, 3, 4]),
            static_shape([4, 6]),
            static_shape([2, 3, 1]),
        ];
        assert!(
            Factory
                .unsupported_reason(&node, 29, &shapes, &types)
                .is_none()
        );
        assert!(
            Factory
                .unsupported_reason(
                    &node,
                    29,
                    &shapes,
                    &[DataType::Int8, DataType::Int8, DataType::Uint8]
                )
                .is_some()
        );
        for b in [static_shape([3, 4, 6]), static_shape([3, 6])] {
            shapes[1] = b;
            assert!(
                Factory
                    .unsupported_reason(&node, 29, &shapes, &types)
                    .is_some()
            );
        }
    }

    #[test]
    fn malformed_inputs_or_missing_workspace_do_not_publish() {
        let a = Owned::u8(&[2, 2], &[1; 4]);
        let bad = signed(&[], &[0]);
        let mut y = Owned::i32(&[2, 2], &[42; 4]);
        for zp in [bad.view(), a.view()] {
            assert!(
                Integer
                    .execute_prepared(&[a.view(), a.view(), zp], &mut [y.view_mut()])
                    .is_err()
            );
        }
        assert!(
            Integer
                .execute(&[a.view(), a.view()], &mut [y.view_mut()])
                .is_err()
        );
        assert_eq!(y.to_i32(), [42; 4]);
    }
}
