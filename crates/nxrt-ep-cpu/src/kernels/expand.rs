//! `Expand`: broadcast the input to a target shape.
//!
//! ONNX `Expand` uses **bidirectional** (numpy) broadcasting between the input
//! shape and the `shape` input; the resulting shape is the broadcast of the
//! two. Use zero strides on repeated axes of a read-only view. A caller
//! supplying independent output storage gets a dense copy instead.

use nxrt_ep_api::tensor::host_broadcast::{copy_expanded, expanded_strides};
use nxrt_ep_api::{Kernel, KernelFactory, Result, TensorMut, TensorView, ViewOutput};
use nxrt_ir::Node;

use super::check_arity;

/// Stateless Expand kernel.
pub struct ExpandKernel;

/// Factory for [`ExpandKernel`] (no attributes).
pub struct ExpandFactory;

impl KernelFactory for ExpandFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ExpandKernel))
    }
}

impl Kernel for ExpandKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn may_produce_views(&self, input_dtypes: &[nxrt_ir::DataType]) -> bool {
        input_dtypes
            .first()
            .is_none_or(|dtype| dtype.byte_size() != 0 && !dtype.is_sub_byte())
    }

    fn can_materialize_bound_views(&self) -> bool {
        true
    }

    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        let ([data, _], [shape], 1) = (inputs, output_shapes, num_outputs) else {
            return None;
        };
        if !data.device.is_host_accessible()
            || !self.may_produce_views(&[data.dtype])
            || data.validate().is_err()
            || nxrt_ir::checked_expected_bytes(data.dtype, shape)
                .is_none_or(|n| n > isize::MAX as usize)
        {
            return None;
        }
        let strides = expanded_strides(data.shape, data.strides, shape).ok()?;
        Some(vec![ViewOutput {
            input_index: 0,
            shape: shape.clone(),
            strides,
            byte_offset: data.byte_offset,
        }])
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // data + shape tensor; the shape tensor is consumed to build the output
        // view upstream, so only the data input is read here.
        check_arity("Expand", inputs, outputs, 2, 2, 1)?;
        // SAFETY: The kernel caller supplies live views with in-bounds
        // initialized inputs and writable outputs for the execution.
        unsafe { copy_expanded(&inputs[0], &mut outputs[0]) }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn broadcast_view_preserves_source_strides_offset_and_shape_checks() {
        let data = Owned::f32(&[4], &[0., 1., 2., 3.]);
        let shape = Owned::i64(&[3], &[2, 4, 2]);
        let mut view = data.view().with_byte_offset(12);
        view.shape = &[1, 2];
        view.strides = &[4, -2];
        let inputs = [view, shape.view()];
        let spec = ExpandKernel
            .view_outputs(&inputs, &[vec![2, 4, 2]], 1)
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(spec.strides, [0, 0, -2]);
        assert_eq!(spec.byte_offset, 12);
        assert!(
            ExpandKernel
                .view_outputs(&inputs, &[vec![2, 4, 3]], 1)
                .is_none()
        );
        assert!(ExpandKernel.view_outputs(&inputs, &[vec![2]], 1).is_none());
        assert!(
            ExpandKernel
                .view_outputs(&inputs, &[vec![usize::MAX, 2]], 1)
                .is_none()
        );
    }

    #[test]
    fn expand_bf16_preserves_element_bits() {
        // [1,3] -> [2,3]; pure byte movement must preserve bf16 patterns exactly.
        let x = Owned::bf16(&[1, 3], &[1.5, -2.25, 3.75]);
        let shape = Owned::i64(&[2], &[2, 3]);
        let mut out = Owned::zeros(nxrt_ir::DataType::BFloat16, &[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_bf16_as_f32(),
            vec![1.5, -2.25, 3.75, 1.5, -2.25, 3.75]
        );
    }

    #[test]
    fn expand_row_vector_to_matrix() {
        // [1,3] -> [2,3]
        let x = Owned::f32(&[1, 3], &[1., 2., 3.]);
        let shape = Owned::i64(&[2], &[2, 3]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3., 1., 2., 3.]);
    }

    #[test]
    fn expand_column_vector_to_matrix() {
        // [3,1] -> [3,4]
        let x = Owned::f32(&[3, 1], &[1., 2., 3.]);
        let shape = Owned::i64(&[2], &[3, 4]);
        let mut out = Owned::zeros_f32(&[3, 4]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.]
        );
    }

    #[test]
    fn expand_bidirectional_new_leading_axis_int64() {
        // input [3] with target [2,1] broadcasts bidirectionally to [2,3].
        let x = Owned::i64(&[3], &[7, 8, 9]);
        let shape = Owned::i64(&[2], &[2, 1]);
        let mut out = Owned::zeros(nxrt_ir::DataType::Int64, &[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![7, 8, 9, 7, 8, 9]);
    }

    #[test]
    fn expand_4d_contiguous_suffix_and_non_host_device_rejection() {
        // [1, 1, 2, 3] -> [2, 2, 2, 3]: trailing [2, 3] is one contiguous 6-element run.
        let x = Owned::f32(&[1, 1, 2, 3], &[1., 2., 3., 4., 5., 6.]);
        let shape = Owned::i64(&[4], &[2, 2, 2, 3]);
        let mut out = Owned::zeros_f32(&[2, 2, 2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        let expected: Vec<f32> = (0..4).flat_map(|_| [1., 2., 3., 4., 5., 6.]).collect();
        assert_eq!(out.to_f32(), expected);

        // Non-host-accessible device view must fail closed before reading.
        let dev_in = TensorView::new(
            nxrt_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            nxrt_ir::DataType::Float32,
            &[1, 3],
            &[3, 1],
            nxrt_ir::DeviceId::cuda(0),
        );
        let mut dst = Owned::zeros_f32(&[2, 3]);
        assert!(
            ExpandKernel
                .execute(&[dev_in, shape.view()], &mut [dst.view_mut()])
                .is_err()
        );

        // Higher-rank input than output (e.g. `[0, 2] -> [2]`) must be rejected
        // rather than discarding the leading zero axis and reading OOB.
        let empty_2d = TensorView::new(
            nxrt_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            nxrt_ir::DataType::Float32,
            &[0, 2],
            &[2, 1],
            nxrt_ir::DeviceId::cpu(),
        );
        let mut dst_1d = Owned::zeros_f32(&[2]);
        assert!(
            ExpandKernel
                .execute(&[empty_2d, shape.view()], &mut [dst_1d.view_mut()])
                .is_err()
        );
    }
}
