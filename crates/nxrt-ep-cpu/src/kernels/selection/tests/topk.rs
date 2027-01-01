use super::*;

#[test]
fn topk_and_nonzero() {
    let x = Owned::f32(&[4], &[2., 5., 1., 4.]);
    let k = Owned::i64(&[], &[2]);
    let mut v = Owned::zeros_f32(&[2]);
    let mut i = Owned::zeros(DataType::Int64, &[2]);
    TopKKernel {
        axis: -1,
        largest: true,
    }
    .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
    .unwrap();
    assert_eq!(v.to_f32(), vec![5., 4.]);
    assert_eq!(i.to_i64(), vec![1, 3]);
    let z = Owned::f32(&[2, 2], &[0., 3., 4., 0.]);
    let mut o = Owned::zeros(DataType::Int64, &[2, 2]);
    NonZeroKernel::default()
        .execute(&[z.view()], &mut [o.view_mut()])
        .unwrap();
    assert_eq!(o.to_i64(), vec![0, 1, 1, 0]);
}

#[test]
fn topk_non_final_axis_uses_k_major_layout() {
    // Shape [2,3,2], axis=1 (width=3, inner=2), k=2. This is the case the
    // old push-order layout got wrong: with inner>1 and k>1 the winners must
    // land in k-major `[outer=2][k=2][inner=2]` order, not `[outer][inner][k]`.
    // Column i=0 down axis 1: [1,5,3] -> top2 values [5,3] idx [1,2].
    // Column i=1 down axis 1: [2,0,4] -> top2 values [4,2] idx [2,0].
    // outer=1 mirrors with +10 so the two outers are distinguishable.
    let x = Owned::f32(
        &[2, 3, 2],
        &[
            1., 2., 5., 0., 3., 4., // outer 0: rows (1,2),(5,0),(3,4)
            11., 12., 15., 10., 13., 14., // outer 1
        ],
    );
    let k = Owned::i64(&[], &[2]);
    let mut v = Owned::zeros_f32(&[2, 2, 2]);
    let mut i = Owned::zeros(DataType::Int64, &[2, 2, 2]);
    TopKKernel {
        axis: 1,
        largest: true,
    }
    .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
    .unwrap();
    // k-major: [ [rank0_i0, rank0_i1], [rank1_i0, rank1_i1] ] per outer.
    assert_eq!(v.to_f32(), vec![5., 4., 3., 2., 15., 14., 13., 12.]);
    assert_eq!(i.to_i64(), vec![1, 2, 2, 0, 1, 2, 2, 0]);
}

#[test]
fn topk_first_axis_is_k_major() {
    // Shape [3,2], axis=0 (width=3, inner=2), k=2.
    // Column 0: [2,4,1] -> top2 [4,2] idx [1,0]. Column 1: [5,0,3] -> [5,3] idx [0,2].
    let x = Owned::f32(&[3, 2], &[2., 5., 4., 0., 1., 3.]);
    let k = Owned::i64(&[], &[2]);
    let mut v = Owned::zeros_f32(&[2, 2]);
    let mut i = Owned::zeros(DataType::Int64, &[2, 2]);
    TopKKernel {
        axis: 0,
        largest: true,
    }
    .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
    .unwrap();
    assert_eq!(v.to_f32(), vec![4., 5., 2., 3.]);
    assert_eq!(i.to_i64(), vec![1, 0, 0, 2]);
}

#[test]
fn topk_partial_select_breaks_ties_by_index() {
    // k < width with duplicate values forces the introselect partition to
    // resolve ties: ONNX requires the lower index to win. Shape [1,6], k=3.
    // Values [5,5,5,5,1,2] -> top3 must be indices [0,1,2] (the three
    // lowest indices among the tied 5.0s), NOT any partition-dependent set.
    let x = Owned::f32(&[1, 6], &[5., 5., 5., 5., 1., 2.]);
    let k = Owned::i64(&[], &[3]);
    let mut v = Owned::zeros_f32(&[1, 3]);
    let mut i = Owned::zeros(DataType::Int64, &[1, 3]);
    TopKKernel {
        axis: 1,
        largest: true,
    }
    .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
    .unwrap();
    assert_eq!(v.to_f32(), vec![5., 5., 5.]);
    assert_eq!(i.to_i64(), vec![0, 1, 2]);
}

#[test]
fn topk_smallest_partial_select() {
    // largest=false with k < width, exercising the ascending partition.
    // [7,3,9,1,5] -> smallest 2 are [1,3] at indices [3,1].
    let x = Owned::f32(&[1, 5], &[7., 3., 9., 1., 5.]);
    let k = Owned::i64(&[], &[2]);
    let mut v = Owned::zeros_f32(&[1, 2]);
    let mut i = Owned::zeros(DataType::Int64, &[1, 2]);
    TopKKernel {
        axis: 1,
        largest: false,
    }
    .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
    .unwrap();
    assert_eq!(v.to_f32(), vec![1., 3.]);
    assert_eq!(i.to_i64(), vec![3, 1]);
}

#[test]
fn non_max_suppression_filters_overlaps_per_class() {
    let boxes = Owned::f32(
        &[1, 3, 4],
        &[
            0., 0., 1., 1., // box 0
            0., 0., 0.9, 0.9, // box 1 overlaps box 0
            2., 2., 3., 3., // box 2 is disjoint
        ],
    );
    let scores = Owned::f32(&[1, 2, 3], &[0.9, 0.8, 0.7, 0.1, 0.95, 0.2]);
    let max_output = Owned::i64(&[], &[2]);
    let iou = Owned::f32(&[], &[0.5]);
    let score = Owned::f32(&[], &[0.15]);
    let mut output = Owned::zeros(DataType::Int64, &[4, 3]);
    NonMaxSuppressionKernel {
        center_point_box: 0,
    }
    .execute(
        &[
            boxes.view(),
            scores.view(),
            max_output.view(),
            iou.view(),
            score.view(),
        ],
        &mut [output.view_mut()],
    )
    .unwrap();
    assert_eq!(output.to_i64(), vec![0, 0, 0, 0, 0, 2, 0, 1, 1, 0, 1, 2]);
}

#[test]
fn nms_kernel_sized_selects_once_and_owns_exact_output() {
    NMS_SELECTION_RUNS.with(|runs| runs.set(0));
    let boxes = Owned::f32(
        &[1, 3, 4],
        &[
            0., 0., 1., 1., //
            0., 0., 0.9, 0.9, //
            2., 2., 3., 3.,
        ],
    );
    let scores = Owned::f32(&[1, 2, 3], &[0.9, 0.8, 0.7, 0.1, 0.95, 0.2]);
    let max_output = Owned::i64(&[], &[2]);
    let iou = Owned::f32(&[], &[0.5]);
    let score = Owned::f32(&[], &[0.15]);
    let outputs = NonMaxSuppressionKernel {
        center_point_box: 0,
    }
    .execute_kernel_sized(
        &[
            boxes.view(),
            scores.view(),
            max_output.view(),
            iou.view(),
            score.view(),
        ],
        &[true],
        nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
    )
    .unwrap();
    assert_eq!(NMS_SELECTION_RUNS.with(std::cell::Cell::get), 1);
    let output = outputs[0].as_ref().unwrap();
    assert_eq!(output.dtype, DataType::Int64);
    assert_eq!(output.shape, [4, 3]);
    assert_eq!(
        output
            .bytes
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>(),
        [0, 0, 0, 0, 0, 2, 0, 1, 1, 0, 1, 2]
    );
}
