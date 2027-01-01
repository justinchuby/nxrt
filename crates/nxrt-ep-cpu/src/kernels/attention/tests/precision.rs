use super::*;

#[test]
fn attention_bf16_matches_widened_f32_reference() {
    let q = Owned::bf16(&[1, 1, 2, 2], &[1., -1., 0., 2.]);
    let k = Owned::bf16(&[1, 1, 2, 2], &[1., 0., 0., 1.]);
    let v = Owned::bf16(&[1, 1, 2, 2], &[2., -1., -2., 3.]);
    let mut out = Owned::zeros(DataType::BFloat16, &[1, 1, 2, 2]);
    kernel(Some(1.), false, Some(1), Some(1), 0, 0.)
        .execute(&[q.view(), k.view(), v.view()], &mut [out.view_mut()])
        .unwrap();
    let expected = reference(
        &q.to_bf16_as_f32(),
        &k.to_bf16_as_f32(),
        &v.to_bf16_as_f32(),
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        1.,
        false,
        0,
        |_, _, _, _| 0.,
    );
    let expected: Vec<_> = expected
        .into_iter()
        .map(half::bf16::from_f32)
        .map(half::bf16::to_f32)
        .collect();
    assert_eq!(out.to_bf16_as_f32(), expected);
}
