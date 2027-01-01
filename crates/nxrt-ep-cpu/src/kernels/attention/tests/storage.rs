use super::*;

#[test]
fn dense_kv_borrows_layout_compatible_views_and_reorders_other_layouts() {
    use nxrt_ep_api::{DeviceId, DevicePtr};
    let data = [-1., 1., 2., 3., 4., 5., 6., 7., 8.0f32];
    for (shape, heads) in [
        (&[1, 2, 2, 2][..], None),
        (&[1, 1, 8][..], Some(2)),
        (&[1, 4, 2][..], Some(1)),
    ] {
        let strides = nxrt_ir::compute_contiguous_strides(shape).unwrap();
        let view = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(size_of::<f32>());
        let (kv, past) = AttentionKv::new(&view, &view, None, heads, None, None).unwrap();
        let AttentionKv::Dense { key, value } = kv else {
            panic!("expected dense KV")
        };
        assert_eq!(past, 0);
        for tensor in [key, value] {
            assert!(matches!(tensor.data, Cow::Borrowed(_)));
            assert_eq!(tensor.data.as_ptr(), data[1..].as_ptr());
        }
    }
    let view = TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        DataType::Float32,
        &[1, 2, 4],
        &[8, 4, 1],
        DeviceId::cpu(),
    )
    .with_byte_offset(size_of::<f32>());
    let key = to_bhsd(&view, "K", Some(2)).unwrap();
    assert!(matches!(key.data, Cow::Owned(_)));
    assert_eq!(&*key.data, &[1., 2., 5., 6., 3., 4., 7., 8.]);
}

#[test]
fn dense_present_requires_disjoint_contiguous_destinations() {
    let mut y = Owned::zeros_f32(&[1, 1, 1, 2]);
    let mut k = Owned::zeros_f32(&[1, 1, 3, 2]);
    let mut v = Owned::zeros_f32(&[1, 1, 3, 2]);
    let q = Owned::zeros_f32(&[1, 1, 1, 2]);
    let mut outputs = [y.view_mut(), k.view_mut(), v.view_mut()];
    assert!(direct_present(&[q.view(), absent()], &outputs));
    let mut mask = q.view();
    mask.data = nxrt_ep_api::DevicePtr(outputs[2].data.0.cast_const());
    mask.byte_offset = 4;
    assert!(!direct_present(
        &[q.view(), q.view(), q.view(), mask],
        &outputs
    ));
    assert!(!direct_present(&[q.view()], &outputs[..2]));
    outputs[2].strides = &[12, 12, 4, 1];
    assert!(!direct_present(&[q.view()], &outputs));
    outputs[2].strides = &[6, 6, 2, 1];
    outputs[2].data = outputs[1].data;
    assert!(!direct_present(&[q.view()], &outputs));
}

#[test]
fn dense_present_snapshots_both_sources_before_crossed_writes() {
    use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
    let mut k = [1.0f32, 2.];
    let mut v = [3.0f32, 4.];
    let (kp, vp) = (k.as_mut_ptr(), v.as_mut_ptr());
    let input = |ptr: *mut f32| {
        TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Float32,
            &[1, 1, 1, 2],
            &[2, 2, 2, 1],
            DeviceId::cpu(),
        )
    };
    let output = |ptr: *mut f32| {
        TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Float32,
            &[1, 1, 1, 2],
            &[2, 2, 2, 1],
            DeviceId::cpu(),
        )
    };
    let mut y = [0.0f32; 2];
    let (key, value) = (input(kp), input(vp));
    let (kv, _) = AttentionKv::new(&key, &value, None, None, None, None).unwrap();
    kv.write_present(&mut [output(y.as_mut_ptr()), output(vp), output(kp)])
        .unwrap();
    assert_eq!(v, [1., 2.]);
    assert_eq!(k, [3., 4.]);
}

#[test]
fn dense_bool_mask_borrows_offset_bytes_and_gathers_strides() {
    let source = Owned::bool_(&[5], &[false, true, false, false, true]);
    let mut view = source.view();
    view.byte_offset = 1;
    view.shape = &[2];
    let dense = crate::dtype::borrow_dense_bool("Attention", &view).unwrap();
    assert_eq!(dense.as_ptr(), view.data_ptr::<u8>());
    assert_eq!(&*dense, &[1, 0]);
    view.strides = &[3];
    let strided = crate::dtype::borrow_dense_bool("Attention", &view).unwrap();
    assert!(matches!(strided, Cow::Owned(_)));
    assert_eq!(&*strided, &[1, 1]);
}

#[test]
fn expanded_masks_borrow_or_convert_only_the_stored_rows() {
    let keep = Owned::bool_(&[32769], &vec![true; 32769]);
    let mut view = keep.view().with_byte_offset(1);
    view.shape = &[2, 8, 128, 32768];
    view.strides = &[0, 0, 0, 1];
    let mut layout = MaskLayout::default();
    let compact = layout.compact(view, [2, 8, 128]).unwrap();
    let Mask::Bool {
        data: Cow::Borrowed(bytes),
        shape,
        ..
    } = Mask::read(&compact).unwrap()
    else {
        panic!("contiguous key padding must stay borrowed")
    };
    assert_eq!(shape, [1, 1, 1, 32768]);
    assert_eq!(bytes.as_ptr(), view.data_ptr::<u8>());
    assert_eq!(bytes.len(), 32768);

    let half = Owned::f16(&[6], &[1., 9., 2., 9., 3., 9.]);
    let mut view = half.view();
    view.shape = &[2, 8, 128, 3];
    view.strides = &[0, 0, 0, 2];
    let compact = layout.compact(view, [2, 8, 128]).unwrap();
    let mask = Mask::read(&compact).unwrap();
    let Mask::Float { data, .. } = &mask else {
        panic!("expected floating mask")
    };
    assert_eq!(&**data, &[1., 2., 3.]);
    assert_eq!(mask.bias(1, 7, 127, 2), 3.);
    assert_eq!(mask.bias(1, 7, 127, 3), f32::NEG_INFINITY);
}

#[test]
fn expanded_mask_axes_match_materialized_attention_and_padding() {
    // Include a short key axis. Even a zero key stride cannot expose
    // the last value, and a broadcast false must hide the entire row.
    let q = Owned::f32(&[2, 2, 3, 1], &[1.; 12]);
    let k = Owned::f32(&[2, 1, 5, 1], &[0.; 10]);
    let v = Owned::f32(&[2, 1, 5, 1], &[1., 2., 4., 8., 99., 3., 5., 7., 9., 99.]);
    let run = |mask: TensorView<'_>| {
        let mut out = Owned::zeros_f32(&[2, 2, 3, 1]);
        kernel(None, false, None, None, 0, 0.)
            .execute(&[q.view(), k.view(), v.view(), mask], &mut [out.view_mut()])
            .unwrap();
        out.to_f32()
    };
    for bits in 1..16 {
        let strides = std::array::from_fn::<_, 4, _>(|axis| {
            if bits & (1 << axis) == 0 {
                [24, 12, 4, 1][axis]
            } else {
                0
            }
        });
        let visible: Vec<_> = (0..48).map(|i| i % 3 != 0).collect();
        let bias: Vec<_> = (0..48).map(|i| (i % 7) as f32 - 3.).collect();
        let offsets = (0..48).map(|n| {
            let indices = [n / 24, n / 12 % 2, n / 4 % 3, n % 4];
            indices
                .into_iter()
                .zip(strides)
                .map(|(i, s)| i * s)
                .sum::<i64>() as usize
        });
        let shape = [2, 2, 3, 4];
        for (source, dense) in [
            (
                Owned::bool_(&shape, &visible),
                Owned::bool_(
                    &shape,
                    &offsets.clone().map(|i| visible[i]).collect::<Vec<_>>(),
                ),
            ),
            (
                Owned::f32(&shape, &bias),
                Owned::f32(
                    &shape,
                    &offsets.clone().map(|i| bias[i]).collect::<Vec<_>>(),
                ),
            ),
        ] {
            let mut view = source.view();
            view.strides = &strides;
            let actual = run(view);
            assert_eq!(actual, run(dense.view()), "broadcast axes {bits:04b}");
            assert!(actual.iter().all(|&v| v <= 9.001));
        }
    }
}

#[test]
fn expanded_key_run_uses_the_logical_width_and_query_index() {
    let source = Owned::bool_(&[2], &[false, true]);
    let mut view = source.view();
    view.shape = &[2, 7];
    view.strides = &[1, 0];
    let mut layout = MaskLayout::default();
    let compact = layout.compact(view, [1, 2, 2]).unwrap();
    let mask = Mask::read(&compact).unwrap();
    let bias = AttnMaskBias {
        mask: &mask,
        is_causal: false,
        extent: KeyExtent::Full { past: 0 },
        total_seq: 10,
    };
    assert_eq!(bias.key_prefix(10, 0..1), 0);
    assert_eq!(bias.key_prefix(10, 1..2), 7);
    assert_eq!(bias.key_prefix(5, 0..2), 5);
    let Mask::Bool { data, shape, keys } = &mask else {
        unreachable!()
    };
    let mut bounds = [(1, 9), (2, 10)];
    assert!(Mask::tighten_boolean(data, shape, 0, *keys, &mut bounds));
    assert_eq!(bounds, [(0, 0), (2, 7)]);
    for i in 0..2 {
        let mut row = [0.; 10];
        bias.add_row(0, 1, i, &mut row);
        for (j, value) in row.into_iter().enumerate() {
            assert_eq!(
                value,
                if i == 1 && j < 7 {
                    0.
                } else {
                    f32::NEG_INFINITY
                }
            );
        }
    }
    // Validate the declared dimensions before removing broadcast axes.
    view.strides = &[0, 0];
    assert!(layout.compact(view, [1, 2, 3]).is_err());
    view.shape = &[1, 1, 1, 1, 1];
    view.strides = &[0; 5];
    assert!(layout.compact(view, [1, 1, 1]).is_err());
}

#[test]
fn boolean_run_respects_windows_broadcast_padding_and_holes() {
    let mut data = [0u8; 512];
    data[257..330].fill(2);
    let run = |i, lo, hi| Mask::boolean_run(&data, &[1, 1, 2, 256], 3, i, lo, hi);
    assert_eq!(run(0, 0, 256), Some((0, 0)));
    assert_eq!(run(1, 0, 256), Some((1, 74)));
    assert_eq!(run(1, 5, 64), Some((5, 64)));
    data[300] = 0;
    assert_eq!(Mask::boolean_run(&data, &[2, 256], 0, 1, 1, 256), None);
    assert_eq!(Mask::boolean_run(&[1], &[], 0, 1, 8, 90), Some((8, 90)));
    assert_eq!(Mask::boolean_run(&[0], &[], 0, 1, 8, 90), Some((0, 0)));
}

#[test]
fn tightened_storage_bounds_match_explicit_visibility() {
    // Include short masks, holes that split only the union, queries
    // preceding the first key, and entirely hidden windows.
    for width in 0..=7 {
        for bits in 0..(1 << width) {
            let data = (0..width)
                .map(|i| ((bits >> i) & 1) as u8)
                .collect::<Vec<_>>();
            for left in [None, Some(0), Some(1), Some(4)] {
                let window = AttentionWindow { left, right: None };
                let original =
                    std::array::from_fn::<_, 9, _>(|i| window.key_range(i as i64 - 2, 7, true));
                let mut rows = original;
                let exact = Mask::tighten_boolean(&data, &[1, 1, 1, width], 0, width, &mut rows);
                let mut contiguous = true;
                for ((lo, hi), (start, end)) in original.into_iter().zip(rows) {
                    let visible = |j: usize| data.get(j) == Some(&1);
                    let expected = (lo..hi).filter(|&j| visible(j)).collect::<Vec<_>>();
                    contiguous &= expected.windows(2).all(|pair| pair[0] + 1 == pair[1]);
                    let actual = (start..end).filter(|&j| exact || visible(j));
                    assert!(actual.eq(expected));
                }
                assert_eq!(exact, contiguous);
            }
        }
    }
}

#[test]
fn padding_proofs_are_local_to_each_batch_and_preserve_late_holes() {
    let data = [0, 1, 1, 0, 1, 0, 1, 1];
    let mut rows = [(0, 3), (0, 4)];
    assert!(Mask::tighten_boolean(&data, &[2, 1, 1, 4], 0, 4, &mut rows));
    assert_eq!(rows, [(1, 3), (1, 3)]);
    let mut rows = [(0, 3), (0, 4)];
    assert!(!Mask::tighten_boolean(
        &data,
        &[2, 1, 1, 4],
        1,
        4,
        &mut rows
    ));
    assert_eq!(rows, [(0, 3), (0, 4)]);
    // A late hole keeps the bias callback. Previously narrowed rows
    // still contain every visible key.
    assert!(!Mask::tighten_boolean(&data, &[2, 4], 0, 4, &mut rows));
    assert_eq!(rows, [(1, 3), (0, 4)]);
    let mut long = [1; 8192];
    long[7000] = 0;
    assert_eq!(boolean_span(&long, 8157, 8192), Some((8157, 8192)));
    assert_eq!(boolean_span(&long, 0, 8192), None);
}

#[test]
fn boolean_key_prefix_keeps_holes_and_covers_every_stored_row() {
    let prefix = |shape: &[usize], data: &[u8], capacity| {
        AttnMaskBias {
            mask: &Mask::Bool {
                shape,
                keys: shape.last().copied().unwrap_or(usize::MAX),
                data: Cow::Borrowed(data),
            },
            is_causal: false,
            extent: KeyExtent::Full { past: 0 },
            total_seq: capacity,
        }
        .key_prefix(capacity, 0..shape.iter().rev().nth(1).copied().unwrap_or(1))
    };
    let rows = [0, 1, 0, 0, 0, 1, 0, 255, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for shape in [&[2, 1, 2, 5][..], &[1, 2, 2, 5], &[4, 5]] {
        assert_eq!(prefix(shape, &rows, 8), 3);
        assert_eq!(prefix(shape, &rows, 2), 2);
    }
    assert_eq!(prefix(&[], &[1], 8), 8);
    assert_eq!(prefix(&[1], &[1], 8), 1);
    assert_eq!(prefix(&[0], &[], 8), 0);
    assert_eq!(prefix(&[3], &[0; 3], 8), 0);
    let mut padded = [0; 2 * 193];
    padded[193 + 2] = 1;
    for index in [3, 63, 64, 65, 128, 192] {
        padded[index] = 1;
        assert_eq!(prefix(&[2, 193], &padded, 193), index + 1);
    }
}

#[test]
fn boolean_key_prefix_scans_the_requested_rows_in_every_plane() {
    let data = [
        1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1,
    ];
    let prefix = |shape: &[usize], queries| {
        AttnMaskBias {
            mask: &Mask::Bool {
                shape,
                keys: shape.last().copied().unwrap_or(usize::MAX),
                data: Cow::Borrowed(&data),
            },
            is_causal: false,
            extent: KeyExtent::Full { past: 0 },
            total_seq: 8,
        }
        .key_prefix(8, queries)
    };
    for shape in [[1, 2, 3, 4], [2, 1, 3, 4]] {
        assert_eq!(prefix(&shape, 0..1), 2);
        assert_eq!(prefix(&shape, 0..2), 3);
        assert_eq!(prefix(&shape, 2..3), 4);
    }
    assert_eq!(prefix(&[2, 3, 1, 4], 64..96), 4);
}

#[test]
fn longest_valid_prefix_bounds_every_lane_even_for_negative_positions() {
    let lengths = Owned::i64(&[2], &[53, 300]);
    let view = lengths.view();
    let mut bias = AttnMaskBias {
        mask: &Mask::None,
        is_causal: true,
        extent: KeyExtent::external(&view, 2, 380, 512, None).unwrap(),
        total_seq: 512,
    };
    assert_eq!(bias.key_prefix(512, 0..64), 0);
    assert_eq!(bias.key_prefix(512, 64..128), 48);
    assert_eq!(bias.key_prefix(512, 128..192), 112);
    assert_eq!(bias.key_prefix(64, 128..192), 64);
    assert_eq!(bias.key_prefix(512, 0..0), 0);
    bias.is_causal = false;
    assert_eq!(bias.key_prefix(512, 0..64), 300);
    let short = Mask::Float {
        data: Cow::Borrowed(&[0.]),
        shape: &[1],
        keys: 17,
    };
    bias.mask = &short;
    assert_eq!(bias.key_prefix(512, 0..64), 17);
}

#[test]
fn row_bias_matches_pointwise_broadcast_causal_and_padding() {
    let lengths = Owned::i64(&[2], &[1, 5]);
    let view = lengths.view();
    for shape in [&[][..], &[0], &[1], &[3, 4], &[2, 1, 7], &[2, 1, 3, 6]] {
        let len = shape.iter().product::<usize>();
        let floats: Vec<_> = (0..len).map(|v| v as f32 / 7.0 - 1.0).collect();
        let bytes: Vec<_> = (0..len).map(|v| if v % 3 == 1 { 0 } else { 255 }).collect();
        for mask in [
            Mask::None,
            Mask::Bool {
                data: Cow::Borrowed(&bytes),
                shape,
                keys: shape.last().copied().unwrap_or(usize::MAX),
            },
            Mask::Float {
                data: Cow::Borrowed(&floats),
                shape,
                keys: shape.last().copied().unwrap_or(usize::MAX),
            },
        ] {
            for is_causal in [false, true] {
                let bias = AttnMaskBias {
                    mask: &mask,
                    is_causal,
                    total_seq: 6,
                    extent: KeyExtent::external(&view, 2, 3, 6, None).unwrap(),
                };
                for start in 0..3 {
                    for end in start + 1..=3 {
                        let prefix = bias.key_prefix(6, start..end);
                        for b in 0..2 {
                            for h in 0..2 {
                                for i in start..end {
                                    for j in prefix..6 {
                                        assert_eq!(bias.at(b, h, i, j), f32::NEG_INFINITY);
                                    }
                                }
                            }
                        }
                    }
                }
                for b in 0..2 {
                    for h in 0..2 {
                        for i in 0..3 {
                            let mut row = [-0.0, 1.0, -2.5, 3.0, 0.0, f32::INFINITY];
                            let mut expected = row;
                            for (j, score) in expected.iter_mut().enumerate() {
                                *score += bias.at(b, h, i, j);
                            }
                            bias.add_row(b, h, i, &mut row);
                            assert_eq!(row.map(f32::to_bits), expected.map(f32::to_bits));
                        }
                    }
                }
            }
        }
    }
}

/// `concat_cache` moves bytes and must not reorder a single element. The
/// memcpy-per-plane form has to agree with the old stride-`dim` scatter
/// bit for bit, including the ragged cases (`dim = 1`, a single past step,
/// an empty past, multi-batch multi-head) where a plane-stride mistake
/// would still produce a plausible-looking buffer.
/// The two branches the bit-identity grid steps over: no past cache at all
/// (first decode step / prefill), and a degenerate shape that hits the
/// `plane == 0` early return. Both must still report the concatenated
/// sequence length rather than falling out with the source's.
#[test]
fn concat_cache_handles_the_absent_past_and_degenerate_shapes() {
    let cur = ramp(2, 3, 4, 5, 1000.0);
    let original = cur.data.as_ptr();
    let got = concat_cache(None, cur, "key", None).expect("no past is always valid");
    assert_eq!(
        got.data.as_ptr(),
        original,
        "no past must pass the current step through"
    );
    assert_eq!((got.batch, got.heads, got.seq, got.dim), (2, 3, 4, 5));

    for &(batch, heads, past_seq, cur_seq, dim) in &[
        (1, 1, 0, 0, 4),
        (1, 2, 3, 1, 0),
        (0, 2, 3, 1, 4),
        (1, 0, 3, 1, 4),
    ] {
        let past = ramp(batch, heads, past_seq, dim, 1.0);
        let cur = ramp(batch, heads, cur_seq, dim, 1000.0);
        let got = concat_cache(Some(&past), cur, "key", None).expect("degenerate shapes are valid");
        assert_eq!(
            got.seq,
            past_seq + cur_seq,
            "degenerate shape b={batch} h={heads} p={past_seq} c={cur_seq} d={dim} \
                 must still report the concatenated length"
        );
        assert_eq!(got.data.len(), batch * heads * (past_seq + cur_seq) * dim);
    }
}
