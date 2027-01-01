use super::{RoutingScratch, reference_routing_weights};

fn assert_selection_bits(actual: &[(usize, f32)], expected: &[(usize, f32)]) {
    assert_eq!(actual.len(), expected.len());
    for (position, ((actual_expert, actual_weight), (expert, weight))) in
        actual.iter().zip(expected).enumerate()
    {
        assert_eq!(actual_expert, expert, "selection {position}");
        assert_eq!(
            actual_weight.to_bits(),
            weight.to_bits(),
            "weight {position}"
        );
    }
}

#[test]
fn borrowed_routing_rejects_incomplete_storage_before_mutating_it() {
    let mut indices = [91usize; 4];
    let mut exps = [37f32; 4];
    let mut selected = [(99usize, 13f32); 2];
    let logits = [f32::NAN; 4];
    let error = super::RoutingBuffers::new(&mut indices, &mut exps, &mut selected[..1])
        .weights(&logits, None, 2, true)
        .unwrap_err();
    assert!(
        error.to_string().contains("selected routes (expected 2)"),
        "{error}"
    );
    assert_eq!(indices, [91; 4]);
    assert_eq!(exps, [37.; 4]);
    assert_eq!(selected, [(99, 13.); 2]);
    let error = super::RoutingBuffers::new(&mut indices, &mut [], &mut selected)
        .weights(&logits, Some(&[1.; 3]), 2, true)
        .unwrap_err();
    assert!(
        error.to_string().contains("aggregation length Some(3)"),
        "{error}"
    );
    assert_eq!(indices, [91; 4]);
    assert_eq!(selected, [(99, 13.); 2]);
}

#[test]
fn reused_routing_preserves_reference_bits_across_geometry_and_special_values() {
    let mut scratch = RoutingScratch::default();
    let patterns = [
        vec![2., 2., -0., 0., -2., 1.],
        vec![f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -f32::MAX],
        vec![
            f32::from_bits(0x7fc0_0001),
            0.,
            f32::from_bits(0xffc0_0051),
            -0.,
        ],
        vec![f32::NEG_INFINITY],
        vec![f32::INFINITY],
    ];
    // Grow, shrink, regrow and switch aggregation modes on the same owner.
    for width in [0usize, 1, 7, 65, 257, 2, 16, 0, 257, 1] {
        for pattern in &patterns {
            let logits: Vec<_> = (0..width).map(|i| pattern[i % pattern.len()]).collect();
            let zeros = vec![0.; width];
            let weights: Vec<_> = (0..width)
                .map(|i| [1., -1., 0., -0., f32::INFINITY, f32::from_bits(0x7fc0_0032)][i % 6])
                .collect();
            for k in [0, 1, width / 2, width, width + 5, usize::MAX] {
                for normalize in [false, true] {
                    for aggregation in [None, Some(zeros.as_slice()), Some(weights.as_slice())] {
                        let expected =
                            reference_routing_weights(&logits, aggregation, k, normalize);
                        let selected = scratch.weights(&logits, aggregation, k, normalize).unwrap();
                        assert_eq!(selected.len(), k.min(width));
                        assert_selection_bits(selected, &expected);
                        // BlockQuantizedMoE consumes expert-sorted selections.
                        // That mutation must not leak into the next score order.
                        selected.sort_unstable_by_key(|&(expert, _)| expert);
                        assert_selection_bits(
                            scratch.weights(&logits, aggregation, k, normalize).unwrap(),
                            &expected,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn routing_matches_sorted_reference_for_permuted_bits_and_selection_boundaries() {
    let mut scratch = RoutingScratch::default();
    let mut seed = 0x91e1_0da5u32;
    for width in [0usize, 1, 2, 8, 17, 64, 257, 1024] {
        let mut logits = Vec::with_capacity(width);
        for _ in 0..width {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            logits.push(f32::from_bits(seed));
        }
        if width > 7 {
            logits[..8].copy_from_slice(&[
                f32::from_bits(0x7fc0_0032),
                f32::from_bits(0xffc0_0021),
                f32::INFINITY,
                f32::NEG_INFINITY,
                0.,
                -0.,
                1.,
                1.,
            ]);
        }
        let aggregation: Vec<_> = (0..width).map(|i| [1., -1., 0., 0.25][i % 4]).collect();
        let ks: Vec<_> = if width < 18 {
            (0..=width + 1).collect()
        } else {
            vec![0, 1, 2, width / 2, width - 1, width, width + 1]
        };
        for k in ks {
            for normalize in [false, true] {
                for weights in [None, Some(aggregation.as_slice())] {
                    let expected = reference_routing_weights(&logits, weights, k, normalize);
                    assert_selection_bits(
                        scratch.weights(&logits, weights, k, normalize).unwrap(),
                        &expected,
                    );
                }
            }
        }
    }
}

#[test]
fn routing_keeps_total_order_ties_signed_zero_and_zero_denominator() {
    let mut scratch = RoutingScratch::default();
    let logits = [2., 2., -0., 0., f32::NEG_INFINITY];
    let weights = [1., -1., 7., -7., 0.];
    assert_selection_bits(
        scratch.weights(&logits, Some(&weights), 5, false).unwrap(),
        &[(0, 1.), (1, -1.), (3, -7.), (2, 7.), (4, 0.)],
    );
    assert_selection_bits(
        scratch.weights(&logits, Some(&weights), 2, true).unwrap(),
        &[(0, 0.), (1, 0.)],
    );
    let logits = [
        f32::from_bits(0x7fc0_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0xffc0_0001),
        0.,
        -0.,
    ];
    let ones = [1.; 6];
    let selected = scratch.weights(&logits, Some(&ones), 6, false).unwrap();
    assert_eq!(
        selected.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
        [0, 1, 4, 5, 2, 3]
    );
}
