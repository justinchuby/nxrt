use super::*;
use crate::{KvComponentPolicy, KvDType, KvErrorBound};

const ONES: [f32; 4] = [1., 0., 1., 0.];
const INEXACT: [f32; 4] = [1., 0., 1., 0.12345];

fn cache(dtype: KvDType, bound: KvErrorBound) -> PagedKvCache {
    let policy = KvQuantPolicy {
        value: KvComponentPolicy {
            default: Some((dtype, bound)),
            ..Default::default()
        },
        ..Default::default()
    };
    let plan = KvQuantConfig::homogeneous(KvDType::F32, 2)
        .with_policy(&policy)
        .unwrap()
        .with_policy(&KvQuantPolicy::default())
        .unwrap();
    assert_eq!(plan.error_bound(KvKind::Key), None);
    assert_eq!(plan.error_bound(KvKind::Value), Some(bound));
    PagedKvCache::new_with_layer_quant_config(2, vec![LayerTensorConfig::new(2, 2); 2], plan, 4)
        .unwrap()
}

fn row(value: &[f32; 4]) -> LayerKv<'_> {
    LayerKv {
        key: &INEXACT,
        value,
    }
}

#[test]
fn reject_late_loss_before_cow_or_overwriting_any_layer() {
    for dtype in [
        KvDType::Int8,
        KvDType::Fp8E4M3Fn,
        KvDType::Fp8E5M2,
        KvDType::Fp8E4M3FnUnit,
        KvDType::F16,
        KvDType::BF16,
    ] {
        let mut cache = cache(dtype, KvErrorBound::EXACT);
        let s = cache.create_sequence();
        cache.append_token_kv(s, &[row(&ONES), row(&ONES)]).unwrap();
        let original = cache.materialize_sequence(s).unwrap();
        let page = cache.page_table.get_sequence(s).unwrap()[0];
        let child = cache.fork(s, 1).unwrap();
        for target in [child, s] {
            let replacement = [
                LayerKv {
                    key: &[7.; 4],
                    value: &ONES,
                },
                row(&INEXACT),
            ];
            for position in [0, 1] {
                let error = cache
                    .write_token_kv(target, position, &replacement)
                    .unwrap_err();
                assert!(
                    matches!(error, KvError::QuantizationBoundExceeded {
                    layer: 1, kind: KvKind::Value, head: 1, channel: 1, dtype: actual, ..
                } if actual == dtype),
                    "{error}"
                );
                assert!(error.to_string().contains("higher precision"));
                assert_eq!(cache.page_table.get_sequence(target).unwrap(), &[page]);
                assert_eq!(cache.materialize_sequence(target).unwrap(), original);
            }
            if target == child {
                cache.remove(child).unwrap();
            }
        }
    }
}

#[test]
fn failed_layer_can_retry_or_discard_the_tentative_page() {
    let mut cache = cache(KvDType::F16, KvErrorBound::EXACT);
    let parent = cache.create_sequence();
    cache
        .append_token_kv(parent, &[row(&ONES), row(&ONES)])
        .unwrap();
    let child = cache.fork(parent, 1).unwrap();
    let pages = cache.page_table.live_page_counts();
    for retry in [false, true] {
        let mut token = cache.begin_token(child).unwrap();
        token.append_layer(row(&ONES)).unwrap();
        assert!(matches!(
            token.append_layer(row(&INEXACT)),
            Err(KvError::QuantizationBoundExceeded { layer: 1, .. })
        ));
        assert_eq!(token.written(), 1);
        if retry {
            token.append_layer(row(&ONES)).unwrap();
            token.finish().unwrap();
        } else {
            drop(token);
            assert_eq!(cache.page_table.live_page_counts(), pages);
            assert_eq!(cache.len(child).unwrap(), 1);
            assert_eq!(
                cache.page_table.get_sequence(parent),
                cache.page_table.get_sequence(child)
            );
        }
    }
    assert_eq!(cache.len(parent).unwrap(), 1);
    assert_eq!(cache.len(child).unwrap(), 2);
}

#[test]
fn bounds_are_inclusive_and_reject_nonfinite_conversions() {
    for bad in [f32::NAN, f32::INFINITY, -1.] {
        assert!(KvErrorBound::new(bad, 0.).is_err());
        assert!(KvErrorBound::new(0., bad).is_err());
    }
    // Exactly half an F16 ulp above 1.0, rounds back to 1.0.
    let delta = 1. / 2048.;
    for (abs, rel, ok) in [
        (delta, 0., true),
        (delta / 2., delta / 2., true),
        (0., delta / 2., false),
    ] {
        let mut cache = cache(KvDType::F16, KvErrorBound::new(abs, rel).unwrap());
        let seq = cache.create_sequence();
        for bad in [f32::NAN, f32::INFINITY, f32::MAX] {
            assert!(
                cache
                    .append_token_kv(seq, &[row(&[bad; 4]), row(&ONES)])
                    .is_err()
            );
            assert_eq!(cache.page_table.live_page_counts(), (0, 0));
        }
        let result = cache.append_token_kv(seq, &[row(&[1. + delta; 4]), row(&ONES)]);
        assert_eq!(result.is_ok(), ok, "{result:?}");
        assert_eq!(cache.len(seq).unwrap(), usize::from(ok));
        if ok {
            assert_eq!(
                cache.materialize_sequence(seq).unwrap().layers[0].value,
                [1.; 4]
            );
        }
    }
}

#[test]
fn leased_pool_preserves_key_bound_and_refuses_unchecked_growth() {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};
    let layers = vec![LayerTensorConfig::new(2, 2)];
    let policy = KvQuantPolicy {
        key: KvComponentPolicy {
            default: Some((KvDType::Int8, KvErrorBound::new(0.001, 0.).unwrap())),
            ..Default::default()
        },
        ..Default::default()
    };
    let plan = KvQuantConfig::homogeneous(KvDType::F32, 1)
        .with_policy(&policy)
        .unwrap();
    // Two tokens of four INT8 keys, two scales and four FP32 values each.
    let bytes = 2 * (4 + 2 * 4 + 4 * 4);
    assert_eq!(
        PageTable::planned_pool_bytes(2, 1, &layers, Some(&plan)),
        bytes
    );
    let open = |plan, budget| {
        PagedKvCache::new_leased(
            2,
            plan,
            layers.clone(),
            1,
            &LedgerGovernor::new(LeaseLedger::new(0, budget, 0)),
            Tier::Host,
            HolderId::new(1),
        )
    };
    assert!(matches!(
        PagedKvCache::new_with_layer_quant_config(0, layers.clone(), plan.clone(), 1),
        Err(KvError::InvalidTensorShape(_))
    ));
    assert!(matches!(
        PagedKvCache::new_with_quant_config(
            PageTensorConfig {
                num_layers: 1,
                num_kv_heads: 2,
                head_dim: 2,
                page_size: 0,
                dtype: KvDType::F32
            },
            plan.clone(),
            1
        ),
        Err(KvError::InvalidTensorShape(_))
    ));
    let mismatch = KvQuantConfig::homogeneous(KvDType::F16, 0);
    assert_eq!(
        PageTable::planned_pool_bytes(2, 1, &layers, Some(&mismatch)),
        u64::MAX
    );
    assert!(matches!(
        open(mismatch, 0),
        Err(KvError::InvalidQuantizationConfig(_))
    ));
    assert!(matches!(
        open(plan.clone(), bytes - 1),
        Err(KvError::PoolNotLeased(_))
    ));
    let mut cache = open(plan.clone(), bytes).unwrap();
    assert_eq!(cache.pool_lease_bytes(), Some(bytes));
    assert_eq!(cache.page_table.quant_config(), Some(&plan));
    let seq = cache.create_sequence();
    cache.append(seq, 0).unwrap();
    assert!(
        cache
            .append(seq, 1)
            .unwrap_err()
            .to_string()
            .contains("append_token_kv")
    );
    assert!(matches!(
        cache.append_token_kv(seq, &[row(&ONES)]),
        Err(KvError::QuantizationBoundExceeded {
            kind: KvKind::Key,
            ..
        })
    ));
    assert_eq!(cache.page_table.live_page_counts(), (0, 0));
    let key = [1., 0.0005, 1., 0.];
    cache
        .append_token_kv(
            seq,
            &[LayerKv {
                key: &key,
                value: &INEXACT,
            }],
        )
        .unwrap();
    let restored = cache.materialize_sequence(seq).unwrap();
    assert_eq!(restored.layers[0].key, ONES);
    assert_eq!(restored.layers[0].value, INEXACT);
}

#[test]
fn boundary_matches_the_actual_stored_values_for_each_codec() {
    for dtype in [
        KvDType::F16,
        KvDType::BF16,
        KvDType::Fp8E4M3FnUnit,
        KvDType::Int8,
        KvDType::Fp8E4M3Fn,
        KvDType::Fp8E5M2,
    ] {
        // Two heads with different scales. Measure against actual pages
        // produced without a conversion policy, independently of the check.
        let values = [1., 0.12345, -2., 0.34567];
        let mut raw = PagedKvCache::new_with_layer_quant_config(
            2,
            vec![LayerTensorConfig::new(2, 2); 2],
            KvQuantConfig::paired(KvDType::F32, dtype, 2),
            1,
        )
        .unwrap();
        let id = raw.create_sequence();
        raw.append_token_kv(id, &[row(&values), row(&values)])
            .unwrap();
        let expected = raw.materialize_sequence(id).unwrap();
        let error = values
            .iter()
            .zip(&expected.layers[0].value)
            .map(|(a, b)| (a - b).abs())
            .fold(0_f32, f32::max);
        assert!(error > 0.);
        for limit in [error.next_down(), error] {
            let mut checked = cache(dtype, KvErrorBound::new(limit, 0.).unwrap());
            let id = checked.create_sequence();
            let result = checked.append_token_kv(id, &[row(&values), row(&values)]);
            if limit < error {
                assert!(
                    matches!(result, Err(KvError::QuantizationBoundExceeded { .. })),
                    "{dtype:?}"
                );
                assert_eq!(checked.len(id).unwrap(), 0);
            } else {
                result.unwrap();
                checked.preempt_sequence(id).unwrap();
                checked.restore_sequence(id).unwrap();
                assert_eq!(checked.materialize_sequence(id).unwrap(), expected);
            }
        }
    }
}
