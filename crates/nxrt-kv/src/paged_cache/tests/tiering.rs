use super::*;

#[test]
fn tiered_eviction_moves_lru_hot_page_to_cold_and_preserves_f32_data() {
    let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::F32), 2);
    let seq = cache.create_sequence();
    let t0 = small_layers([1.0, 2.0, 3.0, 4.0]);
    let t1 = small_layers([5.0, 6.0, 7.0, 8.0]);
    let t2 = small_layers([9.0, 10.0, 11.0, 12.0]);

    cache.append_token_kv(seq, &borrowed_layers(&t0)).unwrap();
    cache.append_token_kv(seq, &borrowed_layers(&t1)).unwrap();
    let first_page = cache.page_table.get_sequence(seq).unwrap()[0];
    assert_eq!(cache.page_table.hot_used_count(), 2);

    cache.append_token_kv(seq, &borrowed_layers(&t2)).unwrap();

    assert_eq!(cache.page_table.pages[&first_page].residency(), Device::Cpu);
    assert_eq!(cache.page_table.hot_used_count(), 2);
    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(
        materialized.layers[0].key,
        [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0
        ]
    );
    assert_eq!(
        materialized.layers[0].value,
        [
            11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0
        ]
    );
}

#[test]
fn tiered_prefetch_promotes_cold_page_and_evicts_another_lru_hot_page() {
    let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::F32), 2);
    let seq = cache.create_sequence();
    for base in [1.0, 5.0, 9.0] {
        let token = small_layers([base, base + 1.0, base + 2.0, base + 3.0]);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
    }
    let pages = cache.page_table.get_sequence(seq).unwrap().to_vec();
    assert_eq!(cache.page_table.pages[&pages[0]].residency(), Device::Cpu);
    assert_eq!(cache.prefetch(seq, 0, 1).unwrap(), 1);

    assert_eq!(
        cache.page_table.pages[&pages[0]].residency(),
        Device::Gpu(0)
    );
    assert_eq!(cache.page_table.hot_used_count(), 2);
    assert!(
        pages[1..]
            .iter()
            .any(|page_id| cache.page_table.pages[page_id].residency() == Device::Cpu)
    );
}

#[test]
fn prefetch_requires_the_whole_range_to_fit_and_be_backed() {
    let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::F32), 2);
    let seq = cache.create_sequence();
    cache.append(seq, 3).unwrap();
    let pages = cache.page_table.get_sequence(seq).unwrap().to_vec();
    let evictions = cache.page_table.stats().hot_evictions;
    assert!(matches!(
        cache.prefetch(seq, 0, 3),
        Err(KvError::OutOfMemory {
            needed: 3,
            available: 2
        })
    ));
    assert_eq!(cache.page_table.stats().hot_evictions, evictions);
    assert_eq!(cache.page_table.pages[&pages[0]].residency(), Device::Cpu);
    // Page one is older than page two but belongs to the requested range.
    assert_eq!(cache.prefetch(seq, 0, 2).unwrap(), 1);
    assert_eq!(cache.page_table.pages[&pages[2]].residency(), Device::Cpu);
    assert_eq!(cache.prefetch(seq, 0, 2).unwrap(), 0);
    assert_eq!(cache.page_table.evict_lru_hot(None).unwrap(), pages[0]);
    cache.page_table.sequences.get_mut(&seq).unwrap().pop();
    assert!(matches!(
        cache.materialize_sequence_promoting(seq),
        Err(KvError::InvalidTensorShape(_))
    ));
    assert!(matches!(
        cache.materialize_sequence(seq),
        Err(KvError::InvalidTensorShape(_))
    ));
    assert!(matches!(
        cache.prefetch(seq, 2, 3),
        Err(KvError::InvalidTensorShape(_))
    ));
}

#[test]
fn prefetch_includes_pinned_sinks_and_rejects_the_evicted_gap() {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 5);
    let seq = cache.create_sequence();
    for i in 0..9 {
        cache
            .append_token_kv(seq, &borrowed_layers(&layers(i as f32)))
            .unwrap();
    }
    cache.apply_sliding_window_with_sinks(seq, 3, 2).unwrap();
    let expected = cache.materialize_sequence(seq).unwrap();
    assert_eq!(cache.preempt_sequence(seq).unwrap(), 3);
    assert!(matches!(
        cache.prefetch(seq, 1, 7),
        Err(KvError::PositionEvicted {
            position: 2,
            retained_start: 6
        })
    ));
    assert_eq!(cache.sequence_hot_pages(seq), 0);
    assert_eq!(cache.prefetch(seq, 0, 2).unwrap(), 1);
    assert_eq!(cache.preempt_sequence(seq).unwrap(), 1);
    assert_eq!(cache.materialize_sequence_promoting(seq).unwrap(), expected);
    assert_eq!(cache.sequence_hot_pages(seq), 3);
}

#[test]
fn tiered_lru_evicts_least_recently_accessed_hot_page() {
    let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::F32), 2);
    let seq = cache.create_sequence();
    let t0 = small_layers([1.0, 1.1, 1.2, 1.3]);
    let t1 = small_layers([2.0, 2.1, 2.2, 2.3]);
    let t2 = small_layers([3.0, 3.1, 3.2, 3.3]);
    cache.append_token_kv(seq, &borrowed_layers(&t0)).unwrap();
    cache.append_token_kv(seq, &borrowed_layers(&t1)).unwrap();
    let pages = cache.page_table.get_sequence(seq).unwrap().to_vec();

    cache.write_token_kv(seq, 0, &borrowed_layers(&t0)).unwrap();
    cache.append_token_kv(seq, &borrowed_layers(&t2)).unwrap();

    assert_eq!(
        cache.page_table.pages[&pages[0]].residency(),
        Device::Gpu(0)
    );
    assert_eq!(cache.page_table.pages[&pages[1]].residency(), Device::Cpu);
}

#[test]
fn half_pages_store_two_bytes_per_element_without_scales() {
    let config = small_config(KvDType::F16);
    let mut cache = PagedKvCache::new_with_tensor_config(config, 2);
    let seq = cache.create_sequence();
    let token = small_layers([1.0003, -0.003, 0.75, 65504.]);
    cache
        .append_token_kv(seq, &borrowed_layers(&token))
        .unwrap();
    let page = &cache.page_table.pages[&cache.page_table.get_sequence(seq).unwrap()[0]];
    let view = page.host_view().unwrap();
    assert!(view.data.is_empty() && view.quant_scales.is_empty());
    assert_eq!(view.f16_data.len(), config.f32_len_per_page());
    assert_eq!(page.allocated_bytes(), 2 * config.f32_len_per_page() as u64);
    let materialized = cache.materialize_sequence(seq).unwrap();
    let rounded = |v: &[f32]| {
        v.iter()
            .map(|&x| half::f16::from_f32(x).to_f32())
            .collect::<Vec<_>>()
    };
    for (layer, (key, value)) in materialized.layers.iter().zip(&token) {
        assert_eq!(layer.key, rounded(key));
        assert_eq!(layer.value, rounded(value));
    }
}

#[test]
fn int8_quantize_dequantize_round_trip_is_within_tolerance() {
    let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::Int8), 2);
    let seq = cache.create_sequence();
    let token = small_layers([-1.0, -0.25, 0.25, 1.0]);

    cache
        .append_token_kv(seq, &borrowed_layers(&token))
        .unwrap();

    let page_id = cache.page_table.get_sequence(seq).unwrap()[0];
    let page = &cache.page_table.pages[&page_id];
    let storage = page.host_view().expect("host store");
    assert!(storage.data.is_empty());
    assert_eq!(
        storage.quantized_data.len(),
        small_config(KvDType::Int8).f32_len_per_page()
    );
    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_close(&materialized.layers[0].key, &token[0].0, 0.05);
    assert_close(&materialized.layers[0].value, &token[0].1, 0.05);
}

#[test]
fn fp8_e4m3fn_round_trip_uses_per_component_head_scales() {
    let config = two_head_config(KvDType::Fp8E4M3Fn);
    let mut cache = PagedKvCache::new_with_tensor_config(config, 1);
    let seq = cache.create_sequence();
    let token = vec![(
        vec![-1.0, -0.3, 0.3, 1.0, -100.0, -30.0, 30.0, 100.0],
        vec![-2.0, -0.6, 0.6, 2.0, -200.0, -60.0, 60.0, 200.0],
    )];

    cache
        .append_token_kv(seq, &borrowed_layers(&token))
        .unwrap();

    let page_id = cache.page_table.get_sequence(seq).unwrap()[0];
    let page = &cache.page_table.pages[&page_id];
    let storage = page.host_view().expect("host store");
    assert!(storage.data.is_empty());
    assert!(storage.quantized_data.is_empty());
    assert_eq!(storage.fp8_data.len(), config.f32_len_per_page());
    assert_eq!(storage.quant_scales.len(), 4);
    assert_close(
        storage.quant_scales,
        &[1.0 / 448.0, 100.0 / 448.0, 2.0 / 448.0, 200.0 / 448.0],
        1.0e-7,
    );

    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_close(
        &materialized.layers[0].key,
        &[
            -1.0,
            -0.285_714_3,
            0.285_714_3,
            1.0,
            -100.0,
            -28.571_43,
            28.571_43,
            100.0,
        ],
        1.0e-5,
    );
    assert_close(
        &materialized.layers[0].value,
        &[
            -2.0,
            -0.571_428_6,
            0.571_428_6,
            2.0,
            -200.0,
            -57.142_86,
            57.142_86,
            200.0,
        ],
        1.0e-5,
    );
}

#[test]
fn fp8_e5m2_round_trip_is_within_format_error_bound() {
    let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::Fp8E5M2), 1);
    let seq = cache.create_sequence();
    let token = small_layers([-1.0, -0.3, 0.3, 1.0]);

    cache
        .append_token_kv(seq, &borrowed_layers(&token))
        .unwrap();

    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_close(
        &materialized.layers[0].key,
        &[-1.0, -0.285_714_3, 0.285_714_3, 1.0],
        1.0e-6,
    );
    assert_close(
        &materialized.layers[0].value,
        &[9.428_572, 9.428_572, 11.0, 11.0],
        1.0e-5,
    );
}

#[test]
fn scaled_kv_keeps_finite_extremes_through_fork_and_restore() {
    let tiny = f32::from_bits(1);
    let small = [0., tiny, -tiny, 0.];
    let large = [0., f32::MAX, -f32::MAX, 0.];
    for dtype in [KvDType::Int8, KvDType::Fp8E4M3Fn, KvDType::Fp8E5M2] {
        let config = PageTensorConfig {
            page_size: 2,
            ..small_config(dtype)
        };
        let mut cache = PagedKvCache::new_with_tensor_config(config, 3);
        let seq = cache.create_sequence();
        let row = LayerKv {
            key: &small,
            value: &large,
        };
        cache.append_token_kv(seq, &[row]).unwrap();
        let child = cache.fork(seq, 1).unwrap();
        cache
            .append_token_kv(
                child,
                &[LayerKv {
                    key: &large,
                    value: &small,
                }],
            )
            .unwrap();
        assert_eq!(cache.preempt_sequence(child).unwrap(), 1);
        assert_eq!(cache.restore_sequence(child).unwrap(), 1);
        let page = cache.page_table.get_sequence(child).unwrap()[0];
        let view = cache.page_table.pages()[&page].host_view().unwrap();
        assert!(
            view.quant_scales.iter().all(|s| s.is_finite() && *s > 0.),
            "{dtype:?}: {:?}",
            view.quant_scales
        );
        let parent = cache.materialize_sequence(seq).unwrap();
        let restored = cache.materialize_sequence(child).unwrap();
        let before = &parent.layers[0];
        let after = &restored.layers[0];
        assert_eq!(before.key, small, "{dtype:?}");
        assert_eq!(after.key[..4], before.key);
        assert_eq!(after.value[..4], before.value);
        assert_eq!(after.value[4..], small);
        assert_eq!(after.key[4..], before.value);
        // At the largest finite input a scale can round up. Moving it
        // down one representable step must still preserve the peak.
        for (&actual, expected) in before.value.iter().zip(large) {
            assert!(
                actual.is_finite() && (actual - expected).abs() <= expected.abs() * f32::EPSILON,
                "{dtype:?} reconstructed {expected} as {actual}"
            );
        }
    }
}

#[test]
fn precision_floors_preserve_range_and_mantissa_across_page_moves() {
    let config = small_config(KvDType::F16);
    let policy = KvQuantPolicy {
        key: KvComponentPolicy {
            per_layer: vec![LayerPrecisionRule {
                layers: vec![-1],
                min_precision: KvDType::BF16,
            }],
            ..Default::default()
        },
        ..Default::default()
    };
    let mut cache = PagedKvCache::new_with_quant_policy(config, &policy, 2).unwrap();
    let seq = cache.create_sequence();
    // The first value needs more mantissa than BF16. The second
    // exceeds the finite range of F16. Both are exactly representable in F32.
    let key = [1.000_976_6, 131_072., -1.000_976_6, -131_072.];
    let value = [0.1, 0.2, 0.3, 0.4];
    cache
        .append_token_kv(
            seq,
            &[LayerKv {
                key: &key,
                value: &value,
            }],
        )
        .unwrap();
    assert_eq!(cache.preempt_sequence(seq).unwrap(), 1);
    assert_eq!(cache.restore_sequence(seq).unwrap(), 1);
    let restored = cache.materialize_sequence(seq).unwrap();
    assert_eq!(restored.layers[0].key, key);
    assert_eq!(
        restored.layers[0].value,
        value.map(|v| half::f16::from_f32(v).to_f32())
    );
    assert_eq!(cache.page_table.bytes_per_page(), 4 * (4 + 2));
}

#[test]
fn precision_floors_preserve_mixed_sources_unless_explicitly_replaced() {
    use KvDType::*;
    let source = KvQuantConfig::paired(BF16, Fp8E4M3FnUnit, 2);
    assert_eq!(
        source
            .clone()
            .with_policy(&KvQuantPolicy::default())
            .unwrap(),
        source
    );
    let policy = KvQuantPolicy {
        key: KvComponentPolicy {
            default: Some((Int8, crate::KvErrorBound::EXACT)),
            per_layer: vec![LayerPrecisionRule {
                layers: vec![-1],
                min_precision: F32,
            }],
        },
        ..Default::default()
    };
    let plan = source.with_policy(&policy).unwrap();
    assert_eq!(
        plan.layer(0).unwrap(),
        crate::LayerKvDType {
            key: Int8,
            value: Fp8E4M3FnUnit
        }
    );
    assert_eq!(
        plan.layer(1).unwrap(),
        crate::LayerKvDType {
            key: F32,
            value: Fp8E4M3FnUnit
        }
    );
}

#[test]
fn precision_floors_are_independent_of_order_and_scale_convention() {
    use KvDType::*;
    let resolve = |first, second| {
        let policy = KvQuantPolicy {
            key: KvComponentPolicy {
                per_layer: [first, second]
                    .into_iter()
                    .map(|min_precision| LayerPrecisionRule {
                        layers: vec![0],
                        min_precision,
                    })
                    .collect(),
                ..Default::default()
            },
            ..Default::default()
        };
        KvQuantConfig::homogeneous(Fp8E4M3FnUnit, 1)
            .with_policy(&policy)
            .unwrap()
            .layer(0)
            .unwrap()
    };
    for (a, b, expected) in [
        (F16, BF16, F32),
        (Fp8E4M3FnUnit, Fp8E4M3Fn, F32),
        (Fp8E5M2, Fp8E4M3Fn, F32),
        (Fp8E4M3FnUnit, F16, F16),
        (BF16, BF16, BF16),
    ] {
        let resolved = resolve(a, b);
        assert_eq!(resolved, resolve(b, a), "{a:?} and {b:?}");
        assert_eq!(resolved.key, expected);
        assert_eq!(resolved.value, Fp8E4M3FnUnit);
    }
}

#[test]
fn runtime_precision_policy_honors_overrides_and_high_precision_layers() {
    let policy = KvQuantPolicy {
        key: KvComponentPolicy {
            default: Some((KvDType::Fp8E5M2, crate::KvErrorBound::EXACT)),
            per_layer: vec![LayerPrecisionRule {
                layers: vec![1],
                min_precision: KvDType::F32,
            }],
        },
        value: KvComponentPolicy::default(),
        high_precision_layers: vec![0, -1],
        quantization_axis: KvQuantAxis::PerToken,
    };

    let quant = KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, 4)
        .with_policy(&policy)
        .unwrap();
    assert_eq!(
        quant.layer(0),
        Some(crate::LayerKvDType {
            key: KvDType::F32,
            value: KvDType::F32,
        })
    );
    assert_eq!(
        quant.layer(1),
        Some(crate::LayerKvDType {
            key: KvDType::F32,
            value: KvDType::Fp8E4M3Fn,
        })
    );
    assert_eq!(
        quant.layer(2),
        Some(crate::LayerKvDType {
            key: KvDType::Fp8E5M2,
            value: KvDType::Fp8E4M3Fn,
        })
    );
    assert_eq!(
        quant.layer(3),
        Some(crate::LayerKvDType {
            key: KvDType::F32,
            value: KvDType::F32,
        })
    );
    assert_eq!(
        KvDType::from_metadata_name("float16").unwrap(),
        KvDType::F16
    );
}
