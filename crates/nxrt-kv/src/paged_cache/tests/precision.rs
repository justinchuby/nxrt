use super::*;

#[test]
fn high_precision_layer_storage_bypasses_fp8_quantization() {
    let config = PageTensorConfig {
        num_layers: 2,
        num_kv_heads: 1,
        head_dim: 4,
        page_size: 1,
        dtype: KvDType::Fp8E4M3Fn,
    };
    let policy = KvQuantPolicy {
        high_precision_layers: vec![1],
        ..KvQuantPolicy::default()
    };
    let mut cache = PagedKvCache::new_with_quant_policy(config, &policy, 1).unwrap();
    let seq = cache.create_sequence();
    let token = vec![
        (vec![0.1, 0.2, 0.3, 0.4], vec![1.1, 1.2, 1.3, 1.4]),
        (vec![10.1, 10.2, 10.3, 10.4], vec![11.1, 11.2, 11.3, 11.4]),
    ];

    cache
        .append_token_kv(seq, &borrowed_layers(&token))
        .unwrap();

    let page_id = cache.page_table.get_sequence(seq).unwrap()[0];
    let page = &cache.page_table.pages[&page_id];
    let storage = page.host_view().expect("host store");
    assert_eq!(storage.data.len(), 8);
    assert_eq!(storage.fp8_data.len(), 8);
    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.layers[1].key, token[1].0);
    assert_eq!(materialized.layers[1].value, token[1].1);
    assert_close(&materialized.layers[0].key, &token[0].0, 0.025);
    assert_close(&materialized.layers[0].value, &token[0].1, 0.1);
}

#[test]
fn int8_quantized_append_materialize_across_pages() {
    let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::Int8), 1);
    let seq = cache.create_sequence();
    let tokens = [
        small_layers([0.0, 0.2, 0.4, 0.6]),
        small_layers([0.8, 1.0, 1.2, 1.4]),
    ];
    for token in &tokens {
        cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
    }

    let pages = cache.page_table.get_sequence(seq).unwrap();
    assert_eq!(pages.len(), 2);
    assert!(
        pages
            .iter()
            .any(|id| cache.page_table.pages[id].residency() == Device::Cpu)
    );
    let materialized = cache.materialize_sequence(seq).unwrap();
    let expected_key = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4];
    let expected_value = [10.0, 10.2, 10.4, 10.6, 10.8, 11.0, 11.2, 11.4];
    assert_close(&materialized.layers[0].key, &expected_key, 0.05);
    assert_close(&materialized.layers[0].value, &expected_value, 0.05);
}

/// Regression test for the fp8 page-scaling bug: filling a whole multi-token
/// page must not requantize tokens that were already stored. This is the test
/// the previous `page_size = 1` fp8 tests could never exercise.
#[test]
fn fp8_full_page_never_requantizes_previously_stored_tokens() {
    let config = full_page_config(KvDType::Fp8E4M3Fn, 16);
    let mut cache = PagedKvCache::new_with_tensor_config(config, 2);
    let seq = cache.create_sequence();
    let tokens = spread_magnitude_tokens();
    for token in &tokens {
        cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
    }
    // A single physical page holds the entire sequence.
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
    let materialized = cache.materialize_sequence(seq).unwrap();

    // Every entry stays within a single E4M3 round-trip (3 mantissa bits ->
    // <=6.25% per normal value); the old code drove token 0 to ~33% error.
    let mut expected_key = Vec::new();
    let mut expected_value = Vec::new();
    for token in &tokens {
        expected_key.extend_from_slice(&token[0].0);
        expected_value.extend_from_slice(&token[0].1);
    }
    assert_relative_error_bounded(&materialized.layers[0].key, &expected_key, 0.07);
    assert_relative_error_bounded(&materialized.layers[0].value, &expected_value, 0.07);

    // Token 0's `1.061` is preserved, not the 1.41143 the old design produced.
    assert!((materialized.layers[0].key[0] - 1.061).abs() < 0.07);

    // Stronger invariant: a stored token is byte-identical whether or not
    // later tokens were appended, proving stored data is never touched again.
    let mut isolated = PagedKvCache::new_with_tensor_config(config, 2);
    let iso_seq = isolated.create_sequence();
    isolated
        .append_token_kv(iso_seq, &borrowed_layers(&tokens[0]))
        .unwrap();
    let iso = isolated.materialize_sequence(iso_seq).unwrap();
    assert_eq!(
        &materialized.layers[0].key[0..4],
        iso.layers[0].key.as_slice()
    );
    assert_eq!(
        &materialized.layers[0].value[0..4],
        iso.layers[0].value.as_slice()
    );
}

/// Same invariant for the int8 path: a full multi-token page keeps every
/// entry within its per-token error bound and never rewrites stored tokens.
#[test]
fn int8_full_page_error_is_bounded_and_stable() {
    let config = full_page_config(KvDType::Int8, 8);
    let mut cache = PagedKvCache::new_with_tensor_config(config, 2);
    let seq = cache.create_sequence();
    let tokens: Vec<_> = (0..8)
        .map(|i| {
            let magnitude = if i == 0 { 1.0 } else { 2.0_f32.powi(i + 8) };
            vec![(
                vec![
                    magnitude,
                    magnitude * 0.9,
                    -magnitude * 0.8,
                    magnitude * 0.95,
                ],
                vec![
                    magnitude * 1.1,
                    -magnitude,
                    magnitude * 0.85,
                    magnitude * 0.7,
                ],
            )]
        })
        .collect();
    for token in &tokens {
        cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
    }
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
    let materialized = cache.materialize_sequence(seq).unwrap();

    let mut expected_key = Vec::new();
    for token in &tokens {
        expected_key.extend_from_slice(&token[0].0);
    }
    // int8 keeps ~7 bits of precision per token -> <1% per entry.
    assert_relative_error_bounded(&materialized.layers[0].key, &expected_key, 0.01);

    let mut isolated = PagedKvCache::new_with_tensor_config(config, 2);
    let iso_seq = isolated.create_sequence();
    isolated
        .append_token_kv(iso_seq, &borrowed_layers(&tokens[0]))
        .unwrap();
    let iso = isolated.materialize_sequence(iso_seq).unwrap();
    assert_eq!(
        &materialized.layers[0].key[0..4],
        iso.layers[0].key.as_slice()
    );
}

#[test]
fn runtime_policy_rejects_per_channel_quantization_axis() {
    let per_channel = KvQuantPolicy {
        quantization_axis: KvQuantAxis::PerChannel,
        ..KvQuantPolicy::default()
    };
    assert!(matches!(
        KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, 2).with_policy(&per_channel),
        Err(KvError::UnsupportedQuantizationAxis(axis)) if axis == "per_channel"
    ));

    // per_token, which is the default, remains accepted.
    let per_token = KvQuantPolicy::default();
    assert!(
        KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, 2)
            .with_policy(&per_token)
            .is_ok()
    );
}

#[test]
fn tensor_write_rejects_unconfigured_invalid_shape_and_position() {
    let mut unconfigured = PagedKvCache::new(2, 1);
    let seq = unconfigured.create_sequence();
    let token = layers(0.0);
    assert!(matches!(
        unconfigured.append_token_kv(seq, &borrowed_layers(&token)),
        Err(KvError::TensorStorageNotConfigured)
    ));

    let mut cache = PagedKvCache::new_with_tensor_config(config(), 2);
    let seq = cache.create_sequence();
    let missing_layer = &borrowed_layers(&token)[..1];
    assert!(matches!(
        cache.append_token_kv(seq, missing_layer),
        Err(KvError::InvalidTensorShape("wrong number of layers"))
    ));

    let malformed = vec![
        LayerKv {
            key: &[1.0],
            value: &[1.0],
        },
        LayerKv {
            key: &[1.0],
            value: &[1.0],
        },
    ];
    assert!(matches!(
        cache.append_token_kv(seq, &malformed),
        Err(KvError::InvalidTensorShape(_))
    ));
    assert!(matches!(
        cache.write_token_kv(seq, 1, &borrowed_layers(&token)),
        Err(KvError::InvalidPosition {
            position: 1,
            length: 0
        })
    ));
}

#[test]
fn int8_rewrite_after_fork_is_copy_on_write() {
    let mut cache = PagedKvCache::new_with_tensor_config(small_config(KvDType::Int8), 2);
    let source = cache.create_sequence();
    let original = small_layers([-1.0, -0.5, 0.5, 1.0]);
    cache
        .append_token_kv(source, &borrowed_layers(&original))
        .unwrap();
    let forked = cache.fork(source, 1).unwrap();
    let replacement = small_layers([2.0, 3.0, 4.0, 5.0]);

    cache
        .write_token_kv(forked, 0, &borrowed_layers(&replacement))
        .unwrap();

    let source_page = cache.page_table.get_sequence(source).unwrap()[0];
    let forked_page = cache.page_table.get_sequence(forked).unwrap()[0];
    assert_ne!(source_page, forked_page);
    assert_close(
        &cache.materialize_sequence(source).unwrap().layers[0].key,
        &original[0].0,
        0.05,
    );
    assert_close(
        &cache.materialize_sequence(forked).unwrap().layers[0].key,
        &replacement[0].0,
        0.05,
    );
}

#[test]
fn eviction_and_prefetch_cover_empty_and_invalid_ranges() {
    for policy in [
        EvictionPolicy::Lru,
        EvictionPolicy::Priority,
        EvictionPolicy::LayerAware,
    ] {
        let mut cache = PagedKvCache::new(1, 2);
        let seq = cache.create_sequence();
        cache.append(seq, 2).unwrap();
        assert_eq!(cache.evict(policy, 3), 2);
    }

    let mut cache = PagedKvCache::new(2, 1);
    let seq = cache.create_sequence();
    cache.append(seq, 1).unwrap();
    assert_eq!(cache.prefetch(seq, 1, 1).unwrap(), 0);
    assert!(matches!(
        cache.prefetch(seq, 1, 0),
        Err(KvError::InvalidPosition {
            position: 0,
            length: 1
        })
    ));
    assert!(matches!(
        cache.prefetch(seq, 0, 2),
        Err(KvError::InvalidPosition {
            position: 2,
            length: 1
        })
    ));
}

#[test]
fn preempt_then_restore_keeps_kv_bit_identical() {
    let configs = heterogeneous_layer_configs();
    // page_size 2 with 5 tokens spans multiple pages, so preemption must
    // move every backing page — not just the tail.
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
    let seq = cache.create_sequence();
    let tokens = (0..5)
        .map(|t| hetero_token(&configs, t))
        .collect::<Vec<_>>();
    for token in &tokens {
        cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
    }
    let before = cache.materialize_sequence(seq).unwrap();
    let page_count = cache.page_table.get_sequence(seq).unwrap().len();
    assert!(page_count > 1, "test should exercise multiple pages");
    assert_eq!(cache.sequence_hot_pages(seq), page_count);

    // Preempt: every exclusively-owned page leaves the hot tier.
    let demoted = cache.preempt_sequence(seq).unwrap();
    assert_eq!(demoted, page_count);
    assert_eq!(cache.sequence_hot_pages(seq), 0);

    // KV is fully readable while cold and byte-identical to before.
    let while_cold = cache.materialize_sequence(seq).unwrap();
    assert_eq!(while_cold, before);

    // Restore: pages return to the hot tier, KV still byte-identical.
    let promoted = cache.restore_sequence(seq).unwrap();
    assert_eq!(promoted, page_count);
    assert_eq!(cache.sequence_hot_pages(seq), page_count);
    let after = cache.materialize_sequence(seq).unwrap();
    assert_eq!(after, before);

    let mut uninterrupted =
        PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
    let reference = uninterrupted.create_sequence();
    let next = hetero_token(&configs, tokens.len());
    for token in tokens.iter().chain(std::iter::once(&next)) {
        uninterrupted
            .append_token_kv(reference, &borrowed_layers(token))
            .unwrap();
    }
    cache.append_token_kv(seq, &borrowed_layers(&next)).unwrap();
    assert_eq!(
        cache.materialize_sequence(seq).unwrap(),
        uninterrupted.materialize_sequence(reference).unwrap()
    );
}

#[test]
fn preempt_leaves_shared_prefix_pages_resident() {
    let configs = heterogeneous_layer_configs();
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
    let seq = cache.create_sequence();
    for token in (0..4).map(|t| hetero_token(&configs, t)) {
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
    }
    // Pin the first page as if it were a retained shared prefix.
    let shared_page = cache.page_table.get_sequence(seq).unwrap()[0];
    assert!(cache.page_table.retain(shared_page));

    let hot_before = cache.sequence_hot_pages(seq);
    let demoted = cache.preempt_sequence(seq).unwrap();
    // The shared page stays resident; only the exclusively-owned pages move.
    assert_eq!(demoted, hot_before - 1);
    assert!(matches!(
        cache
            .page_table
            .pages
            .get(&shared_page)
            .unwrap()
            .residency(),
        Device::Gpu(_)
    ));
}

#[test]
fn preempt_and_restore_are_noops_for_empty_sequence() {
    let mut cache = PagedKvCache::new(2, 4);
    let seq = cache.create_sequence();
    assert_eq!(cache.preempt_sequence(seq).unwrap(), 0);
    assert_eq!(cache.restore_sequence(seq).unwrap(), 0);
}

#[test]
fn preempt_unknown_sequence_errors() {
    let mut cache = PagedKvCache::new(2, 4);
    assert!(matches!(
        cache.preempt_sequence(999),
        Err(KvError::SequenceNotFound(999))
    ));
}

#[test]
fn head_token_row_borrows_pages_in_place_across_boundaries() {
    // config(): 2 layers, 2 kv heads, head_dim 3, page_size 2. Appending 5
    // tokens spans 3 pages, so this crosses page boundaries.
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 8);
    let seq = cache.create_sequence();
    for token in 0..5u32 {
        let data = layers(token as f32);
        cache.append_token_kv(seq, &borrowed_layers(&data)).unwrap();
    }

    // Every (layer, kind, head, position) row must equal the value that was
    // written, and must match the materialized dense tensors element for
    // element (the accessor is the zero-copy equivalent of materialize).
    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.layers.len(), 2);
    for (layer_idx, geom) in materialized.layers.iter().enumerate() {
        for (kind, dense) in [(KvKind::Key, &geom.key), (KvKind::Value, &geom.value)] {
            let width = geom.geometry.width(kind);
            for head in 0..geom.geometry.num_kv_heads {
                for position in 0..5 {
                    let row = cache
                        .head_token_row(seq, layer_idx, kind, head, position)
                        .unwrap()
                        .expect("f32 cache yields a contiguous row");
                    let base = (head * 5 + position) * width;
                    assert_eq!(
                        row,
                        &dense[base..base + width],
                        "layer {layer_idx} {kind:?} head {head} pos {position}"
                    );
                }
            }
        }
    }
}

#[test]
fn head_token_row_rejects_out_of_range_and_quantized() {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 8);
    let seq = cache.create_sequence();
    let data = layers(1.0);
    cache.append_token_kv(seq, &borrowed_layers(&data)).unwrap();

    // Position at/after the sequence length is out of range.
    assert!(matches!(
        cache.head_token_row(seq, 0, KvKind::Key, 0, 1),
        Err(KvError::InvalidPosition { position: 1, .. })
    ));

    // A quantized (fp8) component has no contiguous f32 row to borrow.
    let mut quant = PagedKvCache::new_with_layer_quant_config(
        2,
        vec![LayerTensorConfig::new(1, 4)],
        crate::page_table::KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, 1),
        8,
    )
    .unwrap();
    let qseq = quant.create_sequence();
    quant
        .append_token_kv(
            qseq,
            &[LayerKv {
                key: &[1.0, 2.0, 3.0, 4.0],
                value: &[5.0, 6.0, 7.0, 8.0],
            }],
        )
        .unwrap();
    assert!(
        quant
            .head_token_row(qseq, 0, KvKind::Key, 0, 0)
            .unwrap()
            .is_none(),
        "quantized component must report no borrowable f32 row"
    );
}
