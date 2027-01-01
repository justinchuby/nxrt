use super::*;

#[test]
fn dependent_layers_reserve_one_slot_and_abort_without_detaching_the_prefix() {
    let configs = asymmetric_layers();
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 3);
    let parent = cache.create_sequence();
    let first = hetero_token(&configs, 0);
    let next = hetero_token(&configs, 1);
    let last = hetero_token(&configs, 2);
    cache
        .append_token_kv(parent, &borrowed_layers(&first))
        .unwrap();
    let child = cache.fork(parent, 1).unwrap();
    let original = cache.materialize_sequence(parent).unwrap();
    let pages = cache.page_table.get_sequence(parent).unwrap().to_vec();
    let mut token = cache.begin_token(child).unwrap();
    assert_eq!(token.position(), 1);
    assert!(token.head_token_row(KvKind::Key, 0, 0).is_err());
    token
        .append_layer(borrowed_layers(&next).remove(0))
        .unwrap();
    assert_eq!(
        token.head_token_row(KvKind::Value, 1, 1).unwrap().unwrap(),
        &next[0].1[5..]
    );
    assert!(token.head_token_row(KvKind::Key, 2, 1).is_err());
    assert!(token.head_token_row(KvKind::Key, 0, 2).is_err());
    assert!(
        token
            .append_layer(borrowed_layers(&next).remove(0))
            .is_err()
    );
    assert!(token.finish().is_err());
    assert_eq!(cache.page_table.get_sequence(child).unwrap(), pages);
    assert_eq!(cache.page_table.live_page_counts(), (1, 1));
    assert_eq!(cache.materialize_sequence(child).unwrap(), original);

    let mut token = cache.begin_token(child).unwrap();
    for (index, data) in borrowed_layers(&last).into_iter().enumerate() {
        assert_eq!(token.next_geometry(), Some(configs[index]));
        token.append_layer(data).unwrap();
        let width = configs[index].key_width;
        assert_eq!(
            token.head_token_row(KvKind::Key, 0, 0).unwrap().unwrap(),
            &first[index].0[..width]
        );
        assert_eq!(
            token.head_token_row(KvKind::Key, 0, 1).unwrap().unwrap(),
            &last[index].0[..width]
        );
    }
    assert_eq!(token.next_geometry(), None);
    token.finish().unwrap();
    assert_eq!(cache.len(child).unwrap(), 2);
    assert_eq!(cache.page_table.live_page_counts(), (2, 0));
    assert_eq!(cache.materialize_sequence(parent).unwrap(), original);
    let expected = cache.materialize_sequence(child).unwrap();
    let mut token = cache.begin_token(child).unwrap();
    token
        .append_layer(borrowed_layers(&next).remove(0))
        .unwrap();
    drop(token);
    assert_eq!(cache.page_table.live_page_counts(), (2, 0));
    assert_eq!(cache.materialize_sequence(child).unwrap(), expected);
    cache
        .append_token_kv(parent, &borrowed_layers(&last))
        .unwrap();
    assert_eq!(cache.materialize_sequence(parent).unwrap(), expected);
}

#[test]
fn asymmetric_pages_isolate_tail_append_overwrite_and_rewind() {
    let configs = asymmetric_layers();
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 6);
    assert_eq!(
        cache.page_table.pool_bytes(),
        2 * 6 * 4 * (2 * (3 + 5) + 3 * (4 + 2))
    );
    let seq = cache.create_sequence();
    let tokens = (0..5)
        .map(|t| hetero_token(&configs, t))
        .collect::<Vec<_>>();
    for token in &tokens[..3] {
        cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
    }
    let child = cache.fork(seq, 3).unwrap();
    let live = cache.page_table.live_page_counts();
    let mut swapped = borrowed_layers(&tokens[3]);
    swapped[1] = LayerKv {
        key: &tokens[3][1].1,
        value: &tokens[3][1].0,
    };
    assert!(matches!(
        cache.write_token_kv(child, 0, &swapped),
        Err(KvError::InvalidTensorShape(_))
    ));
    assert_eq!(cache.page_table.live_page_counts(), live);
    cache
        .append_token_kv(child, &borrowed_layers(&tokens[3]))
        .unwrap();
    cache
        .write_token_kv(child, 0, &borrowed_layers(&tokens[3]))
        .unwrap();
    cache.rewind_to(child, 3).unwrap();
    cache
        .append_token_kv(child, &borrowed_layers(&tokens[4]))
        .unwrap();
    for (id, indices) in [(seq, vec![0, 1, 2]), (child, vec![3, 1, 2, 4])] {
        let expected = indices
            .into_iter()
            .map(|i: usize| tokens[i].clone())
            .collect::<Vec<_>>();
        let dense = cache.materialize_sequence(id).unwrap();
        for (i, geom) in configs.iter().enumerate() {
            assert_eq!(&dense.layers[i].geometry, geom);
            assert_eq!(
                dense.layers[i].key,
                expected_head_major(&configs, &expected, i, false)
            );
            assert_eq!(
                dense.layers[i].value,
                expected_head_major(&configs, &expected, i, true)
            );
        }
    }
}

#[test]
fn asymmetric_mixed_precision_rows_use_their_own_strides_and_scales() {
    let configs = asymmetric_layers();
    let quant = crate::KvQuantConfig::paired(KvDType::F16, KvDType::Int8, configs.len());
    // Each head has FP16 keys, int8 values and one FP32 value scale per token.
    let bytes = 2 * 4 * (2 * (3 * 2 + 5 + 4) + 3 * (4 * 2 + 2 + 4));
    assert_eq!(
        crate::PageTable::planned_pool_bytes(2, 4, &configs, Some(&quant)),
        bytes
    );
    let mut cache =
        PagedKvCache::new_with_layer_quant_config(2, configs.clone(), quant, 4).unwrap();
    assert_eq!(cache.page_table.pool_bytes(), bytes);
    let seq = cache.create_sequence();
    for t in [0, 1, 0] {
        cache
            .append_token_kv(seq, &borrowed_layers(&hetero_token(&configs, t)))
            .unwrap();
    }
    assert!(matches!(
        cache.read_head_row(seq, 0, KvKind::Value, 0, 0, &mut [0.; 3]),
        Err(KvError::InvalidTensorShape(_))
    ));
    let dense = cache.materialize_sequence(seq).unwrap();
    for (pos, t) in [0, 1, 0].into_iter().enumerate() {
        let token = hetero_token(&configs, t);
        for (i, geom) in configs.iter().enumerate() {
            let layer = &dense.layers[i];
            for (kind, input, output, tolerance) in [
                (KvKind::Key, &token[i].0, &layer.key, 0.),
                (KvKind::Value, &token[i].1, &layer.value, 7.),
            ] {
                let width = geom.width(kind);
                let mut row = vec![0.; width];
                for (head, expected) in input.chunks_exact(width).enumerate() {
                    assert!(
                        cache
                            .read_head_row(seq, i, kind, head, pos, &mut row)
                            .unwrap()
                            .is_none()
                    );
                    assert_close(&row, expected, tolerance);
                    let offset = (head * 3 + pos) * width;
                    assert_eq!(row, output[offset..offset + width]);
                }
            }
        }
    }
}

#[test]
fn heterogeneous_per_layer_geometry_round_trips_within_a_page() {
    let configs = heterogeneous_layer_configs();
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(4, KvDType::F32, configs.clone(), 8);
    let seq = cache.create_sequence();
    let token = hetero_token(&configs, 0);
    cache
        .append_token_kv(seq, &borrowed_layers(&token))
        .unwrap();

    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.sequence_len, 1);
    assert_eq!(materialized.layers.len(), 2);

    // Per-layer geometry is carried on each layer, not uniformly.
    assert_eq!(
        materialized.layers[0].geometry,
        LayerTensorConfig::new(2, 8)
    );
    assert_eq!(
        materialized.layers[1].geometry,
        LayerTensorConfig::new(3, 16)
    );

    // Per-layer byte correctness: buffer lengths follow each layer's own
    // geometry (num_kv_heads * seq_len * head_dim), not a uniform value.
    assert_eq!(materialized.layers[0].key.len(), 2 * 8);
    assert_eq!(materialized.layers[1].key.len(), 3 * 16);
    assert_eq!(&materialized.layers[0].key, &token[0].0);
    assert_eq!(&materialized.layers[0].value, &token[0].1);
    assert_eq!(&materialized.layers[1].key, &token[1].0);
    assert_eq!(&materialized.layers[1].value, &token[1].1);
}

#[test]
fn heterogeneous_per_layer_geometry_round_trips_across_page_boundaries() {
    let configs = heterogeneous_layer_configs();
    // page_size 2 with 3 tokens forces a second page.
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
    let seq = cache.create_sequence();
    let tokens = (0..3)
        .map(|t| hetero_token(&configs, t))
        .collect::<Vec<_>>();
    for token in &tokens {
        cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
    }
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 2);

    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.sequence_len, 3);
    for layer in 0..configs.len() {
        let geom = configs[layer];
        assert_eq!(materialized.layers[layer].geometry, geom);
        assert_eq!(
            materialized.layers[layer].key.len(),
            geom.num_kv_heads * 3 * geom.key_width
        );
        assert_eq!(
            materialized.layers[layer].key,
            expected_head_major(&configs, &tokens, layer, false)
        );
        assert_eq!(
            materialized.layers[layer].value,
            expected_head_major(&configs, &tokens, layer, true)
        );
    }
}

#[test]
fn heterogeneous_quantized_per_layer_geometry_round_trips_within_tolerance() {
    let configs = heterogeneous_layer_configs();
    let mut cache = PagedKvCache::new_with_layer_quant_config(
        2,
        configs.clone(),
        crate::KvQuantConfig::homogeneous(KvDType::Fp8E4M3Fn, configs.len()),
        8,
    )
    .unwrap();
    let seq = cache.create_sequence();
    let tokens = (0..3)
        .map(|t| hetero_token(&configs, t))
        .collect::<Vec<_>>();
    for token in &tokens {
        cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
    }

    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.layers.len(), configs.len());
    for (layer, dense) in materialized.layers.iter().enumerate() {
        let expected_k = expected_head_major(&configs, &tokens, layer, false);
        let expected_v = expected_head_major(&configs, &tokens, layer, true);
        // FP8 is lossy; assert within a relative tolerance of the max value.
        let tolerance = expected_k.iter().cloned().fold(0.0_f32, f32::max) * 0.1;
        assert_close(&dense.key, &expected_k, tolerance);
        assert_close(&dense.value, &expected_v, tolerance);
    }
}

#[test]
fn heterogeneous_write_rejects_wrong_per_layer_length() {
    let configs = heterogeneous_layer_configs();
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(2, KvDType::F32, configs.clone(), 8);
    let seq = cache.create_sequence();
    // Layer 1 expects 48 scalars (3 heads * 16); give it a layer-0-sized
    // buffer (16) to prove per-layer validation, not a uniform check.
    let mut token = hetero_token(&configs, 0);
    token[1].0.truncate(16);
    token[1].1.truncate(16);
    assert!(matches!(
        cache.append_token_kv(seq, &borrowed_layers(&token)),
        Err(KvError::InvalidTensorShape(_))
    ));
}

#[test]
fn page_tensor_write_read_round_trip() {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 4);
    let seq = cache.create_sequence();
    let token = layers(10.0);

    assert_eq!(
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap(),
        0
    );

    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.sequence_len, 1);
    assert_eq!(materialized.layers.len(), 2);
    for (layer_idx, (expected_k, expected_v)) in token.iter().enumerate() {
        assert_eq!(&materialized.layers[layer_idx].key, expected_k);
        assert_eq!(&materialized.layers[layer_idx].value, expected_v);
    }
}

#[test]
fn append_across_page_boundaries_materializes_in_order() {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 4);
    let seq = cache.create_sequence();
    let all = [layers(0.0), layers(1000.0), layers(2000.0)];
    for token in &all {
        cache.append_token_kv(seq, &borrowed_layers(token)).unwrap();
    }

    assert_eq!(cache.len(seq).unwrap(), 3);
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 2);
    let materialized = cache.materialize_sequence(seq).unwrap();
    for layer_idx in 0..2 {
        let mut expected_k = Vec::new();
        let mut expected_v = Vec::new();
        for head in 0..2 {
            for token in &all {
                expected_k.extend_from_slice(&token[layer_idx].0[head * 3..head * 3 + 3]);
                expected_v.extend_from_slice(&token[layer_idx].1[head * 3..head * 3 + 3]);
            }
        }

        assert_eq!(materialized.layers[layer_idx].key, expected_k);
        assert_eq!(materialized.layers[layer_idx].value, expected_v);
    }
}

#[test]
fn sliding_window_evicts_leading_pages_and_preserves_absolute_positions() {
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 8);
    let seq = cache.create_sequence();
    for position in 0..9 {
        let token = layers(position as f32 * 1000.0);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
    }

    assert_eq!(cache.apply_sliding_window(seq, 3).unwrap(), 3);
    assert_eq!(cache.len(seq).unwrap(), 9);
    assert_eq!(cache.retained_range(seq).unwrap(), 6..9);
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 2);

    for position in 9..11 {
        let token = layers(position as f32 * 1000.0);
        assert_eq!(
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap(),
            position
        );
        cache.apply_sliding_window(seq, 3).unwrap();
    }

    assert_eq!(cache.len(seq).unwrap(), 11);
    assert_eq!(cache.retained_range(seq).unwrap(), 8..11);
    assert!(matches!(
        cache.rewind_to(seq, 7),
        Err(KvError::PositionEvicted {
            position: 7,
            retained_start: 8
        })
    ));
    cache.rewind_to(seq, 10).unwrap();
    assert_eq!(cache.retained_range(seq).unwrap(), 8..10);

    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.start_position, 8);
    assert_eq!(materialized.sequence_len, 2);
    for layer_idx in 0..2 {
        let expected = [layers(8000.0), layers(9000.0)];
        let mut expected_k = Vec::new();
        let mut expected_v = Vec::new();
        for head in 0..2 {
            for token in &expected {
                expected_k.extend_from_slice(&token[layer_idx].0[head * 3..head * 3 + 3]);
                expected_v.extend_from_slice(&token[layer_idx].1[head * 3..head * 3 + 3]);
            }
        }
        assert_eq!(materialized.layers[layer_idx].key, expected_k);
        assert_eq!(materialized.layers[layer_idx].value, expected_v);
    }
}

#[test]
fn sliding_window_with_sinks_pins_prefix_and_evicts_middle() {
    // page_size = 2; sink_tokens = 2 (one pinned sink page); window = 3.
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
    let seq = cache.create_sequence();
    for position in 0..9 {
        let token = layers(position as f32 * 1000.0);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
    }

    // keep_from = 6, sink pinned = [0,2), window = [6,9): evict pages [2,4),[4,6).
    assert_eq!(cache.apply_sliding_window_with_sinks(seq, 3, 2).unwrap(), 2);
    assert_eq!(cache.len(seq).unwrap(), 9);
    assert_eq!(cache.page_table.sequence_sink_len(seq), Some(2));
    assert_eq!(cache.retained_start(seq).unwrap(), 6);
    assert_eq!(cache.retained_buffer_len(seq).unwrap(), 5);
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 3);
    let m = cache.materialize_sequence(seq).unwrap();
    assert_eq!(m.sink_len, 2);
    assert_eq!(m.start_position, 6);
    // Contiguous buffer holds sinks [0,1] followed by window [6,7,8].
    assert_materialized_order(&cache, seq, &[0.0, 1000.0, 6000.0, 7000.0, 8000.0]);

    // Roll forward: sinks stay pinned, window slides.
    for position in 9..13 {
        let token = layers(position as f32 * 1000.0);
        assert_eq!(
            cache
                .append_token_kv(seq, &borrowed_layers(&token))
                .unwrap(),
            position
        );
        cache.apply_sliding_window_with_sinks(seq, 3, 2).unwrap();
    }
    // len = 13, keep_from = 10 -> window_start = 10, sinks still [0,2).
    assert_eq!(cache.len(seq).unwrap(), 13);
    assert_eq!(cache.page_table.sequence_sink_len(seq), Some(2));
    assert_eq!(cache.retained_start(seq).unwrap(), 10);
    assert_materialized_order(&cache, seq, &[0.0, 1000.0, 10000.0, 11000.0, 12000.0]);

    // Rewind inside the window preserves the pinned sinks.
    cache.rewind_to(seq, 12).unwrap();
    assert_eq!(cache.len(seq).unwrap(), 12);
    assert_eq!(cache.page_table.sequence_sink_len(seq), Some(2));
    assert_materialized_order(&cache, seq, &[0.0, 1000.0, 10000.0, 11000.0]);

    // Positions in the evicted gap are rejected.
    assert!(matches!(
        cache.rewind_to(seq, 5),
        Err(KvError::PositionEvicted { position: 5, .. })
    ));
}

#[test]
fn rewind_into_sink_discards_window_and_resets_gap_bookkeeping() {
    // page_size=2; sink_tokens=2 (1 pinned sink page); window=3.
    // After sinks activate the retained set is [0,2) ∪ [keep_from, len).
    // Rewinding to a position inside the sink prefix (<2) must:
    //   - discard all window pages,
    //   - truncate the sink pages to what is needed,
    //   - reset sink_len and retained_start to 0 (plain contiguous prefix).
    let mut cache = PagedKvCache::new_with_tensor_config(config(), 16);
    let seq = cache.create_sequence();
    for position in 0..10 {
        let token = layers(position as f32 * 1000.0);
        cache
            .append_token_kv(seq, &borrowed_layers(&token))
            .unwrap();
    }
    // len=10, keep_from=7 → sinks=[0,2), window=[6,10) (page-aligned).
    cache.apply_sliding_window_with_sinks(seq, 3, 2).unwrap();
    assert_eq!(cache.page_table.sequence_sink_len(seq), Some(2));
    let retained_start = cache.retained_start(seq).unwrap();
    cache
        .validate_attention_cut(seq, 10, 2, retained_start)
        .unwrap();
    assert!(matches!(
        cache.validate_attention_cut(seq, 10, 3, retained_start),
        Err(KvError::PositionEvicted { position: 2, .. })
    ));
    assert!(matches!(
        cache.validate_attention_cut(seq, 9, 2, retained_start - 1),
        Err(KvError::PositionEvicted { .. })
    ));
    cache.validate_attention_cut(seq, 2, 2, 2).unwrap();
    assert!(
        retained_start > 2,
        "gap must be open for the test to be meaningful"
    );

    // Positions in the evicted gap are still rejected.
    assert!(matches!(
        cache.rewind_to(seq, 4),
        Err(KvError::PositionEvicted { position: 4, .. })
    ));

    // Rewind to position 1 (inside sink prefix).
    cache.rewind_to(seq, 1).unwrap();
    // Length is now 1.
    assert_eq!(cache.len(seq).unwrap(), 1);
    // sink_len and retained_start reset: no gap, plain contiguous prefix.
    assert_eq!(cache.page_table.sequence_sink_len(seq), Some(0));
    assert_eq!(cache.retained_start(seq).unwrap(), 0);
    // Only the first page (which covers positions 0 and 1) remains; the
    // window pages were freed.
    assert_eq!(cache.page_table.get_sequence(seq).unwrap().len(), 1);
    // Materialized buffer holds exactly token 0.
    let m = cache.materialize_sequence(seq).unwrap();
    assert_eq!(m.sink_len, 0);
    assert_eq!(m.start_position, 0);
    assert_eq!(m.sequence_len, 1);
    assert_materialized_order(&cache, seq, &[0.0]);

    // After rewind the sequence is usable as a normal contiguous prefix:
    // appending a token and materializing produces two tokens.
    let token = layers(99000.0);
    cache
        .append_token_kv(seq, &borrowed_layers(&token))
        .unwrap();
    assert_eq!(cache.len(seq).unwrap(), 2);
    assert_materialized_order(&cache, seq, &[0.0, 99000.0]);
}

#[test]
fn changing_window_policy_keeps_absolute_rows_and_forked_scales() -> Result<(), KvError> {
    let mut cache = PagedKvCache::new_with_layer_quant_config(
        2,
        config().to_layer_configs(),
        KvQuantConfig::paired(KvDType::Int8, KvDType::Fp8E4M3Fn, 2),
        12,
    )?;
    let parent = cache.create_sequence();
    for i in 0..13 {
        cache.append_token_kv(parent, &borrowed_layers(&layers(i as f32 * 123.4)))?;
    }
    let child = cache.fork(parent, 13)?;
    let original = cache.materialize_sequence(parent)?;
    let ids = cache.page_table.get_sequence(parent).unwrap().to_vec();
    assert_eq!(cache.apply_sliding_window_with_sinks(child, 5, 3)?, 2);
    let saved = cache.materialize_sequence(child)?;
    for (window, sinks, missing) in [(5, 5, 4), (6, 2, 7)] {
        assert!(matches!(
            cache.apply_sliding_window_with_sinks(child, window, sinks),
            Err(KvError::PositionEvicted { position, .. }) if position == missing
        ));
        assert_eq!(cache.materialize_sequence(child)?, saved);
        assert_eq!(cache.page_table.live_page_counts(), (7, 5));
    }
    // Drop the second sink page and advance the window by one page.
    assert_eq!(cache.apply_sliding_window_with_sinks(child, 3, 1)?, 2);
    assert_eq!(
        cache.page_table.get_sequence(child).unwrap(),
        [ids[0], ids[5], ids[6]]
    );
    assert_eq!(cache.apply_sliding_window(child, 3)?, 1);
    assert_eq!(cache.page_table.get_sequence(child).unwrap(), &ids[5..]);
    assert_eq!(cache.page_table.live_page_counts(), (7, 2));
    let tail = cache.materialize_sequence(child)?;
    assert_eq!(
        (tail.sink_len, tail.start_position, tail.sequence_len),
        (0, 10, 3)
    );
    for (actual, all) in tail.layers.iter().zip(&original.layers) {
        for (got, full) in [(&actual.key, &all.key), (&actual.value, &all.value)] {
            for (kept, rows) in got.chunks_exact(9).zip(full.chunks_exact(39)) {
                assert_eq!(kept, &rows[30..]);
            }
        }
    }
    // A tail page cannot be reinterpreted as the original prefix.
    assert!(matches!(
        cache.apply_sliding_window_with_sinks(child, 3, 1),
        Err(KvError::PositionEvicted { position: 0, .. })
    ));
    assert_eq!(
        cache.append_token_kv(child, &borrowed_layers(&layers(9000.)))?,
        13
    );
    assert_eq!(cache.page_table.live_page_counts(), (8, 1));
    assert_eq!(cache.materialize_sequence(parent)?, original);
    cache.remove(parent)?;
    cache.remove(child)?;
    assert_eq!(cache.page_table.live_page_counts(), (0, 0));
    Ok(())
}
