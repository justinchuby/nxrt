use super::*;
use crate::KvCacheOps;

fn configs() -> Vec<crate::LayerTensorConfig> {
    vec![crate::LayerTensorConfig::new(2, 4)]
}

fn filled_cache(tokens: usize) -> (PagedKvCache, SequenceId) {
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(4, crate::KvDType::F32, configs(), 16);
    let seq = cache.create_sequence();
    for token in 0..tokens {
        let key: Vec<f32> = (0..8).map(|i| (token * 100 + i) as f32).collect();
        let value: Vec<f32> = (0..8).map(|i| (token * 100 + i) as f32 + 0.5).collect();
        cache
            .append_token_kv(
                seq,
                &[LayerKv {
                    key: &key,
                    value: &value,
                }],
            )
            .expect("pool has capacity");
    }
    (cache, seq)
}

/// Reading at a rewind target must equal rewinding and then reading.
///
/// This is what lets the ORT rewind path drop its whole-pool clone: the
/// clone existed only so the rewind could be applied to a copy before the
/// read. If these two ever disagree, that swap silently changes what the
/// decoder is handed after a rewind.
#[test]
fn materializing_at_a_target_equals_rewinding_first_then_materializing() {
    for target in [1usize, 3, 5, 8] {
        let (ahead, seq) = filled_cache(8);
        let read_first = ahead
            .materialize_sequence_to(seq, target)
            .expect("target is within the sequence");

        let (mut rewound, seq2) = filled_cache(8);
        rewound.rewind_to(seq2, target).expect("target is valid");
        let rewind_first = rewound
            .materialize_sequence(seq2)
            .expect("rewound sequence materializes");

        assert_eq!(
            read_first.sequence_len, rewind_first.sequence_len,
            "target {target}: lengths differ"
        );
        assert_eq!(
            read_first.layers[0].key, rewind_first.layers[0].key,
            "target {target}: key data differs"
        );
        assert_eq!(
            read_first.layers[0].value, rewind_first.layers[0].value,
            "target {target}: value data differs"
        );
    }
}

/// Reading past the end is refused rather than returning zeros.
#[test]
fn materializing_beyond_the_sequence_is_refused() {
    let (cache, seq) = filled_cache(4);
    let error = cache
        .materialize_sequence_to(seq, 5)
        .expect_err("5 exceeds a 4 token sequence");
    assert!(
        matches!(
            error,
            KvError::InvalidPosition {
                position: 5,
                length: 4
            }
        ),
        "unexpected error: {error}"
    );
}

/// A refused read leaves the sequence exactly as it was.
///
/// This is the guarantee the clone was providing, so it has to survive the
/// clone's removal.
#[test]
fn a_refused_read_does_not_disturb_the_sequence() {
    let (cache, seq) = filled_cache(4);
    let before = cache.len(seq).expect("sequence exists");
    let _ = cache.materialize_sequence_to(seq, 99);
    assert_eq!(
        cache.len(seq).expect("sequence exists"),
        before,
        "a refused read changed the sequence length"
    );
}

#[test]
fn read_across_sink_and_window_boundaries_matches_original_rows() -> Result<(), KvError> {
    let (mut cache, seq) = filled_cache(16);
    let before = cache.materialize_sequence_to(seq, 3)?;
    cache.apply_sliding_window_with_sinks(seq, 4, 4)?;
    let saved = cache.materialize_sequence(seq)?;
    assert_eq!(cache.materialize_sequence_to(seq, 3)?, before);
    assert!(matches!(
        cache.materialize_sequence_to(seq, 5),
        Err(KvError::PositionEvicted { .. })
    ));
    assert_eq!(cache.materialize_sequence(seq)?, saved);
    Ok(())
}

/// Delegating at the sequence's own length is never refused.
///
/// `materialize_sequence` forwards with `end = len(seq)`, so the new bounds
/// checks must be unreachable there or existing callers would start failing.
#[test]
fn materializing_a_whole_sequence_is_never_refused_by_the_new_bounds() {
    let (mut cache, seq) = filled_cache(16);
    cache
        .apply_sliding_window_with_sinks(seq, 4, 4)
        .expect("window applies");
    cache
        .materialize_sequence(seq)
        .expect("a whole-sequence read must still work with a window applied");
}
