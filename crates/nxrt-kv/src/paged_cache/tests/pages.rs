use super::*;

#[test]
fn logical_tail_appends_share_unused_rows_and_split_on_conflict() -> Result<(), KvError> {
    let configs = asymmetric_layers();
    let mut cache =
        PagedKvCache::new_with_layer_tensor_configs(4, KvDType::F32, configs.clone(), 3);
    let meter = Arc::new(crate::KvTelemetry::default());
    cache.page_table.attach_telemetry(meter.clone());
    let parent = cache.create_sequence();
    let first = hetero_token(&configs, 0);
    let next = hetero_token(&configs, 1);
    let other = hetero_token(&configs, 2);
    cache.append_token_kv(parent, &borrowed_layers(&first))?;
    let seed = cache.materialize_sequence(parent)?;
    let child = cache.fork(parent, 1)?;
    let sibling = cache.fork(parent, 1)?;
    assert_eq!(cache.row_tail_capacity(parent)?, 3);
    let mut partial = cache.begin_row_append(child)?;
    partial.append_layer(borrowed_layers(&other).remove(0))?;
    assert!(partial.finish().is_err());
    assert_eq!(cache.materialize_sequence(child)?, seed);
    let append = |cache: &mut PagedKvCache, seq, data: &[_]| -> Result<(), KvError> {
        let mut token = cache.begin_row_append(seq)?;
        for layer in borrowed_layers(data) {
            token.append_layer(layer)?;
        }
        token.finish()
    };
    append(&mut cache, child, &next)?;
    append(&mut cache, child, &other)?;
    assert_eq!(cache.page_table.live_page_counts(), (1, 1));
    assert_eq!(meter.page_traffic().cow_bytes, 0);
    assert!(cache.head_token_row(parent, 0, KvKind::Key, 0, 1).is_err());
    assert_eq!(cache.row_tail_capacity(parent)?, 0);
    assert_eq!(cache.row_tail_capacity(child)?, 1);
    let advanced = cache.materialize_sequence(child)?;
    append(&mut cache, sibling, &other)?;
    let branch = cache.fork(sibling, 2)?;
    append(&mut cache, branch, &next)?;
    assert_eq!(meter.page_traffic().cow_pages, 1);
    assert_eq!(
        meter.page_traffic().cow_bytes,
        cache.page_table.bytes_per_page()
    );
    assert_eq!(cache.materialize_sequence(child)?, advanced);
    assert_eq!(cache.materialize_sequence(parent)?, seed);
    assert_eq!(
        cache
            .head_token_row(sibling, 0, KvKind::Key, 0, 1)?
            .unwrap(),
        &other[0].0[..3]
    );
    assert_eq!(
        cache.head_token_row(branch, 0, KvKind::Key, 0, 2)?.unwrap(),
        &next[0].0[..3]
    );
    // Rewinding with the longer pin alive never exposes its rows for reuse.
    cache.rewind_to(branch, 1)?;
    append(&mut cache, branch, &first)?;
    assert_eq!(meter.page_traffic().cow_pages, 2);
    assert_eq!(
        cache
            .head_token_row(sibling, 0, KvKind::Key, 0, 1)?
            .unwrap(),
        &other[0].0[..3]
    );
    Ok(())
}
