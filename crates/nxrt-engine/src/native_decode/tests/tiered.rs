use super::*;

#[test]
fn tiered_cpu_prefix_reuses_capacity_and_writes_only_unpublished_rows() -> anyhow::Result<()> {
    let mut engine = cpu_prefix_engine()?;
    let memory = engine.resources().memory().clone();
    let native = engine.native_decode_session_mut().unwrap();
    native.prefill_prefix(&[1, 2, 3, 4, 5, 6])?;
    let (block, _lease) = native.export_tiered_prefix_block(None, None, &memory)?;
    let expected = native.snapshot_past()?;
    let inspect = |decoder: &mut NativeDecodeSession| {
        decoder
            .cpu_kv
            .as_mut()
            .unwrap()
            .prefix_bindings()
            .map(|(_, b)| (b.device_ptr(), b.transfer_stats().host_upload_bytes))
            .collect::<Vec<_>>()
    };
    for live in [3, 0] {
        native.rewind(live)?;
        let before = native.snapshot_past()?;
        let mut undo = native.capture_host_past_checkpoint().unwrap();
        let original = inspect(native);
        assert!(original.len() >= 2);
        let bytes = native.cpu_kv.as_ref().unwrap().snapshot_bytes()?;
        native.import_tiered_prefix_block(&block, None, Some(&mut undo))?;
        let mut uploaded = 0;
        for ((ptr, after), (old, prior)) in inspect(native).into_iter().zip(&original) {
            assert_eq!(
                ptr, *old,
                "restore with {live} matching rows replaced the bank"
            );
            uploaded += after - prior;
        }
        assert_eq!(
            uploaded,
            native.cpu_kv.as_ref().unwrap().snapshot_bytes()? - bytes
        );
        assert_eq!(
            native.snapshot_past()?.cpu_kv_snapshot(),
            expected.cpu_kv_snapshot()
        );
        native.restore_host_past_checkpoint(undo)?;
        assert_eq!(native.current_len(), live);
        assert_eq!(
            native.snapshot_past()?.cpu_kv_snapshot(),
            before.cpu_kv_snapshot()
        );
    }
    Ok(())
}

#[test]
fn tiered_cpu_prefix_keeps_a_shorter_cut_available_under_host_pressure() -> anyhow::Result<()> {
    use crate::engine::Holder;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let mut engine = cpu_prefix_engine()?;
    let memory = engine.resources().memory().clone();
    let native = engine.native_decode_session_mut().unwrap();
    native.prefill_prefix(&[1, 2, 3, 4, 5, 6])?;
    let (short, _short_lease) = native.export_tiered_prefix_block(None, None, &memory)?;
    let six = native.snapshot_past()?;
    native.prefill_prefix(&[7, 8, 9])?;
    // Model a different rounding of an already committed row. Restoring
    // this longer cut needs replacement storage even with spare capacity.
    let binding = native.cpu_kv.as_mut().unwrap().binding_for_test(0);
    let byte = binding.read_bytes_range(0, 1)?[0];
    binding.write_bytes(0, &[byte ^ 1])?;
    let (long, _long_lease) = native.export_tiered_prefix_block(None, None, &memory)?;
    native
        .cpu_kv
        .as_mut()
        .unwrap()
        .binding_for_test(0)
        .write_bytes(0, &[byte])?;
    native.rewind(3)?;
    let three = native.snapshot_past()?;
    let mut undo = native.capture_host_past_checkpoint().unwrap();
    let pressure = memory.reserve(
        Tier::Host,
        memory.available(Tier::Host),
        Holder::NativeSessionSnapshot.role(),
        Holder::NativeSessionSnapshot.id(),
    )?;
    let err = native
        .import_tiered_prefix_block(&long, None, Some(&mut undo))
        .unwrap_err();
    assert!(
        err.chain()
            .any(|cause| cause.is::<nxrt_memory_api::MemoryError>()),
        "{err:#}"
    );
    assert_eq!(native.current_len(), 3);
    native.import_tiered_prefix_block(&short, None, Some(&mut undo))?;
    drop(pressure);
    assert_eq!(
        native.snapshot_past()?.cpu_kv_snapshot(),
        six.cpu_kv_snapshot()
    );
    native.restore_host_past_checkpoint(undo)?;
    assert_eq!(
        native.snapshot_past()?.cpu_kv_snapshot(),
        three.cpu_kv_snapshot()
    );
    Ok(())
}

#[test]
fn tiered_cpu_prefix_preflights_all_heads_and_keeps_a_divergent_bank() -> anyhow::Result<()> {
    let session = tiny_decoder(false);
    let pairs = vec![("k_out".into(), "k".into()), ("v_out".into(), "v".into())];
    let (heads, capacity, width, live, len) = (2, 512, 64, 80, 90);
    let mut bindings = Vec::new();
    let mut inputs = BTreeMap::new();
    for (salt, pair) in pairs.iter().enumerate() {
        let mut binding = seeded_kv_binding(&session, pair, heads, capacity, width, len, salt);
        let bytes = binding.read_bytes()?;
        let dense = bytes
            .chunks_exact(capacity * width * 4)
            .flat_map(|head| head[..len * width * 4].iter().copied())
            .collect::<Vec<_>>();
        inputs.insert(pair.1.clone(), dense);
        bindings.push(binding);
    }
    let mut cpu = DecodeCpuKvState::from_parts_for_test(bindings, pairs, capacity, len);
    cpu.set_logical_len(live)?;
    let alloc = session.host_tensor_allocator()?;
    let original = cpu.snapshot(&alloc, NativeSnapshotPurpose::Independent)?;
    let prior = cpu.binding_for_test(0).transfer_stats().host_upload_bytes;
    let bad = cpu.stage_prefix(&session, len, |name, _, _| {
        if name == "v" {
            return Ok(&[]);
        }
        Ok(&inputs[name])
    });
    let error = bad
        .err()
        .expect("a truncated final port cannot be installed");
    assert!(
        error.to_string().contains("prefix length for 'v'"),
        "{error:#}"
    );
    assert_eq!(
        cpu.binding_for_test(0).transfer_stats().host_upload_bytes,
        prior
    );

    // Simulate a later participant refusing admission after rows were staged.
    drop(cpu.stage_prefix(&session, len, |name, _, _| Ok(&inputs[name]))?);
    assert_eq!(
        cpu.snapshot(&alloc, NativeSnapshotPurpose::Independent)?,
        original
    );
    assert_eq!(cpu.binding_for_test(0).logical_shape()[2], live);

    // One bit in the last live row of the last head of V differs, beyond
    // the first comparison chunk. The new bank only needs the cut and one row.
    let last = (len + live) * width * 4 - 1;
    inputs.get_mut("v").unwrap()[last] ^= 1;
    let old = cpu
        .stage_prefix(&session, len, |name, _, _| Ok(&inputs[name]))?
        .publish()?
        .expect("a different prefix needs independent backing");
    assert_eq!(cpu.max_len, len + 1);
    let mut old = *old;
    assert_eq!(
        old.snapshot(&alloc, NativeSnapshotPurpose::Independent)?,
        original
    );
    for (name, binding) in cpu.prefix_bindings() {
        let bytes = binding.read_bytes()?;
        for (actual, expected) in bytes
            .chunks_exact((len + 1) * width * 4)
            .zip(inputs[name].chunks_exact(len * width * 4))
        {
            assert_eq!(&actual[..expected.len()], expected);
        }
    }
    Ok(())
}

#[test]
fn cpu_kv_snapshot_restores_live_rows_after_overwrite_and_growth() -> anyhow::Result<()> {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity, live) = (3usize, 4usize, 8usize, 5usize);
    let pairs = vec![
        (
            "present.0.key".to_string(),
            "past_key_values.0.key".to_string(),
        ),
        (
            "present.0.value".to_string(),
            "past_key_values.0.value".to_string(),
        ),
    ];
    let bindings = pairs
        .iter()
        .enumerate()
        .map(|(salt, pair)| {
            seeded_kv_binding(&session, pair, heads, capacity, head_dim, live, salt)
        })
        .collect();
    let mut state = DecodeCpuKvState::from_parts_for_test(bindings, pairs, capacity, live);
    let bytes = u64::try_from(2 * heads * live * head_dim * std::mem::size_of::<f32>())?;
    assert_eq!(
        state.snapshot_bytes()?,
        bytes,
        "snapshot only owns live rows, not capacity"
    );
    let snapshot = state.snapshot(
        &session.host_tensor_allocator()?,
        super::super::NativeSnapshotPurpose::Independent,
    )?;
    for index in 0..2 {
        state.binding_for_test(index).write_bytes(
            0,
            &vec![0xa5; heads * capacity * head_dim * std::mem::size_of::<f32>()],
        )?;
    }
    state.set_logical_len(0)?;
    state.grow_to(&session, capacity + 1, 0)?;
    state.restore_snapshot(&snapshot)?;
    for index in 0..2 {
        assert_kv_prefix_intact(
            state.binding_for_test(index),
            heads,
            head_dim,
            live,
            index,
            "snapshot restore after growth",
        );
        assert_eq!(
            state.binding_for_test(index).logical_shape(),
            [1, heads, live, head_dim]
        );
    }
    assert_eq!(state.snapshot_bytes()?, bytes);
    Ok(())
}

#[test]
fn cpu_kv_snapshot_preflights_every_binding_before_writing() -> anyhow::Result<()> {
    let session = tiny_decoder(false);
    let (heads, capacity, head_dim, live) = (2usize, 4usize, 3usize, 2usize);
    let pairs = vec![
        (
            "present.0.key".to_string(),
            "past_key_values.0.key".to_string(),
        ),
        (
            "present.0.value".to_string(),
            "past_key_values.0.value".to_string(),
        ),
    ];
    let source = pairs
        .iter()
        .enumerate()
        .map(|(salt, pair)| {
            seeded_kv_binding(&session, pair, heads, capacity, head_dim, live, salt)
        })
        .collect();
    let snapshot = DecodeCpuKvState::from_parts_for_test(source, pairs.clone(), capacity, live)
        .snapshot(
            &session.host_tensor_allocator()?,
            super::super::NativeSnapshotPurpose::Independent,
        )?;
    let mut different = pairs;
    different[1] = ("present.other".to_string(), "past.other".to_string());
    let bindings = different
        .iter()
        .enumerate()
        .map(|(salt, pair)| {
            seeded_kv_binding(&session, pair, heads, capacity, head_dim, live, salt + 10)
        })
        .collect();
    let mut destination =
        DecodeCpuKvState::from_parts_for_test(bindings, different, capacity, live);
    let before = destination.binding_for_test(0).read_bytes()?;
    let error = destination
        .restore_snapshot(&snapshot)
        .expect_err("a later mismatched binding must reject the whole restore");
    assert!(error.to_string().contains("mismatched ports"), "{error:#}");
    assert_eq!(
        destination.binding_for_test(0).read_bytes()?,
        before,
        "the valid first binding must not be overwritten before later validation"
    );
    Ok(())
}

/// The production trigger is a *full* cache: token 4097 arrives with
/// `past_len == max_len`, so the copy spans every row of every block with no
/// slack. The original test left slack (live 5 of 8) and would not have caught
/// an off-by-one at the block boundary.
#[test]
fn growing_a_completely_full_cpu_kv_cache_preserves_every_row() {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity) = (3usize, 4usize, 8usize);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let binding = seeded_kv_binding(&session, &pairs[0], heads, capacity, head_dim, capacity, 0);
    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, capacity, capacity);
    state
        .grow_to(&session, capacity + 1, capacity)
        .expect("grow a full cache");
    assert_eq!(state.max_len, capacity * 2);
    assert_kv_prefix_intact(
        state.binding_for_test(0),
        heads,
        head_dim,
        capacity,
        0,
        "full-cache grow",
    );
}

/// Every KV pair must grow, and each must keep its own contents. A single
/// binding cannot catch a `pairs[index]`/`bindings[index]` misalignment or a
/// loop that stops after the first pair; a real decoder binds two per layer.
#[test]
fn growing_the_cpu_kv_cache_grows_every_pair_independently() {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity, live) = (2usize, 4usize, 8usize, 5usize);
    let pairs = vec![
        (
            "present.0.key".to_string(),
            "past_key_values.0.key".to_string(),
        ),
        (
            "present.0.value".to_string(),
            "past_key_values.0.value".to_string(),
        ),
    ];
    let bindings: Vec<DeviceIoBinding> = pairs
        .iter()
        .enumerate()
        .map(|(salt, pair)| {
            seeded_kv_binding(&session, pair, heads, capacity, head_dim, live, salt + 1)
        })
        .collect();
    let mut state = DecodeCpuKvState::from_parts_for_test(bindings, pairs, capacity, live);
    state.grow_to(&session, capacity + 1, live).expect("grow");
    for index in 0..2 {
        let binding = state.binding_for_test(index);
        assert_eq!(
            binding.physical_shape()[2],
            capacity * 2,
            "pair {index} must have grown"
        );
        assert_kv_prefix_intact(binding, heads, head_dim, live, index + 1, "multi-pair grow");
    }
}

#[test]
fn growing_the_cpu_kv_cache_preserves_each_pairs_dtype_and_rows() -> anyhow::Result<()> {
    let session = tiny_decoder(false);
    let (capacity, live, heads, head_dim) = (4, 3, 2, 5);
    let pairs = vec![
        (
            "present.0.key".to_owned(),
            "past_key_values.0.key".to_owned(),
        ),
        (
            "present.0.value".to_owned(),
            "past_key_values.0.value".to_owned(),
        ),
    ];
    let dtypes = [DataType::Float32, DataType::Float16];
    let mut bindings = Vec::new();
    for ((present, past), dtype) in pairs.iter().zip(dtypes) {
        let mut binding = session.allocate_device_binding(
            past.clone(),
            Some(present.clone()),
            dtype,
            vec![1, heads, capacity, head_dim],
            vec![1, heads, live, head_dim],
        )?;
        let row_bytes = head_dim * dtype.byte_size();
        for head in 0..heads {
            let values = vec![head as u8 + 1; live * row_bytes];
            binding.write_bytes(head * capacity * row_bytes, &values)?;
        }
        bindings.push(binding);
    }

    let mut state = DecodeCpuKvState::from_parts_for_test(bindings, pairs, capacity, live);
    state.grow_to(&session, capacity + 1, live)?;
    for (index, dtype) in dtypes.into_iter().enumerate() {
        let binding = state.binding_for_test(index);
        assert_eq!(binding.dtype, dtype);
        assert_eq!(binding.logical_shape(), [1, heads, live, head_dim]);
        assert_eq!(binding.physical_shape(), [1, heads, capacity * 2, head_dim]);
        let row_bytes = head_dim * dtype.byte_size();
        for head in 0..heads {
            let mut values = vec![0; live * row_bytes];
            binding.read_bytes_range_into(head * capacity * 2 * row_bytes, &mut values)?;
            assert_eq!(values, vec![head as u8 + 1; live * row_bytes]);
        }
    }
    Ok(())
}

/// A second grow must read from the capacity the first one established, not
/// from the original. Reusing a stale stride would corrupt every head but the
/// first on the second grow only — invisible to a single-grow test.
#[test]
fn growing_the_cpu_kv_cache_twice_reads_the_current_stride() {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity, live) = (3usize, 4usize, 8usize, 5usize);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let binding = seeded_kv_binding(&session, &pairs[0], heads, capacity, head_dim, live, 0);
    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, capacity, live);
    state.grow_to(&session, capacity + 1, live).expect("grow 1");
    assert_eq!(state.max_len, 16);
    state.grow_to(&session, 17, live).expect("grow 2");
    assert_eq!(state.max_len, 32);
    assert_kv_prefix_intact(
        state.binding_for_test(0),
        heads,
        head_dim,
        live,
        0,
        "second grow",
    );
}

/// Growing an empty cache carries nothing. This is the post-reset path:
/// `rewind(0)` zeroes the logical length, and an oversized prefill then grows
/// with no history to preserve.
#[test]
fn growing_an_empty_cpu_kv_cache_carries_nothing() {
    let session = tiny_decoder(false);
    let (heads, head_dim, capacity) = (3usize, 4usize, 8usize);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let binding = seeded_kv_binding(&session, &pairs[0], heads, capacity, head_dim, 0, 0);
    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, capacity, 0);
    state.grow_to(&session, 100, 0).expect("grow from empty");
    // 100 exceeds a doubling, so the request wins over the growth factor.
    assert_eq!(state.max_len, 100);
    let binding = state.binding_for_test(0);
    assert_eq!(binding.physical_shape(), [1, heads, 100, head_dim]);
    assert_eq!(binding.logical_shape(), [1, heads, 0, head_dim]);
}

/// Hardware-only tests never pass by skipping a missing runtime/device.
#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "requires a real native CUDA device; run explicitly on the CUDA host"]
fn cuda_prefill_only_marks_compatibility_metrics_unavailable() -> anyhow::Result<()> {
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    let metrics = std::sync::Arc::new(ExecutionMetrics::default());
    let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
    let owner = metrics.queued();
    owner.start()?;
    let mut decoder = capture_safe_cuda_decoder(false, 16)?;
    decoder.prefill_prefix(&[3, 5])?;
    assert!(decoder.current_len() > 0);
    assert!(
        metrics.snapshot().incomplete_observations > 0,
        "prefill bypasses NativeLoopAdapter and must still disclose CUDA coverage"
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "requires a real native CUDA device; run explicitly on the CUDA host"]
fn cuda_verification_only_marks_compatibility_metrics_unavailable() -> anyhow::Result<()> {
    // Prepare the physical prefix outside any observer so this assertion proves
    // the verify-only path itself, rather than inheriting a prefill diagnostic.
    let mut decoder = capture_safe_cuda_decoder(false, 16)?;
    decoder.prefill_prefix(&[3, 5])?;
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    let metrics = std::sync::Arc::new(ExecutionMetrics::default());
    let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
    let owner = metrics.queued();
    owner.start()?;
    let rows = decoder.decode_verify(&[7, 9], 2)?;
    assert!(!rows.is_empty());
    assert!(
        metrics.snapshot().incomplete_observations > 0,
        "verification bypasses NativeLoopAdapter and must still disclose CUDA coverage"
    );
    Ok(())
}

#[test]
fn host_append_rollback_restores_prepared_past_on_original_owner() -> anyhow::Result<()> {
    let mut decoder = request_static_decoder();
    let bindings = decoder.bind_request_inputs(&static_scalar(10.0))?;
    let mut decoder = decoder.enter_request_bindings(bindings)?;
    decoder.decode(&[2], 0)?;
    let checkpoint = decoder.capture_host_past_checkpoint().unwrap();
    let expected = decoder.snapshot_past()?.host_contents();
    decoder.decode(&[3], 1)?;
    let current = decoder.snapshot_past()?.host_contents();
    let foreign = request_static_decoder();
    let error = decoder
        .restore_host_past_checkpoint(foreign.capture_host_past_checkpoint().unwrap())
        .unwrap_err();
    assert!(error.to_string().contains("another executor"));
    assert_eq!(decoder.current_len(), 2);
    assert_eq!(decoder.snapshot_past()?.host_contents(), current);
    decoder.restore_host_past_checkpoint(checkpoint)?;
    assert_eq!(decoder.current_len(), 1);
    assert_eq!(decoder.snapshot_past()?.host_contents(), expected);
    Ok(())
}

#[test]
fn conditioning_rollback_prepares_on_original_owner_before_publication() -> anyhow::Result<()> {
    let mut io = tiny_decoder_io();
    io.encoder_hidden_states_input = Some("explicit.conditioning".into());
    let mut native = request_static_decoder_from(tiny_decoder(false), &io, true);
    let bindings = native.bind_request_inputs(&static_scalar(10.0))?;
    let mut decoder = native.enter_request_bindings(bindings)?;
    decoder.decode(&[2], 0)?;
    let checkpoint = decoder.capture_conditioning_checkpoint();
    let expected = decoder
        .conditioning_output("checkpoint_features")
        .unwrap()
        .to_vec();
    decoder.decode(&[3], 1)?;
    let current = decoder
        .conditioning_output("checkpoint_features")
        .unwrap()
        .to_vec();
    assert_ne!(expected, current);
    let foreign = request_static_decoder_from(tiny_decoder(false), &io, true);
    let error = decoder
        .restore_conditioning_checkpoint(&foreign.capture_conditioning_checkpoint())
        .unwrap_err();
    assert!(error.to_string().contains("another decoder/provider"));
    assert_eq!(
        decoder.conditioning_output("checkpoint_features"),
        Some(current.as_slice())
    );
    decoder.restore_conditioning_checkpoint(&checkpoint)?;
    assert_eq!(
        decoder.conditioning_output("checkpoint_features"),
        Some(expected.as_slice())
    );
    assert_eq!(decoder.current_len(), 2);
    Ok(())
}
