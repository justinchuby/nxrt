use super::*;
use std::collections::BTreeMap;

#[test]
fn scoped_host_inputs_refuse_out_of_bounds_backing_without_panicking() -> anyhow::Result<()> {
    let mut input = Tensor::from_f32(&[1], &[42.])?;
    let bindings = scoped_native_host_inputs(&[("past_key", &input)])?;
    assert_eq!(bindings[0].1.as_bytes().as_ptr(), input.as_bytes().as_ptr());

    input.shape[0] = 2;
    let error = scoped_native_host_inputs(&[("past_key", &input)]).unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("borrow Native input 'past_key'"),
        "{message}"
    );
    assert!(message.contains("requires 8 logical bytes"), "{message}");
    Ok(())
}

#[test]
fn host_step_preparation_does_not_publish_conditioning() -> anyhow::Result<()> {
    let session = super::super::tests::tiny_decoder(false);
    let io = super::super::tests::tiny_decoder_io();
    let mut decoder = NativeDecodeSession::from_session_with_io(session, &io)?;
    decoder.conditioning_outputs = Arc::from(["features".to_owned()]);
    let prepare = |decoder: &NativeDecodeSession, value| {
        decoder.prepare_cpu_logits_and_hidden(
            Some(Tensor::from_f32(&[1, 1, 2], &[0., 1.])?),
            BTreeMap::from([("features".into(), Tensor::from_f32(&[1, 1, 1], &[value])?)]),
            true,
            NativeCpuForwardPurpose::Generation,
        )
    };
    let (_, prior) = prepare(&decoder, 3.)?;
    decoder.last_conditioning = prior;
    let (_, discarded) = prepare(&decoder, 7.)?;
    assert_eq!(discarded.as_ref().unwrap().get("features"), Some(&[7.][..]));
    drop(discarded);
    assert_eq!(decoder.conditioning_output("features"), Some(&[3.][..]));
    assert_eq!(decoder.current_len(), 0);
    Ok(())
}

#[test]
fn fixed_hidden_output_tracks_input_rows_independently_of_logits() {
    use nxrt_ir::Dim::*;
    let shape = [Static(1), Symbolic(nxrt_ir::SymbolId(0)), Static(64)];
    assert_eq!(fixed_hidden_shape(&shape, 8), Some(vec![1, 8, 64]));
    assert_eq!(
        fixed_hidden_shape(&[Static(1), Static(1), Static(64)], 8),
        None
    );
    assert_eq!(fixed_hidden_shape(&shape[..2], 8), None);
    assert_eq!(fixed_hidden_shape(&shape, 0), None);
}

#[test]
fn fixed_kv_clear_preserves_prefix_and_clean_tail_per_head() -> anyhow::Result<()> {
    let mut kv = Tensor::from_f32(&[1, 2, 4, 2], &[3.; 16])?;
    prepare_fixed_kv_clear(&mut kv, 1, 3).unwrap()();
    assert_eq!(kv.to_vec_f32(), [3., 3., 0., 0., 0., 0., 3., 3.].repeat(2));
    prepare_fixed_kv_clear(&mut kv, 3, 1).unwrap()();
    prepare_fixed_kv_clear(&mut kv, 0, 1).unwrap()();
    assert_eq!(kv.to_vec_f32(), [0., 0., 0., 0., 0., 0., 3., 3.].repeat(2));
    prepare_fixed_kv_clear(&mut kv, 0, usize::MAX).unwrap()();
    assert_eq!(kv.to_vec_f32(), [0.; 16]);
    let mut packed = Tensor::zeros(DataType::Int4, vec![1, 2, 4, 2])?;
    assert!(prepare_fixed_kv_clear(&mut packed, 0, 1).is_none());
    Ok(())
}

#[test]
fn fixed_kv_append_uses_the_actual_position_and_checks_capacity() -> anyhow::Result<()> {
    let allocator = nxrt_session::HostTensorAllocator::standalone();
    let position = |value| tensor::i64_tensor_with(&allocator, vec![1, 1], |_| value);
    let step = position(3)?;
    let append = FixedKvAppend::admit(&step, 3, 4).context("one contiguous position")?;
    let ranges = append
        .byte_ranges(&[1, 2, 4, 5], 2, 80)
        .context("two complete physical heads")?
        .collect::<Vec<_>>();
    assert_eq!(ranges, [30..40, 70..80]);
    assert!(append.byte_ranges(&[1, 2, 3, 5], 2, 60).is_none());
    assert!(append.byte_ranges(&[1, 2, 4, 5], 2, 79).is_none());
    assert!(append.byte_ranges(&[1, 2, usize::MAX, 5], 2, 80).is_none());
    assert!(FixedKvAppend::admit(&step, 3, 5).is_none());
    assert!(FixedKvAppend::admit(&position(2)?, 3, 4).is_none());
    assert!(FixedKvAppend::admit(&position(4)?, 3, 4).is_none());
    assert!(FixedKvAppend::admit(&position(-1)?, 3, 4).is_none());
    let repeated = tensor::i64_tensor_with(&allocator, vec![1, 2], |_| 3)?;
    assert!(FixedKvAppend::admit(&repeated, 3, 4).is_none());
    assert!(FixedKvAppend::admit(&repeated, 3, 5).is_none());
    let contiguous = tensor::i64_tensor_with(&allocator, vec![1, 3], |i| 3 + i as i64)?;
    let multi = FixedKvAppend::admit(&contiguous, 3, 6).context("three contiguous rows")?;
    let multi_ranges = multi
        .byte_ranges(&[1, 2, 8, 5], 2, 160)
        .context("two heads x 3 contiguous rows")?
        .collect::<Vec<_>>();
    assert_eq!(multi_ranges, [30..60, 110..140]);
    assert!(multi.byte_ranges(&[1, 2, 5, 5], 2, 100).is_none());
    let gapped = tensor::i64_tensor_with(&allocator, vec![1, 2], |i| if i == 0 { 3 } else { 5 })?;
    assert!(FixedKvAppend::admit(&gapped, 3, 5).is_none());
    Ok(())
}
#[test]
fn fixed_kv_undo_omits_only_proven_zero_rows_and_preserves_other_heads() -> anyhow::Result<()> {
    for (seed_zero, dirty, saved) in [
        (true, 2, false),
        (true, 3, true),
        (true, usize::MAX, true),
        (false, 0, true),
    ] {
        let tail = if saved { 17. } else { 0. };
        let initial = [1., 2., tail, tail, 0., 3., 4., tail, tail, 0.];
        let mut tensor = Tensor::from_f32(&[1, 2, 5, 1], &initial)?;
        let append = FixedKvAppend {
            start_row: 2,
            row_count: 2,
        };
        let entry =
            FixedKvUndo::capture("cache".into(), append, &mut tensor, dirty, seed_zero).unwrap();
        assert_eq!(entry.saved.as_ref().map(Vec::len), saved.then_some(16));
        let address = tensor.as_bytes().as_ptr();
        let source = Tensor::from_f32(
            &[1, 2, 5, 1],
            &[99., 99., 6., 7., 99., 99., 99., 8., 9., 99.],
        )?;
        entry.import_rows(&mut tensor, &source)?;
        assert_eq!(
            tensor.to_vec_f32(),
            [1., 2., 6., 7., 0., 3., 4., 8., 9., 0.]
        );
        assert_eq!(tensor.as_bytes().as_ptr(), address);
        entry.restore(&mut tensor);
        assert_eq!(tensor.to_vec_f32(), initial);
    }
    Ok(())
}

#[test]
fn failed_host_alias_write_restores_new_row_and_keeps_committed_cursor() -> anyhow::Result<()> {
    let session = super::super::tests::tiny_decoder(false);
    let io = super::super::tests::tiny_decoder_io();
    let mut decoder = NativeDecodeSession::from_session_with_io(session, &io)?;
    let name = "cache";
    let mut map = PendingPastMap::new(None, [Ok((name, 4, true))])?;
    let initial = [1., 2., 3., 4.];
    map.insert_owned(name, Tensor::from_f32(&[1, 1, 4, 1], &initial)?, 4)?;
    decoder.past = map.finish()?;
    decoder.current_len = 2;

    let result: anyhow::Result<()> = decoder.with_host_past(|_, prior, undo| {
        let tensor = prior.exclusive_entries().unwrap().get_mut(name).unwrap();
        let tensor = Arc::get_mut(tensor).unwrap().ready_mut().unwrap();
        let append = FixedKvAppend {
            start_row: 2,
            row_count: 1,
        };
        undo.push(FixedKvUndo::capture(name.into(), append, tensor, usize::MAX, true).unwrap());
        tensor.unique_host_bytes_mut()?[8..12].copy_from_slice(&99f32.to_le_bytes());
        anyhow::bail!("fixture returns a failure after writing a permitted row")
    });
    assert!(result.is_err());
    assert_eq!(decoder.current_len(), 2);
    assert_eq!(decoder.past[name].to_vec_f32(), initial);
    assert!(
        decoder.past.exclusive_entries().is_some(),
        "retry can borrow the restored cache"
    );
    Ok(())
}

#[test]
fn storage_attention_kv_regrow_preserves_fixed_physical_strides_and_live_data() -> anyhow::Result<()>
{
    let session = super::super::tests::tiny_decoder(false);
    let (heads, init_cap, dim) = (2usize, 4usize, 3usize);
    for dtype in [
        DataType::Float16,
        DataType::Float8E4M3FN,
        DataType::BFloat16,
    ] {
        let row_bytes = dim * dtype.byte_size();
        let mut binding = session.allocate_device_binding_fixed_strides(
            "past_k",
            "present_k",
            dtype,
            vec![1, heads, init_cap, dim],
            vec![1, heads, 2, dim],
        )?;
        assert!(binding.fixed_physical_strides());
        // Write distinct bytes into live rows (0..2) of head 0 and head 1.
        let h0_live: Vec<u8> = (0..2 * row_bytes).map(|i| (i + 1) as u8).collect();
        let h1_live: Vec<u8> = (0..2 * row_bytes).map(|i| (i + 51) as u8).collect();
        binding.write_bytes(0, &h0_live)?;
        binding.write_bytes(init_cap * row_bytes, &h1_live)?;

        let mut kv = DecodeCpuKvState::from_parts_for_test(
            vec![binding],
            vec![("present_k".into(), "past_k".into())],
            init_cap,
            2,
        );
        // Grow past initial capacity (4 -> 8): live rows must migrate to new head
        // strides while preserving `fixed_physical_strides() == true`.
        kv.grow_to(&session, 6, 2)?;
        assert_eq!(kv.max_len, 8);
        assert_eq!(kv.logical_len, 2);
        let grown = kv.binding_for_test(0);
        assert!(grown.fixed_physical_strides());
        assert_eq!(grown.physical_shape(), &[1, heads, 8, dim]);
        let mut got_h0 = vec![0u8; 2 * row_bytes];
        let mut got_h1 = vec![0u8; 2 * row_bytes];
        grown.read_bytes_range_into(0, &mut got_h0)?;
        grown.read_bytes_range_into(8 * row_bytes, &mut got_h1)?;
        assert_eq!(got_h0, h0_live);
        assert_eq!(got_h1, h1_live);

        // Snapshot + mutate + restore must round-trip cleanly on fixed-stride KV.
        let alloc = session.host_tensor_allocator()?;
        let snap = kv.snapshot(&alloc, super::super::NativeSnapshotPurpose::Independent)?;
        kv.set_logical_len(0)?;
        kv.restore_snapshot(&snap)?;
        assert_eq!(kv.logical_len, 2);
        let restored = kv.binding_for_test(0);
        restored.read_bytes_range_into(0, &mut got_h0)?;
        restored.read_bytes_range_into(8 * row_bytes, &mut got_h1)?;
        assert_eq!(got_h0, h0_live);
        assert_eq!(got_h1, h1_live);
    }
    Ok(())
}
