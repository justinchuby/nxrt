use super::*;

fn embeds(rows: usize, hidden: usize) -> Tensor {
    let values: Vec<f32> = (0..rows * hidden).map(|value| value as f32).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Tensor::from_raw(DataType::Float32, vec![1, rows, hidden], &bytes).expect("embeds")
}

#[test]
fn only_a_leading_batch_of_one_exposes_a_sequence_axis() {
    assert_eq!(sequence_aligned_rows(&embeds(4, 2)), Some(4));
    let flat = Tensor::from_raw(DataType::Float32, vec![4], &[0u8; 16]).expect("flat");
    assert_eq!(sequence_aligned_rows(&flat), None);
}

#[test]
fn slicing_a_step_input_takes_exactly_its_row_range() {
    let hidden = 3;
    let step_inputs = vec![("inputs_embeds".to_string(), embeds(4, hidden))];
    let sliced = slice_step_inputs(
        &step_inputs,
        1,
        2,
        &nxrt_session::HostTensorAllocator::standalone(),
    )
    .expect("slice");
    let (port, tensor) = &sliced[0];
    assert_eq!(port, "inputs_embeds");
    assert_eq!(tensor.shape, vec![1, 2, hidden]);
    let taken: Vec<f32> = tensor
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    // Rows 1 and 2 of a [1, 4, 3] tensor numbered 0..12.
    assert_eq!(taken, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
}

#[test]
fn slicing_past_the_sequence_axis_is_refused() {
    let step_inputs = vec![("inputs_embeds".to_string(), embeds(4, 3))];
    let error = slice_step_inputs(
        &step_inputs,
        3,
        2,
        &nxrt_session::HostTensorAllocator::standalone(),
    )
    .expect_err("out of range");
    assert!(
        error.to_string().contains("cannot take"),
        "unexpected error: {error}"
    );
}

#[test]
fn plugin_sessions_decompose_variable_and_long_prompts_without_affecting_exact_or_replay() {
    // Exact ladder widths stay a single forward; variable lengths decompose cleanly
    // when padded buckets are unavailable.
    assert_eq!(
        prefill_chunk_plan(None, true, true, false, false, Some(8192), 0, 2048),
        None
    );
    assert_eq!(
        prefill_chunk_plan(None, true, true, false, false, Some(8192), 0, 180),
        Some(vec![128, 32, 16, 4])
    );
    // With `valid_tokens` bucket padding enabled, 4..=2560 runs in ONE forward
    // and >2560 runs full 2048 chunks plus ONE padded tail forward.
    assert_eq!(
        prefill_chunk_plan(None, true, false, true, false, Some(8192), 0, 180),
        None
    );
    assert_eq!(
        prefill_chunk_plan(None, true, false, true, false, Some(8192), 0, 2283),
        None
    );
    assert_eq!(
        prefill_chunk_plan(None, true, false, true, false, Some(8192), 0, 3000),
        Some(vec![2048, 952])
    );
    assert_eq!(
        prefill_chunk_plan(None, true, false, true, false, Some(8192), 0, 3),
        Some(vec![1, 1, 1])
    );
    // Near end of fixed context where padding would exceed capacity, fall back to exact ladder.
    assert_eq!(
        prefill_chunk_plan(None, true, false, true, false, Some(8192), 8150, 35),
        Some(vec![32, 1, 1, 1])
    );
    assert_eq!(
        prefill_chunk_plan(None, true, true, false, false, Some(8192), 0, 2560),
        Some(vec![2048, 512])
    );
    assert_eq!(
        prefill_chunk_plan(None, true, true, false, false, Some(8192), 0, 4096),
        Some(vec![2048, 2048])
    );
    // Sparse-indexed QSA partitions (512K..1M) bound indexer scratch to <= 512 MiB.
    assert_eq!(
        prefill_chunk_plan(None, true, true, false, false, Some(262_144), 0, 4096),
        Some(vec![2048, 2048])
    );
    assert_eq!(
        prefill_chunk_plan(None, true, true, false, false, Some(524_288), 0, 2048),
        Some(vec![1024, 1024])
    );
    assert_eq!(
        prefill_chunk_plan(None, true, true, false, false, Some(1_048_576), 0, 1024),
        Some(vec![512, 512])
    );
    // Dense fixed-attention partitions retain the conservative 256 MiB mask cap.
    assert_eq!(
        prefill_chunk_plan(None, true, false, false, false, Some(131_072), 0, 1024),
        Some(vec![512, 512])
    );
    assert_eq!(
        prefill_chunk_plan(None, true, false, false, false, Some(1_048_576), 0, 256),
        Some(vec![64, 64, 64, 64])
    );
    // Non-plugin sessions and historical replays do not auto-chunk.
    assert_eq!(
        prefill_chunk_plan(None, false, true, false, false, Some(1_048_576), 0, 4096),
        None
    );
    assert_eq!(
        prefill_chunk_plan(None, true, true, false, true, Some(1_048_576), 0, 4096),
        None
    );
    // Explicit metadata chunk size always takes precedence.
    assert_eq!(
        prefill_chunk_plan(
            NonZeroUsize::new(512),
            true,
            false,
            true,
            false,
            Some(1_048_576),
            0,
            1024
        ),
        Some(vec![512, 512])
    );
}
