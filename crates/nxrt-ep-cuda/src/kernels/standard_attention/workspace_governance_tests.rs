fn region(layout: StdAttentionWorkspaceLayout, index: usize) -> WorkspaceView {
    let backing = WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(256usize as *mut c_void),
        layout.bytes(),
    );
    layout.bind(Some(backing)).unwrap()[index]
}
fn slots(count: usize) -> [bool; 4] {
    std::array::from_fn(|index| index < count)
}
fn requirement(
    inputs: &[TensorMetadata<'_>],
    q: Option<usize>,
    kv: Option<usize>,
    mask: bool,
    count: usize,
) -> Result<WorkspaceRequirement> {
    let dtype = inputs
        .first()
        .map_or(DataType::Undefined, |input| input.dtype);
    let outputs = (0..count)
        .map(|_| OutputMetadata::Unresolved { dtype })
        .collect::<Vec<_>>();
    super::std_attention_workspace_requirement(
        inputs,
        q,
        kv,
        mask,
        false,
        slots(count),
        &outputs,
        0,
        false,
    )
}
// CPU-only unit tests (no GPU needed) for the governed default-domain
// `Attention` score + staged-K/V composite (#736): shared sizing, route
// split, and retained capacity.
use super::*;
use nxrt_ep_api::TensorMetadata;
use nxrt_memory_api::MemoryRole;

#[test]
fn fixed_pair_recorded_singleton_flash_has_no_row_or_other_geometry_fallback() {
    let select = |q_rows, width, external, singleton| {
        select_flash_launch(1, 2, q_rows, width, width, false, 0, external, singleton)
    };
    assert!(select(1, 128, true, false).unwrap().is_none());
    let launch = select(1, 128, true, true).unwrap().unwrap();
    assert_eq!(launch.entry, "attention_flash_singleton_d128");
    assert!(launch.tiled.is_none());
    let launch = select(1, 256, true, true).unwrap().unwrap();
    assert_eq!(launch.entry, "attention_flash_singleton_d256");
    assert!(launch.tiled.is_none());
    for (q_rows, width, external) in [(2, 128, true), (1, 257, true), (1, 128, false)] {
        assert!(select(q_rows, width, external, true).is_err());
    }

    let q = [1, 2, 1, 2];
    let cache = [1, 2, 128, 2];
    let inputs = [
        meta(DataType::Float32, &q),
        meta(DataType::Float16, &cache),
        meta(DataType::Float16, &cache),
        meta(DataType::Bool, &[128]),
        TensorMetadata::new(DataType::Float16, &[], false),
        TensorMetadata::new(DataType::Float16, &[], false),
        meta(DataType::Int64, &[1]),
    ];
    let outputs = [OutputMetadata::tensor(DataType::Float32, &q)];
    let work = |singleton| {
        std_attention_workspace_requirement(
            &inputs,
            None,
            None,
            false,
            false,
            [true, false, false, false],
            &outputs,
            0,
            singleton,
        )
        .unwrap()
        .capacity
        .minimum()
    };
    assert_eq!(
        work(false) - work(true),
        2 * 128 * 4,
        "only the ordinary row allocates scores"
    );
}

#[test]
fn masked_external_fp16_workspace_does_not_stash_full_cache() {
    let q_shape = [1, 2, 2, 4];
    let k_shape = [1, 2, 2048, 4];
    let v_shape = [1, 2, 2048, 3];
    let mask_shape = [1, 1, 2, 2048];
    let inputs = [
        TensorMetadata::new(DataType::Float32, &q_shape, true),
        TensorMetadata::new(DataType::Float16, &k_shape, true),
        TensorMetadata::new(DataType::Float16, &v_shape, true),
        TensorMetadata::new(DataType::Bool, &mask_shape, true),
        TensorMetadata::new(DataType::Float16, &[], false),
        TensorMetadata::new(DataType::Float16, &[], false),
        TensorMetadata::new(DataType::Int64, &[1], true),
    ];
    let capacity = requirement(&inputs, None, None, false, 1)
        .unwrap()
        .capacity
        .minimum();
    let control = std_attention_workspace_layout(
        1, 2, 2, 2048, 2, 2048, 4, 2048, 3, 2, false, false, false, false, false, 1, false, 0,
    )
    .unwrap();
    assert_eq!(capacity, control.bytes() as u64);
    let mut standard = inputs;
    standard[0].dtype = DataType::Float16;
    assert!(
        requirement(&standard, None, None, false, 1)
            .unwrap()
            .capacity
            .minimum()
            > capacity,
        "standard same-dtype Attention keeps its existing workspace policy"
    );
    for invalid in [&[1, 3, 2, 2048][..], &[1, 1, 2, 2049], &[1, 1, 2, 0]] {
        let mut malformed = inputs;
        malformed[3] = TensorMetadata::new(DataType::Bool, invalid, true);
        let error = requirement(&malformed, None, None, false, 1).unwrap_err();
        assert!(error.to_string().contains("cannot address"), "{error}");
    }
}

fn meta(dtype: DataType, shape: &[usize]) -> TensorMetadata<'_> {
    TensorMetadata::new(dtype, shape, true)
}

fn dense_inputs(
    dtype: DataType,
    batch: usize,
    q_seq: usize,
    past_seq: usize,
) -> Vec<TensorMetadata<'static>> {
    let q = Box::leak(Box::new([batch, q_seq, 32 * 128]));
    let kv = Box::leak(Box::new([batch, q_seq, 8 * 128]));
    let absent_mask = Box::leak(Box::new([]));
    let past = Box::leak(Box::new([batch, 8, past_seq, 128]));
    vec![
        meta(dtype, q),
        meta(dtype, kv),
        meta(dtype, kv),
        TensorMetadata::new(DataType::Undefined, absent_mask, false),
        meta(dtype, past),
        meta(dtype, past),
    ]
}

#[test]
fn complete_layout_is_disjoint_and_requires_valid_caller_backing() {
    let layout = std_attention_workspace_layout(
        2, 4, 1, 8, 2, 8, 3, 8, 5, 2, true, true, true, true, true, 2, true, 320,
    )
    .unwrap();
    #[repr(align(256))]
    struct Backing([u8; 4096]);
    let mut backing = Backing([0; 4096]);
    let view = WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(backing.0.as_mut_ptr().cast()),
        layout.bytes(),
    );
    let parts = layout.bind(Some(view)).unwrap();
    assert_eq!(parts[SCORES].bytes(), 2 * 4 * 8 * 4);
    assert_eq!(parts[DEVICE_LENGTH].bytes(), 2 * 4);
    assert_eq!(parts[OFFSETS].bytes(), 16);
    assert_eq!(parts[PAD_LIMITS].bytes(), 16);
    assert_eq!(parts[STAGED_KEY].bytes(), 2 * 2 * 8 * 3 * 2);
    assert_eq!(parts[STAGED_VALUE].bytes(), 2 * 2 * 8 * 5 * 2);
    assert_eq!(parts[PRESENT_KEY].bytes(), parts[STAGED_KEY].bytes());
    assert_eq!(parts[PRESENT_VALUE].bytes(), parts[STAGED_VALUE].bytes());
    assert_eq!(parts[SPLIT_PARTIALS].bytes(), 320);
    for pair in parts.windows(2) {
        assert!(pair[0].ptr().0 as usize + pair[0].bytes() <= pair[1].ptr().0 as usize);
    }
    for bad in [
        None,
        Some(WorkspaceView::new(view.ptr(), layout.bytes() - 1)),
        Some(WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut((view.ptr().0 as usize + 1) as *mut c_void),
            layout.bytes(),
        )),
        Some(WorkspaceView::new(
            nxrt_ep_api::DevicePtrMut((usize::MAX - 255) as *mut c_void),
            layout.bytes(),
        )),
    ] {
        assert!(
            layout
                .bind(bad)
                .unwrap_err()
                .to_string()
                .contains("prepare and pass")
        );
    }
    assert!(attention_split_scratch_bytes(u64::MAX, 2, 8).is_err());
    assert!(attention_split_scratch_bytes(2, 2, u64::MAX).is_err());
    assert!(
        std_attention_workspace_layout(
            1,
            1,
            1,
            1,
            1,
            usize::MAX,
            2,
            1,
            2,
            4,
            true,
            true,
            false,
            false,
            false,
            1,
            false,
            0
        )
        .is_err()
    );
}

#[test]
fn output_holes_keep_their_positional_scratch_and_validate_dtypes() {
    use nxrt_ir::{NodeId, ValueId};
    let node = Node::new_with_output_slots(
        NodeId(0),
        "Attention",
        vec![],
        vec![Some(ValueId(0)), None, Some(ValueId(2))],
    );
    let slots = std_attention_output_slots(&node).unwrap();
    assert_eq!(slots, [true, false, true, false]);
    let inputs = [
        meta(DataType::Float32, &[1, 2, 1, 3]),
        meta(DataType::Float32, &[1, 1, 2, 3]),
        meta(DataType::Float32, &[1, 1, 2, 5]),
    ];
    let outputs = [
        OutputMetadata::tensor(DataType::Float32, &[1, 2, 1, 5]),
        OutputMetadata::Absent,
        OutputMetadata::tensor(DataType::Float32, &[1, 1, 2, 5]),
    ];
    let req = std_attention_workspace_requirement(
        &inputs, None, None, true, false, slots, &outputs, 0, false,
    )
    .unwrap();
    let expected = std_attention_workspace_layout(
        1, 2, 1, 2, 1, 2, 3, 2, 5, 4, true, false, false, true, false, 1, false, 0,
    )
    .unwrap();
    assert_eq!(req.capacity.minimum(), expected.bytes() as u64);
    assert!(region(expected, PRESENT_KEY).bytes() > 0);
    assert_eq!(region(expected, PRESENT_VALUE).bytes(), 0);
    assert!(
        validate_std_attention_outputs(
            slots,
            &outputs[..1],
            (DataType::Float32, DataType::Float32)
        )
        .unwrap_err()
        .to_string()
        .contains("output slots")
    );
    let mut wrong = outputs.clone();
    wrong[2] = OutputMetadata::Unresolved {
        dtype: DataType::Float16,
    };
    assert!(
        validate_std_attention_outputs(slots, &wrong, (DataType::Float32, DataType::Float32))
            .unwrap_err()
            .to_string()
            .contains("output slot 2 dtype")
    );
}

#[test]
fn output_capacity_funds_the_selected_decode_and_physical_span() {
    let inputs = [
        meta(DataType::Float16, &[1, 4, 1, 3]),
        meta(DataType::Float16, &[1, 2, 1, 3]),
        meta(DataType::Float16, &[1, 2, 1, 5]),
        meta(DataType::Float32, &[1, 1, 1, 1024]),
        meta(DataType::Float16, &[1, 2, 1024, 3]),
        meta(DataType::Float16, &[1, 2, 1024, 5]),
    ];
    let outputs = [
        OutputMetadata::tensor(DataType::Float16, &[1, 4, 1, 5]),
        OutputMetadata::tensor(DataType::Float16, &[1, 2, 1024, 3]),
        OutputMetadata::tensor(DataType::Float16, &[1, 2, 1024, 5]),
    ];
    let split = attention_split_config(true, true, false, false, 1024, 4, 5);
    let bytes = split
        .map(|(splits, _)| attention_split_scratch_bytes(splits, 4, 5).unwrap())
        .unwrap_or(0);
    let expected = std_attention_workspace_layout(
        1, 4, 1, 1024, 2, 1024, 3, 1024, 5, 2, true, false, false, false, false, 1, true, bytes,
    )
    .unwrap();
    let req = std_attention_workspace_requirement(
        &inputs,
        None,
        None,
        true,
        false,
        [true, true, true, false],
        &outputs,
        0,
        false,
    )
    .unwrap();
    assert_eq!(req.capacity.minimum(), expected.bytes() as u64);
    assert_eq!(region(expected, DEVICE_LENGTH).bytes(), 4);
    assert_eq!(region(expected, SPLIT_PARTIALS).bytes(), bytes);
}

#[test]
fn capture_signature_requires_the_exact_borrowed_address_and_layout() {
    let warmed = StdAttnCaptureSignature {
        dtype: DataType::Float32,
        inputs: vec![],
        outputs: vec![],
        batch: 1,
        q_heads: 2,
        kv_heads: 1,
        q_seq: 1,
        key_cap: 1024,
        head_size: 3,
        v_head_size: 5,
        workspace_base: 256,
        workspace_bytes: 2048,
        split: Some((4, 256)),
        default_offset: 7,
    };
    let mut state = Some(warmed.clone());
    StandardAttentionKernel::validate_capture_signature(&state, &warmed).unwrap();
    for changed in [
        StdAttnCaptureSignature {
            workspace_base: 512,
            ..warmed.clone()
        },
        StdAttnCaptureSignature {
            workspace_bytes: 4096,
            ..warmed.clone()
        },
        StdAttnCaptureSignature {
            split: None,
            ..warmed.clone()
        },
        StdAttnCaptureSignature {
            default_offset: 8,
            ..warmed.clone()
        },
    ] {
        assert!(
            StandardAttentionKernel::validate_capture_signature(&state, &changed)
                .unwrap_err()
                .to_string()
                .contains("signature changed")
        );
    }
    let previous = state.take();
    assert!(
        StandardAttentionKernel::validate_capture_signature(&state, &warmed)
            .unwrap_err()
            .to_string()
            .contains("without a successful warmed")
    );
    assert!(previous.is_some());
}

#[test]
fn scores_bytes_matches_score_count_formula() {
    // Planning and execution size the governed score buffer through this
    // exact helper (#736), so pin its formula: `batch·heads·q_seq·total_seq`
    // fp32 scores. A degenerate geometry still reserves one element.
    let (batch, heads, q_seq, total) = (2usize, 4usize, 8usize, 130usize);
    assert_eq!(
        std_attention_scores_bytes(batch, heads, q_seq, total).unwrap(),
        batch * heads * q_seq * total * std::mem::size_of::<f32>()
    );
    assert_eq!(
        std_attention_scores_bytes(0, heads, q_seq, total).unwrap(),
        std::mem::size_of::<f32>()
    );
}

#[test]
fn prefill_without_past_retains_the_composite() {
    // Multi-token prefill (the 512-MiB-class worst case) retains the lane
    // peak, sized to `batch·heads·q_seq·key` fp32. With no past
    // cache there is no aliased growth to stage.
    let hidden = 32 * 128;
    let q = [1usize, 2048, hidden];
    let kv = [1usize, 2048, hidden];
    let inputs = [
        meta(DataType::Float32, &q),
        meta(DataType::Float32, &kv),
        meta(DataType::Float32, &kv),
    ];
    let req = requirement(&inputs, Some(32), Some(32), true, 3).unwrap();
    // Bound present outputs (3-output node, !want_qk) with head_size <= 256
    // use FlashAttention tiled online-softmax prefill: zero global score
    // staging (saving 512 MiB at seq=2048).
    let flash_layout = std_attention_workspace_layout(
        1, 32, 2048, 2048, 32, 2048, 128, 2048, 128, 4, false, false, false, false, false, 1,
        false, 0,
    )
    .unwrap();
    assert_eq!(req.capacity.minimum(), flash_layout.bytes() as u64);
    assert_eq!(region(flash_layout, SCORES).bytes(), 0);
    assert_eq!(region(flash_layout, PRESENT_KEY).bytes(), 0);
    assert_eq!(req.lifetime, WorkspaceLifetime::SessionPersistent);
    assert!(matches!(
        req.role(),
        MemoryRole::Workspace { step_scoped: false }
    ));
    assert_eq!(req.alignment, STD_SCORES_ALIGN);

    // Requesting the 4th qk_matmul_output tensor disables FlashAttention
    // prefill and falls back to exact score staging.
    let req_qk = requirement(&inputs, Some(32), Some(32), true, 4).unwrap();
    let scores_layout = std_attention_workspace_layout(
        1, 32, 2048, 2048, 32, 2048, 128, 2048, 128, 4, true, false, false, false, false, 1, false,
        0,
    )
    .unwrap();
    assert_eq!(req_qk.capacity.minimum(), scores_layout.bytes() as u64);
    assert_eq!(region(scores_layout, SCORES).bytes(), 32 * 2048 * 2048 * 4);
}

#[test]
fn dense_single_token_growth_stages_both_as_session_persistent() {
    let inputs = dense_inputs(DataType::Float16, 1, 1, 2048);
    let layout = std_attention_workspace_layout(
        1, 32, 1, 2049, 8, 2049, 128, 2049, 128, 2, true, true, true, false, false, 1, false, 0,
    )
    .unwrap();
    let req = requirement(&inputs, Some(32), Some(8), true, 3).unwrap();
    assert_eq!(req.capacity.minimum(), layout.bytes() as u64);
    assert_eq!(region(layout, STAGED_KEY).bytes(), 8 * 2049 * 128 * 2);
    assert_eq!(region(layout, STAGED_VALUE).bytes(), 8 * 2049 * 128 * 2);
    assert_eq!(req.lifetime, WorkspaceLifetime::SessionPersistent);
    assert!(matches!(
        req.role(),
        MemoryRole::Workspace { step_scoped: false }
    ));
}

#[test]
fn dense_prefill_growth_retains_both_staging_regions() {
    let inputs = dense_inputs(DataType::Float32, 2, 8, 128);
    let layout = std_attention_workspace_layout(
        2, 32, 8, 136, 8, 136, 128, 136, 128, 4, false, true, true, false, false, 2, false, 0,
    )
    .unwrap();
    let req = requirement(&inputs, Some(32), Some(8), true, 3).unwrap();
    assert_eq!(req.capacity.minimum(), layout.bytes() as u64);
    assert!(region(layout, STAGED_KEY).bytes() != 0);
    assert!(region(layout, STAGED_VALUE).bytes() != 0);
    assert_eq!(req.lifetime, WorkspaceLifetime::SessionPersistent);
    assert!(matches!(
        req.role(),
        MemoryRole::Workspace { step_scoped: false }
    ));
}

#[test]
fn unresolved_outputs_cover_dense_aliasing_even_when_mask_matches_past() {
    let inputs = [
        meta(DataType::Float32, &[1, 2, 1, 3]),
        meta(DataType::Float32, &[1, 1, 1, 3]),
        meta(DataType::Float32, &[1, 1, 1, 5]),
        meta(DataType::Float32, &[1, 1, 1, 4]),
        meta(DataType::Float32, &[1, 1, 4, 3]),
        meta(DataType::Float32, &[1, 1, 4, 5]),
    ];
    let unresolved = [
        OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        },
        OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        },
        OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        },
    ];
    let dense = [
        OutputMetadata::tensor(DataType::Float32, &[1, 2, 1, 5]),
        OutputMetadata::tensor(DataType::Float32, &[1, 1, 5, 3]),
        OutputMetadata::tensor(DataType::Float32, &[1, 1, 5, 5]),
    ];
    let requirement = |outputs: &[OutputMetadata<'_>]| {
        std_attention_workspace_requirement(
            &inputs,
            None,
            None,
            true,
            false,
            [true, true, true, false],
            outputs,
            0,
            false,
        )
        .unwrap()
    };
    let known = requirement(&dense);
    assert!(requirement(&unresolved).capacity.minimum() >= known.capacity.minimum());
    let mut one_unknown = dense.clone();
    one_unknown[1] = unresolved[1].clone();
    assert!(requirement(&one_unknown).capacity.minimum() >= known.capacity.minimum());
    one_unknown = dense.clone();
    one_unknown[2] = unresolved[2].clone();
    assert!(requirement(&one_unknown).capacity.minimum() >= known.capacity.minimum());
    let frozen = [
        dense[0].clone(),
        OutputMetadata::tensor(DataType::Float32, &[1, 1, 4, 3]),
        OutputMetadata::tensor(DataType::Float32, &[1, 1, 4, 5]),
    ];
    assert!(requirement(&frozen).capacity.minimum() < known.capacity.minimum());
}

#[test]
fn one_known_output_capacity_bounds_the_unresolved_peer() {
    let inputs = [
        meta(DataType::Float32, &[1, 2, 1, 3]),
        meta(DataType::Float32, &[1, 1, 1, 3]),
        meta(DataType::Float32, &[1, 1, 1, 5]),
        meta(DataType::Float32, &[1, 1, 1, 4]),
        meta(DataType::Float32, &[1, 1, 4, 3]),
        meta(DataType::Float32, &[1, 1, 4, 5]),
    ];
    let outputs = [
        OutputMetadata::tensor(DataType::Float32, &[1, 2, 1, 5]),
        OutputMetadata::tensor(DataType::Float32, &[1, 1, 11, 3]),
        OutputMetadata::tensor(DataType::Float32, &[1, 1, 11, 5]),
    ];
    let requirement = |outputs: &[OutputMetadata<'_>]| {
        std_attention_workspace_requirement(
            &inputs,
            None,
            None,
            true,
            false,
            [true, true, true, false],
            outputs,
            0,
            false,
        )
    };
    let known = requirement(&outputs).unwrap();
    for index in [1, 2] {
        let mut mixed = outputs.clone();
        mixed[index] = OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        };
        assert!(requirement(&mixed).unwrap().capacity.minimum() >= known.capacity.minimum());
    }
    let mut mismatched = outputs.clone();
    mismatched[2] = OutputMetadata::tensor(DataType::Float32, &[1, 1, 12, 5]);
    assert!(
        requirement(&mismatched)
            .unwrap_err()
            .to_string()
            .contains("physical capacities")
    );
}

#[test]
fn non_float_or_unresolvable_metadata_reserves_nothing() {
    // Non-float operand: rejected by `run`, so charge nothing.
    let q_i = [1usize, 8, 256];
    let int_inputs = [
        meta(DataType::Int32, &q_i),
        meta(DataType::Int32, &q_i),
        meta(DataType::Int32, &q_i),
    ];
    assert_eq!(
        requirement(&int_inputs, Some(4), Some(4), true, 3).unwrap(),
        WorkspaceRequirement::NONE
    );
    // Rank-2 shape is not a resolvable attention operand.
    let bad = [8usize, 256];
    let bad_inputs = [
        meta(DataType::Float32, &bad),
        meta(DataType::Float32, &bad),
        meta(DataType::Float32, &bad),
    ];
    assert_eq!(
        requirement(&bad_inputs, Some(4), Some(4), true, 3).unwrap(),
        WorkspaceRequirement::NONE
    );
}

#[test]
fn adaptive_split_geometry_fills_a_wave_and_stays_capture_safe() {
    // Target ~ATTN_SPLIT_TARGET_BLOCKS
    // blocks = total_rows * num_splits, floored so no split covers fewer than
    // ATTN_SPLIT_MIN_CHUNK keys. For V2-Lite's 16 decode rows the deep-cap
    // optimum measured on H200 is num_splits=32 (grid ~512, ~one wave).
    let rows = 16;
    // Deep cap: capped by the target-blocks wave, not by cap.
    let (n, chunk) = attention_split_geometry(4096, rows).unwrap();
    assert_eq!(n, 32, "deep cap should target ~a full wave of blocks");
    assert_eq!(chunk, 128, "keys per split at the deep optimum");
    assert!(rows * n >= ATTN_SPLIT_TARGET_BLOCKS / 2);
    // Extreme cap: split count is clamped by the wave target (never explodes),
    // so chunk grows instead — keeps the combine loop + scratch bounded.
    let (n_hi, chunk_hi) = attention_split_geometry(16384, rows).unwrap();
    assert_eq!(n_hi, 32);
    assert_eq!(chunk_hi, 512);
    // Shallow cap: MIN_CHUNK floor caps useful splits (cap/MIN_CHUNK), so we
    // scale down gracefully rather than over-splitting tiny rows.
    let (n_lo, chunk_lo) = attention_split_geometry(512, rows).unwrap();
    assert_eq!(n_lo, 4);
    assert_eq!(chunk_lo, 128);
    // Narrow cap: below 2*MIN_CHUNK there is no useful split — stay monolithic.
    assert_eq!(attention_split_geometry(128, rows), None);
    assert_eq!(attention_split_geometry(0, rows), None);
    // Causal and raw-score outputs must keep the monolithic route.
    assert_eq!(
        attention_split_config(true, true, true, false, 4096, rows, 64),
        None
    );
    assert_eq!(
        attention_split_config(true, true, false, true, 4096, rows, 64),
        None
    );
    assert_eq!(
        attention_split_config(true, true, false, false, 4096, rows, 64),
        Some((n, chunk))
    );
    // Same fixed cap/rows always yields the same geometry — the property the
    // CUDA-graph capture path relies on (no dependence on live seqlen).
    assert_eq!(
        attention_split_geometry(4096, rows),
        attention_split_geometry(4096, rows)
    );
}

#[test]
fn tiled_prefill_fits_the_device_shared_memory_budget() {
    // sm_86/sm_89 opt in to 99 KiB per block, sm_75 to 64 KiB.
    let (ampere, turing) = (101_376, 65_536);
    let d128 = tiled_prefill(128, 128, ampere).unwrap();
    assert_eq!(d128.entry, "attention_tiled_prefill_d128");
    assert_eq!((d128.queries, d128.shared_bytes), (64, 69_648));
    assert_eq!(tiled_prefill(128, 128, turing), None);
    let d512 = tiled_prefill(512, 512, turing).unwrap();
    assert_eq!(
        (d512.entry, d512.queries),
        ("attention_tiled_prefill_d512", 16)
    );
    assert_eq!(
        tiled_prefill(48, 64, ampere).unwrap().entry,
        "attention_tiled_prefill_d64"
    );
    assert_eq!(
        tiled_prefill(256, 200, ampere).unwrap().entry,
        "attention_tiled_prefill_d256"
    );
    assert_eq!(tiled_prefill(513, 64, ampere), None);

    // Head sizes above 256 skip global scores only where d512 fits.
    assert!(use_flash_prefill(1, 8, 512, 512, 512, false, turing));
    assert!(!use_flash_prefill(1, 8, 512, 512, 512, false, 49_152));
    assert!(use_flash_prefill(1, 8, 512, 128, 128, false, 0));

    // Short prompts keep the warp-per-row kernel unless only the tiles fit.
    assert_eq!(select_tiled_prefill(31, 128, 128, ampere), None);
    assert_eq!(select_tiled_prefill(32, 128, 128, ampere), Some(d128));
    assert_eq!(
        select_tiled_prefill(2, 512, 512, ampere).map(|t| t.entry),
        Some(d512.entry)
    );
}
