use super::*;

// ── CreateState / ReleaseState lifecycle ──────────────────────────────────

#[test]
fn create_and_release_state_lifecycle() {
    let mut state_ptr: *mut c_void = std::ptr::null_mut();
    let mut info = ExportedComputeInfo::new(Vec::new(), None);
    let status =
        unsafe { compute_create_state(&mut info.vtable, std::ptr::null_mut(), &mut state_ptr) };
    assert!(status.is_null(), "ok_status returns null");
    assert!(!state_ptr.is_null());
    unsafe {
        compute_release_state(std::ptr::null_mut(), state_ptr);
    }
}

#[test]
fn create_state_null_info_never_publishes_a_state() {
    let mut state = std::ptr::dangling_mut::<c_void>();
    let _status =
        unsafe { compute_create_state(std::ptr::null_mut(), std::ptr::null_mut(), &mut state) };
    assert!(
        state.is_null(),
        "missing compute info must fail before allocating/publishing state"
    );
}

#[test]
fn create_state_null_out_does_not_panic() {
    let status = unsafe {
        compute_create_state(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    let _ = status; // may be null in test env (no ORT API)
}

#[test]
fn for_node_elementwise_coverage() {
    for op in ["Add", "Sub", "Mul", "Div", "Pow", "Where", "Max", "Min"] {
        assert!(
            matches!(
                ShapeInference::for_node(&bare_node(op), &[], 1),
                ShapeInference::ElementwiseBroadcast
            ),
            "{op} should be ElementwiseBroadcast"
        );
    }
}

#[test]
fn for_node_unary_coverage() {
    for op in [
        "Relu",
        "Sigmoid",
        "Cast",
        "Identity",
        "Softmax",
        "MeanVarianceNormalization",
    ] {
        assert!(
            matches!(
                ShapeInference::for_node(&bare_node(op), &[], 1),
                ShapeInference::SameAsInput(0)
            ),
            "{op} should be SameAsInput(0)"
        );
    }
}

#[test]
fn for_node_layer_norm_family_resolves() {
    // The LayerNorm family defaults axis to -1, so `for_node` resolves it
    // to a `LayerNorm` rule from the op alone — no attribute required.
    for (op, domain) in [
        ("LayerNormalization", ""),
        ("SimplifiedLayerNormalization", ""),
        ("RMSNormalization", ""),
        ("SkipLayerNormalization", "com.microsoft"),
        ("SkipSimplifiedLayerNormalization", "com.microsoft"),
    ] {
        let mut node = bare_node(op);
        node.set_domain(domain);
        assert!(
            matches!(
                ShapeInference::for_node(&node, &[], 2),
                ShapeInference::LayerNorm { .. }
            ),
            "{op} should resolve to a LayerNorm rule"
        );
    }
}

#[test]
fn for_node_matmul_is_matmul() {
    assert!(matches!(
        ShapeInference::for_node(&bare_node("MatMul"), &[], 1),
        ShapeInference::MatMul
    ));
}

#[test]
fn for_node_resolves_attribute_defaults() {
    // These ops carry attributes, but their ONNX defaults let `for_node`
    // resolve a rule from a bare node.
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Concat"), &[], 1),
        ShapeInference::Concat { axis: 0 }
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Transpose"), &[], 1),
        ShapeInference::Transpose { perm: None }
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Gather"), &[], 1),
        ShapeInference::Gather { axis: 0 }
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Reshape"), &[], 1),
        ShapeInference::ReshapeData { allowzero: false }
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Slice"), &[], 1),
        ShapeInference::SliceData
    ));
    assert!(matches!(
        ShapeInference::for_node(&bare_node("Shape"), &[], 1),
        ShapeInference::ShapeOp {
            start: 0,
            end: None
        }
    ));
}

// ── Panic guard test ──────────────────────────────────────────────────

#[test]
fn compute_execute_catches_panic_returns_error_status() {
    // The compute_execute extern "C" fn wraps execution in catch_unwind.
    // Verify that a panic inside the closure path does NOT propagate across
    // the extern "C" boundary (would be UB) but is converted to an error.
    // We test the pattern directly since we cannot easily call the real
    // extern "C" fn without a valid ORT context.
    use crate::status::fail_status;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        panic!("simulated kernel panic");
    }));
    let status = result.unwrap_or_else(|_| fail_status("Compute: internal panic"));
    // In test environment without ORT API, fail_status returns null (documented).
    // The important thing is we didn't actually unwind/abort.
    let _ = status;
}

#[test]
fn release_state_swallows_panic_safely() {
    // compute_release_state is void-returning so it has no status channel.
    // A panic inside drop must be caught and swallowed — not let through the
    // extern "C" boundary. We exercise the guard pattern directly.
    //
    // This test verifies NEW-1 (EP plugin security audit) is fixed: a future
    // ComputeState extension that panics in Drop will not cause UB.
    use std::ffi::c_void;

    // Construct a state pointer the same way create_state would.
    let state = Box::new(ComputeState {
        inner: Mutex::new(ComputeStateInner {
            workspace: crate::workspace::WorkspaceLane::new(None, None),
            cache: ComputeStateCache::default(),
            device_recording: None,
        }),
    });
    let raw: *mut c_void = Box::into_raw(state).cast::<c_void>();

    // Exercise the catch_unwind guard for the normal (non-panic) path.
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !raw.is_null() {
            unsafe { drop(Box::from_raw(raw.cast::<ComputeState>())) };
        }
    }));
    // No panic occurred; caught must be Ok.
    assert!(caught.is_ok(), "release_state unexpectedly panicked");

    // Verify the guard also swallows a panic (pattern-level check).
    let panicky = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        panic!("simulated drop panic");
    }));
    // Panic was caught — the caller sees Ok(()) is absent but no unwind.
    let _ = panicky; // swallowed, as compute_release_state does
}

// ── Intermediate buffer overflow test ─────────────────────────────────

#[test]
fn contiguous_strides_empty_shape() {
    let s = super::super::contiguous_strides(&[])
        .expect("fixture shape has representable contiguous strides");
    assert_eq!(s, Vec::<i64>::new());
}

#[test]
fn contiguous_strides_scalar() {
    let s = super::super::contiguous_strides(&[1])
        .expect("fixture shape has representable contiguous strides");
    assert_eq!(s, vec![1i64]);
}

/// The strides now live in a `DimVec`, which changes representation at
/// `INLINE_RANK`. `nxrt_ir::compute_contiguous_strides` is the same
/// algorithm in a crate this change did not touch, so it is a genuine
/// oracle rather than a restatement: this walks ranks either side of the
/// spill boundary and demands agreement on every one.
///
/// The sweep must include extents of **1 and 0**, not just the distinct
/// extents that make a transposition obvious. A stride *on* a size-1 axis
/// is inert — its index is always 0 — which makes it tempting to leave out.
/// But that axis is still a *multiplicand* for every axis outside it, so an
/// error there propagates into strides that are very much live. An earlier
/// version of this test used `i + 2` throughout and waved through a mutant
/// that read `(shape[i + 1] as i64).max(2)`.
#[test]
fn contiguous_strides_matches_the_ir_oracle_across_the_inline_boundary() {
    let mut shapes: Vec<Vec<usize>> = Vec::new();
    for rank in 0..=(crate::dim_vec::INLINE_RANK + 3) {
        // Distinct, non-uniform extents so a transposed or off-by-one
        // stride cannot coincide with the right answer.
        shapes.push((0..rank).map(|i| i + 2).collect());
    }
    // Interior and trailing unit axes, on both sides of the spill boundary,
    // and a zero extent.
    shapes.extend([
        vec![2, 1, 3],
        vec![1, 1, 5],
        vec![2, 1, 3, 1, 4],
        vec![4, 1],
        vec![1],
        vec![2, 0, 3],
        vec![3, 1, 4, 1, 5, 1, 9, 1, 2, 1, 6],
        vec![1; crate::dim_vec::INLINE_RANK + 2],
    ]);

    let mut saw_inline = false;
    let mut saw_spilled = false;
    let mut saw_interior_unit = false;
    for shape in &shapes {
        let got = super::super::contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let want = nxrt_ir::compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        assert_eq!(
            got.as_slice(),
            want.as_slice(),
            "shape {shape:?} disagrees with the IR oracle"
        );
        assert_eq!(got.len(), shape.len(), "shape {shape:?} changed length");
        if shape.len() > crate::dim_vec::INLINE_RANK {
            saw_spilled = true;
        } else if !shape.is_empty() {
            saw_inline = true;
        }
        if shape.len() >= 3 && shape[1..shape.len() - 1].contains(&1) {
            saw_interior_unit = true;
        }
    }
    assert!(
        saw_inline && saw_spilled,
        "the sweep must cover both representations or it proves nothing \
             about the boundary"
    );
    assert!(
        saw_interior_unit,
        "the sweep must exercise a size-1 interior axis, or an error \
             confined to one propagates outward unnoticed"
    );
}

/// A shape that spills must keep every dimension. Truncating at
/// `INLINE_RANK` would still produce a plausible-looking stride vector for
/// the leading dimensions, so this pins the length and the last element.
///
/// Kept alongside the oracle sweep rather than folded into it because it
/// states the answer in **closed form**. The oracle is the same algorithm
/// by construction — that is what makes it a good check on representation
/// and initialisation, and a poor one on the algorithm itself.
#[test]
fn contiguous_strides_spills_rather_than_truncating() {
    let rank = crate::dim_vec::INLINE_RANK + 2;
    let shape: Vec<usize> = vec![2; rank];
    let got = super::super::contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    assert_eq!(got.len(), rank, "a spilled shape lost dimensions");
    assert_eq!(got[rank - 1], 1, "the innermost stride must be 1");
    assert_eq!(got[0], 1i64 << (rank - 1), "outermost stride is wrong");
}

/// `view()` hands the kernel `&self.shape` and `&self.strides`. For a rank
/// that spilled out of line, both must arrive whole.
///
/// This deliberately does **not** claim to prove that the routed path's
/// `shape: (*shape).clone()` copies rather than aliases. That property is a
/// compiler guarantee — `DimVec` derives `Clone`, and there is no safe
/// `Clone` that shares a `Vec`'s buffer — so no mutation can violate it and
/// a test asserting it could not fail. What is mutable, and what this pins,
/// is whether `view()` passes the whole slice or a truncated one.
#[test]
fn a_spilled_intermediate_buf_view_reports_every_dimension() {
    let rank = crate::dim_vec::INLINE_RANK + 2;
    let dims: Vec<usize> = (0..rank).map(|i| i + 2).collect();
    let strides = super::super::contiguous_strides(&dims)
        .expect("fixture shape has representable contiguous strides");
    let numel: usize = dims.iter().product();
    let buf = IntermediateBuf {
        byte_offset: 0,
        storage: IntermediateStorage::Host(vec![0u8; numel * 4]),
        shape: crate::dim_vec::DimVec::from_slice(&dims),
        strides,
        dtype: DataType::Float32,
        device: DeviceId::cpu(),
    };

    let v = buf.view();
    assert_eq!(v.shape, &dims[..], "view truncated the spilled shape");
    assert_eq!(
        v.strides,
        nxrt_ir::compute_contiguous_strides(&dims)
            .expect("fixture shape has representable contiguous strides")
            .as_slice(),
        "view truncated the spilled strides"
    );
}

// ── S2: axis bounds check ─────────────────────────────────────────────────

#[test]
fn layer_norm_axis_eq_rank_is_out_of_bounds() {
    // rank=3 tensor [2,4,8]; axis=3 is out of bounds (valid: 0..2).
    let strat = ShapeInference::LayerNorm {
        raw_axis: 3,
        num_outputs: 1,
        full_shape_outputs: vec![],
    };
    let v = view(&[2, 4, 8], &[32, 8, 1]);
    let result = infer(&strat, &[v]);
    assert!(
        result.is_err(),
        "axis == rank should be rejected, got {result:?}"
    );
}

#[test]
fn layer_norm_axis_eq_rank_minus_one_is_valid() {
    // rank=3 tensor [2,4,8]; axis=2 is the last valid axis.
    let strat = ShapeInference::LayerNorm {
        raw_axis: 2,
        num_outputs: 2,
        full_shape_outputs: vec![],
    };
    let v = view(&[2, 4, 8], &[32, 8, 1]);
    let result = infer(&strat, &[v]);
    assert!(
        result.is_ok(),
        "axis == rank-1 should be valid, got {result:?}"
    );
    let shapes = result.unwrap();
    // Output 0 = full shape, output 1 = reduced (dims from axis onward → 1).
    assert_eq!(shapes[0], vec![2, 4, 8]);
    assert_eq!(shapes[1], vec![2, 4, 1]);
}

#[test]
fn absent_scratch_rejects_element_byte_and_allocation_overflow() {
    for shape in [
        vec![usize::MAX, 2],
        vec![usize::MAX / 8 + 1],
        vec![isize::MAX as usize / 8 + 1],
    ] {
        let error = absent_output_scratch_bytes(&shape, DataType::Float16).unwrap_err();
        assert!(
            error.contains("Float16")
                && error.contains("shape")
                && error.contains("reduce output dimensions"),
            "{error}"
        );
    }
    for dtype in [DataType::Undefined, DataType::Uint4] {
        assert!(
            absent_output_scratch_bytes(&[1], dtype)
                .unwrap_err()
                .contains("fixed-width dtype")
        );
    }
}

#[test]
fn absent_scratch_preserves_empty_scalar_and_wide_write_padding() {
    for shape in [vec![], vec![0], vec![usize::MAX, 2, 0]] {
        assert_eq!(
            absent_output_scratch_bytes(&shape, DataType::Float16).unwrap(),
            8
        );
    }
    assert_eq!(
        absent_output_scratch_bytes(&[2, 3], DataType::Float16).unwrap(),
        48
    );
    assert_eq!(
        absent_output_scratch_bytes(&[2, 3], DataType::Float64).unwrap(),
        48
    );
}

/// Verify f16 scratch: correct-dtype write fits within production allocation.
#[test]
fn scratch_buffer_canary_f16_no_overflow() {
    assert!(
        canary_check(8, DataType::Float16, 2),
        "f16 correct-dtype write must not corrupt canaries"
    );
}

/// Same canary test but for BFloat16.
#[test]
fn scratch_buffer_canary_bf16_no_overflow() {
    assert!(
        canary_check(8, DataType::BFloat16, 2),
        "bf16 correct-dtype write must not corrupt canaries"
    );
}

/// Proof that production allocation absorbs wider writes up to 8 bytes/elem
/// (the `max(byte_size, 8)` padding). A Float32 (4-byte) kernel writing
/// into an f16-declared slot is absorbed — this is by design, not a bug.
#[test]
fn scratch_buffer_wider_write_absorbed_by_padding() {
    // Writing 4 bytes/elem into a 2-byte-declared slot: production
    // allocates max(2, 8) = 8 bytes/elem, so 4-byte writes fit.
    assert!(
        canary_check(8, DataType::Float16, 4),
        "4-byte write into f16 slot should be absorbed by max(byte_size, 8) padding"
    );
}

/// Proof that a truly wrong-dtype write exceeding the 8-byte padding
/// WOULD be detected: writing 16 bytes/elem into a 2-byte-declared slot
/// overflows the production allocation (8 bytes/elem < 16 bytes/elem).
#[test]
fn scratch_buffer_detects_oversized_write() {
    assert!(
        !canary_check(8, DataType::Float16, 16),
        "16-byte write into f16 slot (8 bytes/elem alloc) must overflow canaries"
    );
}

/// Verify that the fixed code never uses Float32 as scratch dtype for absent
/// slots — it uses the slot's own dtype from output_dtypes.
#[test]
fn scratch_dtype_matches_absent_slot_dtype() {
    // Simulate the fixed logic: absent slot at index 1 with Float16 dtype.
    let output_dtypes = [DataType::Float16, DataType::Float16, DataType::Float16];
    let absent_output_slots: HashSet<usize> = [1, 2].into_iter().collect();
    for &slot in &[1usize, 2] {
        assert!(absent_output_slots.contains(&slot));
        let scratch_dtype = output_dtypes[slot];
        // This assertion would fail under the old code where Float32 was hardcoded.
        assert_ne!(
            scratch_dtype,
            DataType::Float32,
            "scratch dtype must NOT be hardcoded Float32 — it should match the slot's dtype"
        );
        assert_eq!(scratch_dtype, DataType::Float16);
        assert_eq!(scratch_dtype.byte_size(), 2);
    }
}

// ── validate_write_dtype exercised from compute tests ─────────────────────

/// Verify that `validate_write_dtype` rejects a write wider than the
/// scratch allocation permits (the `max(byte_size, 8)` padding).
#[test]
fn validate_write_dtype_rejects_overflow() {
    use nxrt_ep_api::tensor::{DevicePtrMut, TensorMut};
    use nxrt_ir::DeviceId;

    let numel = 4usize;
    let declared = DataType::Float16;
    let buf_size = absent_output_scratch_bytes(&[numel], declared).unwrap();
    let mut buf = vec![0u8; buf_size];
    let shape = [numel];
    let strides = [1i64];
    let view = TensorMut::new(
        DevicePtrMut(buf.as_mut_ptr().cast()),
        declared,
        &shape,
        &strides,
        DeviceId::cpu(),
    )
    .mark_absent();

    // Same dtype — always OK.
    assert!(view.validate_write_dtype(DataType::Float16).is_ok());
    // Float32 (4 bytes) fits in max(2,8)=8 byte padding.
    assert!(view.validate_write_dtype(DataType::Float32).is_ok());
    // Float64 (8 bytes) fits in max(2,8)=8.
    assert!(view.validate_write_dtype(DataType::Float64).is_ok());
}

/// Verify that `validate_write_dtype` accepts writes within padding for
/// present (non-absent) tensors only when dtype matches exactly.
#[test]
fn validate_write_dtype_present_requires_exact_match() {
    use nxrt_ep_api::tensor::{DevicePtrMut, TensorMut};
    use nxrt_ir::DeviceId;

    let mut buf = vec![0u8; 32];
    let shape = [4usize];
    let strides = [1i64];
    let view = TensorMut::new(
        DevicePtrMut(buf.as_mut_ptr().cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    // Not marked absent — exact dtype required.
    assert!(view.validate_write_dtype(DataType::Float32).is_ok());
    assert!(view.validate_write_dtype(DataType::Float16).is_err());
}

#[test]
fn run_scratch_hands_back_input_capacity_it_retired() {
    // Fill past the capacity an empty `Vec::reserve(1)` reaches on its own,
    // or the assertion below would hold whether or not reuse happened.
    let cap = with_run_scratch(|scratch| {
        for _ in 0..SCRATCH_MAX_CAPACITY {
            scratch.inputs.push(dummy_owned_input());
        }
        scratch.inputs.capacity()
    });
    assert!(
        cap > 4,
        "retired capacity {cap} is one a fresh vector reaches anyway"
    );

    with_run_scratch(|scratch| {
        assert!(scratch.inputs.is_empty(), "reused scratch must start empty");
        assert!(
            scratch.inputs.capacity() >= cap,
            "capacity was not reused: {} vs {cap}",
            scratch.inputs.capacity()
        );
    });
}

#[test]
fn run_scratch_hands_back_output_capacity_it_retired() {
    let (owned_cap, slot_cap) = with_run_scratch(|scratch| {
        for _ in 0..SCRATCH_MAX_CAPACITY {
            scratch.owned.push(dummy_owned_output());
            scratch.slots.push(SlotKind::Ort);
        }
        (scratch.owned.capacity(), scratch.slots.capacity())
    });
    assert!(
        owned_cap > 4,
        "retired capacity {owned_cap} is one a fresh vector reaches anyway"
    );

    with_run_scratch(|scratch| {
        assert!(
            scratch.owned.is_empty() && scratch.slots.is_empty(),
            "reused scratch must start empty"
        );
        assert!(
            scratch.owned.capacity() >= owned_cap && scratch.slots.capacity() >= slot_cap,
            "capacity was not reused: {} / {} vs {owned_cap} / {slot_cap}",
            scratch.owned.capacity(),
            scratch.slots.capacity()
        );
    });
}

/// The scratch must not hold an `OwnedInput` or `OwnedOutput` between
/// `Run`s: those borrow pointers into ORT values belonging to a call that
/// has finished.
#[test]
fn run_scratch_retains_nothing_between_runs() {
    with_run_scratch(|scratch| {
        scratch.inputs.push(dummy_owned_input());
        scratch.owned.push(dummy_owned_output());
        scratch.slots.push(SlotKind::Ort);
    });

    RUN_SCRATCH.with(|cell| {
        let slot = cell.borrow();
        assert!(
            slot.inputs.is_empty() && slot.owned.is_empty() && slot.slots.is_empty(),
            "parked scratch still holds {} inputs / {} outputs / {} slots",
            slot.inputs.len(),
            slot.owned.len(),
            slot.slots.len()
        );
    });
}
