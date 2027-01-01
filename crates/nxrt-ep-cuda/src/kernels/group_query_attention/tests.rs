use super::*;
use nxrt_ir::{Attribute, NodeId};
use nxrt_memory_api::MemoryRole;

fn gqa_node(attrs: &[(&str, Attribute)]) -> Node {
    let mut node = Node::new(NodeId(0), "GroupQueryAttention", vec![], vec![]);
    node.set_domain("com.microsoft");
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    node
}

#[test]
fn gqa_unsupported_reason_accepts_plain_grouped_attention() {
    // Qwen2 0.5B head layout: 14 query heads, 2 KV heads, no exotic attrs.
    let node = gqa_node(&[
        ("num_heads", Attribute::Int(14)),
        ("kv_num_heads", Attribute::Int(2)),
    ]);
    assert!(unsupported_reason(&node).is_none());
}

#[test]
fn gqa_unsupported_reason_declines_smooth_softmax() {
    let node = gqa_node(&[
        ("num_heads", Attribute::Int(14)),
        ("kv_num_heads", Attribute::Int(2)),
        ("smooth_softmax", Attribute::Int(1)),
    ]);
    let reason = unsupported_reason(&node).expect("smooth_softmax must be declined at claim time");
    assert!(reason.contains("smooth_softmax"), "reason: {reason}");
}

#[test]
fn gqa_unsupported_reason_declines_missing_and_misconfigured_heads() {
    // Missing required num_heads.
    let missing = gqa_node(&[("kv_num_heads", Attribute::Int(2))]);
    assert!(
        unsupported_reason(&missing).is_some_and(|r| r.contains("num_heads")),
        "missing num_heads must decline"
    );
    // num_heads not a multiple of kv_num_heads.
    let ratio = gqa_node(&[
        ("num_heads", Attribute::Int(14)),
        ("kv_num_heads", Attribute::Int(3)),
    ]);
    assert!(
        unsupported_reason(&ratio).is_some_and(|r| r.contains("multiple")),
        "non-divisible head counts must decline"
    );
}

#[test]
fn sequence_lengths_shape_accepts_canonical_per_batch_forms() {
    for batch in [1, 3] {
        validate_sequence_lengths_shape(&[batch], batch, batch).unwrap();
        validate_sequence_lengths_shape(&[batch, 1], batch, batch).unwrap();
    }
}

#[test]
fn sequence_lengths_shape_rejects_noncanonical_singleton_layouts_actionably() {
    for shape in [vec![1, 3], vec![3, 1, 1]] {
        let error = validate_sequence_lengths_shape(&shape, 3, 3)
            .expect_err("noncanonical seqlens_k shape must fail");
        let message = format!("{error}");
        assert!(message.contains("[batch_size], [batch_size, 1]"));
        assert!(message.contains(&format!("got shape {shape:?}")));
    }
}

#[test]
fn sequence_lengths_shape_promotes_unit_batch_scalar_and_rejects_larger_batches() {
    validate_sequence_lengths_shape(&[], 1, 1).unwrap();
    let error = validate_sequence_lengths_shape(&[], 1, 2)
        .expect_err("a scalar cannot represent a multi-row batch");
    assert!(format!("{error}").contains("batch_size 2"));
}

#[test]
fn composite_requirement_funds_hidden_kv_but_not_visible_outputs() {
    let inputs = [
        TensorMetadata::new(DataType::Float32, &[1, 1, 8], true),
        TensorMetadata::new(DataType::Float32, &[1, 1, 4], true),
        TensorMetadata::new(DataType::Float32, &[1, 1, 4], true),
    ];
    let y = OutputMetadata::tensor(DataType::Float32, &[1, 1, 8]);
    let kv = OutputMetadata::tensor(DataType::Float32, &[1, 2, 11, 2]);
    let requirement = |outputs: &[OutputMetadata<'_>]| {
        GroupQueryAttentionKernel::composite_workspace_requirement(
            &inputs,
            outputs,
            4,
            2,
            false,
            GroupQueryAttentionBackend::Auto,
            7,
        )
        .unwrap()
    };
    assert_eq!(
        requirement(&[y.clone(), kv.clone(), kv.clone()])
            .capacity
            .minimum(),
        1024 + 12
    );
    assert_eq!(
        requirement(&[y.clone(), kv.clone()]).capacity.minimum(),
        1280 + 12
    );
    assert_eq!(
        requirement(&[y.clone(), OutputMetadata::Absent, kv])
            .capacity
            .minimum(),
        1280 + 12
    );
    // Fully hidden caches need one element row per KV head, with disjoint
    // 256-aligned destinations; external padding is not charged internally.
    assert_eq!(requirement(&[y]).capacity.minimum(), 1536 + 12);
}

#[test]
fn hidden_present_scratch_uses_visible_sibling_capacity() {
    for capacity in [3, 11] {
        let shape = [2, 3, capacity, 5];
        for (key_present, value_present) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let outputs = [
                OutputMetadata::Unresolved {
                    dtype: DataType::Float16,
                },
                if key_present {
                    OutputMetadata::tensor(DataType::Float16, &shape)
                } else {
                    OutputMetadata::Absent
                },
                if value_present {
                    OutputMetadata::tensor(DataType::Float16, &shape)
                } else {
                    OutputMetadata::Absent
                },
            ];
            let scratch = gqa_present_scratch(&outputs, DataType::Float16, 2, 3, 5, 7).unwrap();
            let expected_capacity = if key_present || value_present {
                capacity
            } else {
                7
            };
            assert_eq!(scratch.capacity, expected_capacity);
            let bytes = 2 * 3 * expected_capacity * 5 * 2;
            assert_eq!(scratch.key_bytes, if key_present { 0 } else { bytes });
            assert_eq!(scratch.value_bytes, if value_present { 0 } else { bytes });
        }
    }
}

#[test]
fn visible_unresolved_kv_requires_no_hidden_capacity_reservation() {
    let outputs = std::array::from_fn::<_, 3, _>(|_| OutputMetadata::Unresolved {
        dtype: DataType::Float32,
    });
    let scratch = gqa_present_scratch(&outputs, DataType::Float32, 1, 2, 4, 7).unwrap();
    assert_eq!((scratch.key_bytes, scratch.value_bytes), (0, 0));
}

#[test]
fn hidden_present_scratch_preserves_omitted_trailing_slots() {
    let shape = [1, 2, 11, 4];
    let outputs = [
        OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        },
        OutputMetadata::tensor(DataType::Float32, &shape),
    ];
    let scratch = gqa_present_scratch(&outputs, DataType::Float32, 1, 2, 4, 2).unwrap();
    assert_eq!(
        (scratch.capacity, scratch.key_bytes, scratch.value_bytes),
        (11, 0, 352)
    );
    let scratch = gqa_present_scratch(&outputs[..1], DataType::Float32, 1, 2, 4, 2).unwrap();
    assert_eq!(
        (scratch.capacity, scratch.key_bytes, scratch.value_bytes),
        (2, 64, 64)
    );
}

#[test]
fn present_scratch_rejects_unresolved_mismatched_and_overflowing_geometry() {
    let y = OutputMetadata::Unresolved {
        dtype: DataType::Float32,
    };
    let a = [1, 2, 4, 3];
    let b = [1, 2, 8, 3];
    for (outputs, message) in [
        (
            vec![
                y.clone(),
                OutputMetadata::Unresolved {
                    dtype: DataType::Float32,
                },
            ],
            "resolve its shape or bind an exact output extent",
        ),
        (
            vec![
                y.clone(),
                OutputMetadata::tensor(DataType::Float32, &a),
                OutputMetadata::tensor(DataType::Float32, &b),
            ],
            "share one cache capacity",
        ),
        (
            vec![y.clone(), OutputMetadata::tensor(DataType::Float16, &a)],
            "must be Float32 BNSH",
        ),
        (
            vec![y, OutputMetadata::tensor(DataType::Float32, &[1, 2, 4])],
            "must be Float32 BNSH",
        ),
    ] {
        let error = gqa_present_scratch(&outputs, DataType::Float32, 1, 2, 3, 2).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    assert!(gqa_present_scratch(&[], DataType::Float32, 2, 2, 3, usize::MAX).is_err());
}

#[test]
fn hidden_kv_layout_is_disjoint_and_requires_complete_prepared_backing() {
    let scratch = GqaPresentScratch {
        capacity: 8,
        key_bytes: 512,
        value_bytes: 512,
    };
    let layout = GqaWorkspaceLayout {
        total_bytes: 40,
        ..Default::default()
    }
    .with_present_scratch(&scratch)
    .unwrap();
    assert_eq!(layout.present_k_offset, 256);
    assert_eq!(layout.present_v_offset, 768);
    assert_eq!(layout.total_bytes, 1280);
    #[repr(align(256))]
    struct Backing([u8; 1280]);
    let mut backing = Backing([0; 1280]);
    let ptr = backing.0.as_mut_ptr().cast();
    assert!(
        layout
            .bind(None)
            .unwrap_err()
            .to_string()
            .contains("execute_in_context")
    );
    assert!(
        layout
            .bind(Some(WorkspaceView::new(DevicePtrMut(ptr), 1279)))
            .is_err()
    );
    assert!(
        layout
            .bind(Some(WorkspaceView::new(
                DevicePtrMut(ptr.wrapping_add(1)),
                1280
            )))
            .is_err()
    );
    let view = layout
        .bind(Some(WorkspaceView::new(DevicePtrMut(ptr), 1280)))
        .unwrap();
    let key = gqa_carve(
        view,
        layout.present_k_offset,
        layout.present_k_bytes,
        "hidden key",
    )
    .unwrap();
    let value = gqa_carve(
        view,
        layout.present_v_offset,
        layout.present_v_bytes,
        "hidden value",
    )
    .unwrap();
    assert_eq!(value - key, 512);
    let visible = GqaPresentScratch {
        capacity: 8,
        key_bytes: 0,
        value_bytes: 0,
    };
    assert_eq!(
        GqaWorkspaceLayout {
            total_bytes: 40,
            ..Default::default()
        }
        .with_present_scratch(&visible)
        .unwrap()
        .total_bytes,
        40
    );
}

#[test]
fn metadata_layout_partitions_only_the_active_batch() {
    for batch in [0, 1, 3, 17] {
        let layout = gqa_metadata_layout(batch).unwrap();
        assert_eq!(layout.bytes(), batch * 3 * std::mem::size_of::<i32>());
        assert_eq!(layout.alignment(), std::mem::align_of::<i32>());
        let mut backing = [0i32; 3 * 17];
        let view = WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            std::mem::size_of_val(&backing),
        );
        let regions = layout.bind(Some(view)).unwrap();
        for (index, region) in regions.iter().enumerate() {
            assert_eq!(region.bytes(), batch * 4);
            assert_eq!(
                region.ptr().0 as usize,
                backing.as_ptr() as usize + index * batch * 4
            );
        }
    }
}

#[test]
fn metadata_binds_invocation_extent_inside_larger_retained_capacity() {
    let layout = GqaWorkspaceLayout {
        total_bytes: 40,
        ..Default::default()
    }
    .with_metadata(3)
    .unwrap();
    assert_eq!(layout.total_bytes, 256 + 36);
    #[repr(align(256))]
    struct Backing([u8; 1024]);
    let mut backing = Backing([0; 1024]);
    let view = WorkspaceView::new(DevicePtrMut(backing.0.as_mut_ptr().cast()), backing.0.len());
    let regions = bind_gqa_metadata(3, layout.total_bytes, view).unwrap();
    assert_eq!(regions[0].ptr().0 as usize, view.ptr().0 as usize + 256);
    assert_eq!(regions[1].ptr().0 as usize, view.ptr().0 as usize + 268);
    assert!(regions.iter().all(|region| region.bytes() == 12));
    assert!(bind_gqa_metadata(3, 35, view).is_err());
    assert!(bind_gqa_metadata(3, layout.total_bytes, WorkspaceView::new(view.ptr(), 291)).is_err());
    let empty = GqaWorkspaceLayout::default().with_metadata(0).unwrap();
    assert_eq!(empty.total_bytes, 1);
    let empty_regions = bind_gqa_metadata(0, 1, view).unwrap();
    assert!(
        empty_regions
            .iter()
            .all(|region| region.bytes() == 0 && region.ptr().0 == view.ptr().0)
    );
}

#[test]
fn metadata_planning_rejects_an_unbindable_complete_layout() {
    let error = GqaWorkspaceLayout {
        total_bytes: isize::MAX as usize - 7,
        ..Default::default()
    }
    .with_metadata(1)
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("complete workspace exceeds addressable capacity")
    );
}

#[test]
fn metadata_layout_rejects_unaddressable_array_and_combined_footprint() {
    let error = gqa_metadata_layout(usize::MAX).unwrap_err();
    assert!(error.to_string().contains("reduce the batch size"));
    // Each row fits independently, but their simultaneous footprint cannot.
    let error = gqa_metadata_layout(isize::MAX as usize / 8).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("totals, past lengths and query starts")
    );
}

#[test]
fn metadata_layout_requires_the_complete_owner_capacity() {
    let mut backing = [0i32; 9];
    let ptr = DevicePtrMut(backing.as_mut_ptr().cast());
    let layout = gqa_metadata_layout(3).unwrap();
    assert!(layout.bind(None).is_err());
    assert!(layout.bind(Some(WorkspaceView::new(ptr, 35))).is_err());
    let regions = layout.bind(Some(WorkspaceView::new(ptr, 36))).unwrap();
    assert!(regions.iter().all(|region| region.bytes() == 12));
    // A smaller invocation uses a new layout on the same retained backing;
    // it must not inherit the previous row offsets or larger view extents.
    let regions = gqa_metadata_layout(1)
        .unwrap()
        .bind(Some(WorkspaceView::new(ptr, 36)))
        .unwrap();
    assert_eq!(regions[1].ptr().0 as usize - regions[0].ptr().0 as usize, 4);
    assert!(regions.iter().all(|region| region.bytes() == 4));
}

#[test]
fn attention_scratch_covers_every_shorter_auto_route() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for compute_major in [6, 7] {
            for q_seq in [1, 2] {
                for dim in [7, 16, 64, 513] {
                    for bound in [128, 129, 512, 513] {
                        let scratch = gqa_attention_scratch(
                            GroupQueryAttentionBackend::Auto,
                            compute_major,
                            dtype,
                            1,
                            4,
                            q_seq,
                            dim,
                            bound,
                            false,
                        )
                        .unwrap();
                        for length in q_seq..=bound {
                            let backend = gqa_selected_backend(
                                GroupQueryAttentionBackend::Auto,
                                compute_major,
                                dtype,
                                q_seq,
                                length,
                                dim,
                            );
                            match gqa_attention_route(backend, dtype, q_seq, dim) {
                                GqaAttentionRoute::ReferenceF32 => assert!(
                                    matches!(scratch, GqaAttentionScratch::Reference { stride } if stride >= length)
                                ),
                                GqaAttentionRoute::BlasSoftmax => {
                                    let GqaAttentionScratch::BlasSoftmax { layout } = scratch
                                    else {
                                        panic!(
                                            "unfunded half route: {dtype:?}/{compute_major}/{q_seq}/{dim}/{bound}/{length}"
                                        );
                                    };
                                    let needed = blas_softmax_scratch_layout(
                                        AttentionDtype::from_onnx(dtype).unwrap(),
                                        1,
                                        4,
                                        q_seq,
                                        length,
                                    )
                                    .unwrap();
                                    assert!(layout.bytes() >= needed.bytes());
                                }
                                GqaAttentionRoute::DecodeF32
                                | GqaAttentionRoute::DecodeF16
                                | GqaAttentionRoute::DecodeBf16 => {
                                    assert!(matches!(scratch, GqaAttentionScratch::Decode { .. }));
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn attention_scratch_keeps_decode_and_guaranteed_fused_free_of_matrices() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for backend in [
            GroupQueryAttentionBackend::Auto,
            GroupQueryAttentionBackend::Fused,
            GroupQueryAttentionBackend::NoFlashPrefill,
        ] {
            assert!(matches!(
                gqa_attention_scratch(backend, 7, dtype, 1, 4, 1, 64, 8192, false).unwrap(),
                GqaAttentionScratch::None | GqaAttentionScratch::Decode { .. }
            ));
        }
    }
    for dtype in [DataType::Float16, DataType::BFloat16] {
        assert!(matches!(
            gqa_attention_scratch(
                GroupQueryAttentionBackend::Fused,
                6,
                dtype,
                1,
                4,
                8,
                64,
                8192,
                false
            )
            .unwrap(),
            GqaAttentionScratch::None
        ));
    }
    // Fixed captured capacity can still be fused when the input-only
    // logical bound crosses the threshold. Plan must cover the longer
    // non-aliased invocation sharing those input shapes too.
    assert_eq!(
        gqa_selected_backend(
            GroupQueryAttentionBackend::Auto,
            7,
            DataType::Float16,
            8,
            512,
            64
        ),
        GroupQueryAttentionBackend::Fused
    );
    assert!(matches!(
        gqa_attention_scratch(
            GroupQueryAttentionBackend::Auto,
            7,
            DataType::Float16,
            1,
            4,
            8,
            64,
            513,
            false
        )
        .unwrap(),
        GqaAttentionScratch::BlasSoftmax { .. }
    ));
    assert!(matches!(
        gqa_attention_scratch(
            GroupQueryAttentionBackend::Auto,
            7,
            DataType::Float32,
            1,
            4,
            8,
            64,
            8,
            true
        )
        .unwrap(),
        GqaAttentionScratch::Reference { stride: 8 }
    ));
}

#[test]
fn general_half_scratch_reserves_and_binds_the_complete_core_layout() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let scratch = gqa_attention_scratch(
            GroupQueryAttentionBackend::NoFlashPrefill,
            7,
            dtype,
            2,
            4,
            3,
            7,
            17,
            false,
        )
        .unwrap();
        let GqaAttentionScratch::BlasSoftmax {
            layout: blas_softmax,
        } = scratch
        else {
            panic!("general half scratch");
        };
        let composite =
            gqa_workspace_layout(2, 4, 3, 4 * 7, 2 * 7, 2, true, true, true, scratch).unwrap();
        let staging = gqa_workspace_layout(
            2,
            4,
            3,
            4 * 7,
            2 * 7,
            2,
            true,
            true,
            true,
            GqaAttentionScratch::None,
        )
        .unwrap();
        assert_eq!(
            composite.blas_softmax_offset,
            gqa_align_up(staging.total_bytes, blas_softmax.alignment()).unwrap()
        );
        assert_eq!(composite.blas_softmax_bytes, blas_softmax.bytes());
        assert_eq!(
            composite.total_bytes,
            composite.blas_softmax_offset + blas_softmax.bytes()
        );
        assert_eq!(
            composite.scores_bytes, 0,
            "reference f32 scores and half scratch are exclusive"
        );
        let view = |address, bytes| WorkspaceView::new(DevicePtrMut(address as *mut c_void), bytes);
        assert!(
            bind_gqa_blas_softmax_scratch(
                scratch,
                &composite,
                Some(view(0x1000, composite.total_bytes))
            )
            .is_ok()
        );
        for backing in [
            None,
            Some(view(0, composite.total_bytes)),
            Some(view(0x1001, composite.total_bytes)),
            Some(view(0x1000, composite.total_bytes - 1)),
            Some(view(usize::MAX - 255, composite.total_bytes)),
        ] {
            let error = bind_gqa_blas_softmax_scratch(scratch, &composite, backing)
                .err()
                .expect("invalid prepared backing");
            assert!(error.to_string().contains("workspace"), "{error}");
        }
    }
    assert!(
        gqa_attention_scratch(
            GroupQueryAttentionBackend::NoFlashPrefill,
            7,
            DataType::Float16,
            usize::MAX,
            4,
            3,
            7,
            17,
            false
        )
        .is_err()
    );
}

#[test]
fn reference_score_stride_bounds_valid_rows_without_output_metadata() {
    for past_capacity in [0, 1, 13, 128] {
        for key_length in [0, 1, 7] {
            let stride = gqa_score_stride(past_capacity, key_length).unwrap();
            for effective_past in 0..=past_capacity {
                assert!(effective_past + key_length <= stride);
            }
            assert_eq!(stride, past_capacity + key_length);
        }
    }
    let error = gqa_score_stride(usize::MAX, 1).unwrap_err().to_string();
    assert!(error.contains("past cache capacity"), "{error}");
    assert!(error.contains("current key length 1"), "{error}");
    assert!(error.contains("reduce the cache extent"), "{error}");
}

#[test]
fn reference_scores_bytes_matches_score_count_formula() {
    // Planning and execution size the governed score buffer through this
    // exact helper (#736), so pin its formula: `batch·heads·q_seq·kv` f32
    // scores. A degenerate geometry still reserves one element, matching the
    // kernel's historical `score_count.max(1) * 4`.
    let (batch, heads, q_seq, kv) = (2usize, 4usize, 8usize, 130usize);
    let bytes = gqa_reference_scores_bytes(batch, heads, q_seq, kv).unwrap();
    assert_eq!(
        bytes,
        batch * heads * q_seq * kv * std::mem::size_of::<f32>()
    );
    assert_eq!(
        gqa_reference_scores_bytes(0, heads, q_seq, kv).unwrap(),
        std::mem::size_of::<f32>()
    );
}

#[test]
fn attention_route_selects_matrix_scratch_only_for_reference_or_general_half() {
    use GqaAttentionRoute::*;
    let route = |dtype, q_seq, dim| {
        gqa_attention_route(
            GroupQueryAttentionBackend::NoFlashPrefill,
            dtype,
            q_seq,
            dim,
        )
    };
    assert_eq!(route(DataType::Float32, 8, 64), ReferenceF32);
    for dim in [64, 192, 512] {
        assert_eq!(route(DataType::Float32, 1, dim), DecodeF32);
    }
    for dim in [513, 576] {
        assert_eq!(route(DataType::Float32, 1, dim), ReferenceF32);
    }
    for dtype in [DataType::Float16, DataType::BFloat16] {
        assert_eq!(route(dtype, 8, 64), BlasSoftmax);
    }
    assert_eq!(
        gqa_attention_route(GroupQueryAttentionBackend::Fused, DataType::Float16, 8, 64),
        Fused
    );
}

#[test]
fn workspace_requirement_governs_reference_scores_and_transposes_by_route() {
    let (num_heads, kv_heads, dim) = (4usize, 2usize, 64usize);
    let requirement = |inputs: &[TensorMetadata<'_>]| {
        let cache_shape = [inputs[0].shape[0], kv_heads, 1024, dim];
        let outputs = [
            OutputMetadata::Unresolved {
                dtype: inputs[0].dtype,
            },
            OutputMetadata::tensor(inputs[0].dtype, &cache_shape),
            OutputMetadata::tensor(inputs[0].dtype, &cache_shape),
        ];
        GroupQueryAttentionKernel::composite_workspace_requirement(
            inputs,
            &outputs,
            num_heads,
            kv_heads,
            false,
            GroupQueryAttentionBackend::Auto,
            7,
        )
    };
    let (batch, q_seq, cache) = (1usize, 8usize, 256usize);
    let q_shape = [batch, q_seq, num_heads * dim];
    let kv_shape = [batch, q_seq, kv_heads * dim];
    let past_shape = [batch, kv_heads, cache, dim];
    let seqlens_shape = [batch];
    let total_shape = [1usize];
    fn meta(dtype: DataType, shape: &[usize]) -> TensorMetadata<'_> {
        TensorMetadata::new(dtype, shape, true)
    }
    let f32_inputs = [
        meta(DataType::Float32, &q_shape),
        meta(DataType::Float32, &kv_shape),
        meta(DataType::Float32, &kv_shape),
        meta(DataType::Float32, &past_shape),
        meta(DataType::Float32, &past_shape),
        meta(DataType::Int32, &seqlens_shape),
        meta(DataType::Int32, &total_shape),
    ];
    // f32 prefill routes to the reference path: governed, session-persistent,
    // and sized through the shared helper against the cache capacity.
    let req = requirement(&f32_inputs).expect("requirement");
    let tensor_bytes = batch * q_seq * num_heads * dim * 4;
    let aligned_tensor = gqa_align_up(tensor_bytes, GQA_SCORES_ALIGN).unwrap();
    let expected = (2 * aligned_tensor
        + gqa_reference_scores_bytes(batch, num_heads, q_seq, cache + q_seq).unwrap())
        as u64;
    assert_eq!(req.capacity.minimum(), expected.div_ceil(256) * 256 + 12);
    assert_eq!(req.alignment, GQA_SCORES_ALIGN);
    assert_eq!(req.lifetime, WorkspaceLifetime::SessionPersistent);
    assert!(matches!(
        req.role(),
        MemoryRole::Workspace { step_scoped: false }
    ));

    // With no past this short shape is guaranteed fused under Auto; only transposes remain.
    let mut no_past = f32_inputs;
    no_past[3] = TensorMetadata::new(DataType::Float32, &[], false);
    no_past[4] = TensorMetadata::new(DataType::Float32, &[], false);
    assert_eq!(
        requirement(&no_past).unwrap().capacity.minimum(),
        (2 * aligned_tensor) as u64 + 12,
    );

    // An unpacked key sequence can differ from the query sequence. The
    // score bound follows the key length, not the query transpose geometry.
    let short_key_shape = [batch, 3, kv_heads * dim];
    let mut different_key_length = f32_inputs;
    different_key_length[1] = meta(DataType::Float32, &short_key_shape);
    different_key_length[2] = meta(DataType::Float32, &short_key_shape);
    assert_eq!(
        requirement(&different_key_length)
            .unwrap()
            .capacity
            .minimum(),
        (2 * aligned_tensor
            + gqa_reference_scores_bytes(batch, num_heads, q_seq, cache + 3).unwrap())
        .div_ceil(256) as u64
            * 256
            + 12,
    );

    // This Auto fp16 geometry is guaranteed fused on the selected tier;
    // its multi-token Q/output transpose scratch is still needed.
    let f16_inputs = [
        meta(DataType::Float16, &q_shape),
        meta(DataType::Float16, &kv_shape),
        meta(DataType::Float16, &kv_shape),
        meta(DataType::Float16, &past_shape),
        meta(DataType::Float16, &past_shape),
        meta(DataType::Int32, &seqlens_shape),
        meta(DataType::Int32, &total_shape),
    ];
    let f16_req = requirement(&f16_inputs).expect("fp16 requirement");
    let f16_tensor = batch * q_seq * num_heads * dim * 2;
    assert_eq!(
        f16_req.capacity.minimum(),
        (2 * gqa_align_up(f16_tensor, GQA_SCORES_ALIGN).unwrap()) as u64 + 12,
        "fp16 prefill charges only its Q/output transpose scratch"
    );

    // Forced general-half fallback includes the complete shared core,
    // while the same Auto geometry above is provably fused on this tier.
    let forced_half = GroupQueryAttentionKernel::composite_workspace_requirement(
        &f16_inputs,
        &[
            OutputMetadata::Unresolved {
                dtype: DataType::Float16,
            },
            OutputMetadata::tensor(DataType::Float16, &past_shape),
            OutputMetadata::tensor(DataType::Float16, &past_shape),
        ],
        num_heads,
        kv_heads,
        false,
        GroupQueryAttentionBackend::NoFlashPrefill,
        7,
    )
    .unwrap();
    let core =
        blas_softmax_scratch_layout(AttentionDtype::F16, batch, num_heads, q_seq, cache + q_seq)
            .unwrap();
    assert_eq!(
        forced_half.capacity.minimum(),
        (2 * gqa_align_up(f16_tensor, GQA_SCORES_ALIGN).unwrap() + core.bytes()).div_ceil(256)
            as u64
            * 256
            + 12
    );

    // A supported f32 single-token shape is covered by the capture-safe
    // split-K kernel and reserves no scores either.
    let decode_q = [batch, 1usize, num_heads * dim];
    let decode_kv = [batch, 1usize, kv_heads * dim];
    let decode_inputs = [
        meta(DataType::Float32, &decode_q),
        meta(DataType::Float32, &decode_kv),
        meta(DataType::Float32, &decode_kv),
        meta(DataType::Float32, &past_shape),
        meta(DataType::Float32, &past_shape),
        meta(DataType::Int32, &seqlens_shape),
        meta(DataType::Int32, &total_shape),
    ];
    let decode_req = requirement(&decode_inputs).expect("decode requirement");
    assert_eq!(
        decode_req.capacity.minimum(),
        4 * 16 * (64 + 2) * 4 + 12,
        "unpacked non-RoPE single-token decode uses direct Q/output and gqa_decode scores"
    );
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut half_decode = decode_inputs;
        for input in &mut half_decode[..5] {
            input.dtype = dtype;
        }
        assert_eq!(
            requirement(&half_decode).unwrap().capacity.minimum(),
            4 * 16 * (64 + 2) * 4 + 12
        );
    }
}

#[test]
fn packed_staging_bytes_matches_split_scratch_formula() {
    // Planning and execution size each packed QKV staging buffer through this
    // helper: `batch·seq·hidden·element_size`.
    let (batch, seq, hidden, elem) = (2usize, 7usize, 512usize, 2usize);
    assert_eq!(
        gqa_packed_staging_bytes(batch, seq, hidden, elem).unwrap(),
        batch * seq * hidden * elem
    );
}

#[test]
fn workspace_layout_places_staging_before_unpadded_scores() {
    let (batch, num_heads, kv_heads, q_seq, dim, elem) =
        (1usize, 8usize, 2usize, 16usize, 64usize, 4usize);
    let q_hidden = num_heads * dim;
    let k_hidden = kv_heads * dim;
    let kv_capacity = 128usize;

    // Both regions live (f32 packed reference prefill): staging first, the
    // score matrix last and unpadded, all sub-buffers 256-aligned.
    let both = gqa_workspace_layout(
        batch,
        num_heads,
        q_seq,
        q_hidden,
        k_hidden,
        elem,
        true,
        false,
        false,
        GqaAttentionScratch::Reference {
            stride: kv_capacity,
        },
    )
    .unwrap();
    let q_bytes = batch * q_seq * q_hidden * elem;
    let kv_bytes = batch * q_seq * k_hidden * elem;
    let align = |b: usize| b.div_ceil(GQA_SCORES_ALIGN) * GQA_SCORES_ALIGN;
    assert_eq!(both.packed_q_offset, 0);
    assert_eq!(both.packed_q_bytes, q_bytes);
    assert_eq!(both.packed_k_offset, align(q_bytes));
    assert_eq!(both.packed_v_offset, align(q_bytes) + align(kv_bytes));
    let staging_total = align(q_bytes) + 2 * align(kv_bytes);
    assert_eq!(both.scores_offset, staging_total);
    assert_eq!(both.scores_offset % GQA_SCORES_ALIGN, 0);
    let scores_bytes = gqa_reference_scores_bytes(batch, num_heads, q_seq, kv_capacity).unwrap();
    assert_eq!(both.scores_bytes, scores_bytes);
    assert_eq!(both.total_bytes, staging_total + scores_bytes);

    // Staging only (fp16 packed prefill: no reference score matrix).
    let staging = gqa_workspace_layout(
        batch,
        num_heads,
        q_seq,
        q_hidden,
        k_hidden,
        elem,
        true,
        false,
        false,
        GqaAttentionScratch::None,
    )
    .unwrap();
    assert_eq!(staging.scores_bytes, 0);
    assert_eq!(staging.total_bytes, staging_total);

    // Scores only (unpacked f32 reference prefill): offset 0, total is the
    // exact unpadded score bytes, so the composite matches the pre-staging
    // reservation for unpacked inputs.
    let scores = gqa_workspace_layout(
        batch,
        num_heads,
        q_seq,
        q_hidden,
        k_hidden,
        elem,
        false,
        false,
        false,
        GqaAttentionScratch::Reference {
            stride: kv_capacity,
        },
    )
    .unwrap();
    assert_eq!(scores.packed_q_bytes, 0);
    assert_eq!(scores.scores_offset, 0);
    assert_eq!(scores.total_bytes, scores_bytes);

    // No region live (fp16/bf16 decode, or unpacked non-reference).
    let none = gqa_workspace_layout(
        batch,
        num_heads,
        q_seq,
        q_hidden,
        k_hidden,
        elem,
        false,
        false,
        false,
        GqaAttentionScratch::None,
    )
    .unwrap();
    assert_eq!(none.total_bytes, 0);
}

#[test]
fn transpose_scratch_routes_and_layout_match_use() {
    assert_eq!(
        gqa_transpose_scratch(false, false, 1),
        GqaTransposeScratch {
            query: false,
            output: false
        },
        "unpacked non-RoPE decode uses Q/output directly"
    );
    assert_eq!(
        gqa_transpose_scratch(false, true, 1),
        GqaTransposeScratch {
            query: true,
            output: false
        },
        "RoPE decode needs a writable Q copy but no output transpose"
    );
    assert_eq!(
        gqa_transpose_scratch(true, false, 1),
        GqaTransposeScratch {
            query: true,
            output: false
        },
        "packed decode needs Q extraction but no output transpose"
    );
    assert_eq!(
        gqa_transpose_scratch(false, false, 8),
        GqaTransposeScratch {
            query: true,
            output: true
        },
        "multi-token prefill needs both transposes"
    );

    let (batch, heads, kv_heads, dim, elem) = (1usize, 8usize, 2usize, 64usize, 2usize);
    let q_hidden = heads * dim;
    let k_hidden = kv_heads * dim;
    let packed_decode = gqa_workspace_layout(
        batch,
        heads,
        1,
        q_hidden,
        k_hidden,
        elem,
        true,
        true,
        false,
        GqaAttentionScratch::None,
    )
    .unwrap();
    assert_eq!(packed_decode.q_bnsh_offset, packed_decode.packed_q_offset);
    assert_eq!(packed_decode.q_bnsh_bytes, packed_decode.packed_q_bytes);
    let packed_total = gqa_align_up(packed_decode.packed_q_bytes, GQA_SCORES_ALIGN).unwrap()
        + gqa_align_up(packed_decode.packed_k_bytes, GQA_SCORES_ALIGN).unwrap()
        + gqa_align_up(packed_decode.packed_v_bytes, GQA_SCORES_ALIGN).unwrap();
    assert_eq!(
        packed_decode.total_bytes, packed_total,
        "packed Sq==1 Q extraction and BNSH scratch must share one peak"
    );

    let prefill = gqa_workspace_layout(
        batch,
        heads,
        8,
        q_hidden,
        k_hidden,
        elem,
        false,
        true,
        true,
        GqaAttentionScratch::None,
    )
    .unwrap();
    let tensor_bytes = batch * 8 * q_hidden * elem;
    let aligned = gqa_align_up(tensor_bytes, GQA_SCORES_ALIGN).unwrap();
    assert_eq!(prefill.q_bnsh_offset, 0);
    assert_eq!(prefill.out_bnsh_offset, aligned);
    assert_eq!(prefill.total_bytes, 2 * aligned);
}

#[test]
fn transpose_workspace_shortfall_is_deterministic() {
    let view = WorkspaceView::new(nxrt_ep_api::DevicePtrMut(0x1000usize as *mut c_void), 1024);
    let error = gqa_carve(view, 768, 512, "query BNSH transpose scratch")
        .expect_err("short prepared workspace must fail");
    assert!(
        error
            .to_string()
            .contains("prepared workspace 1024 bytes is smaller than the 1280 bytes"),
        "unexpected shortfall error: {error}"
    );
}

#[test]
fn workspace_requirement_charges_packed_staging_only_when_packed() {
    let (num_heads, kv_heads, dim) = (8usize, 2usize, 64usize);
    let requirement = |inputs: &[TensorMetadata<'_>]| {
        let cache_shape = [inputs[0].shape[0], kv_heads, 1024, dim];
        let outputs = [
            OutputMetadata::Unresolved {
                dtype: inputs[0].dtype,
            },
            OutputMetadata::tensor(inputs[0].dtype, &cache_shape),
            OutputMetadata::tensor(inputs[0].dtype, &cache_shape),
        ];
        GroupQueryAttentionKernel::composite_workspace_requirement(
            inputs,
            &outputs,
            num_heads,
            kv_heads,
            false,
            GroupQueryAttentionBackend::Auto,
            7,
        )
    };
    let (batch, q_seq, cache) = (1usize, 32usize, 256usize);
    let packed_heads = num_heads + 2 * kv_heads;
    let packed_q_shape = [batch, q_seq, packed_heads * dim];
    let past_shape = [batch, kv_heads, cache, dim];
    let seqlens_shape = [batch];
    let total_shape = [1usize];
    fn meta(dtype: DataType, shape: &[usize], present: bool) -> TensorMetadata<'_> {
        TensorMetadata::new(dtype, shape, present)
    }
    let absent = [0usize; 0];

    // fp16 packed prefill: no reference score matrix, but the split staging
    // is charged (Q + K + V, 256-aligned). This is the new governed slice.
    let f16_packed = [
        meta(DataType::Float16, &packed_q_shape, true),
        meta(DataType::Float16, &absent, false),
        meta(DataType::Float16, &absent, false),
        meta(DataType::Float16, &past_shape, true),
        meta(DataType::Float16, &past_shape, true),
        meta(DataType::Int32, &seqlens_shape, true),
        meta(DataType::Int32, &total_shape, true),
    ];
    let req = requirement(&f16_packed).expect("requirement");
    let q_bytes = batch * q_seq * (num_heads * dim) * 2;
    let kv_bytes = batch * q_seq * (kv_heads * dim) * 2;
    let align = |b: usize| b.div_ceil(GQA_SCORES_ALIGN) * GQA_SCORES_ALIGN;
    let transpose_total = 2 * align(q_bytes);
    let staging_total = align(q_bytes) + 2 * align(kv_bytes);
    assert_eq!(
        req.capacity.minimum(),
        (staging_total + transpose_total) as u64 + 12,
        "fp16 packed prefill charges packed staging plus Q/output transpose scratch"
    );
    assert_eq!(req.lifetime, WorkspaceLifetime::SessionPersistent);

    // The same geometry with unpacked K/V present never splits, so staging
    // charges zero (the primary "size from use" finding for this slice).
    let kv_shape = [batch, q_seq, kv_heads * dim];
    let unpacked_q_shape = [batch, q_seq, num_heads * dim];
    let f16_unpacked = [
        meta(DataType::Float16, &unpacked_q_shape, true),
        meta(DataType::Float16, &kv_shape, true),
        meta(DataType::Float16, &kv_shape, true),
        meta(DataType::Float16, &past_shape, true),
        meta(DataType::Float16, &past_shape, true),
        meta(DataType::Int32, &seqlens_shape, true),
        meta(DataType::Int32, &total_shape, true),
    ];
    let unpacked_req = requirement(&f16_unpacked).expect("unpacked requirement");
    assert_eq!(
        unpacked_req.capacity.minimum(),
        transpose_total as u64 + 12,
        "unpacked fp16 prefill skips split staging but still needs both transposes"
    );

    // f32 packed prefill charges both the staging and the reference scores.
    let f32_packed = [
        meta(DataType::Float32, &packed_q_shape, true),
        meta(DataType::Float32, &absent, false),
        meta(DataType::Float32, &absent, false),
        meta(DataType::Float32, &past_shape, true),
        meta(DataType::Float32, &past_shape, true),
        meta(DataType::Int32, &seqlens_shape, true),
        meta(DataType::Int32, &total_shape, true),
    ];
    let f32_req = requirement(&f32_packed).expect("f32 packed requirement");
    let f32_staging = align(batch * q_seq * (num_heads * dim) * 4)
        + 2 * align(batch * q_seq * (kv_heads * dim) * 4);
    let scores = gqa_reference_scores_bytes(batch, num_heads, q_seq, cache + q_seq).unwrap();
    assert_eq!(
        f32_req.capacity.minimum(),
        (f32_staging + 2 * align(batch * q_seq * (num_heads * dim) * 4) + scores).div_ceil(256)
            as u64
            * 256
            + 12,
        "f32 packed prefill charges staging, both transposes, and reference scores"
    );
}
