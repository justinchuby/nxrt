use super::*;

#[test]
fn reduce_sum_opset_13_absent_and_empty_axes_keep_schema_defaults() {
    let mut node = nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "ReduceSum",
        vec![Some(nxrt_ir::ValueId(0)), None],
        vec![nxrt_ir::ValueId(2)],
    );
    node.version = Some(13);
    node.attributes
        .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
    node.attributes
        .insert("noop_with_empty_axes".into(), nxrt_ir::Attribute::Int(1));
    let strategy = ShapeInference::for_node(&node, &[vec![Some(2), Some(3), Some(4)], vec![]], 1);
    assert!(matches!(
        strategy,
        ShapeInference::ReductionFromInput { .. }
    ));

    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    assert_eq!(
        infer(&strategy, &[view(&shape, &strides)]).unwrap(),
        vec![Vec::<usize>::new()],
        "absent optional axes means reduce all regardless of noop_with_empty_axes"
    );

    let axes: [i64; 0] = [];
    let axis_shape = [0usize];
    let axis_strides = [1i64];
    assert_eq!(
        infer(
            &strategy,
            &[
                view(&shape, &strides),
                i64_view(&axes, &axis_shape, &axis_strides),
            ],
        )
        .unwrap(),
        vec![shape.to_vec()],
        "present empty axes honours noop_with_empty_axes=1"
    );
}

#[test]
fn reduction_keepdims_single_axis() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Reduction {
            keepdims: true,
            axes: Some(vec![1]),
            noop_with_empty_axes: false,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 1, 4]]);
}

#[test]
fn reduction_no_keepdims() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Reduction {
            keepdims: false,
            axes: Some(vec![1]),
            noop_with_empty_axes: false,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 4]]);
}

#[test]
fn reduction_all_axes_keepdims() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Reduction {
            keepdims: true,
            axes: None,
            noop_with_empty_axes: false,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 1, 1]]);
}

#[test]
fn reduction_from_absent_axes_uses_reduce_all_default() {
    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    let result = infer(
        &ShapeInference::ReductionFromInput {
            keepdims: true,
            noop_with_empty_axes: true,
        },
        &[view(&shape, &strides)],
    )
    .unwrap();
    assert_eq!(result, vec![vec![1, 1, 1]]);
    let scalar = infer(
        &ShapeInference::ReductionFromInput {
            keepdims: false,
            noop_with_empty_axes: true,
        },
        &[view(&shape, &strides)],
    )
    .unwrap();
    assert_eq!(scalar, vec![Vec::<usize>::new()]);
}

#[test]
fn reduction_from_present_empty_axes_honours_noop_flag() {
    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    let axes: [i64; 0] = [];
    let axis_shape = [0usize];
    let axis_strides = [1i64];
    let inputs = [
        view(&shape, &strides),
        i64_view(&axes, &axis_shape, &axis_strides),
    ];
    let no_op = infer(
        &ShapeInference::ReductionFromInput {
            keepdims: false,
            noop_with_empty_axes: true,
        },
        &inputs,
    )
    .unwrap();
    assert_eq!(no_op, vec![shape.to_vec()]);
    let reduce_all = infer(
        &ShapeInference::ReductionFromInput {
            keepdims: false,
            noop_with_empty_axes: false,
        },
        &inputs,
    )
    .unwrap();
    assert_eq!(reduce_all, vec![Vec::<usize>::new()]);
}

#[test]
fn reduction_noop_empty_axes() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Reduction {
            keepdims: true,
            axes: Some(vec![]),
            noop_with_empty_axes: true,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 3, 4]]); // identity
}

// ── Conv ─────────────────────────────────────────────────────────────────

#[test]
fn conv_1d_no_padding() {
    // in=[1,3,7], kernel=3, stride=1, dilation=1, pad=0 → out=[1,16,5]
    let s = [1usize, 3, 7];
    let st = [21i64, 7, 1];
    let res = infer(
        &ShapeInference::Conv {
            out_channels: Some(16),
            same_padding: false,
            per_axis: vec![ConvSpatialAxis {
                kernel: Some(3),
                pad_before: 0,
                pad_after: 0,
                stride: 1,
                dilation: 1,
            }],
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 16, 5]]);
}

#[test]
fn conv_2d_with_padding() {
    // in=[1,3,5,5], kernel=3, stride=1, dilation=1, pad=1 all → out=[1,16,5,5]
    let s = [1usize, 3, 5, 5];
    let st = [75i64, 25, 5, 1];
    let rule = ConvSpatialAxis {
        kernel: Some(3),
        pad_before: 1,
        pad_after: 1,
        stride: 1,
        dilation: 1,
    };
    let res = infer(
        &ShapeInference::Conv {
            out_channels: Some(16),
            same_padding: false,
            per_axis: vec![rule.clone(), rule],
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 16, 5, 5]]);
}

// ── Multi-node subgraph routing ───────────────────────────────────────────
//
// Prove that intermediate buffers are correctly allocated, written, and
// threaded between nodes. We use a trivial "identity" kernel (no-op copy)
// to focus on the routing mechanics, not on kernel math.
//
// The subgraph: ORT_input[0] → node0 → intermediate[0] → node1 → ORT_output[0]
//
// We can't run compute_execute without a live OrtKernelContext, but we can
// verify the SubgraphRouting structure is well-formed and that
// IntermediateBuf view/view_mut work correctly.

#[test]
fn intermediate_buf_view_roundtrip() {
    let data = vec![0u8; 12 * 4]; // 12 f32 elements
    let shape = vec![3usize, 4];
    let strides = nxrt_ir::compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let buf = IntermediateBuf {
        byte_offset: 0,
        storage: IntermediateStorage::Host(data),
        shape: crate::dim_vec::DimVec::from_slice(&shape),
        strides: crate::dim_vec::DimVec::from_slice(&strides),
        dtype: DataType::Float32,
        device: DeviceId::cpu(),
    };
    let v = buf.view();
    assert_eq!(v.shape, &shape[..]);
    assert_eq!(v.dtype, DataType::Float32);
    assert_eq!(v.device, DeviceId::cpu());
}

#[test]
fn returned_intermediate_retains_its_owner_without_entering_the_writable_pool() {
    use std::sync::atomic::AtomicUsize;
    struct Owner {
        bytes: Vec<u8>,
        drops: Arc<AtomicUsize>,
    }
    impl AsRef<[u8]> for Owner {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }
    impl Drop for Owner {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    let drops = Arc::new(AtomicUsize::new(0));
    let bytes = 3f32.to_le_bytes().to_vec();
    let pointer = bytes.as_ptr();
    let payload = nxrt_ep_api::HostOutputBytes::retain(Owner {
        bytes,
        drops: drops.clone(),
    });
    let clone = payload.clone();
    let mut buffer = IntermediateBuf {
        byte_offset: 0,
        storage: IntermediateStorage::returned(payload),
        shape: crate::dim_vec::DimVec::from_slice(&[1]),
        strides: crate::dim_vec::DimVec::from_slice(&[1]),
        dtype: DataType::Float32,
        device: DeviceId::cpu(),
    };
    assert_eq!(buffer.view().data_ptr::<u8>(), pointer);
    assert!(
        buf_view_mut(&mut buffer)
            .err()
            .unwrap()
            .contains("immutable host storage")
    );
    let mut pool = HostPool::default();
    pool.recycle_storage(buffer.storage);
    assert_eq!(pool.len(), 0);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(clone.as_ref(), 3f32.to_le_bytes());
    drop(clone);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn device_intermediate_view_preserves_residency() {
    let buf = IntermediateBuf {
        byte_offset: 0,
        storage: IntermediateStorage::Scratch(std::ptr::dangling_mut()),
        shape: crate::dim_vec::DimVec::new(),
        strides: crate::dim_vec::DimVec::new(),
        dtype: DataType::Int64,
        device: DeviceId::cuda(2),
    };
    let view = buf.view();
    assert_eq!(view.device, DeviceId::cuda(2));
    assert!(!view.device.is_host_accessible());
}

#[test]
fn single_kernel_fast_binding_preserves_absent_outputs() {
    let mut routing = SubgraphRouting {
        input_sources: vec![vec![NodeInputSource::Ort(2), NodeInputSource::Absent]],
        output_sinks: vec![vec![
            NodeOutputSink::Absent,
            NodeOutputSink::Ort(0),
            NodeOutputSink::Absent,
            NodeOutputSink::Ort(1),
        ]],
        num_intermediate_buffers: 0,
    };
    assert_eq!(
        routing.single_kernel_input_slots(),
        Some(vec![Some(2), None])
    );
    routing.input_sources[0][0] = NodeInputSource::OrtOutput(0);
    assert!(
        routing.single_kernel_input_slots().is_none(),
        "a retained output needs the routed executor"
    );
}

#[test]
fn subgraph_routing_structure() {
    // Build a two-node routing: node0 takes ORT[0], writes Buffer[0];
    // node1 takes Buffer[0], writes ORT[0].
    let routing = SubgraphRouting {
        input_sources: vec![
            vec![NodeInputSource::Ort(0)],
            vec![NodeInputSource::Buffer(0)],
        ],
        output_sinks: vec![
            vec![NodeOutputSink::Buffer(0)],
            vec![NodeOutputSink::Ort(0)],
        ],
        num_intermediate_buffers: 1,
    };
    assert_eq!(routing.input_sources.len(), 2);
    assert_eq!(routing.output_sinks.len(), 2);
    // Verify the chain: ORT→Buffer→ORT.
    assert!(matches!(
        routing.input_sources[0][0],
        NodeInputSource::Ort(0)
    ));
    assert!(matches!(
        routing.output_sinks[0][0],
        NodeOutputSink::Buffer(0)
    ));
    assert!(matches!(
        routing.input_sources[1][0],
        NodeInputSource::Buffer(0)
    ));
    assert!(matches!(routing.output_sinks[1][0], NodeOutputSink::Ort(0)));
}

// ── Intermediate buffer liveness and recycling ────────────────────────────

#[test]
fn last_reader_marks_the_final_consumer_of_each_buffer() {
    // node0: ORT[0] → Buffer[0]; node1: Buffer[0] → Buffer[1];
    // node2: Buffer[1] → ORT[0]. Buffer 0 dies after node1, buffer 1 after
    // node2.
    let sources = vec![
        vec![NodeInputSource::Ort(0)],
        vec![NodeInputSource::Buffer(0)],
        vec![NodeInputSource::Buffer(1)],
    ];
    assert_eq!(
        super::super::last_reader_per_buffer(&sources, 2),
        vec![Some(1), Some(2)]
    );
}

#[test]
fn last_reader_takes_the_highest_index_when_a_buffer_is_read_twice() {
    // A buffer feeding both a later node and a much later node must stay
    // alive until the *last* one has run, or the second read sees storage
    // that has already been handed to another node.
    let sources = vec![
        vec![NodeInputSource::Ort(0)],
        vec![NodeInputSource::Buffer(0)],
        vec![NodeInputSource::Ort(1)],
        vec![NodeInputSource::Buffer(0), NodeInputSource::Buffer(1)],
    ];
    assert_eq!(
        super::super::last_reader_per_buffer(&sources, 2),
        vec![Some(3), Some(3)]
    );
}

#[test]
fn last_reader_is_none_for_unread_and_out_of_range_buffers() {
    // Buffer 1 is never read (its producer also routes the output to ORT),
    // and buffer 7 does not exist. Neither may be reported as live.
    let sources = vec![
        vec![NodeInputSource::Ort(0)],
        vec![NodeInputSource::Buffer(0), NodeInputSource::Buffer(7)],
        vec![NodeInputSource::Absent],
    ];
    assert_eq!(
        super::super::last_reader_per_buffer(&sources, 2),
        vec![Some(1), None]
    );
}

#[test]
fn the_retirement_index_agrees_with_the_scan_it_replaces() {
    let chain: Vec<Vec<NodeInputSource>> = std::iter::once(vec![NodeInputSource::Ort(0)])
        .chain((0..9).map(|i| vec![NodeInputSource::Buffer(i)]))
        .collect();
    let cases: Vec<(Vec<Vec<NodeInputSource>>, usize)> = vec![
        // A plain chain: every buffer dies after the node that reads it.
        (chain, 9),
        // A buffer read twice must retire only after the later reader, and
        // must appear exactly once in the index.
        (
            vec![
                vec![NodeInputSource::Ort(0)],
                vec![NodeInputSource::Buffer(0)],
                vec![NodeInputSource::Ort(1)],
                vec![NodeInputSource::Buffer(0), NodeInputSource::Buffer(1)],
            ],
            2,
        ),
        // Unread and out-of-range buffers retire nowhere.
        (
            vec![
                vec![NodeInputSource::Ort(0)],
                vec![NodeInputSource::Buffer(0), NodeInputSource::Buffer(7)],
                vec![NodeInputSource::Absent],
            ],
            2,
        ),
        // One node retiring several buffers at once: order must be
        // ascending, as the scan produced it.
        (
            vec![
                vec![NodeInputSource::Ort(0)],
                vec![NodeInputSource::Ort(1)],
                vec![
                    NodeInputSource::Buffer(2),
                    NodeInputSource::Buffer(0),
                    NodeInputSource::Buffer(1),
                ],
            ],
            3,
        ),
        // No buffers at all.
        (vec![vec![NodeInputSource::Ort(0)]], 0),
    ];
    for (sources, buffers) in cases {
        assert_eq!(
            index_retirements(&sources, buffers),
            scan_retirements(&sources, buffers),
            "retirement index diverged from the scan for {sources:?}"
        );
    }
}

/// Every buffer retires exactly once, or storage leaks for the length of
/// the subgraph (or worse, is recycled twice).
#[test]
fn every_read_buffer_retires_exactly_once() {
    let sources: Vec<Vec<NodeInputSource>> = std::iter::once(vec![NodeInputSource::Ort(0)])
        .chain((0..20).map(|i| vec![NodeInputSource::Buffer(i)]))
        .collect();
    let (starts, items) = super::super::retirements_per_node(&sources, 20);
    let mut seen = items.clone();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), items.len(), "a buffer retired twice");
    assert_eq!(items.len(), 20, "every buffer of a chain is read once");
    assert_eq!(starts[sources.len()], items.len());
}

/// Absent strides are keyed by absent index, not slot index.
///
/// Getting this wrong is invisible for a node with a single absent output
/// at slot 0 -- the two indices coincide -- and silently hands the wrong
/// strides to every other shape. It is pinned with absent slots that are
/// neither first nor contiguous, and with differing shapes per slot so a
/// mis-key produces a different answer rather than the same one twice.
#[test]
fn absent_strides_are_keyed_by_absent_index_not_slot_index() {
    let shapes = dim_shapes(&[&[2, 3, 4], &[5, 6], &[7, 8, 9], &[10]]);
    // Slots 1 and 3 are absent, so absent index 0 is slot 1 and absent
    // index 1 is slot 3.
    let got = super::super::absent_slot_strides([1usize, 3].into_iter(), &shapes)
        .expect("fixture shape has representable contiguous strides");
    assert_eq!(got.len(), 2, "one entry per absent slot, not per output");
    assert_eq!(
        got[0],
        super::super::contiguous_strides(&shapes[1])
            .expect("fixture shape has representable contiguous strides")
    );
    assert_eq!(
        got[1],
        super::super::contiguous_strides(&shapes[3])
            .expect("fixture shape has representable contiguous strides")
    );
    assert_ne!(
        got[0],
        super::super::contiguous_strides(&shapes[0])
            .expect("fixture shape has representable contiguous strides"),
        "keying by slot index would have produced this"
    );
}

#[test]
fn a_node_with_no_absent_outputs_builds_no_absent_strides() {
    let shapes = dim_shapes(&[&[2, 3], &[4, 5]]);
    assert!(
        super::super::absent_slot_strides(std::iter::empty(), &shapes)
            .expect("fixture shape has representable contiguous strides")
            .is_empty()
    );
}

/// An out-of-range slot must not panic in the middle of a `Run`. It cannot
/// arise from a well-formed slot map, but this runs inside ORT's callback
/// where a panic crosses an FFI boundary.
#[test]
fn an_out_of_range_absent_slot_reports_an_error_without_panicking() {
    let shapes = dim_shapes(&[&[2, 3]]);
    let error = super::super::absent_slot_strides([9usize].into_iter(), &shapes).unwrap_err();
    assert!(
        error.contains("slot 9") && error.contains("shape metadata"),
        "{error}"
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn absent_suffix_failure_is_not_published_as_empty_strides_and_recovers() {
    let shapes = dim_shapes(&[&[2, 3], &[0, i64::MAX as usize, i64::MAX as usize]]);
    let error = super::super::absent_slot_strides([0, 1].into_iter(), &shapes).unwrap_err();
    assert!(
        error.contains("slot 1") && error.contains("axis 0") && error.contains("suffix product"),
        "{error}"
    );
    let good = super::super::absent_slot_strides([0].into_iter(), &shapes)
        .expect("legal absent shape after failure");
    assert_eq!(&good[0][..], &[3, 1]);
}

#[test]
fn recycled_intermediate_storage_is_reused_without_reallocating() {
    // Each test owns its pool outright. That is not only isolation from
    // libtest's thread reuse -- it is the same shape production uses now,
    // so these tests exercise the real signature rather than a global the
    // hot path no longer touches.
    let pool = &mut super::super::HostPool::default();
    // The point of the pool is address reuse: a retired buffer must come
    // back on the next request of the same size, so a chain of nodes keeps
    // rewriting storage that is still in cache.
    let first = pool.take_intermediate(4096);
    let addr = first.as_ptr() as usize;
    pool.recycle_intermediate(first);
    let second = pool.take_intermediate(4096);
    assert_eq!(second.as_ptr() as usize, addr);
    assert_eq!(second.len(), 4096);
}

#[test]
fn a_recycled_buffer_serves_a_smaller_request_at_the_requested_length() {
    let pool = &mut super::super::HostPool::default();
    let big = pool.take_intermediate(8192);
    let addr = big.as_ptr() as usize;
    pool.recycle_intermediate(big);
    let small = pool.take_intermediate(64);
    assert_eq!(small.as_ptr() as usize, addr);
    // Length is what the caller asked for — `byte_len` bounds every
    // `from_raw_parts` built from this buffer, so an over-long slice would
    // be a real out-of-bounds view.
    assert_eq!(small.len(), 64);
}

#[test]
fn a_request_larger_than_every_pooled_buffer_allocates_fresh_zeroed_storage() {
    let pool = &mut super::super::HostPool::default();
    let seed = pool.take_intermediate(32);
    pool.recycle_intermediate(seed);
    let big = pool.take_intermediate(1 << 20);
    assert_eq!(big.len(), 1 << 20);
    assert!(big.iter().all(|b| *b == 0));
}

#[test]
fn scratch_backed_buffers_are_not_pooled() {
    let pool = &mut super::super::HostPool::default();
    // ORT retains the scratch allocation; no writable host vector exists
    // to adopt into this pool.
    pool.recycle_storage(super::super::IntermediateStorage::Scratch(
        std::ptr::dangling_mut(),
    ));
    pool.recycle_intermediate(Vec::new());
    assert_eq!(pool.len(), 0);
    let taken = pool.take_intermediate(16);
    assert_eq!(taken.len(), 16);
    assert!(taken.capacity() >= 16);
}

#[test]
fn the_pool_is_bounded() {
    let pool = &mut super::super::HostPool::default();
    let bufs: Vec<Vec<u8>> = (0..super::super::HOST_INTERMEDIATE_POOL_SLOTS * 4)
        .map(|_| pool.take_intermediate(128))
        .collect();
    for b in bufs {
        pool.recycle_intermediate(b);
    }
    assert!(pool.len() <= super::super::HOST_INTERMEDIATE_POOL_SLOTS);
}

#[test]
fn a_pooled_buffer_survives_the_run_that_retired_it() {
    // The pool now shares storage with per-`Run` scratch, every other field
    // of which is cleared when the `Run` leaves *because* keeping it would
    // be a dangling borrow. The pool is the one field where the opposite is
    // true, and nothing else in the suite would notice it being cleared:
    // reuse is invisible to every correctness assertion, so dropping it
    // would leave the suite green and silently restore a `malloc`/`free`
    // pair per node. This is the tripwire for that.
    let mut scratch = super::super::RunScratch::default();
    let buf = scratch.host_pool.take_intermediate(2048);
    let addr = buf.as_ptr() as usize;
    scratch.host_pool.recycle_intermediate(buf);

    // Exactly what `ScratchGuard::drop` does at the end of a `Run`.
    scratch.clear_and_bound();

    assert_eq!(
        scratch.host_pool.len(),
        1,
        "clear_and_bound discarded pooled storage that the next `Run` \
             should have reused"
    );
    let after = scratch.host_pool.take_intermediate(2048);
    assert_eq!(
        after.as_ptr() as usize,
        addr,
        "the buffer survived the `Run` boundary but is no longer the one \
             that was retired"
    );
}

#[test]
fn conv_auto_padding_uses_live_spatial_extents() {
    for mode in ["SAME_UPPER", "SAME_LOWER", "VALID"] {
        let mut node = nxrt_ir::Node::new(nxrt_ir::NodeId(0), "Conv", vec![], vec![]);
        node.attributes
            .insert("auto_pad".into(), nxrt_ir::Attribute::String(mode.into()));
        node.attributes
            .insert("strides".into(), nxrt_ir::Attribute::Ints(vec![2, 2]));
        let rule = ShapeInference::for_node(
            &node,
            &[
                vec![None, Some(2), None, None],
                vec![Some(24), Some(2), Some(4), Some(8)],
            ],
            1,
        );
        assert!(matches!(rule, ShapeInference::Conv { .. }));
        for shape in [[1usize, 2, 96, 511], [2, 2, 97, 512]] {
            let strides = [0i64; 4];
            let actual = infer(&rule, &[view(&shape, &strides)]).unwrap();
            let spatial = if mode == "VALID" {
                vec![(shape[2] - 4) / 2 + 1, (shape[3] - 8) / 2 + 1]
            } else {
                vec![shape[2].div_ceil(2), shape[3].div_ceil(2)]
            };
            assert_eq!(actual, vec![vec![shape[0], 24, spatial[0], spatial[1]]]);
        }
        node.attributes
            .insert("pads".into(), nxrt_ir::Attribute::Ints(vec![0; 4]));
        assert!(matches!(
            ShapeInference::for_node(
                &node,
                &[
                    vec![Some(1), Some(2), Some(96), Some(511)],
                    vec![Some(24), Some(2), Some(4), Some(8)]
                ],
                1
            ),
            ShapeInference::Declined { .. }
        ));
    }
}

#[test]
fn runtime_shape_conv_preserves_partial_weight_facts() {
    let mut node = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.version = Some(29);
    node.attributes
        .insert("pads".into(), Attribute::Ints(vec![1; 4]));
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![2, 1]));
    node.attributes.insert("group".into(), Attribute::Int(2));
    let rule = ShapeInference::for_node(
        &node,
        &[
            vec![None, Some(4), None, None],
            vec![None, Some(2), None, Some(3)],
        ],
        1,
    );
    assert!(
        !matches!(rule, ShapeInference::Declined { .. }),
        "partial W metadata must be resolved from live weight shapes"
    );
    let missing_weights = [view(&[2, 4, 9, 11], &[0; 4])];
    assert!(
        infer(&rule, &missing_weights)
            .unwrap_err()
            .contains("live weights required")
    );
    assert_paths_agree(&rule, &missing_weights);
    let backing = [0.0f32];
    let zero_kernel = [
        view(&[2, 4, 9, 11], &[0; 4]),
        f32_data(&[6, 2, 0, 3], &[0; 4], &backing),
    ];
    assert!(infer(&rule, &zero_kernel).unwrap_err().contains("positive"));
    assert_paths_agree(&rule, &zero_kernel);
    for (x, w, expected) in [
        ([2, 4, 9, 11], [6, 2, 3, 3], [2, 6, 5, 11]),
        ([1, 4, 12, 13], [10, 2, 5, 3], [1, 10, 5, 13]),
    ] {
        let backing = [0.0f32];
        let inputs = [view(&x, &[0; 4]), f32_data(&w, &[0; 4], &backing)];
        assert_eq!(infer(&rule, &inputs).unwrap(), vec![expected.to_vec()]);
        assert_paths_agree(&rule, &inputs);
    }
}

#[test]
fn runtime_shape_conv_validates_live_weight_metadata() {
    let rule = ShapeInference::Conv {
        out_channels: Some(6),
        same_padding: false,
        per_axis: vec![super::super::shape_inference::ConvSpatialAxis {
            kernel: Some(3),
            pad_before: 1,
            pad_after: 1,
            stride: 1,
            dilation: 1,
        }],
    };
    let backing = [0.0f32];
    for shape in [&[7, 2, 3][..], &[6, 2, 5], &[6, 2]] {
        let weights = f32_data(shape, &[0; 3], &backing);
        let inputs = [view(&[2, 4, 9], &[0; 3]), weights];
        assert!(infer(&rule, &inputs).is_err());
        assert_paths_agree(&rule, &inputs);
    }
    // Cached static geometry also supports initializer-owned weights omitted
    // from the live input list.
    assert_eq!(
        infer(&rule, &[view(&[2, 4, 9], &[0; 3])]).unwrap(),
        vec![vec![2, 6, 9]]
    );
}
