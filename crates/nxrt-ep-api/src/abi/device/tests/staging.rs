use super::*;

#[test]
fn upload_readback_exposes_only_the_source_then_the_initialized_destination() {
    use std::cell::Cell;

    let spec = |dtype: DataType, count: usize| TensorSpec {
        dtype,
        shape: vec![count],
        len: count * dtype.byte_size(),
    };
    let destination = spec(DataType::Float32, 4);
    let target = UploadReadback(&destination);
    let before = STAGING_ALLOCS.with(Cell::get);
    for invalid in [
        spec(DataType::Float32, 0),
        spec(DataType::Float32, 5),
        spec(DataType::Int32, 2),
    ] {
        let error = target
            .prepare_readback(&invalid, &staging_provider(), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains("nonempty source"), "{error}");
    }
    assert_eq!(STAGING_ALLOCS.with(Cell::get), before);
    let host = target
        .prepare_readback(&spec(DataType::Float32, 2), &staging_provider(), None)
        .unwrap();
    assert_eq!(host.byte_len(), 8);
    let HostOrtValueStorage::Staging(staging) = &host.storage else {
        unreachable!();
    };
    let ptr = staging.ptr();
    // SAFETY: the simulated synchronous readback initializes the exposed
    // source bytes. No reference to the allocation survives this write.
    unsafe { ptr.write_bytes(0x5a, 8) };
    let complete = target.finish(host);
    assert_eq!(complete.ptr(), ptr);
    assert_eq!(complete.len(), 16);
    // SAFETY: the owned range was zeroed before the mock copy above.
    let bytes = unsafe { std::slice::from_raw_parts(complete.ptr(), complete.len()) };
    assert_eq!(bytes[..8], [0x5a; 8]);
    assert_eq!(bytes[8..], [0; 8]);
    assert_eq!(STAGING_ALLOCS.with(Cell::get), before + 1);
}

#[test]
fn input_workspace_rejects_foreign_or_short_backing_and_hides_spare_bytes() {
    let provider = staging_provider();
    let spec = |count| TensorSpec {
        dtype: DataType::Float32,
        shape: vec![count],
        len: count * 4,
    };
    let dest = spec(4);
    let target = UploadReadback(&dest);
    for workspace in [
        DeviceInputWorkspace::reserve(&staging_provider(), 32).unwrap(),
        DeviceInputWorkspace::reserve(&provider, 8).unwrap(),
    ] {
        let reason = target
            .prepare_readback(&spec(2), &provider, Some(workspace))
            .err()
            .unwrap();
        assert!(
            reason.to_string().contains("Reserve the largest input"),
            "{reason}"
        );
    }
    let mut workspace = DeviceInputWorkspace::reserve(&provider, 32).unwrap();
    workspace.0.as_bytes_mut().fill(0x5a);
    let host = target
        .prepare_readback(&spec(2), &provider, Some(workspace))
        .unwrap();
    assert_eq!(host.byte_len(), 8);
    let staged = target.finish(host);
    assert_eq!(staged.capacity(), 32);
    assert_eq!(staged.len(), 16);
    assert_eq!(&staged.as_bytes()[8..], &[0; 8]);
}

#[test]
fn fixed_readback_borrows_the_full_workspace_but_exposes_only_the_frame() {
    use std::cell::Cell;

    let transfers = SyncTransfers::new(&staging_provider());
    let owner = HostStaging::refill(&transfers.host, None, &[42; 64], 8).unwrap();
    let address = owner.ptr();
    transfers.staging.set(Some(owner));
    let target = WorkspaceReadback(&transfers);
    let before = STAGING_ALLOCS.with(Cell::get);
    for len in [64, 4, 32, 8, 64] {
        let frame = TensorSpec {
            dtype: DataType::Float32,
            shape: vec![len / 4],
            len,
        };
        let host = target.prepare_readback(&frame, &transfers.host).unwrap();
        assert!(transfers.staging.take().is_none());
        assert_eq!(host.byte_len(), len);
        let HostOrtValueStorage::Staging(range) = &host.storage else {
            panic!("readback must own its workspace")
        };
        assert_eq!(range.ptr(), address);
        // SAFETY: emulate a completed full copy into this exclusive range.
        unsafe { range.ptr().write_bytes(7, len) };
        let staged = target.finish(host);
        assert_eq!(staged.len(), len);
        assert_eq!(staged.as_bytes(), vec![7; len]);
        assert_eq!(staged.capacity(), 64);
        transfers.staging.set(Some(staged));
    }
    assert_eq!(STAGING_ALLOCS.with(Cell::get), before);
}

#[test]
fn refill_staging_reuses_the_largest_extent_and_alignment_across_ports() {
    let host = staging_provider();
    let mut stage = HostStaging::new(
        &host,
        &TensorSpec {
            dtype: DataType::Uint8,
            shape: vec![3],
            len: 3,
        },
    )
    .unwrap();
    stage = HostStaging::refill(&host, Some(stage), &[1; 33], 1).unwrap();
    stage = HostStaging::refill(&host, Some(stage), &[2; 8], 8).unwrap();
    let ptr = stage.ptr();
    assert_eq!(ptr.align_offset(8), 0);
    for (len, align) in [(33, 1), (8, 8), (16, 4), (3, 1)] {
        let bytes = vec![len as u8; len];
        stage = HostStaging::refill(&host, Some(stage), &bytes, align).unwrap();
        assert_eq!(stage.ptr(), ptr);
        assert_eq!(stage.len(), len);
        assert_eq!(stage.capacity(), 33);
        assert_eq!(unsafe { std::slice::from_raw_parts(ptr, len) }, bytes);
    }
}

#[test]
fn staging_payload_is_writable_via_the_transfer_abi() {
    let spec = TensorSpec {
        dtype: DataType::Float32,
        shape: vec![1],
        len: 4,
    };
    let owner = HostStaging::new(&staging_provider(), &spec).unwrap();
    let mut value = spec.value(HostOrtValueStorage::Staging(owner)).unwrap();
    let value_ptr = ptr::from_mut(&mut value).cast();
    unsafe {
        let api = &*host::ort_api();
        let mut data = ptr::null();
        let mut write = ptr::null_mut();
        assert!(api.GetTensorData.unwrap()(value_ptr, &mut data).is_null());
        data.cast_mut().cast::<f32>().write(91.0);
        assert!(api.GetTensorMutableData.unwrap()(value_ptr, &mut write).is_null());
        assert_eq!(write.cast_const(), data);
        assert_eq!(write.cast::<f32>().read(), 91.0);
    }
}

#[test]
fn device_partition_resolves_independent_past_and_successor_extents() {
    use nxrt_ir::{Node, NodeId, static_shape};
    let mut graph = Graph::new();
    let past = graph.intern_symbol("past");
    let present = graph.intern_symbol("present");
    let state_shape = |length| vec![Dim::Static(1), Dim::Symbolic(length), Dim::Static(2)];
    let input = graph.create_named_value("past", DataType::Float32, state_shape(past));
    let token = graph.create_named_value("token", DataType::Float32, static_shape([1, 1, 2]));
    let output = graph.create_named_value("present", DataType::Float32, state_shape(present));
    graph.set_inputs(vec![input, token]);
    graph.set_outputs(vec![output]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Concat",
        vec![Some(input), Some(token)],
        vec![output],
    ));

    assert!(Partition::new(&graph).is_err());
    let template = PartitionTemplate::new(&graph).unwrap();
    assert!(matches!(
        template.resolve(&HashMap::from([(past, 3)]), true),
        Err(error) if error.to_string().contains("\"present\"") && error.to_string().contains("axis 1")
    ));
    let resolved = template
        .resolve(&HashMap::from([(past, 3), (present, 4)]), true)
        .unwrap();
    assert_eq!(resolved.inputs[0].shape, [1, 3, 2]);
    assert_eq!(resolved.inputs[1].shape, [1, 1, 2]);
    assert_eq!(resolved.outputs[0].shape, [1, 4, 2]);
    assert_eq!((resolved.inputs[0].len, resolved.outputs[0].len), (24, 32));
    for (past_extent, present_extent, allow_empty_inputs) in
        [(0, 4, false), (usize::MAX, 4, true), (3, 0, true)]
    {
        assert!(matches!(
            template.resolve(
                &HashMap::from([(past, past_extent), (present, present_extent)]),
                allow_empty_inputs,
            ),
            Err(error) if error.to_string().contains("empty or oversized")
        ));
    }
}

#[test]
fn device_attention_boundary_accepts_absent_mask_for_empty_and_growing_kv() {
    use nxrt_ir::{Node, NodeId, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let sequence = graph.intern_symbol("sequence");
    let past = graph.intern_symbol("past");
    let present = graph.intern_symbol("present");
    let sequence_shape = |width| vec![Dim::Static(1), Dim::Symbolic(sequence), Dim::Static(width)];
    let kv_shape = |extent| {
        vec![
            Dim::Static(1),
            Dim::Static(3),
            Dim::Symbolic(extent),
            Dim::Static(64),
        ]
    };
    let q = graph.create_named_value("q", DataType::Float32, sequence_shape(576));
    let k = graph.create_named_value("k", DataType::Float32, sequence_shape(192));
    let v = graph.create_named_value("v", DataType::Float32, sequence_shape(192));
    let past_k = graph.create_named_value("past_k", DataType::Float32, kv_shape(past));
    let past_v = graph.create_named_value("past_v", DataType::Float32, kv_shape(past));
    let y = graph.create_named_value("y", DataType::Float32, sequence_shape(576));
    let present_k = graph.create_named_value("present_k", DataType::Float32, kv_shape(present));
    let present_v = graph.create_named_value("present_v", DataType::Float32, kv_shape(present));
    let mask = graph.create_named_value("unbound_mask", DataType::Bool, static_shape([1, 1, 1, 1]));
    graph.set_inputs(vec![q, k, v, past_k, past_v]);
    graph.set_outputs(vec![y, present_k, present_v]);
    let node = |mask| {
        Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), mask, Some(past_k), Some(past_v)],
            vec![y, present_k, present_v],
        )
    };
    graph.insert_node(node(None));
    let template = PartitionTemplate::new(&graph).unwrap();
    for (s, p, t) in [(3, 0, 3), (1, 3, 4)] {
        let resolved = template
            .resolve(
                &HashMap::from([(sequence, s), (past, p), (present, t)]),
                true,
            )
            .unwrap();
        assert_eq!(resolved.input_count(), 5);
        assert_eq!(resolved.output_count(), 3);
        assert_eq!(resolved.inputs[3].shape, [1, 3, p, 64]);
        assert_eq!(resolved.inputs[4].shape, [1, 3, p, 64]);
        assert_eq!(resolved.outputs[0].shape, [1, s, 576]);
        assert_eq!(resolved.outputs[1].shape, [1, 3, t, 64]);
        assert_eq!(resolved.outputs[2].shape, [1, 3, t, 64]);
    }
    graph.replace_node(NodeId(0), node(Some(mask)));
    assert!(matches!(
        PartitionTemplate::new(&graph),
        Err(error) if error.to_string().contains("outside the explicit Device partition")
    ));
}

#[test]
fn device_partition_requires_distinct_separate_outputs() {
    use nxrt_ir::{Node, NodeId, static_shape};
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
    assert!(Partition::new(&graph).is_ok());
    graph.add_output(x);
    assert!(matches!(Partition::new(&graph), Err(e) if e.to_string().contains("separate outputs")));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(NodeId(1), "Identity", vec![Some(x)], vec![z]));
    graph.set_outputs(vec![z, y]);
    assert_eq!(Partition::new(&graph).unwrap().output_count(), 2);
    graph.set_outputs(vec![z, z]);
    assert!(Partition::new(&graph).is_err());
    graph.set_outputs(vec![x]);
    assert!(matches!(Partition::new(&graph), Err(e) if e.to_string().contains("separate outputs")));
}
