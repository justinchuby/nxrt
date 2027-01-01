use super::*;

/// ep_get_capability_inner returns a (null) status — not a crash — when
/// called with null ep pointer.
#[test]
fn get_capability_null_ep_returns_status() {
    // Reset host API so invalid_arg_status returns null safely.
    unsafe { crate::status::set_host_api(ptr::null()) };
    let status = ep_get_capability_inner(ptr::null_mut(), ptr::null(), ptr::null_mut());
    // With no ORT API loaded, invalid_arg_status returns null.
    // The important invariant: no panic, no segfault.
    let _ = status;
}

/// ep_compile_inner returns a status (not a crash) when graphs is null.
#[test]
fn compile_null_graphs_returns_status() {
    unsafe { crate::status::set_host_api(ptr::null()) };
    // Pass a non-null sentinel for ep and out_infos so we reach the
    // graphs null check, which should return before dereferencing either.
    let mut dummy_out: *mut ort::OrtNodeComputeInfo = ptr::null_mut();
    let status = ep_compile_inner(
        std::ptr::dangling_mut::<ort::OrtEp>(), // non-null sentinel; never dereferenced
        ptr::null_mut(),                        // null graphs → returns invalid_arg_status
        1,
        &raw mut dummy_out,
    );
    // With no ORT API, invalid_arg_status returns null — no segfault.
    let _ = status;
}

/// Panic inside an extern "C" callback wrapper is caught and does not
/// unwind past the catch_unwind boundary.
#[test]
fn catch_unwind_in_callback_wrapper_works() {
    unsafe { crate::status::set_host_api(ptr::null()) };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let r =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> *mut ort::OrtStatus {
                panic!("simulated panic in ep callback")
            }));
        r.unwrap_or_else(|_| crate::status::fail_status("internal panic"))
    }));
    assert!(result.is_ok(), "panic must be contained by catch_unwind");
}

/// ShapeInference::for_node returns Declined for NonZero (data-dependent
/// output shape), ensuring the capability filter rejects it.
#[test]
fn shape_inference_declines_nonzero() {
    use nxrt_ir::{Node, NodeId};
    let node = Node::new(NodeId(0), "NonZero", vec![None], vec![]);
    let si = crate::compute::ShapeInference::for_node(&node, &[vec![Some(2), Some(3)]], 1);
    assert!(
        matches!(si, crate::compute::ShapeInference::Declined { .. }),
        "NonZero must be Declined; got {si:?}"
    );
}

#[test]
fn device_claims_decline_every_host_value_reading_shape_rule() {
    use nxrt_ir::{Node, NodeId, ValueId};

    for (op, inputs) in [
        ("ConstantOfShape", 1usize),
        ("Expand", 2),
        ("STFT", 4),
        ("Tile", 2),
        ("Compress", 2),
        ("HannWindow", 1),
        ("Reshape", 2),
        ("Unsqueeze", 2),
        ("Slice", 3),
    ] {
        let mut node = Node::new(
            NodeId(0),
            op,
            (0..inputs)
                .map(|index| Some(ValueId(index as u32)))
                .collect(),
            vec![ValueId(100)],
        );
        node.version = match op {
            "STFT" => Some(17),
            "Unsqueeze" => Some(13),
            _ => None,
        };
        let shapes = vec![vec![Some(1)]; inputs];
        let strategy = crate::compute::ShapeInference::for_node(&node, &shapes, 1);
        assert!(
            shape_inference_reads_runtime_values(&strategy, &node),
            "{op} must not be claimed by a device plugin while its shape rule reads values"
        );
    }

    for (op, reads_values) in [("Pack", false), ("Unpack", true)] {
        let mut node = Node::new(
            NodeId(0),
            op,
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(100)],
        );
        node.version = Some(29);
        let strategy = crate::compute::ShapeInference::for_node(&node, &[], 1);
        assert!(matches!(
            strategy,
            crate::compute::ShapeInference::NativeRegistry { .. }
        ));
        assert_eq!(
            shape_inference_reads_runtime_values(&strategy, &node),
            reads_values,
            "{op}"
        );
    }

    let mut dft = Node::new(NodeId(0), "DFT", vec![Some(ValueId(0))], vec![ValueId(100)]);
    dft.version = Some(20);
    let strategy =
        crate::compute::ShapeInference::for_node(&dft, &[vec![Some(1), Some(8), Some(1)]], 1);
    assert!(!shape_inference_reads_runtime_values(&strategy, &dft));
    dft.push_input(Some(ValueId(1)));
    let strategy = crate::compute::ShapeInference::for_node(
        &dft,
        &[vec![Some(1), Some(8), Some(1)], vec![]],
        1,
    );
    assert!(shape_inference_reads_runtime_values(&strategy, &dft));

    let mut squeeze = Node::new(
        NodeId(0),
        "Squeeze",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(100)],
    );
    squeeze.version = Some(13);
    let strategy = crate::compute::ShapeInference::for_node(
        &squeeze,
        &[vec![Some(1), Some(1), Some(3)], vec![Some(1)]],
        1,
    );
    assert!(matches!(
        strategy,
        crate::compute::ShapeInference::SqueezeFromInput
    ));
    assert!(shape_inference_reads_runtime_values(&strategy, &squeeze));
    squeeze.set_input(1, None);
    let strategy = crate::compute::ShapeInference::for_node(
        &squeeze,
        &[vec![Some(1), Some(1), Some(3)], vec![]],
        1,
    );
    assert!(matches!(
        strategy,
        crate::compute::ShapeInference::SqueezeAllUnitDims
    ));
    assert!(!shape_inference_reads_runtime_values(&strategy, &squeeze));

    let reshape = Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(100)],
    );
    assert!(shape_inference_reads_runtime_values(
        &crate::compute::ShapeInference::ReshapeData { allowzero: false },
        &reshape
    ));
    assert!(!shape_inference_reads_runtime_values(
        &crate::compute::ShapeInference::ReshapeConstant {
            shape: vec![0, -1],
            allowzero: false
        },
        &reshape
    ));

    let mut reduction = Node::new(
        NodeId(0),
        "ReduceSum",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(100)],
    );
    reduction.version = Some(13);
    let strategy = crate::compute::ShapeInference::for_node(
        &reduction,
        &[vec![Some(2), Some(3), Some(4)], vec![Some(1)]],
        1,
    );
    assert!(matches!(
        strategy,
        crate::compute::ShapeInference::ReductionFromInput { .. }
    ));
    assert!(shape_inference_reads_runtime_values(&strategy, &reduction));
    reduction.set_input(1, None);
    let strategy = crate::compute::ShapeInference::for_node(
        &reduction,
        &[vec![Some(2), Some(3), Some(4)], vec![]],
        1,
    );
    assert!(matches!(
        strategy,
        crate::compute::ShapeInference::ReductionFromInput { .. }
    ));
    assert!(!shape_inference_reads_runtime_values(&strategy, &reduction));
}

/// ShapeInference::for_node accepts Add (elementwise broadcast) without
/// attributes.
#[test]
fn shape_inference_accepts_add() {
    use nxrt_ir::{Node, NodeId};
    let node = Node::new(NodeId(0), "Add", vec![None, None], vec![]);
    let si = crate::compute::ShapeInference::for_node(
        &node,
        &[vec![Some(2), Some(3)], vec![Some(2), Some(3)]],
        1,
    );
    assert!(
        matches!(si, crate::compute::ShapeInference::ElementwiseBroadcast),
        "Add must be ElementwiseBroadcast; got {si:?}"
    );
}

/// ShapeInference::for_node reads the axis attribute for Concat.
#[test]
fn shape_inference_reads_concat_axis_attribute() {
    use nxrt_ir::{Attribute, Node, NodeId};
    let mut node = Node::new(NodeId(0), "Concat", vec![None, None], vec![]);
    node.attributes
        .insert("axis".to_string(), Attribute::Int(1));
    let si = crate::compute::ShapeInference::for_node(
        &node,
        &[vec![Some(2), Some(3)], vec![Some(2), Some(5)]],
        1,
    );
    match si {
        crate::compute::ShapeInference::Concat { axis } => {
            assert_eq!(axis, 1, "axis attribute must be read as 1");
        }
        other => panic!("Expected Concat; got {other:?}"),
    }
}

/// ShapeInference::for_node handles opset-13 Unsqueeze when axes are
/// injected from initializer data.
#[test]
fn shape_inference_unsqueeze_with_injected_axes() {
    use nxrt_ir::{Attribute, Node, NodeId};
    let mut node = Node::new(NodeId(0), "Unsqueeze", vec![None, None], vec![]);
    node.version = Some(13);
    // Simulate axes injected from initializer.
    node.attributes
        .insert("axes".to_string(), Attribute::Ints(vec![0, 2]));
    let si = crate::compute::ShapeInference::for_node(&node, &[vec![Some(3), Some(4)]], 1);
    match si {
        crate::compute::ShapeInference::Unsqueeze { axes } => {
            assert_eq!(axes, vec![0, 2]);
        }
        other => panic!("Expected Unsqueeze; got {other:?}"),
    }
}

/// cleanup_partial_infos frees written entries and nulls them out.
#[test]
fn cleanup_partial_infos_nulls_freed_slots() {
    unsafe { crate::status::set_host_api(ptr::null()) };
    // Allocate an array of 3 pointers, writing non-null "sentinels" for 2.
    let mut infos: [*mut ort::OrtNodeComputeInfo; 3] = [ptr::null_mut(); 3];
    // Create real ExportedComputeInfo that cleanup_partial_infos will drop.
    let info0 = Box::into_raw(Box::new(ExportedComputeInfo::new(Vec::new(), None)));
    let info1 = Box::into_raw(Box::new(ExportedComputeInfo::new(Vec::new(), None)));
    infos[0] = info0.cast();
    infos[1] = info1.cast();
    // Simulate failure at index 2 — cleanup [0..2].
    cleanup_partial_infos(infos.as_mut_ptr(), 2);
    assert!(infos[0].is_null(), "slot 0 must be nulled after cleanup");
    assert!(infos[1].is_null(), "slot 1 must be nulled after cleanup");
}

/// dtype_to_onnx_tensor_elem maps all CPU_EP_SUPPORTED_DTYPES correctly.
#[test]
fn dtype_mapping_matches_ort_constants() {
    use crate::kernel_ctx::CPU_EP_SUPPORTED_DTYPES;
    for &dtype in CPU_EP_SUPPORTED_DTYPES {
        let elem = dtype_to_onnx_tensor_elem(dtype);
        assert_ne!(elem, 0, "dtype {dtype:?} mapped to UNDEFINED");
    }
    // Spot-check specific values.
    assert_eq!(dtype_to_onnx_tensor_elem(DataType::Float16), 10);
    assert_eq!(dtype_to_onnx_tensor_elem(DataType::BFloat16), 16);
    assert_eq!(dtype_to_onnx_tensor_elem(DataType::Float32), 1);
    for (dtype, expected) in [
        (DataType::Complex64, 14),
        (DataType::Complex128, 15),
        (DataType::Float8E4M3FN, 17),
        (DataType::Float8E4M3FNUZ, 18),
        (DataType::Float8E5M2, 19),
        (DataType::Float8E5M2FNUZ, 20),
        (DataType::Uint4, 21),
        (DataType::Int4, 22),
        (DataType::Float4E2M1, 23),
        (DataType::Float8E8M0, 24),
        (DataType::Uint2, 25),
        (DataType::Int2, 26),
    ] {
        assert_eq!(dtype_to_onnx_tensor_elem(dtype), expected);
    }
}

/// KernelRegistryEntry can be constructed with static data.
#[test]
fn kernel_registry_entry_construction() {
    use crate::kernel_ctx::CPU_EP_SUPPORTED_DTYPES;
    let entry = KernelRegistryEntry {
        op_type: "Add",
        domain: "",
        since_version: 7,
        end_version: 21,
        supported_dtypes: CPU_EP_SUPPORTED_DTYPES,
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    };
    assert_eq!(entry.op_type, "Add");
    assert!(entry.supported_dtypes.contains(&DataType::Float16));
    assert!(entry.supported_dtypes.contains(&DataType::BFloat16));
}

#[test]
fn ort_one_hot_stops_before_standalone_schema() {
    let mut graph = nxrt_ir::Graph::new();
    graph.set_opset_import(String::new(), 28);
    let mut node = nxrt_ir::Node::new(nxrt_ir::NodeId(0), "OneHot", vec![], vec![]);
    let entry = |domain, since_version, end_version| KernelRegistryEntry {
        op_type: "OneHot",
        domain,
        since_version,
        end_version,
        supported_dtypes: &[DataType::Float32],
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    };
    for v9_end in [i32::MAX, 10] {
        // CPU passes an unbounded v9 range here; CUDA already ends it at 10.
        let entries = [entry("", 9, v9_end), entry("", 11, i32::MAX)];
        let ranges = entries.map(|e| (e.since_version, ort_descriptor_end_version(&e)));
        assert_eq!(ranges, [(9, 10), (11, 27)]);
    }
    assert_eq!(
        ort_descriptor_end_version(&entry("ai.onnx", 11, i32::MAX)),
        27
    );
    assert_eq!(
        ort_descriptor_end_version(&entry("com.example", 11, i32::MAX)),
        i32::MAX
    );
    for version in [9, 11, 28, 29] {
        node.version = Some(version);
        let opset = graph.effective_opset(&node).unwrap();
        assert_eq!(
            exceeded_ort_schema_max(&node, opset),
            if version < 28 { None } else { Some(27) },
            "ORT must gate on the resolved node schema, not the model opset"
        );
    }
    node.set_domain("com.example");
    assert!(exceeded_ort_schema_max(&node, 28).is_none());
}

/// build_ort_kernel_registry returns None when host API is not set.
#[test]
fn build_registry_without_host_api_returns_none() {
    unsafe { crate::status::set_host_api(ptr::null()) };
    use crate::kernel_ctx::CPU_EP_SUPPORTED_DTYPES;
    let entries = vec![KernelRegistryEntry {
        op_type: "Add",
        domain: "",
        since_version: 7,
        end_version: 21,
        supported_dtypes: CPU_EP_SUPPORTED_DTYPES,
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    }];
    let result = build_ort_kernel_registry(&entries, "test_ep");
    assert!(
        result.registry.is_none(),
        "must return None registry without host API"
    );
}

#[test]
fn absent_output_types_are_positional_and_never_copied_from_present_outputs() {
    let (mut graph, id) = graph_with_node(
        "TypedOutputs",
        "test",
        &[],
        &[DataType::Float32, DataType::Int64, DataType::Bool],
    );
    graph.replace_output(id, 1, None);
    graph.replace_output(id, 2, None);
    let node = graph.node(id);
    let dtypes = compiled_output_dtypes(node, &graph, true, |slot| match slot {
        1 => Some(DataType::Int64),
        2 => Some(DataType::Bool),
        _ => panic!("present output must use its SSA value"),
    })
    .unwrap();
    assert_eq!(dtypes, [DataType::Float32, DataType::Int64, DataType::Bool]);
    let omitted = compiled_output_dtypes(node, &graph, false, |_| None).unwrap();
    assert_eq!(
        omitted,
        [DataType::Float32, DataType::Undefined, DataType::Undefined],
        "kernel-sized outputs do not allocate scratch for unrequested slots"
    );
    for missing in [None, Some(DataType::Undefined)] {
        let error = compiled_output_dtypes(node, &graph, true, |_| missing).unwrap_err();
        assert!(
            error.contains("test::TypedOutputs")
                && error.contains("absent output slot 1")
                && error.contains("ORT type information"),
            "{error}"
        );
    }
}

#[test]
fn absent_output_dtype_resolution_uses_slot_facts_without_operator_allowlists() {
    let (mut graph, id) = graph_with_node(
        "Dropout",
        "",
        &[DataType::Float32],
        &[DataType::Float32, DataType::Bool],
    );
    graph.replace_output(id, 1, None);
    let node = graph.node(id);
    let inferred = [Some(DataType::Float32), Some(DataType::Bool)];
    assert_eq!(
        compiled_output_dtypes(node, &graph, true, |slot| {
            resolve_absent_output_dtype(slot, None, Some(&inferred))
        })
        .unwrap(),
        vec![DataType::Float32, DataType::Bool]
    );
    assert_eq!(
        resolve_absent_output_dtype(1, Some(DataType::Float16), Some(&inferred)),
        Some(DataType::Float16)
    );
    assert_eq!(
        resolve_absent_output_dtype(1, Some(DataType::Undefined), Some(&inferred)),
        Some(DataType::Bool)
    );
    assert_eq!(
        resolve_absent_output_dtype(
            1,
            None,
            Some(&[Some(DataType::Float32), Some(DataType::Undefined)])
        ),
        None
    );
    let error = compiled_output_dtypes(node, &graph, true, |slot| {
        resolve_absent_output_dtype(slot, None, None)
    })
    .unwrap_err();
    assert!(
        error.contains("Dropout") && error.contains("absent output slot 1"),
        "{error}"
    );
}

// ─── dtype filter tests ─────────────────────────────────────────────────

#[test]
fn configured_projection_checks_the_owned_weight_and_ordered_signature() {
    use nxrt_ir::{Graph, Node, NodeId, dequantize_packed::Format, gguf_functions, static_shape};
    let body = gguf_functions::packed_mul_mat(Format::Q8_0, 2, 32).unwrap();
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 32]));
    let w = graph.create_named_value("w", DataType::Uint8, static_shape([68]));
    let short = graph.create_named_value("short", DataType::Uint8, static_shape([67]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    let wrong = graph.create_named_value("wrong", DataType::Float16, static_shape([2, 2]));
    let mut call = Node::new(NodeId(0), &body.name, vec![Some(x), Some(w)], vec![y]);
    call.set_domain(&body.domain);
    call.overload.clone_from(&body.overload);
    assert!(super::super::verified_owned_packed_call(&call, &graph, &[w]).is_none());
    call.set_verified_function_specialization(std::num::NonZeroU8::new(
        gguf_functions::verify_tag(&body).unwrap(),
    ));
    assert!(matches!(
        super::super::verified_owned_packed_call(&call, &graph, &[w]),
        Some(Ok(()))
    ));
    assert!(matches!(
        super::super::verified_owned_packed_call(&call, &graph, &[]),
        Some(Err(_))
    ));
    for inputs in [
        vec![Some(w), Some(x)],
        vec![Some(x), Some(short)],
        vec![Some(x), Some(w), Some(x)],
    ] {
        call.set_inputs(inputs);
        assert!(matches!(
            super::super::verified_owned_packed_call(&call, &graph, &[w, short]),
            Some(Err(_))
        ));
    }
    call.set_inputs(vec![Some(x), Some(w)]);
    call.set_outputs(vec![Some(wrong)]);
    assert!(matches!(
        super::super::verified_owned_packed_call(&call, &graph, &[w]),
        Some(Err(_))
    ));
}
