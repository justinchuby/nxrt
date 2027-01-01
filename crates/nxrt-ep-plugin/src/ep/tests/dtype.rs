use super::*;

/// f32 node with matching registry entry is claimed.
#[test]
fn dtype_filter_claims_f32_node() {
    let entries = vec![KernelRegistryEntry {
        op_type: "Add",
        domain: "",
        since_version: 7,
        end_version: 21,
        supported_dtypes: &[DataType::Float32, DataType::Float16],
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    }];
    let (g, nid) = graph_with_node(
        "Add",
        "",
        &[DataType::Float32, DataType::Float32],
        &[DataType::Float32],
    );
    let node = g.nodes().get(nid).unwrap();
    assert!(super::super::node_passes_dtype_filter(node, &g, &entries,));
}

#[test]
fn dtype_filter_keeps_standalone_pad_types_out_of_cpu_ort_claims() {
    let (_, descriptors) = nxrt_ep_cpu::build_cpu_registry_with_descriptors().unwrap();
    let pad = descriptors
        .iter()
        .find(|entry| entry.op_type == "Pad" && entry.domain.is_empty())
        .unwrap();
    let entries = [KernelRegistryEntry {
        op_type: "Pad",
        domain: "",
        since_version: 1,
        end_version: i32::MAX,
        supported_dtypes: pad.supported_dtypes,
        input_dtype_constraints: nxrt_ep_cpu::kernels::input_dtype_constraints_for_op(
            &pad.op_type,
            &pad.domain,
        ),
        output_dtype_constraints: nxrt_ep_cpu::kernels::output_dtype_constraints_for_op(
            &pad.op_type,
            &pad.domain,
        ),
    }];
    for (dtype, accepted) in [
        (DataType::Float32, true),
        (DataType::Float64, true),
        (DataType::Int4, false),
        (DataType::Uint4, false),
        (DataType::Float4E2M1, false),
        (DataType::Float8E8M0, false),
        (DataType::Int2, false),
        (DataType::Uint2, false),
    ] {
        let (g, id) = graph_with_node("Pad", "", &[dtype, DataType::Int64], &[dtype]);
        assert_eq!(
            super::super::node_passes_dtype_filter(g.node(id), &g, &entries),
            accepted,
            "{dtype:?}"
        );
    }
}

#[test]
fn dtype_filter_admits_window_ops_with_int_size_and_numeric_outputs() {
    let (_, descriptors) = nxrt_ep_cpu::build_cpu_registry_with_descriptors().unwrap();
    for op in ["HannWindow", "HammingWindow", "BlackmanWindow"] {
        let entries: Vec<KernelRegistryEntry> = descriptors
            .iter()
            .filter(|d| d.op_type == op && d.domain.is_empty())
            .map(|d| KernelRegistryEntry {
                op_type: op,
                domain: "",
                since_version: i32::try_from(d.since_version).unwrap(),
                end_version: i32::try_from(d.end_version).unwrap_or(i32::MAX),
                supported_dtypes: d.supported_dtypes,
                input_dtype_constraints: nxrt_ep_cpu::kernels::input_dtype_constraints_for_op(
                    op, "",
                ),
                output_dtype_constraints: nxrt_ep_cpu::kernels::output_dtype_constraints_for_op(
                    op, "",
                ),
            })
            .collect();
        assert!(!entries.is_empty(), "missing descriptor for {op}");
        for opset in [17_i64, 29_i64] {
            for size_dt in [DataType::Int32, DataType::Int64] {
                for out_dt in [
                    DataType::Float32,
                    DataType::Float64,
                    DataType::Float16,
                    DataType::BFloat16,
                    DataType::Int32,
                    DataType::Int64,
                    DataType::Uint8,
                ] {
                    let (mut g, id) = graph_with_node(op, "", &[size_dt], &[out_dt]);
                    g.node_mut(id).set_version(Some(opset));
                    assert!(
                        super::super::node_passes_dtype_filter(g.node(id), &g, &entries),
                        "{op}@{opset} size={size_dt:?} out={out_dt:?} must pass plugin dtype filter"
                    );
                }
            }
            // Non-integer size input and non-numeric output must be rejected.
            let (mut g_bad_in, id_bad_in) =
                graph_with_node(op, "", &[DataType::Float32], &[DataType::Float32]);
            g_bad_in.node_mut(id_bad_in).set_version(Some(opset));
            assert!(!super::super::node_passes_dtype_filter(
                g_bad_in.node(id_bad_in),
                &g_bad_in,
                &entries
            ));
            let (mut g_bad_out, id_bad_out) =
                graph_with_node(op, "", &[DataType::Int64], &[DataType::Bool]);
            g_bad_out.node_mut(id_bad_out).set_version(Some(opset));
            assert!(!super::super::node_passes_dtype_filter(
                g_bad_out.node(id_bad_out),
                &g_bad_out,
                &entries
            ));
        }
        for entry in &entries {
            let exported = super::super::ort_type_constraints_for_entry(entry);
            let names: Vec<_> = exported.iter().map(|(name, _)| *name).collect();
            assert_eq!(
                names,
                vec![c"T1", c"T2"],
                "{op} must export ONNX schema constraints T1 (size) and T2 (output)"
            );
            assert!(exported[0].1.contains(&DataType::Int32));
            assert!(exported[0].1.contains(&DataType::Int64));
            assert!(exported[1].1.contains(&DataType::Float32));
            assert!(exported[1].1.contains(&DataType::Float64));
        }
    }
}

/// Node with unsupported dtype (Int64 for Add that only supports f32/f16)
/// is NOT claimed.
#[test]
fn dtype_filter_rejects_unsupported_dtype() {
    let entries = vec![KernelRegistryEntry {
        op_type: "Add",
        domain: "",
        since_version: 7,
        end_version: 21,
        supported_dtypes: &[DataType::Float32, DataType::Float16],
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    }];
    let (g, nid) = graph_with_node(
        "Add",
        "",
        &[DataType::Int64, DataType::Int64],
        &[DataType::Int64],
    );
    let node = g.nodes().get(nid).unwrap();
    assert!(!super::super::node_passes_dtype_filter(node, &g, &entries,));
}

#[test]
fn dtype_filter_selects_versioned_conv_dtype_contract() {
    let entries = vec![
        KernelRegistryEntry {
            op_type: "Conv",
            domain: "",
            since_version: 1,
            end_version: 21,
            supported_dtypes: &[DataType::Float32, DataType::Float16],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        },
        KernelRegistryEntry {
            op_type: "Conv",
            domain: "",
            since_version: 22,
            end_version: i32::MAX,
            supported_dtypes: &[DataType::Float32, DataType::Float16, DataType::BFloat16],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        },
    ];
    for (graph_version, node_version, accepted) in [
        (22, Some(21), false),
        (21, Some(22), true),
        (21, None, false),
        (22, None, true),
    ] {
        let (mut graph, id) = graph_with_node(
            "Conv",
            "",
            &[DataType::BFloat16, DataType::BFloat16],
            &[DataType::BFloat16],
        );
        graph.set_opset_import("", graph_version);
        graph.node_mut(id).set_version(node_version);
        assert_eq!(
            super::super::node_passes_dtype_filter(graph.node(id), &graph, &entries),
            accepted,
            "BF16 Conv graph opset {graph_version}, node version {node_version:?}"
        );
    }
}

#[test]
fn dtype_filter_rejects_ambiguous_versioned_contract_without_node_version() {
    let entries = vec![
        KernelRegistryEntry {
            op_type: "Conv",
            domain: "",
            since_version: 1,
            end_version: 21,
            supported_dtypes: &[DataType::Float32],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        },
        KernelRegistryEntry {
            op_type: "Conv",
            domain: "",
            since_version: 22,
            end_version: i32::MAX,
            supported_dtypes: &[DataType::Float32, DataType::BFloat16],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        },
    ];
    let (graph, id) = graph_with_node(
        "Conv",
        "",
        &[DataType::Float32, DataType::Float32],
        &[DataType::Float32],
    );
    assert!(
        !super::super::node_passes_dtype_filter(graph.node(id), &graph, &entries),
        "multiple versioned contracts require a resolved opset"
    );
}

/// The union of an op's edge dtypes is not its kernel's rule.
///
/// `com.microsoft::MatMulNBits` spec-allows `float16` `zero_points`, and
/// ORT's own kernel builds a session for one, but this EP's kernel accepts
/// only `uint8` there. Membership in the union would claim the node and
/// then fail inside `Compute`, where the only outcome is a run-time error
/// on a model that worked before. The per-slot list must decline it.
#[test]
fn dtype_filter_applies_per_slot_constraints() {
    const FLOATS: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];
    let entries = vec![KernelRegistryEntry {
        op_type: "MatMulNBits",
        domain: "com.microsoft",
        since_version: 1,
        end_version: i32::MAX,
        supported_dtypes: &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Uint8,
            DataType::Int32,
        ],
        input_dtype_constraints: &[
            (0, FLOATS),
            (1, &[DataType::Uint8]),
            (2, FLOATS),
            (3, &[DataType::Uint8]),
        ],
        output_dtype_constraints: &[],
    }];

    // A, B, scales, zero_points — all as the kernel requires.
    let (good, good_id) = graph_with_node(
        "MatMulNBits",
        "com.microsoft",
        &[
            DataType::Float32,
            DataType::Uint8,
            DataType::Float32,
            DataType::Uint8,
        ],
        &[DataType::Float32],
    );
    assert!(super::super::node_passes_dtype_filter(
        good.nodes().get(good_id).unwrap(),
        &good,
        &entries,
    ));

    // float16 zero_points: in the union, wrong for slot 3.
    let (bad, bad_id) = graph_with_node(
        "MatMulNBits",
        "com.microsoft",
        &[
            DataType::Float32,
            DataType::Uint8,
            DataType::Float32,
            DataType::Float16,
        ],
        &[DataType::Float32],
    );
    assert!(
        !super::super::node_passes_dtype_filter(bad.nodes().get(bad_id).unwrap(), &bad, &entries,),
        "a float16 zero_points node must not be claimed: the kernel rejects it"
    );

    // uint8 activation: also in the union, also wrong for slot 0.
    let (swapped, swapped_id) = graph_with_node(
        "MatMulNBits",
        "com.microsoft",
        &[
            DataType::Uint8,
            DataType::Uint8,
            DataType::Float32,
            DataType::Uint8,
        ],
        &[DataType::Float32],
    );
    assert!(
        !super::super::node_passes_dtype_filter(
            swapped.nodes().get(swapped_id).unwrap(),
            &swapped,
            &entries,
        ),
        "a uint8 activation must not be claimed"
    );
}

#[test]
fn dtype_filter_honors_dequantize_packed_output_attribute() {
    use nxrt_ir::{Attribute, dequantize_packed};

    let entries = [KernelRegistryEntry {
        op_type: "DequantizePacked",
        domain: "",
        since_version: 29,
        end_version: i32::MAX,
        supported_dtypes: dequantize_packed::DTYPES,
        input_dtype_constraints: dequantize_packed::INPUT_DTYPES,
        output_dtype_constraints: dequantize_packed::OUTPUT_DTYPES,
    }];
    for (input, output, accepted) in [
        (DataType::Uint8, DataType::Float64, true),
        (DataType::Uint8, DataType::Float32, false),
        (DataType::Uint8, DataType::Uint8, false),
        (DataType::Float32, DataType::Float64, false),
    ] {
        let (mut graph, id) = graph_with_node("DequantizePacked", "", &[input], &[output]);
        let mut node = graph.try_node_mut(id).unwrap();
        node.attributes_mut()
            .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
        node.attributes_mut()
            .insert("shape".into(), Attribute::Ints(vec![32]));
        node.attributes_mut()
            .insert("output_dtype".into(), Attribute::Int(11));
        assert_eq!(
            super::super::node_passes_dtype_filter(graph.node(id), &graph, &entries),
            accepted,
            "{input:?} → {output:?}"
        );
    }
}

#[test]
fn dtype_filter_applies_per_output_slot_constraints() {
    const FLOATS: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];
    let entries = vec![KernelRegistryEntry {
        op_type: "DsaIndexSelect",
        domain: "pkg.nxrt._private",
        since_version: 1,
        end_version: i32::MAX,
        supported_dtypes: &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int64,
        ],
        input_dtype_constraints: &[
            (0, FLOATS),
            (1, FLOATS),
            (2, FLOATS),
            (3, &[DataType::Float32]),
        ],
        output_dtype_constraints: &[(0, &[DataType::Int64])],
    }];

    let (good, good_id) = graph_with_node(
        "DsaIndexSelect",
        "pkg.nxrt._private",
        &[
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
        ],
        &[DataType::Int64],
    );
    assert!(super::super::node_passes_dtype_filter(
        good.nodes().get(good_id).unwrap(),
        &good,
        &entries,
    ));

    let (bad, bad_id) = graph_with_node(
        "DsaIndexSelect",
        "pkg.nxrt._private",
        &[
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
        ],
        &[DataType::Float32],
    );
    assert!(
        !super::super::node_passes_dtype_filter(bad.nodes().get(bad_id).unwrap(), &bad, &entries,),
        "a Float32 selected_indices output must be declined before Compile/Compute"
    );
}

/// Node with Undefined dtype is NOT claimed (fail closed).
#[test]
fn dtype_filter_rejects_undefined_dtype() {
    let entries = vec![KernelRegistryEntry {
        op_type: "Add",
        domain: "",
        since_version: 7,
        end_version: 21,
        supported_dtypes: &[DataType::Float32],
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    }];
    let (g, nid) = graph_with_node("Add", "", &[DataType::Undefined], &[DataType::Float32]);
    let node = g.nodes().get(nid).unwrap();
    assert!(!super::super::node_passes_dtype_filter(node, &g, &entries,));
}

/// Node with no matching registry entry is NOT claimed (fail closed).
#[test]
fn dtype_filter_rejects_unknown_op() {
    let entries = vec![KernelRegistryEntry {
        op_type: "Add",
        domain: "",
        since_version: 7,
        end_version: 21,
        supported_dtypes: &[DataType::Float32],
        input_dtype_constraints: &[],
        output_dtype_constraints: &[],
    }];
    let (g, nid) = graph_with_node("UnknownOp", "", &[DataType::Float32], &[DataType::Float32]);
    let node = g.nodes().get(nid).unwrap();
    assert!(!super::super::node_passes_dtype_filter(node, &g, &entries,));
}

/// Empty registry entries → filter is bypassed (legacy compile-only mode).
#[test]
fn dtype_filter_bypassed_when_no_entries() {
    let (g, nid) = graph_with_node("Add", "", &[DataType::Int64], &[DataType::Int64]);
    let node = g.nodes().get(nid).unwrap();
    assert!(super::super::node_passes_dtype_filter(node, &g, &[],));
}
