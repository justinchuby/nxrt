use super::*;

#[cfg(feature = "ops-cnn")]
#[test]
fn conv_claim_and_factory_share_the_registered_rank_boundary() {
    let ep = CpuExecutionProvider::new().unwrap();
    let node = Node::new(NodeId(0), "Conv", vec![], vec![]);
    for rank in [2, 6] {
        let shapes = vec![nxrt_ir::static_shape(vec![2; rank]); 2];
        let claim = ep.supports_op(&node, 29, &shapes, &[DataType::Float32; 2], &[]);
        let reason = claim
            .reason()
            .expect("unsupported ranks must fail during claim");
        assert!(
            reason.contains("matching rank-3 NCL, rank-4 NCHW, or rank-5 NCDHW"),
            "{reason}"
        );
        let concrete = vec![vec![2; rank]; 2];
        let error = ep
            .get_kernel(&node, &concrete, 29)
            .err()
            .expect("factory must reject the same rank")
            .to_string();
        assert!(error.contains(reason), "claim={reason}; factory={error}");
    }
    // The current claim metadata cannot distinguish absent rank from a
    // scalar Shape. Concrete construction still knows and rejects rank 0.
    assert!(ep.get_kernel(&node, &[vec![], vec![]], 29).is_err());
    let mismatched = [
        nxrt_ir::static_shape([1, 2, 9]),
        nxrt_ir::static_shape([4, 2, 3, 3]),
    ];
    assert!(
        !ep.supports_op(&node, 29, &mismatched, &[DataType::Float32; 2], &[])
            .is_supported()
    );
    for shapes in [
        vec![
            nxrt_ir::static_shape([1, 2, 9]),
            nxrt_ir::static_shape([4, 2, 3]),
        ],
        vec![
            nxrt_ir::static_shape([1, 2, 7, 9]),
            nxrt_ir::static_shape([4, 2, 3, 3]),
        ],
        vec![vec![nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0)); 3]; 2],
        vec![vec![]; 2],
        vec![vec![], nxrt_ir::static_shape([4, 2, 3])],
        vec![nxrt_ir::static_shape([1, 2, 9]), vec![]],
        vec![],
    ] {
        assert!(
            ep.supports_op(&node, 29, &shapes, &[DataType::Float32; 2], &[])
                .is_supported(),
            "{shapes:?}"
        );
    }
}

#[test]
fn supports_op_reflects_selected_operator_groups() {
    let ep = CpuExecutionProvider::new().unwrap();
    let mm = Node::new(nxrt_ir::NodeId(0), "MatMul", vec![], vec![]);
    assert!(ep.supports_op(&mm, 29, &[], &[], &[]).is_supported());
    let conv = Node::new(nxrt_ir::NodeId(1), "Conv", vec![], vec![]);
    assert_eq!(
        ep.supports_op(&conv, 29, &[], &[], &[]).is_supported(),
        cfg!(feature = "ops-cnn")
    );
}

#[test]
fn transpose_packed_cpu_claim_respects_onnx_type_versions() {
    let ep = CpuExecutionProvider::new().unwrap();
    let node = Node::new(nxrt_ir::NodeId(0), "Transpose", vec![], vec![]);
    let shapes = [nxrt_ir::static_shape([3, 5])];
    for (dtype, since) in [
        (DataType::Int4, 21),
        (DataType::Uint4, 21),
        (DataType::Float4E2M1, 23),
        (DataType::Float8E8M0, 24),
        (DataType::Int2, 25),
        (DataType::Uint2, 25),
    ] {
        let rejected = ep.supports_op(&node, since - 1, &shapes, &[dtype], &[]);
        let reason = rejected.reason().expect("older opset must be declined");
        assert!(reason.contains("requires opset 29"), "{reason}");
        assert!(
            ep.supports_op(&node, 29, &shapes, &[dtype], &[])
                .is_supported()
        );
    }
}

#[test]
fn standard_domain_aliases_reject_conflicting_direct_revisions() {
    let ep = CpuExecutionProvider::new().unwrap();
    for domain in ["", "ai.onnx"] {
        let mut op = Node::new(nxrt_ir::NodeId(0), "Relu", vec![], vec![]);
        op.set_domain(domain);
        for rev in [1, 28, 30] {
            assert!(!ep.supports_op(&op, rev, &[], &[], &[]).is_supported());
            assert!(ep.get_kernel(&op, &[], rev).is_err());
            op.version = Some(rev as i64);
            assert!(!ep.supports_op(&op, 29, &[], &[], &[]).is_supported());
            assert!(ep.get_kernel(&op, &[], 29).is_err());
            op.version = None;
        }
        assert!(ep.get_kernel(&op, &[], 29).is_ok());
    }
}

#[test]
fn supports_op_is_opset_aware_for_standard_gelu() {
    let ep = CpuExecutionProvider::new().unwrap();
    let gelu = Node::new(nxrt_ir::NodeId(0), "Gelu", vec![], vec![]);

    let rejected = ep.supports_op(&gelu, 19, &[], &[], &[]);
    let reason = rejected.reason().expect("opset 19 must be declined");
    assert!(
        reason.contains("ai.onnx::Gelu requires opset 29"),
        "{reason}"
    );
    assert!(reason.contains("graph preparation"), "{reason}");

    assert!(ep.supports_op(&gelu, 29, &[], &[], &[]).is_supported());
}

#[test]
fn activation_bf16_claims_use_current_revision() {
    let ep = CpuExecutionProvider::new().unwrap();
    for op_type in ["Elu", "HardSigmoid", "Selu", "Softplus", "Softsign"] {
        let node = Node::new(nxrt_ir::NodeId(0), op_type, vec![], vec![]);
        let rejected = ep.supports_op(&node, 21, &[], &[DataType::BFloat16], &[]);
        let reason = rejected.reason().expect("opset 21 BF16 must be declined");
        assert!(reason.contains("requires opset 29"), "{reason}");
        assert!(reason.contains("graph preparation"), "{reason}");
        assert!(
            ep.supports_op(&node, 29, &[], &[DataType::BFloat16], &[])
                .is_supported(),
            "{op_type}"
        );
    }
}

#[test]
fn registered_kernel_limits_cover_both_default_domain_spellings() {
    for domain in ["", "ai.onnx"] {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut node = Node::new(NodeId(0), "STFT", vec![], vec![]);
        node.set_domain(domain);
        let unsupported =
            ep.supports_op(&node, 29, &[], &[DataType::Float64, DataType::Int64], &[]);
        let reason = unsupported
            .reason()
            .expect("STFT f64 is not implemented by the f32 kernel");
        assert!(reason.contains("STFT signal must"), "{domain}: {reason}");
        assert!(
            ep.supports_op(&node, 29, &[], &[DataType::Float32, DataType::Int64], &[])
                .is_supported()
        );
        node.op_type = "TensorScatter".into();
        let unsupported = ep.supports_op(&node, 29, &[], &[DataType::Bool; 2], &[]);
        let reason = unsupported
            .reason()
            .expect("TensorScatter cannot dispatch BOOL arithmetic");
        assert!(
            reason.contains("TensorScatter: cache dtype Bool"),
            "{domain}: {reason}"
        );
        assert!(
            ep.supports_op(&node, 29, &[], &[DataType::Int32; 2], &[])
                .is_supported()
        );
        node.op_type = "Einsum".into();
        node.attributes.insert(
            "equation".into(),
            nxrt_ir::Attribute::String("ij,jk->ik".into()),
        );
        let shapes = [nxrt_ir::static_shape([2, 3]), nxrt_ir::static_shape([3, 4])];
        assert!(
            ep.supports_op(&node, 29, &shapes, &[DataType::BFloat16; 2], &[])
                .is_supported()
        );
        assert!(
            ep.supports_op(&node, 29, &shapes, &[DataType::Float32; 2], &[])
                .is_supported()
        );
    }
}

#[test]
fn ort_plugin_keeps_official_einsum_dtype_boundary() {
    let ep = CpuExecutionProvider::for_ort_plugin().unwrap();
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes.insert(
        "equation".into(),
        nxrt_ir::Attribute::String("ij,jk->ik".into()),
    );
    let shapes = [nxrt_ir::static_shape([2, 3]), nxrt_ir::static_shape([3, 4])];

    let support = ep.supports_op(&node, 27, &shapes, &[DataType::BFloat16; 2], &[]);
    let reason = support
        .reason()
        .expect("ORT plugin must retain the official Einsum-12 dtype boundary");
    assert!(reason.contains("not admitted by Einsum-12"), "{reason}");
}

#[cfg(feature = "ops-cnn")]
#[test]
fn deform_conv_claim_preserves_schema_versions_and_unknown_rank() {
    let ep = CpuExecutionProvider::new().unwrap();
    let mut node = Node::new(
        NodeId(0),
        "DeformConv",
        (0..3).map(|i| Some(nxrt_ir::ValueId(i))).collect(),
        vec![nxrt_ir::ValueId(3)],
    );
    let shapes = [
        nxrt_ir::static_shape([1, 1, 3, 3]),
        nxrt_ir::static_shape([1, 1, 1, 1]),
        nxrt_ir::static_shape([1, 2, 3, 3]),
    ];
    for domain in ["", "ai.onnx"] {
        node.set_domain(domain);
        let old = ep.supports_op(&node, 19, &shapes, &[DataType::BFloat16; 3], &[]);
        let reason = old.reason().expect("BF16 entered DeformConv at opset 22");
        assert!(reason.contains("requires opset 29"), "{reason}");
        assert!(
            ep.supports_op(&node, 29, &shapes, &[DataType::BFloat16; 3], &[])
                .is_supported()
        );
        assert!(
            ep.supports_op(&node, 29, &vec![vec![]; 3], &[DataType::Float32; 3], &[])
                .is_supported()
        );
    }
    let partial = [vec![], nxrt_ir::static_shape([1, 1]), vec![]];
    assert!(
        !ep.supports_op(&node, 29, &partial, &[DataType::Float32; 3], &[])
            .is_supported()
    );
    node.push_input(Some(nxrt_ir::ValueId(4)));
    node.push_input(Some(nxrt_ir::ValueId(5)));
    node.push_input(Some(nxrt_ir::ValueId(6)));
    assert!(
        !ep.supports_op(&node, 29, &[], &[DataType::Float32; 6], &[])
            .is_supported()
    );
}

#[test]
fn stft_claims_only_the_kernel_compute_dtypes() {
    let ep = CpuExecutionProvider::new().unwrap();
    let stft = Node::new(nxrt_ir::NodeId(0), "STFT", vec![], vec![]);
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        assert!(
            ep.supports_op(
                &stft,
                29,
                &[],
                &[dtype, DataType::Int64, DataType::Undefined, DataType::Int64],
                &[],
            )
            .is_supported(),
            "{dtype:?} STFT should be claimed"
        );
    }

    let rejected = ep.supports_op(
        &stft,
        29,
        &[],
        &[
            DataType::Float64,
            DataType::Int64,
            DataType::Undefined,
            DataType::Int64,
        ],
        &[],
    );
    assert!(!rejected.is_supported());
    assert!(
        rejected.reason().unwrap().contains("computes in f32"),
        "{:?}",
        rejected.reason()
    );
}

#[test]
fn qlinear_matmul_claim_gate_checks_quantized_dtypes() {
    let ep = CpuExecutionProvider::new().unwrap();
    let ort = CpuExecutionProvider::for_ort_plugin().unwrap();
    let node = Node::new(nxrt_ir::NodeId(0), "QLinearMatMul", vec![], vec![]);
    let valid = [
        DataType::Uint8,
        DataType::Float32,
        DataType::Uint8,
        DataType::Int8,
        DataType::Float32,
        DataType::Int8,
        DataType::Float32,
        DataType::Uint8,
    ];
    assert!(
        ep.supports_op(&node, 29, &[], &valid, &[]).is_supported(),
        "valid QLinearMatMul types should be claimed"
    );
    assert!(ort.supports_op(&node, 21, &[], &valid, &[]).is_supported());
    let (_, descriptors) = crate::build_cpu_registry_with_descriptors().unwrap();
    let versions: Vec<_> = descriptors
        .iter()
        .filter(|op| op.op_type == "QLinearMatMul" && op.domain.is_empty())
        .map(|op| (op.since_version, op.end_version))
        .collect();
    assert_eq!(versions, [(10, u64::MAX)]);

    for half in [DataType::Float16, DataType::BFloat16] {
        let mut types = valid;
        for index in [1, 4, 6] {
            types[index] = half;
        }
        assert!(!ep.supports_op(&node, 9, &[], &types, &[]).is_supported());
        for opset in [10, 21] {
            assert!(ep.supports_op(&node, 29, &[], &types, &[]).is_supported());
            let legacy = ort.supports_op(&node, opset, &[], &types, &[]);
            let reason = legacy.reason().unwrap();
            assert!(
                reason.contains("half scales are only supported by standalone nxrt"),
                "{reason}"
            );
        }
        types[6] = DataType::Float32;
        let mixed = ep.supports_op(&node, 29, &[], &types, &[]);
        let reason = mixed.reason().unwrap();
        assert!(
            reason.contains("y_scale dtype to match a_scale"),
            "{reason}"
        );
    }

    let mut invalid = valid;
    invalid[0] = DataType::Float32;
    let rejected = ep.supports_op(&node, 29, &[], &invalid, &[]);
    assert!(!rejected.is_supported());
    let reason = rejected.reason().unwrap();
    assert!(reason.contains("A must have Int8 or Uint8"), "{reason}");

    let valid_shapes = [
        static_shape([2, 3, 4]),
        static_shape([2, 3, 1]),
        static_shape([2, 3, 1]),
        static_shape([1, 4, 5]),
        static_shape([1, 1, 5]),
        static_shape([1, 1, 5]),
        static_shape([]),
        static_shape([]),
    ];
    assert!(
        ep.supports_op(&node, 29, &valid_shapes, &valid, &[])
            .is_supported(),
        "valid N-D per-row/per-column quantization should be claimed"
    );
    let valid_2d_shapes = [
        static_shape([3, 4]),
        static_shape([3]),
        static_shape([3]),
        static_shape([4, 5]),
        static_shape([5]),
        static_shape([5]),
        static_shape([1]),
        static_shape([1]),
    ];
    assert!(
        ep.supports_op(&node, 29, &valid_2d_shapes, &valid, &[])
            .is_supported(),
        "valid 2-D per-row/per-column quantization should be claimed"
    );

    let mut mismatched_pair = valid_shapes.clone();
    mismatched_pair[2] = static_shape([]);
    let rejected = ep.supports_op(&node, 29, &mismatched_pair, &valid, &[]);
    assert!(!rejected.is_supported());
    assert!(
        rejected.reason().unwrap().contains("shapes must match"),
        "{:?}",
        rejected.reason()
    );

    let mut invalid_nd_vector = valid_shapes;
    invalid_nd_vector[1] = static_shape([3]);
    invalid_nd_vector[2] = static_shape([3]);
    let rejected = ep.supports_op(&node, 29, &invalid_nd_vector, &valid, &[]);
    assert!(!rejected.is_supported());
    assert!(
        rejected.reason().unwrap().contains("invalid a"),
        "{:?}",
        rejected.reason()
    );
}

#[test]
fn scatter_nd_claim_gate_only_accepts_executable_dtypes() {
    let ep = CpuExecutionProvider::new().unwrap();
    let node = Node::new(nxrt_ir::NodeId(0), "ScatterND", vec![], vec![]);

    for dtype in [
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Float64,
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::Uint8,
        DataType::Uint16,
        DataType::Uint32,
        DataType::Uint64,
    ] {
        assert!(
            ep.supports_op(&node, 29, &[], &[dtype, DataType::Int64, dtype], &[])
                .is_supported(),
            "{dtype:?} should be claimed"
        );
    }

    for dtype in [
        DataType::String,
        DataType::Bool,
        DataType::Complex64,
        DataType::Complex128,
    ] {
        let rejected = ep.supports_op(&node, 29, &[], &[dtype, DataType::Int64, dtype], &[]);
        assert!(!rejected.is_supported(), "{dtype:?} must not be claimed");
        assert!(
            rejected.reason().unwrap().contains("not implemented"),
            "{dtype:?}"
        );
    }
}

#[test]
fn supports_op_rejects_malformed_csa_ratio_specific_arity() {
    let ep = CpuExecutionProvider::new().unwrap();
    let mut ratio4_missing_index = stateful_csa_node(4, 19, 5);
    ratio4_missing_index.set_input(17, None);
    for (node, expected) in [
        (
            ratio4_missing_index,
            "ratio-4 requires all eight positional index inputs (11..=18)",
        ),
        (
            stateful_csa_node(4, 19, 4),
            "ratio-4 requires 5 or 6 outputs, got 4",
        ),
        (
            stateful_csa_node(128, 12, 3),
            "ratio-4-only inputs (11..=18)",
        ),
        (
            stateful_csa_node(128, 11, 4),
            "ratio-128 supports exactly 3 outputs, got 4",
        ),
    ] {
        let rejected = ep.supports_op(&node, 1, &[], &[], &[]);
        assert!(!rejected.is_supported());
        let reason = rejected.reason().expect("CSA claim must be denied");
        assert!(reason.contains(expected), "{reason}");
    }
}

#[test]
fn dsa_index_select_claim_gate_accepts_a_compatible_node() {
    let ep = CpuExecutionProvider::new().unwrap();
    let (node, shapes, dtypes) = dsa_index_select_baseline();
    let claim = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
    assert!(
        claim.is_supported(),
        "a shape/dtype/attribute-compatible DsaIndexSelect node must be claimed; got {:?}",
        claim.reason()
    );
    // Claim/execute mirroring: the factory must accept the same node
    // (`DsaIndexSelectFactory::create` only parses attributes, so an
    // empty shape list is the correct call shape here).
    assert!(
        ep.get_kernel(&node, &[], 1).is_ok(),
        "a node the claim gate accepts must also be instantiable by the factory"
    );
}

#[test]
fn dsa_index_select_claim_gate_rejects_non_f32_attention_bias() {
    // `attention_bias` carries the `-inf`/finfo.min causal-fill sentinel,
    // which is only meaningful at Float32 precision; the kernel and the
    // claim gate both hard-require Float32 for input 3 regardless of the
    // query/key/weights element type.
    let ep = CpuExecutionProvider::new().unwrap();
    let (node, shapes, mut dtypes) = dsa_index_select_baseline();
    dtypes[3] = DataType::Float16;
    let rejected = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
    assert!(!rejected.is_supported());
    let reason = rejected
        .reason()
        .expect("DsaIndexSelect claim must be denied");
    assert!(
        reason.contains("attention_bias") && reason.contains("expected Float32"),
        "{reason}"
    );
    // Mirror: the factory must reject with the same reasoning family, not
    // silently accept a node the claim gate declined.
    let mut execute_dtypes = dtypes.clone();
    execute_dtypes[3] = DataType::Float16;
    assert!(
        nxrt_ep_ops::dsa_index_select::unsupported_reason(&node, &shapes, &execute_dtypes)
            .unwrap()
            .contains("expected Float32")
    );
}

#[test]
fn dsa_index_select_claim_gate_rejects_incompatible_shape() {
    // query/key head_dim mismatch (query D=4, key D=5): a cross-input
    // shape contract violation, not a rank or dtype issue.
    let ep = CpuExecutionProvider::new().unwrap();
    let (node, mut shapes, dtypes) = dsa_index_select_baseline();
    shapes[1] = static_shape([1, 3, 5]);
    let rejected = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
    assert!(!rejected.is_supported());
    let reason = rejected
        .reason()
        .expect("DsaIndexSelect claim must be denied");
    assert!(reason.contains("query/key head_dim"), "{reason}");
}

#[test]
fn dsa_index_select_claim_gate_rejects_bad_bias_head_broadcast() {
    // `attention_bias` dim 1 must be exactly 1 (head-broadcast); a wider
    // dim 1 is a distinct rejection axis from rank or cross-seq mismatches.
    let ep = CpuExecutionProvider::new().unwrap();
    let (node, mut shapes, dtypes) = dsa_index_select_baseline();
    shapes[3] = static_shape([1, 2, 2, 3]);
    let rejected = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
    assert!(!rejected.is_supported());
    let reason = rejected
        .reason()
        .expect("DsaIndexSelect claim must be denied");
    assert!(reason.contains("head-broadcast"), "{reason}");
}

#[test]
fn dsa_index_select_claim_gate_rejects_non_positive_top_k() {
    let ep = CpuExecutionProvider::new().unwrap();
    let (mut node, shapes, dtypes) = dsa_index_select_baseline();
    node.attributes.insert("top_k".into(), Attribute::Int(0));
    let rejected = ep.supports_op(&node, 1, &shapes, &dtypes, &[]);
    assert!(!rejected.is_supported());
    let reason = rejected
        .reason()
        .expect("DsaIndexSelect claim must be denied");
    assert!(
        reason.contains("top_k") && reason.contains("must be > 0"),
        "{reason}"
    );
    // Mirror: the factory (execute-time attribute parse) rejects for the
    // same reason, proving the claim gate did not invent a check the
    // kernel does not also enforce.
    assert!(ep.get_kernel(&node, &[], 1).is_err());
}

#[test]
fn ingress_only_nodes_have_no_cpu_kernel() {
    let ep = CpuExecutionProvider::new().unwrap();
    for op in [
        "RotaryEmbedding",
        "CDist",
        "Inverse",
        "LayerNormalization",
        "FusedGemm",
        "FusedMatMulBias",
        "FusedAttention",
        "Gelu",
        "BiasGelu",
        "FastGelu",
        "QuickGelu",
        "Silu",
    ] {
        let mut node =
            crate::kernels::test_call(nxrt_ir::NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
        node.set_domain("com.microsoft");
        assert!(
            !ep.supports_op(&node, 1, &[], &[], &[]).is_supported(),
            "{op}"
        );
        assert!(ep.get_kernel(&node, &[], 1).is_err(), "{op}");
    }

    // The fused `FusedMatMulBias` (MatMul+Add) now has a CPU-private
    // kernel, so it is supported and instantiable.
    let mut fmb = crate::kernels::test_call(nxrt_ir::NodeId(1), "FusedMatMulBias", 3);
    fmb.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    assert!(ep.supports_op(&fmb, 1, &[], &[], &[]).is_supported());
    assert!(ep.get_kernel(&fmb, &[], 1).is_ok());

    // The fused `FusedGemm` (MatMul+Add+Relu) now has a CPU-private
    // kernel too, so it is supported and instantiable.
    let mut fg = crate::kernels::test_call(nxrt_ir::NodeId(2), "FusedGemm", 3);
    fg.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    assert!(ep.supports_op(&fg, 1, &[], &[], &[]).is_supported());
    assert!(ep.get_kernel(&fg, &[], 1).is_ok());

    // The fused `FusedAttention` (SDPA core) is supported in the CPU domain; its factory needs the synthesized `scale` attribute to
    // instantiate.
    let mut fa = crate::kernels::test_call(nxrt_ir::NodeId(4), "FusedAttention", 3);
    fa.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    assert!(ep.supports_op(&fa, 1, &[], &[], &[]).is_supported());
    fa.attributes
        .insert("scale".to_string(), nxrt_ir::Attribute::Float(0.5));
    assert!(ep.get_kernel(&fa, &[], 1).is_ok());

    // A contrib op with no kernel is still rejected — support is keyed on
    // (op_type, domain).
    let mut unknown = Node::new(nxrt_ir::NodeId(3), "NotARealFusedOp", vec![], vec![]);
    unknown.set_domain("com.microsoft");
    assert!(!ep.supports_op(&unknown, 1, &[], &[], &[]).is_supported());
}

#[test]
fn copy_handles_identical_and_shifted_borrowed_buffer_ranges() {
    let ep = CpuExecutionProvider::new().unwrap();
    for destination in [0usize, 4, 8] {
        let mut backing = (0..24).map(|v| v as u8).collect::<Vec<_>>();
        let mut expected = backing.clone();
        expected.copy_within(4..12, destination);
        let pointer = backing.as_mut_ptr();
        // SAFETY: backing stays live; only the destination handle writes,
        // and no owner access races the synchronous copy. Borrowed handles
        // never free the allocation and raw ranges may overlap.
        let (src, mut dst) = unsafe {
            (
                DeviceBuffer::from_borrowed_parts(pointer.add(4).cast(), ep.device_id(), 8, 1),
                DeviceBuffer::from_borrowed_mut_parts(
                    pointer.add(destination).cast(),
                    ep.device_id(),
                    8,
                    1,
                )
                .unwrap(),
            )
        };
        ep.copy(&src, &mut dst, 8).unwrap();
        ep.deallocate(src).unwrap();
        ep.deallocate(dst).unwrap();
        assert_eq!(backing, expected);
    }
}
