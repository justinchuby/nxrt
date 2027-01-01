use super::*;
use nxrt_ir::{Attribute, NodeId, ValueId};

#[test]
fn constant_admission_checks_payload_and_syntax_revision() {
    let mut node = Node::new(NodeId(0), "Constant", vec![], vec![ValueId(0)]);
    node.attributes
        .insert("value_int".into(), Attribute::Int(2));
    assert_eq!(constant_bytes(&node, 11), None);
    assert_eq!(constant_bytes(&node, 12), Some(8));
    node.attributes.clear();
    node.attributes.insert(
        "value".into(),
        Attribute::Tensor(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![2],
            vec![0; 4],
        )),
    );
    assert_eq!(constant_bytes(&node, 29), None);
}

#[cfg(feature = "bundle-runtime")]
#[test]
fn bundled_backend_selects_only_known_siblings() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = Some(tmp.path());
    let metal = tmp
        .path()
        .join(libloading::library_filename("nxrt_drift_metal"));
    let cl = tmp
        .path()
        .join(libloading::library_filename("nxrt_drift_opencl"));
    assert!(
        bundled_backend(dir, None)
            .unwrap_err()
            .contains(BACKEND_PATH)
    );
    std::fs::write(&metal, []).unwrap();
    assert_eq!(bundled_backend(dir, None).unwrap(), metal);
    assert!(bundled_backend(dir, Some(b"opencl")).is_err());
    assert!(bundled_backend(dir, Some(b"../metal")).is_err());
    std::fs::write(&cl, []).unwrap();
    assert!(bundled_backend(dir, None).unwrap_err().contains("Multiple"));
    assert_eq!(bundled_backend(dir, Some(b"opencl")).unwrap(), cl);
    assert_eq!(bundled_backend(dir, Some(b"metal")).unwrap(), metal);
}

#[test]
fn fixed_channels_specialize_batch_and_spatial_axes_only() {
    use nxrt_ir::{Dim, SymbolId};
    let sym = Dim::Symbolic(SymbolId(0));
    for op in [
        "BatchNormalization",
        "GroupNormalization",
        "InstanceNormalization",
        "ConvTranspose",
    ] {
        let node = Node::new(NodeId(0), op, vec![], vec![]);
        let mut shapes = [vec![sym, Dim::Static(4), sym, Dim::Static(8)]];
        assert_eq!(
            admission_input_shape(&node, 29, &shapes),
            Some(vec![1, 4, 1, 8])
        );
        shapes[0][1] = sym;
        assert_eq!(admission_input_shape(&node, 29, &shapes), None);
    }
}

#[test]
fn symbolic_channel_admission_requires_per_channel_affine() {
    use nxrt_ir::{Dim, SymbolId, ValueId, static_shape};
    let sym = |i| Dim::Symbolic(SymbolId(i));
    let input = vec![sym(0), sym(1), sym(2), sym(3)];
    for op in [
        "GroupNormalization",
        "InstanceNormalization",
        "BatchNormalization",
    ] {
        let mut node = Node::new(
            NodeId(0),
            op,
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        let mut shapes = vec![input.clone(), static_shape([8]), static_shape([8])];
        if op == "GroupNormalization" {
            node.attributes
                .insert("num_groups".into(), Attribute::Int(4));
            assert_eq!(admission_input_shape(&node, 20, &shapes), None);
            let accepts =
                |shape| region::Normalization::new(&node, 29, &[shape, vec![8], vec![8]]).is_some();
            assert!(accepts(vec![2, 8, 5, 32]));
            assert!(!accepts(vec![2, 4, 5, 32]));
        }
        assert_eq!(
            admission_input_shape(&node, 29, &shapes),
            Some(vec![1, 8, 1, 1])
        );
        shapes[1] = vec![sym(1)];
        assert_eq!(admission_input_shape(&node, 29, &shapes), None);
    }
}

#[test]
fn transposed_convolution_admits_symbolic_lengths_with_cropping() {
    use nxrt_ir::{Dim, SymbolId, ValueId, static_shape};
    let mut node = Node::new(
        NodeId(0),
        "ConvTranspose",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.attributes
        .insert("pads".into(), Attribute::Ints(vec![7, 7]));
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![2]));
    let dynamic = Dim::Symbolic(SymbolId(0));
    let shapes = [
        vec![dynamic, Dim::Static(1), dynamic],
        static_shape([1, 1, 8]),
    ];
    let probe = admission_input_shape(&node, 29, &shapes).unwrap();
    let admits = |shape| region::Deconvolution::new(&node, &[shape, vec![1, 1, 8]]).is_some();
    assert!(admits(probe));
    assert!(admits(vec![32, 1, 16]));
    assert!(!admits(vec![32, 1, 1]));
    assert!(!admits(vec![32, 2, 16]));
    node.attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 2, 3, 4]));
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![2, 1]));
    let shape = vec![dynamic, Dim::Static(1), Dim::Static(8), dynamic];
    assert_eq!(
        admission_input_shape(&node, 29, &[shape]),
        Some(vec![1, 1, 8, 7])
    );
}

#[test]
fn symbolic_gemm_uses_the_stored_weight_orientation() {
    use nxrt_ir::{Dim, SymbolId, static_shape};
    let mut n = Node::new(
        NodeId(0),
        "Gemm",
        vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
        vec![ValueId(3)],
    );
    let seq = Dim::Symbolic(SymbolId(0));
    let a = vec![Dim::Static(3), seq, Dim::Static(8)];
    let fits = |node: &Node, v, w: Shape, c: Shape| {
        region::GemmOptions::parse(node, v)
            .unwrap()
            .supports_shapes(&[&a, &w, &c], v)
    };
    assert!(fits(&n, 29, static_shape([8, 16]), static_shape([1, 16])));
    assert!(!fits(&n, 28, static_shape([8, 16]), static_shape([1, 16])));
    assert!(fits(&n, 29, static_shape([8, 16]), static_shape([2, 16])));
    assert!(!fits(&n, 29, static_shape([7, 16]), static_shape([1, 16])));
    n.attributes.insert("transB".into(), Attribute::Int(1));
    assert!(fits(
        &n,
        29,
        static_shape([16, 8]),
        vec![seq, Dim::Static(16)]
    ));
    assert!(!fits(&n, 29, static_shape([8, 16]), static_shape([1, 16])));
    n.attributes.insert("transA".into(), Attribute::Int(1));
    assert!(fits(
        &n,
        29,
        vec![Dim::Static(16), seq],
        static_shape([8, 16])
    ));
    assert!(!fits(&n, 29, static_shape([16, 8]), static_shape([7, 16])));
}

#[test]
fn canonical_cast_round_mode_keeps_half_conversion_available() {
    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
    for version in [25, 28, 29] {
        let mut g = nxrt_ir::Graph::new();
        g.set_opset_import("", version);
        let x = g.create_value(DataType::BFloat16, nxrt_ir::static_shape([7]));
        let y = g.create_value(DataType::Float32, nxrt_ir::static_shape([7]));
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
        node.attributes.insert("to".into(), Attribute::Int(1));
        let id = g.insert_node(node);
        region_defaults().run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(
            g.node(id).attr("round_mode").and_then(Attribute::as_str),
            Some("up")
        );
        assert_eq!(cast_target(g.node(id), version), Some(DataType::Float32));
        assert_eq!(cast_target(g.node(id), 23), None);
        g.node_mut(id)
            .attributes_mut()
            .insert("round_mode".into(), Attribute::String(b"invalid".to_vec()));
        assert_eq!(cast_target(g.node(id), version), None);
    }
}

#[test]
fn region_defaults_resolve_version_without_padding_ports() {
    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
    let mut g = nxrt_ir::Graph::new();
    g.set_opset_import("", 11);
    let x = g.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([2, 2]));
    g.add_input(x);
    let y = g.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([2, 2]));
    g.add_output(y);
    let id = g.insert_node(Node::new(
        NodeId(0),
        "Gemm",
        vec![Some(x), Some(x)],
        vec![y],
    ));
    let mut candidate = g.clone();
    region_defaults()
        .run(&mut candidate, &PassContext::new())
        .unwrap();
    assert_eq!(candidate.opset_import(""), Some(11));
    assert_eq!(candidate.node(id).inputs().len(), 2);
    assert!(matches!(
        candidate.node(id).attr("alpha"),
        Some(Attribute::Float(1.))
    ));
    assert!(g.node(id).attributes.is_empty());
}

#[test]
fn drift_specialized_gguf_gate_rejects_non_fp32_half_matmul_activation_or_output() {
    let make_half = |output_dtype: Option<DataType>| {
        let mut node = Node::new(
            NodeId(0),
            nxrt_ir::packed_matmul::HALF_OP,
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        node.version = Some(1);
        node.attributes
            .insert("shape".into(), Attribute::Ints(vec![16, 16]));
        node.attributes.insert(
            "weight_dtype".into(),
            Attribute::Int(i64::from(DataType::Float16.to_onnx())),
        );
        if let Some(out) = output_dtype {
            node.attributes.insert(
                "output_dtype".into(),
                Attribute::Int(i64::from(out.to_onnx())),
            );
        }
        node
    };

    // FP32 activation + FP32 output (omitted or explicit) -> accepted on Metal only.
    let fp32_default = make_half(None);
    assert!(accepts_specialized_gguf(
        true,
        &fp32_default,
        &[DataType::Float32, DataType::Float16]
    ));
    assert!(!accepts_specialized_gguf(
        false,
        &fp32_default,
        &[DataType::Float32, DataType::Float16]
    ));

    // Non-FP32 activation dtype -> rejected so portable ONNX lowering runs.
    assert!(!accepts_specialized_gguf(
        true,
        &fp32_default,
        &[DataType::Float16, DataType::Float16]
    ));
    assert!(!accepts_specialized_gguf(
        true,
        &fp32_default,
        &[DataType::BFloat16, DataType::Float16]
    ));

    // Non-FP32 output dtype -> rejected even when activation is FP32.
    let fp16_out = make_half(Some(DataType::Float16));
    assert!(!accepts_specialized_gguf(
        true,
        &fp16_out,
        &[DataType::Float32, DataType::Float16]
    ));
    let bf16_out = make_half(Some(DataType::BFloat16));
    assert!(!accepts_specialized_gguf(
        true,
        &bf16_out,
        &[DataType::Float32, DataType::Float16]
    ));
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn mapped_input_rebinds_after_its_file_owner_drops() {
    use nxrt_ir::WeightRef;
    use nxrt_loader::WeightStore;

    let path = PathBuf::from(std::env::var_os(BACKEND_PATH).expect("select the Metal backend"));
    let backend = Arc::new(Backend::load(&path).unwrap());
    assert!(backend.supports_mapped_run());
    let words = 16_384;
    let bytes = words * size_of::<u32>();
    let mut error = [0; 1024];
    let handle = region::builder::copy_words(&backend.builder_api, words as i32).unwrap();
    let graph = DeviceGraph { backend, handle };
    let directory = tempfile::tempdir().unwrap();
    let mut output = vec![0_u32; words];
    let ordinary = vec![0x1234_abcd_u32; words];
    for fill in [7_u8, 129] {
        let file = directory.path().join(format!("weights-{fill}.bin"));
        let offset = 32;
        std::fs::write(&file, vec![fill; 2 * bytes]).unwrap();
        let mut store = WeightStore::new();
        store.map_external(&file).unwrap();
        let weight = WeightRef::External {
            path: file,
            offset,
            length: bytes,
            dtype: DataType::Uint8,
            dims: vec![bytes],
        };
        let (id, _, _) = store.external_mmap_provenance(&weight).unwrap();
        let backing = store.mmap_full_bytes(id).unwrap();
        let mapping = InputMapping {
            input_index: 0,
            base: backing.as_ptr().cast(),
            bytes: backing.len(),
        };
        let input = [backing[offset..offset + bytes].as_ptr().cast()];
        let destination = [output.as_mut_ptr().cast()];
        // SAFETY: the live file map and output cover the complete compiled port.
        let status = unsafe {
            graph
                .handle
                .run_mapped(&input, &destination, &mapping, &mut error)
        };
        assert_eq!(status, 0, "{}", diagnostic("bind mapped input", &error));
        assert!(
            output
                .iter()
                .all(|&word| word == u32::from_ne_bytes([fill; 4]))
        );
        drop(store);

        // SAFETY: these ordinary buffers cover the compiled ports. The
        // previously borrowed file range has already been unmapped.
        let status = unsafe {
            graph
                .handle
                .run(&[ordinary.as_ptr().cast()], &destination, &mut error)
        };
        assert_eq!(status, 0, "{}", diagnostic("rebind ordinary input", &error));
        assert_eq!(output, ordinary);
    }
}

#[test]
fn trilu_admission_checks_dtypes_and_word_capacity() {
    let trilu = Trilu {
        upper: true,
        has_diagonal: true,
    };
    assert!(trilu.accepts_dtypes(&[DataType::Float16, DataType::Int64]));
    assert!(!trilu.accepts_dtypes(&[DataType::Float16, DataType::Float32]));
    assert_eq!(
        trilu.storage_bytes([2, 3, 5], DataType::Int64),
        cfg!(target_endian = "little").then_some(240)
    );
    assert!(trilu.storage_bytes([1, 3, 3], DataType::String).is_none());
    assert!(trilu.storage_bytes([1, 3, 3], DataType::Int4).is_none());
    assert!(
        trilu
            .storage_bytes([1, 3, 3], DataType::Float8E8M0)
            .is_none()
    );
    assert_eq!(trilu.storage_bytes([1, 0, 3], DataType::Float32), Some(0));
    assert_eq!(trilu.geometry(&[vec![0, 5], vec![]]), Some([0, 0, 0]));
    assert!(trilu.geometry(&[vec![0], vec![]]).is_none());
    let mut bytes = [0_u8; 8];
    let pointer = bytes.as_mut_ptr();
    let error = validate_disjoint_buffers("Trilu", pointer, 8, pointer, 8)
        .unwrap_err()
        .to_string();
    assert!(error.contains("Trilu") && error.contains("separate valid buffers"));
    assert!(
        trilu
            .storage_bytes([1, i32::MAX - 3, 1], DataType::Int64)
            .is_none()
    );
}

#[test]
fn numeric_cast_rejects_overlapping_or_overflowing_buffers() {
    let mut bytes = [0_u8; 16];
    let start = bytes.as_mut_ptr();
    assert!(validate_disjoint_buffers("Cast", start, 8, start.wrapping_add(8), 8).is_ok());
    let error = validate_disjoint_buffers("Cast", start, 8, start.wrapping_add(6), 4)
        .unwrap_err()
        .to_string();
    assert!(error.contains("buffers overlap") && error.contains("separate valid buffers"));
    assert!(
        validate_disjoint_buffers("Cast", usize::MAX as *const u8, 2, start, 1)
            .unwrap_err()
            .to_string()
            .contains("overflow")
    );
}

#[test]
fn checked_shape_rejects_broadcast_empty_and_unrepresentable_channels() {
    assert_eq!(drift_shape(&[vec![1, 5], vec![1, 5]]), Some(vec![1, 5]));
    assert_eq!(drift_shape(&[vec![], vec![]]), Some(vec![]));
    assert_eq!(drift_shape(&[vec![2, 5], vec![1, 5]]), None);
    assert_eq!(drift_shape(&[vec![0, 5], vec![0, 5]]), None);
    let oversized = vec![i32::MAX as usize];
    assert_eq!(drift_shape(&[oversized.clone(), oversized]), None);
}

#[test]
fn matmul_admits_matching_batches_or_shared_right_matrices() {
    let shape = matmul_shape(&[vec![2, 5, 3], vec![3, 7]]).unwrap();
    assert_eq!(shape.output, [2, 5, 7]);
    assert_eq!(shape.right_batch, 1);
    let shape = matmul_shape(&[vec![1, 2, 5, 3], vec![1, 2, 3, 7]]).unwrap();
    assert_eq!(shape.output, [1, 2, 5, 7]);
    assert_eq!(shape.right_batch, 2);
    assert!(matmul_shape(&[vec![2, 5, 3], vec![3, 3, 7]]).is_none());
    assert!(matmul_shape(&[vec![2, 5, 3], vec![2, 4, 7]]).is_none());
}

#[test]
fn lowering_requires_the_matching_standard_schema() {
    let mut node = Node::new(
        NodeId(0),
        "Add",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    assert_eq!(opcode(&node, 7).and_then(Lowering::code), Some(0));
    assert!(opcode(&node, 6).is_none());
    node.set_domain("private");
    assert!(opcode(&node, 18).is_none());
    node.set_domain("");
    node.op_type = "Mul".into();
    assert_eq!(opcode(&node, 18).and_then(Lowering::code), Some(1));
    node.attributes
        .insert("legacy_axis".into(), Attribute::Int(0));
    assert!(opcode(&node, 18).is_none());
}
