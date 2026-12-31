//! Pure-Rust end-to-end integration tests for `onnx-torch-importer`.
//!
//! All `.pt2` fixtures are synthesized in-memory using `zip::ZipWriter` so `cargo test`
//! requires zero Python or PyTorch runtime dependencies.

mod common;

use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use std::num::NonZeroU32;

use common::native_cpu_session;
use nxrt_ir::{Attribute, DataType, Graph, TensorData, WeightRef};
use nxrt_loader::{OnnxLoadLimits, WeightStore, load_model_ir};
use nxrt_metadata::{
    ShapeRecurrence, StateAliasing, StateKind,
    program::{self, Limits},
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_torch_importer::extensions::TorchLowerings;
use onnx_torch_importer::promotion::{
    PromotionKind, PromotionOperand, ScalarCategory, promote_operands,
};
use onnx_torch_importer::{
    DEFAULT_IMPORT_IR_VERSION, DEFAULT_IMPORT_OPSET_VERSION, ImportError, ImportOptions,
    MetadataPolicy, StateHint, UserOutputSlot, import_pt2_bytes, list_pt2_models_bytes,
};
use serde_json::{Value, json};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

/// Helper to build a synthetic `.pt2` ZIP archive in memory.
struct Pt2FixtureBuilder {
    prefix: String,
    byteorder: String,
    archive_version: String,
    entries: Vec<(String, Vec<u8>)>,
}

impl Pt2FixtureBuilder {
    fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_string(),
            byteorder: "little".to_string(),
            archive_version: "0".to_string(),
            entries: Vec::new(),
        }
    }

    fn byteorder(mut self, bo: &str) -> Self {
        self.byteorder = bo.to_string();
        self
    }

    fn add_bytes(&mut self, rel_path: &str, data: Vec<u8>) {
        self.entries
            .push((format!("{}{rel_path}", self.prefix), data));
    }

    fn add_json(&mut self, rel_path: &str, value: &Value) {
        self.add_bytes(rel_path, serde_json::to_vec(value).unwrap());
    }

    fn add_model(
        &mut self,
        model_name: &str,
        ep: &Value,
        weights_cfg: &Value,
        constants_cfg: &Value,
    ) {
        self.add_json(&format!("models/{model_name}.json"), ep);
        self.add_json(
            &format!("data/weights/{model_name}_weights_config.json"),
            weights_cfg,
        );
        self.add_json(
            &format!("data/constants/{model_name}_constants_config.json"),
            constants_cfg,
        );
    }

    fn build(self) -> Vec<u8> {
        self.build_with_compression(zip::CompressionMethod::Deflated)
    }

    fn build_stored(self) -> Vec<u8> {
        self.build_with_compression(zip::CompressionMethod::Stored)
    }

    fn build_with_compression(mut self, method: zip::CompressionMethod) -> Vec<u8> {
        self.add_bytes("archive_format", b"pt2".to_vec());
        self.add_bytes("archive_version", self.archive_version.clone().into_bytes());
        self.add_bytes(".data/version", b"6".to_vec());
        self.add_bytes("byteorder", self.byteorder.clone().into_bytes());

        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default().compression_method(method);
            for (name, bytes) in self.entries {
                zw.start_file(name, opts).unwrap();
                zw.write_all(&bytes).unwrap();
            }
            zw.finish().unwrap();
        }
        buf.into_inner()
    }
}

fn f32_bytes_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bytes_be(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn tensor_meta(dtype: i32, sizes: &[i64], strides: &[i64], storage_offset: i64) -> Value {
    json!({
        "dtype": dtype,
        "sizes": sizes.iter().map(|&s| json!({"as_int": s})).collect::<Vec<_>>(),
        "requires_grad": false,
        "device": {"type": "cpu", "index": null},
        "strides": strides.iter().map(|&s| json!({"as_int": s})).collect::<Vec<_>>(),
        "storage_offset": {"as_int": storage_offset},
        "layout": 7
    })
}

fn contiguous_strides(sizes: &[i64]) -> Vec<i64> {
    let mut s = vec![1i64; sizes.len()];
    let mut acc = 1i64;
    for i in (0..sizes.len()).rev() {
        s[i] = acc;
        acc *= sizes[i];
    }
    s
}

fn dense_meta(dtype: i32, sizes: &[i64]) -> Value {
    tensor_meta(dtype, sizes, &contiguous_strides(sizes), 0)
}

fn wrap_ep(graph: Value, signature: Value, forward_arg_names: Option<Vec<&str>>) -> Value {
    json!({
        "graph_module": {
            "graph": graph,
            "signature": signature,
            "module_call_graph": [
                {
                    "fqn": "",
                    "signature": {
                        "inputs": [],
                        "outputs": [],
                        "in_spec": "",
                        "out_spec": "",
                        "forward_arg_names": forward_arg_names
                    }
                }
            ],
            "metadata": {},
            "treespec_namedtuple_fields": {}
        },
        "opset_version": {"aten": 10},
        "range_constraints": {},
        "schema_version": {"major": 8, "minor": 20},
        "verifiers": [],
        "torch_version": "2.15.0+cpu",
        "guards_code": []
    })
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual={actual:?}, expected={expected:?}"
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= atol,
            "element {i} mismatch: actual={a}, expected={e} (atol={atol})\nfull actual: {actual:?}\nfull expected: {expected:?}"
        );
    }
}

fn custom_gate_pt2(result_shape: &[i64]) -> Vec<u8> {
    let tensors = [
        json!({"as_tensor": {"name": "gate"}}),
        json!({"as_tensor": {"name": "up"}}),
    ];
    let result = json!({"as_tensor": {"name": "out"}});
    let ep = wrap_ep(
        json!({
            "inputs": tensors, "outputs": [result],
            "nodes": [{
                "target": "torch.ops.acme.gated.default", "name": "acme_gate",
                "inputs": [
                    {"name":"gate","arg":tensors[0],"kind":1},
                    {"name":"up","arg":tensors[1],"kind":1}
                ],
                "outputs":[result]
            }],
            "tensor_values":{"gate":dense_meta(7,&[2]),"up":dense_meta(7,&[2]),"out":dense_meta(7,result_shape)}
        }),
        json!({
            "input_specs":[{"user_input":{"arg":tensors[0]}},{"user_input":{"arg":tensors[1]}}],
            "output_specs":[{"user_output":{"arg":result}}]
        }),
        Some(vec!["gate", "up"]),
    );
    let mut archive = Pt2FixtureBuilder::new("");
    archive.add_model("model", &ep, &json!({"config":{}}), &json!({"config":{}}));
    archive.build()
}

#[test]
fn scoped_torch_lowering_reopens_portable_graph_for_native_cpu() {
    let one = NonZeroU32::MIN;
    let mut hooks = TorchLowerings::default();
    hooks
        .register_pure("acme.gated.default", one, |ops, inputs| {
            let gate = ops.silu(inputs[0].value.clone())?;
            Ok(vec![ops.mul(&gate, &inputs[1].value)?])
        })
        .unwrap();
    let options = ImportOptions {
        optimize: false,
        ..Default::default()
    };
    let source = custom_gate_pt2(&[2]);
    assert!(matches!(
        import_pt2_bytes(&source, &options),
        Err(ImportError::UnsupportedOps(_))
    ));
    let program = hooks.import_bytes(&source, &options, one).unwrap();
    for (name, count) in [("Swish", 1), ("Mul", 1)] {
        assert_eq!(
            program
                .graph()
                .nodes()
                .values()
                .filter(|node| node.op_type == name)
                .count(),
            count
        );
    }
    assert!(
        program
            .graph()
            .nodes()
            .values()
            .all(|node| node.is_default_domain())
    );
    assert!(program.inference_metadata().is_none());
    let bytes = nxrt_loader::encode_model(&program.to_onnx_model().unwrap()).unwrap();
    drop((program, hooks, source));
    let mut session = InferenceSession::builder()
        .model_bytes(bytes)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let a = Tensor::from_f32(&[2], &[-1., 2.]).unwrap();
    let b = Tensor::from_f32(&[2], &[3., 4.]).unwrap();
    let out = session.run(&[("gate", &a), ("up", &b)]).unwrap();
    assert_eq!(out[0].dtype, DataType::Float32);
    assert_eq!(out[0].shape, [2]);
    assert_close(
        &out[0].to_vec_f32(),
        &[-3. / (1. + 1_f32.exp()), 8. / (1. + (-2_f32).exp())],
        1e-6,
    );
}

#[test]
fn scoped_torch_lowering_rejects_bad_dispatch_and_contracts() {
    let one = NonZeroU32::MIN;
    let two = NonZeroU32::new(2).unwrap();
    let mut hooks = TorchLowerings::default();
    let target = "acme.gated.default";
    let lower = |_: &mut onnx_torch_importer::extensions::PureTensorOps<'_>,
                 values: &[onnx_torch_importer::extensions::TensorOperand<'_>]| {
        Ok(vec![values[0].value.clone()])
    };
    assert!(
        hooks
            .register_pure("aten.relu.default", one, lower)
            .is_err()
    );
    hooks.register_pure(target, one, lower).unwrap();
    assert!(
        hooks
            .register_pure(target, one, lower)
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    let source = custom_gate_pt2(&[2]);
    let options = ImportOptions::default();
    assert!(
        hooks
            .import_bytes(&source, &options, two)
            .err()
            .unwrap()
            .to_string()
            .contains("revision 2")
    );
    assert!(
        hooks
            .import_bytes(&custom_gate_pt2(&[3]), &options, one)
            .err()
            .unwrap()
            .to_string()
            .contains("expected Float32")
    );

    let mut other = nxrt_mobius::builder::GraphBuilder::new(nxrt_mobius::builder::Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let foreign = other
        .input("foreign", DataType::Float32, nxrt_ir::static_shape([2]))
        .unwrap();
    hooks
        .register_pure(target, two, move |_, _| Ok(vec![foreign.clone()]))
        .unwrap();
    assert!(
        hooks
            .import_bytes(&source, &options, two)
            .err()
            .unwrap()
            .to_string()
            .contains("different graph")
    );
}

#[test]
fn archive_prefix_multi_model_and_selection_errors() {
    // Build a simple identity model shared under two names in a bare-root archive.
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.relu.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "relu"
            }],
            "tensor_values": {
                "x": dense_meta(7, &[2, 2]),
                "y": dense_meta(7, &[2, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["x"]),
    );

    let mut builder = Pt2FixtureBuilder::new(""); // bare root (no `package/` prefix)
    builder.add_model(
        "encoder",
        &ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    builder.add_model(
        "decoder",
        &ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let bytes = builder.build();

    assert_eq!(
        list_pt2_models_bytes(&bytes).unwrap(),
        vec!["decoder".to_string(), "encoder".to_string()]
    );

    // Ambiguous selection when neither model is named "model".
    let err = import_pt2_bytes(&bytes, &ImportOptions::default())
        .err()
        .expect("should reject ambiguous multi-model selection");
    assert!(matches!(err, ImportError::AmbiguousModelSelection { .. }));
    assert!(err.to_string().contains("encoder"));
    assert!(err.to_string().contains("decoder"));

    // Missing model error names available models.
    let err = import_pt2_bytes(
        &bytes,
        &ImportOptions {
            model_name: Some("missing".to_string()),
            ..ImportOptions::default()
        },
    )
    .err()
    .expect("should reject missing model");
    assert!(matches!(err, ImportError::ModelNotFound { .. }));
    assert!(err.to_string().contains("missing"));

    // Explicit model selection uses opset 29 and assigns an IR version only on export.
    let imported = import_pt2_bytes(
        &bytes,
        &ImportOptions {
            model_name: Some("encoder".to_string()),
            ..ImportOptions::default()
        },
    )
    .unwrap();
    assert_eq!(imported.model_name, "encoder");
    assert_eq!(imported.graph().ir_version, None);
    assert_eq!(
        imported.to_onnx_model().unwrap().metadata.ir_version,
        DEFAULT_IMPORT_IR_VERSION
    );
    assert_eq!(
        imported.graph().opset_imports().get(""),
        Some(&DEFAULT_IMPORT_OPSET_VERSION)
    );
}

#[test]
fn dense_linear_opset29_preserves_parameters_and_native_results() {
    // Same asymmetric case as Mobius's stateless_linear fixture.
    let input = Tensor::from_f32(&[2, 3], &[2., -1., 3., -3., 4., 1.]).unwrap();
    let weight = f32_bytes_le(&[1., 2., -1., -2., 1., 3., 0., -3., 2., 4., -1., 1.]);
    let bias = f32_bytes_le(&[0.5, -1.5, 2., -0.25]);
    for (with_bias, expected) in [
        (false, [-3., 4., 9., 12., 4., 13., -10., -15.]),
        (true, [-2.5, 2.5, 11., 11.75, 4.5, 11.5, -8., -15.25]),
    ] {
        let mut builder = Pt2FixtureBuilder::new("package/");
        let mut inputs = vec![json!({"as_tensor": {"name": "x"}})];
        let mut specs = vec![json!({"user_input": {"arg": inputs[0]}})];
        let mut args = vec![json!({"name": "input", "arg": inputs[0], "kind": 1})];
        let mut tensors = json!({"x": dense_meta(7, &[2, 3]), "out": dense_meta(7, &[2, 4])});
        let mut config = json!({});
        let parameters = [("weight", &[4, 3][..], &weight)]
            .into_iter()
            .chain(with_bias.then_some(("bias", &[4][..], &bias)));
        for (name, shape, bytes) in parameters {
            let arg = json!({"as_tensor": {"name": name}});
            inputs.push(arg.clone());
            args.push(json!({"name": name, "arg": arg, "kind": 1}));
            specs.push(json!({"parameter": {"arg": {"name": name}, "parameter_name": name}}));
            let meta = dense_meta(7, shape);
            tensors[name] = meta.clone();
            config[name] = json!({
                "path_name": name, "is_param": true, "use_pickle": false, "tensor_meta": meta,
            });
            builder.add_bytes(&format!("data/weights/{name}"), bytes.clone());
        }
        let ep = wrap_ep(
            json!({
                "inputs": inputs,
                "outputs": [{"as_tensor": {"name": "out"}}],
                "nodes": [{
                    "target": "torch.ops.aten.linear.default", "inputs": args,
                    "outputs": [{"as_tensor": {"name": "out"}}], "metadata": {}, "name": "linear"
                }],
                "tensor_values": tensors,
                "sym_int_values": {},
                "sym_bool_values": {}
            }),
            json!({
                "input_specs": specs,
                "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "out"}}}}]
            }),
            Some(vec!["x"]),
        );
        builder.add_model(
            "model",
            &ep,
            &json!({"config": config}),
            &json!({"config": {}}),
        );
        let pt2 = builder.build();

        for optimize in [false, true] {
            let imported = import_pt2_bytes(
                &pt2,
                &ImportOptions {
                    optimize,
                    ..ImportOptions::default()
                },
            )
            .unwrap();
            assert!(imported.stateful_io.is_empty());
            assert!(imported.inference_metadata().is_none());
            let graph = imported.graph();
            assert_eq!(graph.opset_import(""), Some(29));
            if !optimize {
                assert_eq!(graph.nodes().len(), 1 + usize::from(with_bias));
                assert_eq!(graph.initializers().len(), 1 + usize::from(with_bias));
                let &[x] = graph.inputs() else {
                    panic!("expected only x")
                };
                let &[y] = graph.outputs() else {
                    panic!("expected only out")
                };
                assert_eq!(graph.value(x).name.as_deref(), Some("x"));
                assert_eq!(graph.value(y).name.as_deref(), Some("output_0_out"));
                let last = graph.node(graph.value(y).producer().unwrap());
                let gemm = if with_bias {
                    assert_eq!(last.op_type, "Add");
                    assert!(last.is_default_domain());
                    let &[Some(projected), Some(b)] = last.inputs() else {
                        panic!("expected Add of the projection and bias");
                    };
                    assert_eq!(graph.value(b).name.as_deref(), Some("bias"));
                    let b = graph.initializer(b).unwrap();
                    assert_eq!((b.dtype(), b.dims()), (DataType::Float32, &[4][..]));
                    assert_eq!(imported.weights().bytes(b), Some(bias.as_slice()));
                    graph.node(graph.value(projected).producer().unwrap())
                } else {
                    last
                };
                assert_eq!(graph.effective_opset(gemm), Some(29));
                assert_eq!(nxrt_ir::gemm::projection_trans_b(graph, gemm), Some(true));
                let &[Some(a), Some(w)] = gemm.inputs() else {
                    panic!("expected Gemm with only activation and weight");
                };
                assert_eq!(a, x);
                assert_eq!(graph.value(w).name.as_deref(), Some("weight"));
                let w = graph.initializer(w).unwrap();
                assert_eq!((w.dtype(), w.dims()), (DataType::Float32, &[4, 3][..]));
                assert_eq!(imported.weights().bytes(w), Some(weight.as_slice()));
            }
            let (graph, weights) = imported.into_graph();
            let mut session = InferenceSession::builder()
                .model_graph(graph, weights)
                .device(DevicePreference::Cpu)
                .execution_provider(std::sync::Arc::new({
                    let cpu = nxrt_session::CpuExecutionProvider::initialized_with_resources(
                        Default::default(),
                    )
                    .unwrap();
                    if !optimize {
                        cpu.without_optional_passes()
                    } else {
                        cpu
                    }
                }))
                .build()
                .unwrap();
            let outputs = session.run(&[("x", &input)]).unwrap();
            let [output] = outputs.as_slice() else {
                panic!("expected only out")
            };
            assert_eq!(output.shape, [2, 4]);
            assert_eq!(output.dtype, DataType::Float32);
            assert_eq!(output.to_vec_f32(), expected);
        }
        let always = import_pt2_bytes(
            &pt2,
            &ImportOptions {
                metadata_policy: MetadataPolicy::Always,
                artifact_name: Some("classifier.onnx".into()),
                ..ImportOptions::default()
            },
        )
        .unwrap();
        let metadata = always.inference_metadata().unwrap();
        let doc = metadata.document();
        assert!(doc.state.is_empty());
        assert_eq!(
            doc.components["model"],
            program::Component::Graph {
                graph: "classifier.onnx".into(),
                slots: Default::default()
            }
        );
        assert!(doc.programs["run"].outputs.contains_key("output_0_out"));
        let embedded = always
            .to_onnx_model()
            .unwrap()
            .metadata
            .metadata_props
            .into_iter()
            .find_map(|(name, value)| (name == "nxrt.inference_metadata").then_some(value))
            .unwrap();
        let parsed = program::parse(&embedded, Limits::default()).unwrap();
        assert_eq!(parsed.document(), doc);
        // Both publication paths must retain the checked plan and backing.
        let resolved = always.product().unwrap().metadata().unwrap();
        let plan = std::ptr::from_ref(resolved.program("run").unwrap());
        let owner = always.weights().clone();
        let moved = always.into_product().unwrap();
        assert_eq!(
            plan,
            std::ptr::from_ref(moved.metadata().unwrap().program("run").unwrap())
        );
        assert!(std::sync::Arc::ptr_eq(
            &owner,
            moved.single().unwrap().weights()
        ));
    }
}

fn single_node_fixture(
    target: &str,
    args: &[Value],
    input_meta: &[(&str, Value)],
    output_meta: Value,
) -> Vec<u8> {
    let tensor = |name| json!({"as_tensor":{"name":name}});
    let inputs: Vec<_> = input_meta.iter().map(|(name, _)| tensor(*name)).collect();
    let specs: Vec<_> = inputs
        .iter()
        .map(|arg| json!({"user_input":{"arg":arg}}))
        .collect();
    let mut meta: serde_json::Map<_, _> = input_meta
        .iter()
        .cloned()
        .map(|(name, meta)| (name.to_owned(), meta))
        .collect();
    meta.insert("out".into(), output_meta);
    let ep = wrap_ep(
        json!({
            "inputs": inputs, "outputs": [tensor("out")],
            "nodes": [{
                "target": target, "inputs": args, "outputs": [tensor("out")],
                "metadata": {}, "name": "operation"
            }],
            "tensor_values": meta, "sym_int_values": {}, "sym_bool_values": {},
        }),
        json!({
            "input_specs": specs,
            "output_specs": [{"user_output":{"arg":tensor("out")}}],
        }),
        Some(input_meta.iter().map(|(name, _)| *name).collect()),
    );
    let mut fixture = Pt2FixtureBuilder::new("package/");
    fixture.add_model("model", &ep, &json!({"config":{}}), &json!({"config":{}}));
    fixture.build()
}

fn tensor_arg(name: &str, value: &str) -> Value {
    json!({"name":name,"arg":{"as_tensor":{"name":value}},"kind":1})
}

fn grouped_conv_fixture(strides: &[i64], weight: &[i64], bias: &[i64], groups: i64) -> Vec<u8> {
    single_node_fixture(
        "torch.ops.aten.conv2d.default",
        &[
            tensor_arg("input", "x"),
            tensor_arg("weight", "w"),
            tensor_arg("bias", "b"),
            json!({"name":"stride","arg":{"as_ints":strides},"kind":1}),
            json!({"name":"padding","arg":{"as_ints":[0,1]},"kind":1}),
            json!({"name":"dilation","arg":{"as_ints":[1,2]},"kind":1}),
            json!({"name":"groups","arg":{"as_int":groups},"kind":1}),
        ],
        &[
            ("x", dense_meta(7, &[4, 2, 4])),
            ("w", dense_meta(7, weight)),
            ("b", dense_meta(7, bias)),
        ],
        dense_meta(7, &[4, 1, 2]),
    )
}

#[test]
fn shared_forward_conv_preserves_raw_onnx_and_native_results() {
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits},
        functional::{ConvGeometry, conv},
    };

    let imported = import_pt2_bytes(
        &grouped_conv_fixture(&[1, 2], &[4, 2, 2, 2], &[4], 2),
        &ImportOptions {
            optimize: false,
            ..ImportOptions::default()
        },
    )
    .unwrap();
    let authored = |pads_begin: &[i64], with_bias: bool| {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 4,
            max_inline_bytes: 0,
        });
        let x = graph
            .input("x", DataType::Float32, nxrt_ir::static_shape([1, 4, 2, 4]))
            .unwrap();
        let w = graph
            .input("w", DataType::Float32, nxrt_ir::static_shape([4, 2, 2, 2]))
            .unwrap();
        let bias = with_bias.then(|| {
            graph
                .input("b", DataType::Float32, nxrt_ir::static_shape([4]))
                .unwrap()
        });
        let y = conv(
            &mut graph.ops(),
            &x,
            &w,
            bias.as_ref(),
            ConvGeometry {
                strides: &[1, 2],
                dilations: &[1, 2],
                pads_begin,
                pads_end: &[0, 1],
                groups: 2,
            },
        )
        .unwrap();
        graph.output("out", &y).unwrap();
        graph.finish().unwrap()
    };
    let symmetric = authored(&[0, 1], true);
    let asymmetric = authored(&[0, 0], false);
    for (graph, wrapped, pads, input_count) in [
        (imported.graph(), true, [0, 1, 0, 1], 3),
        (&symmetric, false, [0, 1, 0, 1], 3),
        (&asymmetric, false, [0, 0, 0, 1], 2),
    ] {
        let conv = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Conv")
            .unwrap();
        assert!(conv.is_default_domain());
        assert_eq!(graph.effective_opset(conv), Some(29));
        assert_eq!(conv.inputs().len(), input_count);
        assert!(conv.inputs().iter().all(Option::is_some));
        assert_eq!(conv.attributes.len(), 4);
        assert_eq!(conv.attributes["group"].as_int(), Some(2));
        assert_eq!(conv.attributes["strides"].as_ints(), Some(&[1, 2][..]));
        assert_eq!(conv.attributes["dilations"].as_ints(), Some(&[1, 2][..]));
        assert_eq!(conv.attributes["pads"].as_ints(), Some(pads.as_slice()));
        if wrapped {
            let producer = graph.value(conv.inputs()[0].unwrap()).producer().unwrap();
            assert_eq!(graph.node(producer).op_type, "Unsqueeze");
            let output = graph.outputs()[0];
            let squeeze = graph.node(graph.value(output).producer().unwrap());
            assert_eq!(squeeze.op_type, "Squeeze");
            assert_eq!(squeeze.inputs()[0], conv.outputs()[0]);
        }
    }

    let x: Vec<_> = (1..=32).map(|n| n as f32).collect();
    let unbatched = Tensor::from_f32(&[4, 2, 4], &x).unwrap();
    let batched = Tensor::from_f32(&[1, 4, 2, 4], &x).unwrap();
    let w = Tensor::from_f32(
        &[4, 2, 2, 2],
        &[
            1., 2., 3., 4., 0., 0., 0., 0., 0., 0., 0., 0., -1., 1., 2., -2., 1., 0., 0., 1., 0.,
            1., 1., 0., 0., 1., -1., 0., 1., 0., 0., -1.,
        ],
    )
    .unwrap();
    let b = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    // The top-left output is 2*2 + 4*6 + 1 when left-padded; without
    // left padding or bias it is 1 + 2*3 + 3*5 + 4*7.
    let expected = [29., 61., -20., -4., 51., 103., -16., -12.];
    let torch = native_cpu_session(imported)
        .run(&[("x", &unbatched), ("w", &w), ("b", &b)])
        .unwrap();
    assert_eq!(torch[0].shape, [4, 1, 2]);
    assert_eq!(torch[0].dtype, DataType::Float32);
    assert_eq!(torch[0].to_vec_f32(), expected);
    for (graph, bias, expected) in [
        (symmetric, Some(&b), expected),
        (asymmetric, None, [50., 24., -2., 19., 96., 50., -8., 4.]),
    ] {
        let mut session = InferenceSession::builder()
            .model_graph(graph, std::sync::Arc::new(nxrt_loader::WeightStore::new()))
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let mut inputs = vec![("x", &batched), ("w", &w)];
        inputs.extend(bias.map(|b| ("b", b)));
        let outputs = session.run(&inputs).unwrap();
        assert_eq!(outputs[0].shape, [1, 4, 1, 2]);
        assert_eq!(outputs[0].dtype, DataType::Float32);
        assert_eq!(outputs[0].to_vec_f32(), expected);
    }
}

#[test]
fn shared_forward_conv_rejects_invalid_geometry() {
    let options = ImportOptions {
        optimize: false,
        ..ImportOptions::default()
    };
    for (strides, weight, bias, groups, detail) in [
        (
            &[1, 2, 3][..],
            [4, 2, 2, 2],
            [4],
            2,
            "strides must have 2 entries",
        ),
        (
            &[1, 0][..],
            [4, 2, 2, 2],
            [4],
            2,
            "strides must have 2 entries >= 1",
        ),
        (&[1, 2][..], [4, 2, 2, 2], [4], 0, "groups must be positive"),
        (
            &[1, 2][..],
            [4, 1, 2, 2],
            [4],
            2,
            "incompatible with groups=2",
        ),
        (
            &[1, 2][..],
            [3, 2, 2, 2],
            [3],
            2,
            "incompatible with groups=2",
        ),
        (
            &[1, 2][..],
            [4, 2, 2, 2],
            [3],
            2,
            "bias shape [3] must be [M]",
        ),
    ] {
        let error = import_pt2_bytes(
            &grouped_conv_fixture(strides, &weight, &bias, groups),
            &options,
        )
        .err()
        .expect("reject invalid forward Conv geometry")
        .to_string();
        assert!(
            error.contains("forward Conv") && error.contains(detail),
            "{error}"
        );
    }
}

#[test]
fn shared_forward_conv_defers_unknown_input_and_bias_ranks() {
    let tensor = |name| json!({"as_tensor":{"name":name}});
    let inputs = [tensor("x"), tensor("w"), tensor("b")];
    let specs: Vec<_> = inputs
        .iter()
        .map(|arg| json!({"user_input":{"arg":arg}}))
        .collect();
    let ep = wrap_ep(
        json!({
            "inputs": inputs, "outputs": [tensor("out")],
            "nodes": [
                {"target":"torch.ops.aten.neg.default","name":"neg_x",
                 "inputs":[tensor_arg("self","x")],"outputs":[tensor("neg_x")],"metadata":{}},
                {"target":"torch.ops.aten.neg.default","name":"neg_b",
                 "inputs":[tensor_arg("self","b")],"outputs":[tensor("neg_b")],"metadata":{}},
                {"target":"torch.ops.aten.conv1d.default","name":"conv",
                 "inputs":[tensor_arg("input","neg_x"),tensor_arg("weight","w"),
                           tensor_arg("bias","neg_b")],
                 "outputs":[tensor("out")],"metadata":{}},
            ],
            "tensor_values": {
                "x":dense_meta(7,&[1,1,3]), "w":dense_meta(7,&[1,1,2]),
                "b":dense_meta(5,&[1]), "out":dense_meta(7,&[1,1,2]),
            },
            "sym_int_values": {}, "sym_bool_values": {},
        }),
        json!({"input_specs":specs,"output_specs":[{"user_output":{"arg":tensor("out")}}]}),
        Some(vec!["x", "w", "b"]),
    );
    let mut fixture = Pt2FixtureBuilder::new("package/");
    fixture.add_model("model", &ep, &json!({"config":{}}), &json!({"config":{}}));
    let imported = import_pt2_bytes(
        &fixture.build(),
        &ImportOptions {
            optimize: false,
            ..ImportOptions::default()
        },
    )
    .unwrap();
    // Neither Neg output has FX shape metadata. X is already batched, and the
    // bias still needs its source Cast before inference resolves the ranks.
    let graph = imported.graph();
    let conv = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "Conv")
        .unwrap();
    for (slot, expected_op) in [(0, "Neg"), (2, "Cast")] {
        let producer = graph
            .value(conv.inputs()[slot].unwrap())
            .producer()
            .unwrap();
        assert_eq!(graph.node(producer).op_type, expected_op);
    }
    let x = Tensor::from_f32(&[1, 1, 3], &[1., 2., 3.]).unwrap();
    let w = Tensor::from_f32(&[1, 1, 2], &[2., 3.]).unwrap();
    let b = Tensor::from_i64(&[1], &[4]).unwrap();
    let outputs = native_cpu_session(imported)
        .run(&[("x", &x), ("w", &w), ("b", &b)])
        .unwrap();
    assert_eq!(outputs[0].shape, [1, 1, 2]);
    assert_eq!(outputs[0].to_vec_f32(), [-12., -17.]);
}

#[test]
fn shared_sdpa_preserves_raw_onnx_and_native_rank_geometry() {
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits},
        functional::{SdpaLayout, SdpaOptions, SdpaScale, sdpa},
    };

    let options = ImportOptions {
        optimize: false,
        ..ImportOptions::default()
    };
    for (shapes, output_shape, layout, enable_gqa) in [
        (
            [&[2, 1, 1][..], &[2, 3, 1], &[2, 3, 2]],
            &[2, 1, 2][..],
            SdpaLayout::Packed {
                query_heads: 1,
                kv_heads: 1,
            },
            false,
        ),
        (
            [&[1, 2, 1, 1][..], &[1, 1, 3, 1], &[1, 1, 3, 2]],
            &[1, 2, 1, 2][..],
            SdpaLayout::ExplicitHeads,
            true,
        ),
    ] {
        let names = ["q", "k", "v", "mask"];
        let shapes = [shapes[0], shapes[1], shapes[2], &[1, 3]];
        let meta = |shape: &[usize]| {
            dense_meta(7, &shape.iter().map(|&dim| dim as i64).collect::<Vec<_>>())
        };
        let input_meta: Vec<_> = names.into_iter().zip(shapes.map(meta)).collect();
        let fixture = single_node_fixture(
            "torch.ops.aten.scaled_dot_product_attention.default",
            &[
                tensor_arg("query", "q"),
                tensor_arg("key", "k"),
                tensor_arg("value", "v"),
                tensor_arg("attn_mask", "mask"),
                json!({"name":"scale", "arg":{"as_float":0.25}, "kind":2}),
                json!({"name":"enable_gqa", "arg":{"as_bool":enable_gqa}, "kind":2}),
            ],
            &input_meta,
            meta(output_shape),
        );
        let imported = import_pt2_bytes(&fixture, &options).unwrap();
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 4,
            max_inline_bytes: 0,
        });
        let [q, k, v, mask] = std::array::from_fn(|i| {
            graph
                .input(
                    names[i],
                    DataType::Float32,
                    nxrt_ir::static_shape(shapes[i].iter().copied()),
                )
                .unwrap()
        });
        let out = sdpa(
            &mut graph.ops(),
            &q,
            &k,
            &v,
            SdpaOptions {
                layout,
                mask: Some(&mask),
                scale: Some(SdpaScale::new(0.25).unwrap()),
                right_aligned_causal: None,
            },
        )
        .unwrap();
        graph.output("out", &out).unwrap();
        let graph = graph.finish().unwrap();
        for (g, causal_attr) in [(imported.graph(), Some(0)), (&graph, None)] {
            let node = g
                .nodes()
                .values()
                .find(|n| n.op_type == "Attention")
                .unwrap();
            assert!(node.is_default_domain());
            assert_eq!(g.effective_opset(node), Some(29));
            let inputs: Vec<_> = g.inputs().iter().copied().map(Some).collect();
            assert_eq!(node.inputs(), inputs);
            assert_eq!(node.outputs().len(), 1);
            assert!(node.outputs()[0].is_some());
            assert_eq!(node.attr("scale").and_then(Attribute::as_float), Some(0.25));
            assert_eq!(
                node.attr("is_causal").and_then(Attribute::as_int),
                causal_attr
            );
            let heads = matches!(layout, SdpaLayout::Packed { .. }).then_some(1);
            for name in ["q_num_heads", "kv_num_heads"] {
                assert_eq!(node.attr(name).and_then(Attribute::as_int), heads);
            }
        }

        let mut keys = vec![0.0, 2.0, 4.0];
        let mut values = vec![2.0, 6.0, 100.0, 100.0, 6.0, 2.0];
        if !enable_gqa {
            keys.extend_from_within(..);
            values.extend_from_within(..);
        }
        let input_data = [
            Tensor::from_f32(shapes[0], &[1.0, -1.0]).unwrap(),
            Tensor::from_f32(shapes[1], &keys).unwrap(),
            Tensor::from_f32(shapes[2], &values).unwrap(),
            Tensor::from_f32(shapes[3], &[0.0, f32::NEG_INFINITY, 0.0]).unwrap(),
        ];
        let inputs: Vec<_> = names.into_iter().zip(&input_data).collect();
        let authored = InferenceSession::builder()
            .model_graph(graph, std::sync::Arc::new(WeightStore::new()))
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        for mut session in [authored, native_cpu_session(imported)] {
            let outputs = session.run(&inputs).unwrap();
            let [out] = outputs.as_slice() else {
                panic!("expected exactly one stateless attention output");
            };
            assert_eq!(out.shape, output_shape);
            assert_eq!(out.dtype, DataType::Float32);
            // The unmasked logits are [0, 1] and [0, -1]; V rows are [2, 6] and [6, 2].
            assert_close(
                &out.to_vec_f32(),
                &[4.9242344, 3.0757656, 3.0757656, 4.9242344],
                1e-6,
            );
        }
    }
}

#[test]
fn sdpa_scale_outside_positive_f32_uses_torch_math_fallback() {
    for (scale, operand) in [(1e-46_f64, 1e23_f32), (1e40, 1e-20)] {
        let fixture = single_node_fixture(
            "torch.ops.aten.scaled_dot_product_attention.default",
            &[
                tensor_arg("query", "q"),
                tensor_arg("key", "k"),
                tensor_arg("value", "v"),
                json!({"name":"scale", "arg":{"as_float":scale}, "kind":2}),
            ],
            &[
                ("q", dense_meta(7, &[1, 1, 1])),
                ("k", dense_meta(7, &[1, 2, 1])),
                ("v", dense_meta(7, &[1, 2, 1])),
            ],
            dense_meta(7, &[1, 1, 1]),
        );
        let imported = import_pt2_bytes(
            &fixture,
            &ImportOptions {
                optimize: false,
                ..ImportOptions::default()
            },
        )
        .unwrap();
        assert!(
            !imported
                .graph()
                .nodes()
                .values()
                .any(|n| n.op_type == "Attention"),
            "scale {scale} must not narrow to zero or infinity in Attention"
        );
        let q = Tensor::from_f32(&[1, 1, 1], &[operand]).unwrap();
        let k = Tensor::from_f32(&[1, 2, 1], &[0.0, operand]).unwrap();
        let v = Tensor::from_f32(&[1, 2, 1], &[2.0, 6.0]).unwrap();
        let output = native_cpu_session(imported)
            .run(&[("q", &q), ("k", &k), ("v", &v)])
            .unwrap();
        // The source scale times operand squared is approximately 1.
        assert_close(&output[0].to_vec_f32(), &[4.9242344], 1e-6);
    }
}

#[test]
fn shared_activations_preserve_raw_onnx_and_native_results() {
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits, Module},
        nn::Activation,
    };

    let options = ImportOptions {
        optimize: false,
        ..ImportOptions::default()
    };
    let fixture = |target, approximation: Option<&str>, dtype| {
        let mut args = vec![tensor_arg("self", "x")];
        if let Some(approximation) = approximation {
            args.push(json!({
                "name":"approximate", "arg":{"as_string":approximation}, "kind":2
            }));
        }
        single_node_fixture(
            target,
            &args,
            &[("x", dense_meta(dtype, &[4]))],
            dense_meta(7, &[4]),
        )
    };
    let input = Tensor::from_f32(&[4], &[-2.5, -1.0, 0.5, 2.0]).unwrap();
    for (target, approximation, activation, op_type, expected) in [
        (
            "torch.ops.aten.silu.default",
            None,
            Activation::Silu,
            "Swish",
            [-0.18964545, -0.26894142, 0.31122968, 1.7615942],
        ),
        (
            "torch.ops.aten.gelu.default",
            None,
            Activation::GeluErf,
            "Gelu",
            [-0.01552416, -0.15865526, 0.34573123, 1.9544997],
        ),
        (
            "torch.ops.aten.gelu.default",
            Some("tanh"),
            Activation::GeluTanh,
            "Gelu",
            [-0.01508427, -0.15880801, 0.345714, 1.9545977],
        ),
    ] {
        let imported = import_pt2_bytes(&fixture(target, approximation, 7), &options).unwrap();
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 4,
            max_inline_bytes: 0,
        });
        let x = graph
            .input("x", DataType::Float32, nxrt_ir::static_shape([4]))
            .unwrap();
        let out = activation.forward(&mut graph.ops(), x).unwrap();
        graph.output("out", &out).unwrap();
        let graph = graph.finish().unwrap();
        for g in [imported.graph(), &graph] {
            let node = g
                .nodes()
                .values()
                .find(|node| node.op_type == op_type)
                .unwrap();
            assert!(node.is_default_domain());
            assert_eq!(g.effective_opset(node), Some(29));
            if op_type == "Swish" {
                assert_eq!(node.attributes["alpha"].as_float(), Some(1.0));
            } else {
                assert_eq!(
                    node.attributes["approximate"].as_str(),
                    Some(approximation.unwrap_or("none"))
                );
            }
        }
        let mut authored = InferenceSession::builder()
            .model_graph(graph, std::sync::Arc::new(nxrt_loader::WeightStore::new()))
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let a = authored.run(&[("x", &input)]).unwrap();
        let b = native_cpu_session(imported).run(&[("x", &input)]).unwrap();
        for outputs in [&a, &b] {
            let [value] = outputs.as_slice() else {
                panic!("expected exactly one activation output");
            };
            assert_eq!(value.shape, [4]);
            assert_eq!(value.dtype, DataType::Float32);
            assert_close(&value.to_vec_f32(), &expected, 1e-6);
        }
        assert_eq!(a[0].as_bytes(), b[0].as_bytes());
    }

    let error = import_pt2_bytes(
        &fixture("torch.ops.aten.gelu.default", Some("unsupported"), 7),
        &options,
    )
    .err()
    .expect("reject an unsupported approximation");
    assert!(
        error
            .to_string()
            .contains("GELU approximate=\"unsupported\"")
    );

    let imported =
        import_pt2_bytes(&fixture("torch.ops.aten.silu.default", None, 5), &options).unwrap();
    let input = Tensor::from_i64(&[4], &[-2, -1, 0, 2]).unwrap();
    let outputs = native_cpu_session(imported).run(&[("x", &input)]).unwrap();
    assert_eq!(outputs[0].dtype, DataType::Float32);
    assert_close(
        &outputs[0].to_vec_f32(),
        &[-0.23840584, -0.26894142, 0.0, 1.7615942],
        1e-6,
    );
}

fn f16_input(shape: &[usize], values: &[f32]) -> Tensor {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_ne_bytes())
        .collect();
    Tensor::from_raw(DataType::Float16, shape.to_vec(), &bytes).unwrap()
}

fn rms_norm_fixture(dtype: i32, scale_dtype: Option<i32>, eps: Option<f32>) -> Vec<u8> {
    let mut args = vec![
        tensor_arg("input", "x"),
        json!({"name":"normalized_shape","arg":{"as_ints":[3]},"kind":1}),
    ];
    let mut inputs = vec![("x", dense_meta(dtype, &[2, 3]))];
    if let Some(scale_dtype) = scale_dtype {
        args.push(tensor_arg("weight", "scale"));
        inputs.push(("scale", dense_meta(scale_dtype, &[3])));
    }
    if let Some(eps) = eps {
        args.push(json!({"name":"eps","arg":{"as_float":eps},"kind":1}));
    }
    single_node_fixture(
        "torch.ops.aten.rms_norm.default",
        &args,
        &inputs,
        dense_meta(dtype, &[2, 3]),
    )
}

fn rms_norm_node(graph: &Graph, epsilon: f32) -> &nxrt_ir::Node {
    let node = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "RMSNormalization")
        .unwrap();
    assert!(node.is_default_domain());
    assert_eq!(graph.effective_opset(node), Some(29));
    assert_eq!(node.attr("axis").and_then(Attribute::as_int), Some(-1));
    assert_eq!(
        node.attr("epsilon").and_then(Attribute::as_float),
        Some(epsilon)
    );
    assert!(node.attr("stash_type").is_none());
    assert_eq!(node.outputs().len(), 1);
    node
}

#[test]
fn rms_norm_shared_opset29_and_native_results() {
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits, Module, Parameter},
        component::TensorBinding,
        nn::RmsNorm,
    };

    let eps = 0.125;
    let input = [2., -1., 3., -3., 4., 1.];
    let scale = [0.5, 2., -1.5];
    let expected: Vec<_> = input
        .chunks_exact(3)
        .flat_map(|row| {
            let denom = (row.iter().map(|x| x * x).sum::<f32>() / 3. + eps).sqrt();
            row.iter().zip(scale).map(move |(&x, w)| x / denom * w)
        })
        .collect();
    let x_tensor = Tensor::from_f32(&[2, 3], &input).unwrap();
    let scale_tensor = Tensor::from_f32(&[3], &scale).unwrap();

    let torch = import_pt2_bytes(
        &rms_norm_fixture(7, Some(7), Some(eps)),
        &ImportOptions {
            optimize: false,
            ..Default::default()
        },
    )
    .unwrap();
    let torch_node = rms_norm_node(torch.graph(), eps);
    let &[x_id, scale_id] = torch.graph().inputs() else {
        panic!("expected runtime input and scale")
    };
    assert_eq!(torch_node.inputs(), &[Some(x_id), Some(scale_id)]);
    let torch_out = native_cpu_session(torch)
        .run(&[("x", &x_tensor), ("scale", &scale_tensor)])
        .unwrap();

    let mut mobius = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 64,
    });
    let x = mobius
        .input("x", DataType::Float32, vec![2.into(), 3.into()])
        .unwrap();
    let scale_parameter = Parameter::new(TensorBinding {
        name: "scale".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![3],
        logical_shape: vec![3],
        packed_format: None,
    });
    let y = RmsNorm::new(scale_parameter, eps, DataType::Float32)
        .unwrap()
        .forward(&mut mobius.ops(), x)
        .unwrap();
    mobius.output("y", &y).unwrap();
    let mut mobius = mobius.finish().unwrap();
    let node = rms_norm_node(&mobius, eps);
    let &[Some(x), Some(w)] = node.inputs() else {
        panic!("expected RMSNormalization of input and original scale")
    };
    assert_eq!(mobius.inputs(), &[x]);
    assert_eq!(mobius.value(w).name.as_deref(), Some("scale"));
    assert!(matches!(
        mobius.initializer(w),
        Some(WeightRef::Unresolved { .. })
    ));
    mobius.set_initializer(
        w,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![3], f32_bytes_le(&scale)).into(),
        ),
    );
    let mobius_out = InferenceSession::builder()
        .model_graph(mobius, WeightStore::new().into())
        .device(DevicePreference::Cpu)
        .build()
        .unwrap()
        .run(&[("x", &x_tensor)])
        .unwrap();

    for output in [&torch_out[0], &mobius_out[0]] {
        assert_eq!(
            (output.dtype, output.shape.as_slice()),
            (DataType::Float32, &[2, 3][..])
        );
        assert_close(&output.to_vec_f32(), &expected, 1e-6);
    }
}

#[test]
fn rms_norm_torch_keeps_dynamic_unit_scale_and_mixed_precision() {
    for scale_dtype in [None, Some(7)] {
        let dtype = if scale_dtype.is_some() { 6 } else { 7 };
        let torch = import_pt2_bytes(
            &rms_norm_fixture(dtype, scale_dtype, None),
            &ImportOptions {
                optimize: false,
                ..Default::default()
            },
        )
        .unwrap();
        let node = rms_norm_node(torch.graph(), f32::EPSILON);
        let &[Some(input), Some(scale)] = node.inputs() else {
            panic!("expected input and scale")
        };
        let producer = |id| {
            torch
                .graph()
                .node(torch.graph().value(id).producer().unwrap())
        };
        assert_eq!(torch.graph().value(input).dtype(), DataType::Float32);
        assert_eq!(torch.graph().value(scale).dtype(), DataType::Float32);
        if scale_dtype.is_some() {
            assert_eq!(producer(input).op_type, "Cast");
            let &[_, w] = torch.graph().inputs() else {
                panic!("expected runtime input and scale")
            };
            assert_eq!(scale, w);
            let y = torch.graph().outputs()[0];
            assert_eq!(torch.graph().value(y).dtype(), DataType::Float16);
            assert_eq!(producer(y).op_type, "Cast");
            assert_eq!(producer(y).inputs(), node.outputs());
        } else {
            let ones = producer(scale);
            assert_eq!(ones.op_type, "ConstantOfShape");
            let shape = producer(ones.inputs()[0].unwrap());
            assert_eq!(shape.op_type, "Shape");
            assert_eq!(shape.attr("start").and_then(Attribute::as_int), Some(-1));
        }
    }
}

fn import_native_layer_norm(affine: bool, epsilon: f32) -> onnx_torch_importer::ImportedProgram {
    let tensor = |name| json!({"as_tensor":{"name":name}});
    let (norm_shape, stats_shape, stats_dtype) = if affine {
        (&[3][..], &[2, 1][..], 7)
    } else {
        (&[2, 3][..], &[1, 1][..], 6)
    };
    let mut args = vec![
        tensor_arg("input", "x"),
        json!({"name":"normalized_shape","arg":{"as_ints":norm_shape},"kind":1}),
    ];
    let mut names = vec!["x"];
    let mut meta = json!({
        "x": dense_meta(6, &[2, 3]),
        "y": dense_meta(6, &[2, 3]),
        "mean": dense_meta(stats_dtype, stats_shape),
        "rstd": dense_meta(stats_dtype, stats_shape),
    });
    if affine {
        names.extend(["scale", "bias"]);
        args.extend([tensor_arg("weight", "scale"), tensor_arg("bias", "bias")]);
        meta["scale"] = dense_meta(7, &[3]);
        meta["bias"] = dense_meta(7, &[3]);
    }
    args.push(json!({"name":"eps","arg":{"as_float":epsilon},"kind":1}));
    let inputs: Vec<_> = names.iter().copied().map(tensor).collect();
    let outputs = [tensor("y"), tensor("mean"), tensor("rstd")];
    let ep = wrap_ep(
        json!({
            "inputs": inputs, "outputs": outputs,
            "nodes": [{
                "target": "torch.ops.aten.native_layer_norm.default",
                "inputs": args, "outputs": outputs, "metadata": {}, "name": "norm"
            }],
            "tensor_values": meta, "sym_int_values": {}, "sym_bool_values": {},
        }),
        json!({
            "input_specs": inputs.iter().map(|arg| json!({"user_input":{"arg":arg}})).collect::<Vec<_>>(),
            "output_specs": outputs.iter().map(|arg| json!({"user_output":{"arg":arg}})).collect::<Vec<_>>(),
        }),
        Some(names),
    );
    let mut fixture = Pt2FixtureBuilder::new("package/");
    fixture.add_model("model", &ep, &json!({"config":{}}), &json!({"config":{}}));
    import_pt2_bytes(
        &fixture.build(),
        &ImportOptions {
            optimize: false,
            fuse_standard_ops: false,
            ..Default::default()
        },
    )
    .unwrap()
}

fn layer_norm_node(graph: &Graph, axis: i64, epsilon: f32) -> &nxrt_ir::Node {
    let node = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "LayerNormalization")
        .unwrap();
    assert!(node.is_default_domain());
    assert_eq!(graph.effective_opset(node), Some(29));
    assert_eq!(node.attr("axis").and_then(Attribute::as_int), Some(axis));
    assert_eq!(
        node.attr("epsilon").and_then(Attribute::as_float),
        Some(epsilon)
    );
    assert!(node.attr("stash_type").is_none());
    node
}

#[test]
fn layer_norm_shared_opset29_and_native_results() {
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits, Module, Parameter},
        component::TensorBinding,
        nn::LayerNorm,
    };

    let epsilon = 0.25;
    let input = [1., 3., 5., 4., 4., 4.];
    let scale = [-1.5, 2., 0.5];
    let bias = [0.25, -0.5, 1.25];
    let rstd = (8.0_f32 / 3. + epsilon).sqrt().recip();
    let expected = [3. * rstd + 0.25, -0.5, rstd + 1.25, 0.25, -0.5, 1.25];

    let torch = import_native_layer_norm(true, epsilon);
    let graph = torch.graph();
    let node = layer_norm_node(graph, -1, epsilon);
    let &[x, w, b] = graph.inputs() else {
        panic!("expected Torch inputs x, scale, and bias")
    };
    let &[Some(x_run), Some(scale_id), Some(bias_id)] = node.inputs() else {
        panic!("expected LayerNormalization inputs X, Scale, and B")
    };
    assert_eq!((scale_id, bias_id), (w, b));
    let producer = |id| graph.node(graph.value(id).producer().unwrap());
    assert_eq!(producer(x_run).op_type, "Cast");
    assert_eq!(producer(x_run).inputs(), &[Some(x)]);
    let &[Some(y_run), Some(mean), Some(inv_std)] = node.outputs() else {
        panic!("expected all three standard normalization outputs")
    };
    for id in [x_run, y_run, mean, inv_std] {
        assert_eq!(graph.value(id).dtype(), DataType::Float32);
    }
    let y = graph.outputs()[0];
    assert_eq!(graph.outputs(), &[y, mean, inv_std]);
    assert_eq!(producer(y).op_type, "Cast");
    assert_eq!(producer(y).inputs(), &[Some(y_run)]);

    let w_tensor = Tensor::from_f32(&[3], &scale).unwrap();
    let b_tensor = Tensor::from_f32(&[3], &bias).unwrap();
    let torch_out = native_cpu_session(torch)
        .run(&[
            ("x", &f16_input(&[2, 3], &input)),
            ("scale", &w_tensor),
            ("bias", &b_tensor),
        ])
        .unwrap();
    assert_eq!(torch_out.len(), 3);
    assert_eq!(torch_out[0].dtype, DataType::Float16);
    assert_eq!(torch_out[0].shape, [2, 3]);
    assert_eq!(
        torch_out[0].as_bytes(),
        f16_input(&[2, 3], &expected).as_bytes()
    );
    assert_eq!(torch_out[1].shape, [2, 1]);
    assert_eq!(torch_out[2].shape, [2, 1]);
    assert_close(&torch_out[1].to_vec_f32(), &[3., 4.], 1e-6);
    assert_close(&torch_out[2].to_vec_f32(), &[rstd, 2.], 1e-6);

    let mut mobius = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 64,
    });
    let x = mobius
        .input("x", DataType::Float32, vec![2.into(), 3.into()])
        .unwrap();
    let parameter = |name: &str| {
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: DataType::Float32,
            storage_shape: vec![3],
            logical_shape: vec![3],
            packed_format: None,
        })
    };
    let y = LayerNorm::new(
        parameter("scale"),
        Some(parameter("bias")),
        epsilon,
        DataType::Float32,
    )
    .unwrap()
    .forward(&mut mobius.ops(), x)
    .unwrap();
    mobius.output("y", &y).unwrap();
    let mut mobius = mobius.finish().unwrap();
    let node = layer_norm_node(&mobius, -1, epsilon);
    assert_eq!(node.outputs().len(), 1);
    let &[Some(x), Some(w), Some(b)] = node.inputs() else {
        panic!("expected Mobius LayerNormalization with original affine parameters")
    };
    assert_eq!(mobius.inputs(), &[x]);
    for (id, name, values) in [(w, "scale", scale), (b, "bias", bias)] {
        assert_eq!(mobius.value(id).name.as_deref(), Some(name));
        assert!(matches!(
            mobius.initializer(id),
            Some(WeightRef::Unresolved { .. })
        ));
        mobius.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![3], f32_bytes_le(&values)).into(),
            ),
        );
    }
    let mobius_out = InferenceSession::builder()
        .model_graph(mobius, WeightStore::new().into())
        .device(DevicePreference::Cpu)
        .build()
        .unwrap()
        .run(&[("x", &Tensor::from_f32(&[2, 3], &input).unwrap())])
        .unwrap();
    assert_eq!(mobius_out[0].shape, [2, 3]);
    let mobius_y = mobius_out[0].to_vec_f32();
    assert_close(&mobius_y, &expected, 1e-6);
    assert_eq!(
        torch_out[0].as_bytes(),
        f16_input(&[2, 3], &mobius_y).as_bytes()
    );
}

#[test]
fn layer_norm_torch_keeps_shape_derived_scale_and_fx_stat_casts() {
    let torch = import_native_layer_norm(false, 0.25);
    let graph = torch.graph();
    let node = layer_norm_node(graph, -2, 0.25);
    let &[Some(x), Some(unit)] = node.inputs() else {
        panic!("expected unit scale with no bias input")
    };
    assert_eq!(graph.inputs(), &[x]);
    let producer = |id| graph.node(graph.value(id).producer().unwrap());
    let ones = producer(unit);
    assert_eq!(ones.op_type, "ConstantOfShape");
    let shape = producer(ones.inputs()[0].unwrap());
    assert_eq!(shape.op_type, "Shape");
    assert_eq!(shape.inputs(), &[Some(x)]);
    assert_eq!(shape.attr("start").and_then(Attribute::as_int), Some(-2));
    let &[Some(y), Some(mean), Some(rstd)] = node.outputs() else {
        panic!("expected all three standard normalization outputs")
    };
    assert_eq!(graph.outputs()[0], y);
    assert_eq!(graph.outputs().len(), 3);
    for (&out, saved) in graph.outputs()[1..].iter().zip([mean, rstd]) {
        assert_eq!(graph.value(saved).dtype(), DataType::Float32);
        assert_eq!(graph.value(out).dtype(), DataType::Float16);
        assert_eq!(producer(out).op_type, "Cast");
        assert_eq!(producer(out).inputs(), &[Some(saved)]);
    }
}

#[test]
fn rms_norm_shared_geometry_rejects_nonbroadcastable_scale() {
    let pt2 = single_node_fixture(
        "torch.ops.aten.rms_norm.default",
        &[
            tensor_arg("input", "x"),
            json!({"name":"normalized_shape","arg":{"as_ints":[3]},"kind":1}),
            tensor_arg("weight", "scale"),
        ],
        &[
            ("x", dense_meta(7, &[2, 3])),
            ("scale", dense_meta(7, &[2])),
        ],
        dense_meta(7, &[2, 3]),
    );
    let error = import_pt2_bytes(&pt2, &ImportOptions::default())
        .err()
        .expect("scale would not broadcast into the activation");
    let message = error.to_string();
    assert!(
        message.contains("scale shape [2] cannot broadcast into input shape [2, 3]"),
        "{message}"
    );
}

#[test]
fn rms_norm_torch_double_stays_outside_the_float_stash() {
    let torch = import_pt2_bytes(
        &rms_norm_fixture(8, None, None),
        &ImportOptions {
            optimize: false,
            fuse_standard_ops: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !torch
            .graph()
            .nodes()
            .values()
            .any(|node| node.op_type == "RMSNormalization")
    );
    assert!(
        torch
            .graph()
            .nodes()
            .values()
            .any(|node| node.op_type == "ReduceMean")
    );
    // The large row would overflow a Float32 stash; the small row is sensitive
    // to the Float64 default epsilon.
    let x = [3e19_f64, -4e19, 2e19, 1e-8, -2e-8, 3e-8];
    let bytes: Vec<_> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let input = Tensor::from_raw(DataType::Float64, vec![2, 3], &bytes).unwrap();
    let (graph, weights) = torch.into_graph();
    let mut session = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let outputs = session.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs[0].dtype, DataType::Float64);
    let expected = x.chunks_exact(3).flat_map(|row| {
        let denom = (row.iter().map(|x| x * x).sum::<f64>() / 3. + f64::EPSILON).sqrt();
        row.iter().map(move |&x| x / denom)
    });
    assert_eq!(outputs[0].as_bytes().len(), 8 * x.len());
    for (bytes, expected) in outputs[0]
        .as_bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .zip(expected)
    {
        let actual = f64::from_le_bytes(*bytes);
        assert!((actual - expected).abs() <= 1e-14, "{actual} != {expected}");
    }
}

#[test]
fn dense_linear_symbolic_runtime_weights_widen_before_projection_and_bias_add() {
    let symbolic = |meta: &mut Value, axis, name| {
        meta["sizes"][axis] = json!({"as_expr":{"expr_str":format!("Symbol('{name}')")}});
    };
    let mut x = dense_meta(7, &[1, 1, 3]);
    let mut w = dense_meta(6, &[2, 3]);
    let mut b = dense_meta(6, &[2]);
    let mut out = dense_meta(7, &[1, 1, 2]);
    symbolic(&mut x, 1usize, "sequence");
    symbolic(&mut x, 2usize, "features");
    symbolic(&mut w, 0usize, "outputs");
    symbolic(&mut w, 1usize, "features");
    symbolic(&mut b, 0usize, "outputs");
    symbolic(&mut out, 1usize, "sequence");
    symbolic(&mut out, 2usize, "outputs");
    let pt2 = single_node_fixture(
        "torch.ops.aten.linear.default",
        &[
            tensor_arg("input", "x"),
            tensor_arg("weight", "w"),
            tensor_arg("bias", "b"),
        ],
        &[("x", x), ("w", w), ("b", b)],
        out,
    );
    let imported = import_pt2_bytes(
        &pt2,
        &ImportOptions {
            optimize: false,
            ..Default::default()
        },
    )
    .unwrap();
    let graph = imported.graph();
    let &[xid, wid, bid] = graph.inputs() else {
        panic!("expected runtime x, w and b")
    };
    let y = graph.value(graph.outputs()[0]);
    assert_eq!(
        y.shape(),
        [
            graph.value(xid).shape()[0],
            graph.value(xid).shape()[1],
            graph.value(wid).shape()[0],
        ]
    );
    assert!(graph.initializers().is_empty());
    assert_eq!(graph.nodes().len(), 4);
    let add = graph.node(y.producer().unwrap());
    assert_eq!(add.op_type, "Add");
    let &[Some(projected), Some(bias)] = add.inputs() else {
        panic!("expected separate Add")
    };
    let gemm = graph.node(graph.value(projected).producer().unwrap());
    assert_eq!(nxrt_ir::gemm::projection_trans_b(graph, gemm), Some(true));
    let &[Some(input), Some(weight)] = gemm.inputs() else {
        panic!("expected bias-free Gemm")
    };
    assert_eq!(input, xid);
    for (cast, original) in [(weight, wid), (bias, bid)] {
        let value = graph.value(cast);
        assert_eq!(value.dtype(), DataType::Float32);
        let cast = graph.node(value.producer().unwrap());
        assert_eq!(cast.op_type, "Cast");
        assert_eq!(cast.inputs(), [Some(original)]);
        assert_eq!(graph.value(original).dtype(), DataType::Float16);
    }

    let mut session = native_cpu_session(imported);
    let x = Tensor::from_f32(&[1, 2, 3], &[1., 2., 3., -1., -2., -3.]).unwrap();
    let w = f16_input(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = f16_input(&[2], &[0.5, -1.5]);
    let result = session.run(&[("x", &x), ("w", &w), ("b", &b)]).unwrap();
    assert_eq!(result[0].shape, [1, 2, 2]);
    assert_eq!(result[0].to_vec_f32(), [14.5, 30.5, -13.5, -33.5]);
}

#[test]
fn dense_linear_keeps_half_precision_rounding_before_bias() {
    let pt2 = single_node_fixture(
        "torch.ops.aten.linear.default",
        &[
            tensor_arg("input", "x"),
            tensor_arg("weight", "w"),
            tensor_arg("bias", "b"),
        ],
        &[
            ("x", dense_meta(6, &[1, 2])),
            ("w", dense_meta(6, &[1, 2])),
            ("b", dense_meta(6, &[])),
        ],
        dense_meta(6, &[1, 1]),
    );
    let x = f16_input(&[1, 2], &[1., 1.]);
    let w = f16_input(&[1, 2], &[1., 1. / 2048.]);
    let b = f16_input(&[], &[-1.]);
    for optimize in [false, true] {
        let imported = import_pt2_bytes(
            &pt2,
            &ImportOptions {
                optimize,
                ..Default::default()
            },
        )
        .unwrap();
        let (graph, weights) = imported.into_graph();
        let mut session = InferenceSession::builder()
            .model_graph(graph, weights)
            .device(DevicePreference::Cpu)
            .execution_provider(std::sync::Arc::new({
                let cpu = nxrt_session::CpuExecutionProvider::initialized_with_resources(
                    Default::default(),
                )
                .unwrap();
                if !optimize {
                    cpu.without_optional_passes()
                } else {
                    cpu
                }
            }))
            .build()
            .unwrap();
        let result = session.run(&[("x", &x), ("w", &w), ("b", &b)]).unwrap();
        // Gemm rounds the tie to 1 before Add subtracts 1. An epilogue
        // that instead added bias to the wide accumulation would return 2^-11.
        assert_eq!(result[0].dtype, DataType::Float16);
        assert_eq!(result[0].as_bytes(), [0, 0]);
    }
}

#[test]
fn dense_linear_refuses_non_equivalent_source_operands() {
    for (x, w, b, message) in [
        (
            dense_meta(7, &[3]),
            dense_meta(7, &[3]),
            None,
            "weight has rank 1",
        ),
        (
            dense_meta(7, &[3]),
            dense_meta(7, &[1, 2, 3]),
            None,
            "weight has rank 3",
        ),
        (
            dense_meta(10, &[3]),
            dense_meta(10, &[2, 3]),
            None,
            "complex Linear",
        ),
        (
            dense_meta(6, &[3]),
            dense_meta(7, &[2, 3]),
            None,
            "implicit lossy cast",
        ),
        (
            dense_meta(7, &[3]),
            dense_meta(7, &[1, 3]),
            Some(dense_meta(7, &[2])),
            "without expanding",
        ),
    ] {
        let mut args = vec![tensor_arg("input", "x"), tensor_arg("weight", "w")];
        let mut meta = vec![("x", x), ("w", w)];
        if let Some(b) = b {
            args.push(tensor_arg("bias", "b"));
            meta.push(("b", b));
        }
        let pt2 = single_node_fixture(
            "torch.ops.aten.linear.default",
            &args,
            &meta,
            dense_meta(7, &[2]),
        );
        let error = import_pt2_bytes(&pt2, &ImportOptions::default())
            .err()
            .expect("non-equivalent operand must fail");
        let error = error.to_string();
        assert!(
            error.contains("aten.linear.default") && error.contains(message),
            "{error}"
        );
    }
}

#[test]
fn dense_linear_does_not_absorb_scaled_addmm() {
    let pt2 = single_node_fixture(
        "torch.ops.aten.addmm.default",
        &[
            tensor_arg("input", "b"),
            tensor_arg("mat1", "x"),
            tensor_arg("mat2", "w"),
            json!({"name":"beta","arg":{"as_float":0.5},"kind":1}),
            json!({"name":"alpha","arg":{"as_float":2.0},"kind":1}),
        ],
        &[
            ("x", dense_meta(7, &[1, 3])),
            ("w", dense_meta(7, &[3, 2])),
            ("b", dense_meta(7, &[2])),
        ],
        dense_meta(7, &[1, 2]),
    );
    let imported = import_pt2_bytes(
        &pt2,
        &ImportOptions {
            optimize: false,
            ..Default::default()
        },
    )
    .unwrap();
    let graph = imported.graph();
    let node = graph.node(graph.value(graph.outputs()[0]).producer().unwrap());
    assert_eq!(node.op_type, "Gemm");
    assert_eq!(node.inputs().len(), 3);
    assert_eq!(node.attr("alpha").unwrap().as_float(), Some(2.0));
    assert_eq!(node.attr("beta").unwrap().as_float(), Some(0.5));
}

#[test]
fn big_endian_strided_and_offset_weights_execute_accurately() {
    // Raw storage has 2 padding f32s (storage_offset = 2), followed by column-major 2x3 matrix
    // with logical values:
    //   row 0: [1.0, 2.0, 3.0]
    //   row 1: [4.0, 5.0, 6.0]
    // Stored in big-endian with strides [1, 2]:
    //   storage[2 + r*1 + c*2] => indices [2..8] = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    let raw_be = f32_bytes_be(&[99.0, -99.0, 1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let w_meta = tensor_meta(7, &[2, 3], &[1, 2], 2);

    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_w"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [{"as_tensor": {"name": "out"}}],
            "nodes": [{
                "target": "torch.ops.aten.linear.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                    {"name": "weight", "arg": {"as_tensor": {"name": "p_w"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "out"}}],
                "metadata": {},
                "name": "lin"
            }],
            "tensor_values": {
                "p_w": w_meta,
                "x": dense_meta(7, &[1, 3]),
                "out": dense_meta(7, &[1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_w"}, "parameter_name": "w"}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "out"}}}}
            ]
        }),
        Some(vec!["x"]),
    );

    let weights_cfg = json!({
        "config": {
            "w": {
                "path_name": "weight_0",
                "is_param": true,
                "use_pickle": false,
                "tensor_meta": w_meta
            }
        }
    });

    let mut b = Pt2FixtureBuilder::new("package/").byteorder("big");
    b.add_bytes("data/weights/weight_0", raw_be);
    b.add_model("model", &ep, &weights_cfg, &json!({"config": {}}));
    let bytes = b.build();

    let imported = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    let mut session = native_cpu_session(imported);

    // x = [10, 100, 1000]
    // y = x @ w^T = [1*10 + 2*100 + 3*1000, 4*10 + 5*100 + 6*1000] = [3210, 6540]
    let x = Tensor::from_f32(&[1, 3], &[10.0, 100.0, 1000.0]).unwrap();
    let outs = session.run(&[("x", &x)]).unwrap();
    assert_close(&outs[0].to_vec_f32(), &[3210.0, 6540.0], 1e-4);
}

#[test]
fn rejects_pickled_and_custom_object_payloads_with_actionable_errors() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "p_w"}}, {"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.add.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                    {"name": "other", "arg": {"as_tensor": {"name": "p_w"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "add"
            }],
            "tensor_values": {
                "p_w": dense_meta(7, &[2]),
                "x": dense_meta(7, &[2]),
                "y": dense_meta(7, &[2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_w"}, "parameter_name": "quant.weight"}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["x"]),
    );

    let weights_cfg = json!({
        "config": {
            "quant.weight": {
                "path_name": "weight_0",
                "is_param": true,
                "use_pickle": true,
                "tensor_meta": dense_meta(7, &[2])
            }
        }
    });

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_bytes("data/weights/weight_0", b"fake pickle bytes".to_vec());
    b.add_model("model", &ep, &weights_cfg, &json!({"config": {}}));
    let bytes = b.build();

    let err = import_pt2_bytes(&bytes, &ImportOptions::default())
        .err()
        .expect("pickled payload must be rejected");
    let msg = err.to_string();
    assert!(matches!(err, ImportError::UnsupportedPayload { .. }));
    assert!(msg.contains("quant.weight"), "error should name FQN: {msg}");
    assert!(
        msg.contains("pickle"),
        "error should explain pickle refusal: {msg}"
    );
}

#[test]
fn aggregates_all_unsupported_ops_across_graph() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "z"}}],
            "nodes": [
                {
                    "target": "torch.ops.custom_ext.frobnicate.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "metadata": {},
                    "name": "frob_node"
                },
                {
                    "target": "torch.ops.custom_ext.quuxify.default",
                    "inputs": [{"name": "A", "arg": {"as_tensor": {"name": "y"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "z"}}],
                    "metadata": {},
                    "name": "quux_node"
                }
            ],
            "tensor_values": {
                "x": dense_meta(7, &[4, 4]),
                "y": dense_meta(7, &[4, 3]),
                "z": dense_meta(7, &[4, 3])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "z"}}}}]
        }),
        Some(vec!["x"]),
    );

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let bytes = b.build();

    let err = import_pt2_bytes(&bytes, &ImportOptions::default())
        .err()
        .expect("unsupported ops must fail");
    match &err {
        ImportError::UnsupportedOps(ops) => {
            assert_eq!(ops.len(), 2, "must collect all unsupported ops in one pass");
            assert_eq!(ops[0].target, "torch.ops.custom_ext.frobnicate.default");
            assert_eq!(ops[1].target, "torch.ops.custom_ext.quuxify.default");
        }
        other => panic!("expected UnsupportedOps, got {other:?}"),
    }
    let msg = err.to_string();
    assert!(msg.contains("frobnicate"));
    assert!(msg.contains("quuxify"));
    assert!(msg.contains("run_decompositions"));
}

#[test]
fn stateless_mlp_conv_and_transformer_sdpa_execute_with_ir14_opset29_roundtrip() {
    // 1. Stateless MLP: Linear -> Gelu -> LayerNorm
    let w1 = f32_bytes_le(&[1.0, 0.0, 0.0, 2.0, -1.0, 1.0]); // [3, 2]
    let b1 = f32_bytes_le(&[0.5, -0.5, 0.0]); // [3]
    let ln_w = f32_bytes_le(&[1.0, 1.0, 1.0]);
    let ln_b = f32_bytes_le(&[0.0, 0.0, 0.0]);

    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_w1"}},
                {"as_tensor": {"name": "p_b1"}},
                {"as_tensor": {"name": "p_ln_w"}},
                {"as_tensor": {"name": "p_ln_b"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [
                {
                    "target": "torch.ops.aten.linear.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_w1"}}, "kind": 1},
                        {"name": "bias", "arg": {"as_tensor": {"name": "p_b1"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "h1"}}],
                    "metadata": {},
                    "name": "lin1"
                },
                {
                    "target": "torch.ops.aten.gelu.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "h1"}}, "kind": 1},
                        {"name": "approximate", "arg": {"as_string": "none"}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "h2"}}],
                    "metadata": {},
                    "name": "gelu1"
                },
                {
                    "target": "torch.ops.aten.layer_norm.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "h2"}}, "kind": 1},
                        {"name": "normalized_shape", "arg": {"as_ints": [3]}, "kind": 1},
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_ln_w"}}, "kind": 1},
                        {"name": "bias", "arg": {"as_tensor": {"name": "p_ln_b"}}, "kind": 1},
                        {"name": "eps", "arg": {"as_float": 1e-5}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "metadata": {},
                    "name": "ln1"
                }
            ],
            "tensor_values": {
                "p_w1": dense_meta(7, &[3, 2]),
                "p_b1": dense_meta(7, &[3]),
                "p_ln_w": dense_meta(7, &[3]),
                "p_ln_b": dense_meta(7, &[3]),
                "x": dense_meta(7, &[1, 2]),
                "h1": dense_meta(7, &[1, 3]),
                "h2": dense_meta(7, &[1, 3]),
                "y": dense_meta(7, &[1, 3])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_w1"}, "parameter_name": "fc.weight"}},
                {"parameter": {"arg": {"name": "p_b1"}, "parameter_name": "fc.bias"}},
                {"parameter": {"arg": {"name": "p_ln_w"}, "parameter_name": "ln.weight"}},
                {"parameter": {"arg": {"name": "p_ln_b"}, "parameter_name": "ln.bias"}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["x"]),
    );

    let weights_cfg = json!({
        "config": {
            "fc.weight": {"path_name": "weight_0", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3, 2])},
            "fc.bias": {"path_name": "weight_1", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3])},
            "ln.weight": {"path_name": "weight_2", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3])},
            "ln.bias": {"path_name": "weight_3", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3])}
        }
    });

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_bytes("data/weights/weight_0", w1);
    b.add_bytes("data/weights/weight_1", b1);
    b.add_bytes("data/weights/weight_2", ln_w);
    b.add_bytes("data/weights/weight_3", ln_b);
    b.add_model("model", &ep, &weights_cfg, &json!({"config": {}}));
    let bytes = b.build();

    let imported = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert_eq!(imported.graph().ir_version, None);
    assert_eq!(imported.graph().opset_imports().get(""), Some(&29));
    // The affine Linear keeps its bias in C. The bias-free packed
    // projection predicate would reject this valid three-input Gemm.
    let graph = imported.graph();
    let gemm = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "Gemm")
        .expect("expected a single affine projection");
    assert_eq!(nxrt_ir::gemm::linear_trans_b(graph, gemm), Some(true));
    let [Some(_), Some(weight), Some(bias)] = gemm.inputs() else {
        panic!("expected Gemm(X, weight, bias), got {:?}", gemm.inputs());
    };
    assert!(graph.is_constant_initializer(*weight));
    assert!(graph.is_constant_initializer(*bias));
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| !matches!(node.op_type.as_str(), "Transpose" | "MatMul" | "Add"))
    );
    assert!(imported.stateful_io.is_empty());
    assert!(imported.inference_metadata().is_none());

    // Round-trip via `.onnx` file and verify IR 14 + opset 29 + identical execution!
    let tmp_onnx = std::env::temp_dir().join("onnx_torch_importer_test_mlp.onnx");
    imported.write_onnx(&tmp_onnx).unwrap();
    let loaded_graph = load_model_ir(&tmp_onnx, &OnnxLoadLimits::default()).unwrap();
    let _ = std::fs::remove_file(&tmp_onnx);
    assert_eq!(loaded_graph.ir_version, Some(14));
    assert_eq!(loaded_graph.opset_imports().get(""), Some(&29));

    let mut session = native_cpu_session(imported);
    let x = Tensor::from_f32(&[1, 2], &[1.0, 2.0]).unwrap();
    let outs = session.run(&[("x", &x)]).unwrap();
    let y = outs[0].to_vec_f32();
    // LayerNorm output has zero mean and unit variance across the 3 features.
    let mean: f32 = y.iter().sum::<f32>() / 3.0;
    let var: f32 = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 3.0;
    assert!(mean.abs() < 1e-4, "expected zero mean, got {mean}");
    assert!(
        (var - 1.0).abs() < 1e-3,
        "expected unit variance, got {var}"
    );

    // 2. Stateless Conv2d + AvgPool2d + Flatten
    let conv_w = f32_bytes_le(&[1.0, 0.0, 0.0, 1.0]); // [1, 1, 2, 2]
    let conv_b = f32_bytes_le(&[1.0]); // [1]
    let conv_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_w"}},
                {"as_tensor": {"name": "p_b"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [{"as_tensor": {"name": "flat"}}],
            "nodes": [
                {
                    "target": "torch.ops.aten.convolution.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_w"}}, "kind": 1},
                        {"name": "bias", "arg": {"as_tensor": {"name": "p_b"}}, "kind": 1},
                        {"name": "stride", "arg": {"as_ints": [1, 1]}, "kind": 1},
                        {"name": "padding", "arg": {"as_ints": [0, 0]}, "kind": 1},
                        {"name": "dilation", "arg": {"as_ints": [1, 1]}, "kind": 1},
                        {"name": "transposed", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "output_padding", "arg": {"as_ints": [0, 0]}, "kind": 1},
                        {"name": "groups", "arg": {"as_int": 1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "c"}}],
                    "metadata": {},
                    "name": "conv"
                },
                {
                    "target": "torch.ops.aten.flatten.using_ints",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "c"}}, "kind": 1},
                        {"name": "start_dim", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "end_dim", "arg": {"as_int": -1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "flat"}}],
                    "metadata": {},
                    "name": "flatten"
                }
            ],
            "tensor_values": {
                "p_w": dense_meta(7, &[1, 1, 2, 2]),
                "p_b": dense_meta(7, &[1]),
                "x": dense_meta(7, &[1, 1, 3, 3]),
                "c": dense_meta(7, &[1, 1, 2, 2]),
                "flat": dense_meta(7, &[1, 4])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_w"}, "parameter_name": "conv.weight"}},
                {"parameter": {"arg": {"name": "p_b"}, "parameter_name": "conv.bias"}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "flat"}}}}]
        }),
        Some(vec!["x"]),
    );
    let mut cb = Pt2FixtureBuilder::new("package/");
    cb.add_bytes("data/weights/weight_0", conv_w);
    cb.add_bytes("data/weights/weight_1", conv_b);
    cb.add_model(
        "model",
        &conv_ep,
        &json!({"config": {
            "conv.weight": {"path_name": "weight_0", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 1, 2, 2])},
            "conv.bias": {"path_name": "weight_1", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[1])}
        }}),
        &json!({"config": {}}),
    );
    let conv_imp = import_pt2_bytes(&cb.build(), &ImportOptions::default()).unwrap();
    let mut conv_sess = native_cpu_session(conv_imp);
    // 3x3 input [1..=9], diagonal 2x2 kernel [[1,0],[0,1]] + bias 1:
    // (1+5+1)=7, (2+6+1)=9, (4+8+1)=13, (5+9+1)=15
    let img = Tensor::from_f32(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
    let conv_out = conv_sess.run(&[("x", &img)]).unwrap();
    assert_close(&conv_out[0].to_vec_f32(), &[7.0, 9.0, 13.0, 15.0], 1e-4);

    // 3. Stateless Transformer SDPA + RMSNorm + Embedding
    let emb_w = f32_bytes_le(&[
        1.0, 0.0, 0.0, 1.0, // token 0
        0.0, 1.0, 1.0, 0.0, // token 1
        2.0, 2.0, 2.0, 2.0, // token 2
    ]); // [3, 4]
    let rms_w = f32_bytes_le(&[1.0, 1.0, 1.0, 1.0]);
    let attn_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_emb"}},
                {"as_tensor": {"name": "p_rms"}},
                {"as_tensor": {"name": "ids"}}
            ],
            "outputs": [{"as_tensor": {"name": "out"}}],
            "nodes": [
                {
                    "target": "torch.ops.aten.embedding.default",
                    "inputs": [
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_emb"}}, "kind": 1},
                        {"name": "indices", "arg": {"as_tensor": {"name": "ids"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "e"}}],
                    "metadata": {},
                    "name": "emb"
                },
                {
                    "target": "torch.ops.aten.rms_norm.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "e"}}, "kind": 1},
                        {"name": "normalized_shape", "arg": {"as_ints": [4]}, "kind": 1},
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_rms"}}, "kind": 1},
                        {"name": "eps", "arg": {"as_float": 1e-6}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "n"}}],
                    "metadata": {},
                    "name": "rms"
                },
                {
                    "target": "torch.ops.aten.view.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "n"}}, "kind": 1},
                        {"name": "size", "arg": {"as_ints": [1, 2, 2, 2]}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "v"}}],
                    "metadata": {},
                    "name": "view"
                },
                {
                    "target": "torch.ops.aten.transpose.int",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "dim0", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "dim1", "arg": {"as_int": 2}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "qkv"}}],
                    "metadata": {},
                    "name": "tr"
                },
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "qkv"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "qkv"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "qkv"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": true}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "out"}}],
                    "metadata": {},
                    "name": "sdpa"
                }
            ],
            "tensor_values": {
                "p_emb": dense_meta(7, &[3, 4]),
                "p_rms": dense_meta(7, &[4]),
                "ids": dense_meta(5, &[1, 2]),
                "e": dense_meta(7, &[1, 2, 4]),
                "n": dense_meta(7, &[1, 2, 4]),
                "v": dense_meta(7, &[1, 2, 2, 2]),
                "qkv": dense_meta(7, &[1, 2, 2, 2]),
                "out": dense_meta(7, &[1, 2, 2, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_emb"}, "parameter_name": "emb.weight"}},
                {"parameter": {"arg": {"name": "p_rms"}, "parameter_name": "rms.weight"}},
                {"user_input": {"arg": {"as_tensor": {"name": "ids"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "out"}}}}]
        }),
        Some(vec!["ids"]),
    );
    let mut tb = Pt2FixtureBuilder::new("package/");
    tb.add_bytes("data/weights/weight_0", emb_w);
    tb.add_bytes("data/weights/weight_1", rms_w);
    tb.add_model(
        "model",
        &attn_ep,
        &json!({"config": {
            "emb.weight": {"path_name": "weight_0", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3, 4])},
            "rms.weight": {"path_name": "weight_1", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[4])}
        }}),
        &json!({"config": {}}),
    );
    let attn_imp = import_pt2_bytes(&tb.build(), &ImportOptions::default()).unwrap();
    let mut attn_sess = native_cpu_session(attn_imp);
    let ids = Tensor::from_i64(&[1, 2], &[0, 2]).unwrap();
    let attn_out = attn_sess.run(&[("ids", &ids)]).unwrap();
    assert_eq!(attn_out[0].shape, vec![1, 2, 2, 2]);
    // All outputs must be finite; token 0 with causal mask attends only to itself!
    let vals = attn_out[0].to_vec_f32();
    assert!(vals.iter().all(|v| v.is_finite()));
    // Token 0 = [1, 0, 0, 1], rms = sqrt(0.5), normalized = [sqrt(2), 0, 0, sqrt(2)].
    // Head 0 at pos 0 = [sqrt(2), 0]; head 1 at pos 0 = [0, sqrt(2)].
    let s2 = std::f32::consts::SQRT_2;
    assert_close(&vals[0..2], &[s2, 0.0], 1e-3);
    assert_close(&vals[4..6], &[0.0, s2], 1e-3);
}

#[test]
fn stateful_mutated_buffer_overridable_initializer_and_metadata() {
    // Buffer `acc` starts at [10.0, 20.0, 30.0] (shape [1, 3]).
    // Each step:
    //   new_acc = acc + x
    //   y = new_acc * 2.0
    //   returns user_output(y) + buffer_mutation(new_acc -> "acc")
    let acc_init = f32_bytes_le(&[10.0, 20.0, 30.0]);
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "b_acc"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "new_acc"}},
                {"as_tensor": {"name": "y"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "b_acc"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "new_acc"}}],
                    "metadata": {},
                    "name": "add_acc"
                },
                {
                    "target": "torch.ops.aten.mul.Scalar",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "new_acc"}}, "kind": 1},
                        {"name": "other", "arg": {"as_float": 2.0}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "metadata": {},
                    "name": "scale_y"
                }
            ],
            "tensor_values": {
                "b_acc": dense_meta(7, &[1, 3]),
                "x": dense_meta(7, &[1, 3]),
                "new_acc": dense_meta(7, &[1, 3]),
                "y": dense_meta(7, &[1, 3])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"buffer": {"arg": {"name": "b_acc"}, "buffer_name": "acc", "persistent": true}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [
                {"buffer_mutation": {"arg": {"name": "new_acc"}, "buffer_name": "acc"}},
                {"user_output": {"arg": {"as_tensor": {"name": "y"}}}}
            ]
        }),
        Some(vec!["x"]),
    );

    let weights_cfg = json!({
        "config": {
            "acc": {
                "path_name": "weight_0",
                "is_param": false,
                "use_pickle": false,
                "tensor_meta": dense_meta(7, &[1, 3])
            }
        }
    });

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_bytes("data/weights/weight_0", acc_init);
    b.add_model("model", &ep, &weights_cfg, &json!({"config": {}}));
    let bytes = b.build();

    let imported = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();

    // 1. Verify opset 29 and overridable initializers without an ONNX IR header.
    assert_eq!(imported.graph().ir_version, None);
    assert_eq!(imported.graph().opset_imports().get(""), Some(&29));
    assert_eq!(imported.stateful_io.len(), 1);
    let pair = &imported.stateful_io[0];
    assert_eq!(pair.fqn, "acc");
    assert_eq!(pair.input_name, "state_in_acc");
    assert_eq!(pair.output_name, "state_out_acc");
    assert!(pair.has_initial_tensor);

    let overridable: Vec<_> = imported.graph().overridable_initializer_inputs().collect();
    assert_eq!(overridable, vec![pair.input_value]);
    assert!(
        !imported.graph().is_constant_initializer(pair.input_value),
        "mutated buffer input must NOT be treated as a constant initializer"
    );

    let init_states = imported.initial_state_tensors();
    assert_eq!(init_states.len(), 1);
    let init_td = init_states[0]
        .1
        .expect("default initializer must be attached");
    assert_eq!(init_td.dtype, DataType::Float32);
    assert_eq!(init_td.dims, vec![1, 3]);

    // 2. Verify synthesized InferenceMetadata parses and validates cleanly!
    let meta = imported
        .inference_metadata()
        .expect("stateful model must emit InferenceMetadata");
    let json_str = imported
        .metadata_json()
        .unwrap()
        .expect("metadata_json must be populated");
    let reparsed =
        program::parse(&json_str, Limits::default()).expect("metadata JSON must re-parse cleanly");
    let renamed = std::env::temp_dir().join(format!("renamed-{}.onnx.json", std::process::id()));
    let published = imported.write_onnx(&renamed).unwrap().unwrap();
    let props = nxrt_loader::read_model_metadata_props(&renamed).unwrap();
    std::fs::remove_file(&renamed).unwrap();
    let embedded = &props
        .iter()
        .find(|(k, _)| k == "nxrt.inference_metadata")
        .unwrap()
        .1;
    assert_eq!(embedded, &published);
    assert!(embedded.contains(renamed.file_name().unwrap().to_str().unwrap()));
    assert!(!json_str.contains(renamed.file_name().unwrap().to_str().unwrap()));
    let doc = reparsed.document();
    assert_eq!(doc, meta.document());
    assert_eq!(doc.default.as_deref(), Some("initial"));
    assert!(!doc.programs["initial"].inputs.contains_key("state_in_acc"));
    assert!(doc.programs["advance"].inputs.contains_key("state_in_acc"));
    for p in doc.programs.values() {
        assert!(p.inputs.contains_key("x"));
        assert!(p.outputs.contains_key("state_out_acc"));
    }
    let view = &doc.interfaces["feedback"];
    assert_eq!(view.contract.as_deref(), Some("pkg.nxrt.tensor_feedback@1"));
    let binding = &view.parameters.as_ref().unwrap()["bindings"]["state_in_acc"];
    assert_eq!(binding["output"], "state_out_acc");
    assert_eq!(binding["graph_default"], true);
    for (field, value) in [
        ("graph_default", json!(false)),
        ("output", json!("absent")),
        ("hints", json!({"sequence_axis":2})),
        ("typo", json!(true)),
    ] {
        let mut changed = serde_json::to_value(doc).unwrap();
        changed["interfaces"]["feedback"]["parameters"]["bindings"]["state_in_acc"][field] = value;
        let err = program::parse(&changed.to_string(), Limits::default()).unwrap_err();
        assert!(err.to_string().contains("feedback"), "{err}");
    }
    assert_eq!(&init_td.data[..], f32_bytes_le(&[10., 20., 30.]));
    // 3. Verify multi-step execution via InferenceSession:
    //    Step 0 omits `state_in_acc` -> uses ONNX IR >= 4 initializer default [10, 20, 30].
    //    Step 1 overrides `state_in_acc` with step 0's mutated `state_out_acc`.
    //    Step 2 omits `state_in_acc` again -> restores immutable default [10, 20, 30].
    {
        let mut session = native_cpu_session(imported);

        let x0 = Tensor::from_f32(&[1, 3], &[1.0, 2.0, 3.0]).unwrap();
        let outs0 = session.run(&[("x", &x0)]).unwrap();
        assert_close(&outs0[0].to_vec_f32(), &[22.0, 44.0, 66.0], 1e-4);
        assert_close(&outs0[1].to_vec_f32(), &[11.0, 22.0, 33.0], 1e-4);

        let x1 = Tensor::from_f32(&[1, 3], &[4.0, 5.0, 6.0]).unwrap();
        let outs1 = session
            .run(&[("x", &x1), ("state_in_acc", &outs0[1])])
            .unwrap();
        assert_close(&outs1[0].to_vec_f32(), &[30.0, 54.0, 78.0], 1e-4);
        assert_close(&outs1[1].to_vec_f32(), &[15.0, 27.0, 39.0], 1e-4);

        let x2 = Tensor::from_f32(&[1, 3], &[0.5, 0.5, 0.5]).unwrap();
        let outs2 = session.run(&[("x", &x2)]).unwrap();
        assert_close(&outs2[0].to_vec_f32(), &[21.0, 41.0, 61.0], 1e-4);
        assert_close(&outs2[1].to_vec_f32(), &[10.5, 20.5, 30.5], 1e-4);
    }

    // 4. Verify ImportOptions::state_hints override.
    let mut hints = BTreeMap::new();
    hints.insert(
        "acc".to_string(),
        StateHint {
            group: Some("recurrent_carry".to_string()),
            kind: Some(StateKind::Recurrent),
            aliasing: Some(StateAliasing::Permitted),
            recurrence: Some(ShapeRecurrence::Bounded {
                axis: 1,
                max: "max_acc_width".to_string(),
            }),
            ..StateHint::default()
        },
    );
    let hinted = import_pt2_bytes(
        &bytes,
        &ImportOptions {
            metadata_policy: MetadataPolicy::Auto,
            state_hints: hints,
            ..ImportOptions::default()
        },
    )
    .unwrap();
    let h_meta = hinted.inference_metadata().unwrap();
    let params = h_meta.document().interfaces["feedback"]
        .parameters
        .as_ref()
        .unwrap();
    let hint: StateHint =
        serde_json::from_value(params["bindings"]["state_in_acc"]["hints"].clone()).unwrap();
    assert_eq!(hint.group.as_deref(), Some("recurrent_carry"));
    assert_eq!(hint.aliasing, Some(StateAliasing::Permitted));
    assert_eq!(
        hint.recurrence,
        Some(ShapeRecurrence::Bounded {
            axis: 1,
            max: "max_acc_width".into()
        })
    );
    let disabled = import_pt2_bytes(
        &bytes,
        &ImportOptions {
            metadata_policy: MetadataPolicy::Never,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(disabled.inference_metadata().is_none());
    assert!(disabled.metadata_json().unwrap().is_none());
    assert_eq!(disabled.stateful_io[0].output_name, "state_out_acc");
    assert!(disabled.initial_state_tensors()[0].1.is_some());

    let conflict = import_pt2_bytes(
        &bytes,
        &ImportOptions {
            state_hints: [
                (
                    "acc".into(),
                    StateHint {
                        aliasing: Some(StateAliasing::Forbidden),
                        ..Default::default()
                    },
                ),
                (
                    "state_in_acc".into(),
                    StateHint {
                        aliasing: Some(StateAliasing::Permitted),
                        ..Default::default()
                    },
                ),
            ]
            .into(),
            ..Default::default()
        },
    );
    assert!(
        conflict
            .err()
            .unwrap()
            .to_string()
            .contains("conflicting hints")
    );
}

#[test]
fn pytorch_dtype_promotion_rules_match_semantics() {
    // Float16 + BFloat16 -> Float32
    let p = promote_operands(
        &[
            PromotionOperand::Tensor {
                dtype: DataType::Float16,
                is_zero_dim: false,
                is_complex: false,
            },
            PromotionOperand::Tensor {
                dtype: DataType::BFloat16,
                is_zero_dim: false,
                is_complex: false,
            },
        ],
        PromotionKind::Default,
    )
    .unwrap();
    assert_eq!(p.result, DataType::Float32);

    // 0-D Float32 tensor + dimensioned Float16 tensor -> Float16 (PyTorch 0-D precedence!)
    let p = promote_operands(
        &[
            PromotionOperand::Tensor {
                dtype: DataType::Float16,
                is_zero_dim: false,
                is_complex: false,
            },
            PromotionOperand::Tensor {
                dtype: DataType::Float32,
                is_zero_dim: true,
                is_complex: false,
            },
        ],
        PromotionKind::Default,
    )
    .unwrap();
    assert_eq!(p.result, DataType::Float16);

    // Int64 / Int64 under TrueDiv -> Float32
    let p = promote_operands(
        &[
            PromotionOperand::Tensor {
                dtype: DataType::Int64,
                is_zero_dim: false,
                is_complex: false,
            },
            PromotionOperand::Scalar(ScalarCategory::Int),
        ],
        PromotionKind::TrueDiv,
    )
    .unwrap();
    assert_eq!(p.result, DataType::Float32);
}

#[test]
fn handles_omitted_optional_positional_args_before_trailing_kwargs() {
    // Mirrors PyTorch 2.15 ExportedProgram JSON where `aten.arange.start_step` omits default `step=1`
    // and passes `layout=Strided` at inputs[2].
    let ep = wrap_ep(
        json!({
            "inputs": [],
            "outputs": [{"as_tensor": {"name": "r"}}],
            "nodes": [{
                "target": "torch.ops.aten.arange.start_step",
                "inputs": [
                    {"name": "start", "arg": {"as_int": 0}, "kind": 1},
                    {"name": "end", "arg": {"as_int": 4}, "kind": 1},
                    {"name": "layout", "arg": {"as_layout": 7}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "r"}}],
                "metadata": {},
                "name": "arange"
            }],
            "tensor_values": {
                "r": dense_meta(5, &[4])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "r"}}}}]
        }),
        Some(vec![]),
    );

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let mut session = native_cpu_session(imported);
    let outs = session.run(&[]).unwrap();
    assert_eq!(outs[0].to_vec_i64(), vec![0, 1, 2, 3]);
}

#[test]
fn rejects_non_functionalized_inplace_mutating_ops() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "b_acc"}}, {"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "add_"}}],
            "nodes": [{
                "target": "torch.ops.aten.add_.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "b_acc"}}, "kind": 1},
                    {"name": "other", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "add_"}}],
                "metadata": {},
                "name": "add_"
            }],
            "tensor_values": {
                "b_acc": dense_meta(7, &[1, 3]),
                "x": dense_meta(7, &[1, 3]),
                "add_": dense_meta(7, &[1, 3])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"buffer": {"arg": {"name": "b_acc"}, "buffer_name": "acc", "persistent": true}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "add_"}}}}]
        }),
        Some(vec!["x"]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_bytes("data/weights/weight_0", f32_bytes_le(&[1.0, 2.0, 3.0]));
    b.add_model(
        "model",
        &ep,
        &json!({"config": {"acc": {"path_name": "weight_0", "is_param": false, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 3])}}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b.build(), &ImportOptions::default())
        .err()
        .expect("non-functionalized in-place add_ must be rejected");
    let msg = err.to_string();
    assert!(matches!(err, ImportError::InvalidSignature { .. }));
    assert!(msg.contains("add_.Tensor"), "{msg}");
    assert!(msg.contains("run_decompositions({})"), "{msg}");
}

#[test]
fn rejects_corrupted_weight_crc32_and_preserves_graph_owned_state() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "b_acc"}}, {"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "new_acc"}}, {"as_tensor": {"name": "new_acc"}}],
            "nodes": [{
                "target": "torch.ops.aten.add.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "b_acc"}}, "kind": 1},
                    {"name": "other", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "new_acc"}}],
                "metadata": {},
                "name": "add"
            }],
            "tensor_values": {
                "b_acc": dense_meta(7, &[1, 2]),
                "x": dense_meta(7, &[1, 2]),
                "new_acc": dense_meta(7, &[1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"buffer": {"arg": {"name": "b_acc"}, "buffer_name": "acc", "persistent": true}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [
                {"buffer_mutation": {"arg": {"name": "new_acc"}, "buffer_name": "acc"}},
                {"user_output": {"arg": {"as_tensor": {"name": "new_acc"}}}}
            ]
        }),
        Some(vec!["x"]),
    );

    // 1. Corrupt stored weight bytes inside the ZIP archive -> CRC32 failure!
    let mut b = Pt2FixtureBuilder::new("package/");
    let sentinel = f32_bytes_le(&[123.5, 456.25]);
    b.add_bytes("data/weights/weight_0", sentinel.clone());
    b.add_model(
        "model",
        &ep,
        &json!({"config": {"acc": {"path_name": "weight_0", "is_param": false, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 2])}}}),
        &json!({"config": {}}),
    );
    let mut archive_bytes = b.build_stored();
    // Flip a byte inside the stored weight payload (first occurrence of sentinel bytes).
    let pos = archive_bytes
        .windows(sentinel.len())
        .position(|w| w == sentinel.as_slice())
        .expect("stored weight bytes must be present");
    archive_bytes[pos] ^= 0xFF;
    let err = import_pt2_bytes(&archive_bytes, &ImportOptions::default())
        .err()
        .expect("corrupted weight bytes must fail CRC32 validation");
    assert!(matches!(err, ImportError::InvalidArchive { .. }));
    assert!(err.to_string().contains("CRC32"), "{err}");

    // 2. A graph-owned NaN keeps its payload outside JSON.
    let mut b2 = Pt2FixtureBuilder::new("package/");
    b2.add_bytes("data/weights/weight_0", f32_bytes_le(&[f32::NAN, 1.0]));
    b2.add_model(
        "model",
        &ep,
        &json!({"config": {"acc": {"path_name": "weight_0", "is_param": false, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 2])}}}),
        &json!({"config": {}}),
    );
    let nan = import_pt2_bytes(&b2.build(), &ImportOptions::default()).unwrap();
    assert_eq!(
        &nan.initial_state_tensors()[0].1.unwrap().data[..],
        f32_bytes_le(&[f32::NAN, 1.0])
    );
    program::parse(&nan.metadata_json().unwrap().unwrap(), Limits::default()).unwrap();

    // Uniform nonzero defaults also remain in the actual initializer.
    let mut b3 = Pt2FixtureBuilder::new("package/");
    b3.add_bytes("data/weights/weight_0", f32_bytes_le(&[5.0, 5.0]));
    b3.add_model(
        "model",
        &ep,
        &json!({"config": {"acc": {"path_name": "weight_0", "is_param": false, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 2])}}}),
        &json!({"config": {}}),
    );
    let imp3 = import_pt2_bytes(&b3.build(), &ImportOptions::default()).unwrap();
    assert_eq!(
        &imp3.initial_state_tensors()[0].1.unwrap().data[..],
        f32_bytes_le(&[5.0, 5.0])
    );
}

#[test]
fn handles_non_tensor_user_outputs_and_rejects_unsupported_variants() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "x"}}, {"as_none": true}, {"as_int": 42}],
            "nodes": [],
            "tensor_values": { "x": dense_meta(7, &[2]) },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "x"}}}},
                {"user_output": {"arg": {"as_none": true}}},
                {"user_output": {"arg": {"as_int": 42}}}
            ]
        }),
        Some(vec!["x"]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    assert_eq!(
        imported.signature.user_output_mapping,
        vec![
            UserOutputSlot::Port(0),
            UserOutputSlot::None,
            UserOutputSlot::Port(1)
        ]
    );
    assert_eq!(imported.signature.user_outputs.len(), 2);
    assert_eq!(imported.signature.user_outputs[1].dtype, DataType::Int64);

    // Unsupported UserOutput variant (e.g. AsString) fails with output index.
    let bad_ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_string": "unsupported"}],
            "nodes": [],
            "tensor_values": { "x": dense_meta(7, &[2]) },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}],
            "output_specs": [{"user_output": {"arg": {"as_string": "unsupported"}}}]
        }),
        Some(vec!["x"]),
    );
    let mut b2 = Pt2FixtureBuilder::new("package/");
    b2.add_model(
        "model",
        &bad_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b2.build(), &ImportOptions::default())
        .err()
        .expect("unsupported user output variant must error");
    assert!(matches!(err, ImportError::InvalidSignature { .. }));
    assert!(err.to_string().contains("#0"), "{err}");
}

#[test]
fn emits_and_executes_native_opset29_ops_and_4d_gqa_attention() {
    // 1. Native Log1p, Expm1, Swish (from silu), CumProd (plus rank-0 cumprod/cumsum bypass).
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}, {"as_tensor": {"name": "s"}}],
            "outputs": [
                {"as_tensor": {"name": "y_log1p"}},
                {"as_tensor": {"name": "y_expm1"}},
                {"as_tensor": {"name": "y_silu"}},
                {"as_tensor": {"name": "y_cumprod"}},
                {"as_tensor": {"name": "y_r0_cp"}},
                {"as_tensor": {"name": "y_r0_cs"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.log1p.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y_log1p"}}],
                    "metadata": {},
                    "name": "log1p"
                },
                {
                    "target": "torch.ops.aten.expm1.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y_expm1"}}],
                    "metadata": {},
                    "name": "expm1"
                },
                {
                    "target": "torch.ops.aten.silu.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y_silu"}}],
                    "metadata": {},
                    "name": "silu"
                },
                {
                    "target": "torch.ops.aten.cumprod.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_cumprod"}}],
                    "metadata": {},
                    "name": "cumprod"
                },
                {
                    "target": "torch.ops.aten.cumprod.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "s"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_r0_cp"}}],
                    "metadata": {},
                    "name": "r0_cp"
                },
                {
                    "target": "torch.ops.aten.cumsum.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "s"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": -1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_r0_cs"}}],
                    "metadata": {},
                    "name": "r0_cs"
                }
            ],
            "tensor_values": {
                "x": dense_meta(7, &[3]),
                "s": dense_meta(7, &[]),
                "y_log1p": dense_meta(7, &[3]),
                "y_expm1": dense_meta(7, &[3]),
                "y_silu": dense_meta(7, &[3]),
                "y_cumprod": dense_meta(7, &[3]),
                "y_r0_cp": dense_meta(7, &[]),
                "y_r0_cs": dense_meta(7, &[])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "s"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "y_log1p"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_expm1"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_silu"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_cumprod"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_r0_cp"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_r0_cs"}}}}
            ]
        }),
        Some(vec!["x", "s"]),
    );

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let ops: Vec<&str> = imported
        .graph()
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert!(ops.contains(&"Log1p"), "expected native Log1p in {ops:?}");
    assert!(ops.contains(&"Expm1"), "expected native Expm1 in {ops:?}");
    assert!(ops.contains(&"Swish"), "expected native Swish in {ops:?}");
    assert!(
        ops.contains(&"CumProd"),
        "expected native CumProd in {ops:?}"
    );

    let mut session = native_cpu_session(imported);
    let x = Tensor::from_f32(&[3], &[1e-5, 2.0, 3.0]).unwrap();
    let s = Tensor::from_f32(&[], &[7.5]).unwrap();
    let outs = session.run(&[("x", &x), ("s", &s)]).unwrap();
    assert_close(
        &outs[0].to_vec_f32(),
        &[1e-5_f32.ln_1p(), 2.0_f32.ln_1p(), 3.0_f32.ln_1p()],
        1e-6,
    );
    assert_close(
        &outs[1].to_vec_f32(),
        &[1e-5_f32.exp_m1(), 2.0_f32.exp_m1(), 3.0_f32.exp_m1()],
        1e-5,
    );
    let silu_ref = |v: f32| v / (1.0 + (-v).exp());
    assert_close(
        &outs[2].to_vec_f32(),
        &[silu_ref(1e-5), silu_ref(2.0), silu_ref(3.0)],
        1e-5,
    );
    assert_close(&outs[3].to_vec_f32(), &[1e-5, 2e-5, 6e-5], 1e-6);
    assert_close(&outs[4].to_vec_f32(), &[7.5], 1e-6);
    assert_close(&outs[5].to_vec_f32(), &[7.5], 1e-6);

    // 2. 4-D zero-dropout GQA emits native ONNX `Attention` directly (no Expand/Reshape KV repeat!).
    let gqa_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [{"as_tensor": {"name": "out"}}],
            "nodes": [{
                "target": "torch.ops.aten.scaled_dot_product_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": true}, "kind": 1},
                    {"name": "enable_gqa", "arg": {"as_bool": true}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "out"}}],
                "metadata": {},
                "name": "gqa"
            }],
            "tensor_values": {
                "q": dense_meta(7, &[1, 4, 2, 2]),
                "k": dense_meta(7, &[1, 2, 2, 2]),
                "v": dense_meta(7, &[1, 2, 2, 2]),
                "out": dense_meta(7, &[1, 4, 2, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "out"}}}}]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut gb = Pt2FixtureBuilder::new("package/");
    gb.add_model(
        "model",
        &gqa_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let gqa_imp = import_pt2_bytes(&gb.build(), &ImportOptions::default()).unwrap();
    let gqa_ops: Vec<&str> = gqa_imp
        .graph()
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(
        gqa_ops,
        vec!["Attention"],
        "4-D GQA must emit single native Attention node"
    );
    let mut gqa_sess = native_cpu_session(gqa_imp);
    let q = Tensor::from_f32(&[1, 4, 2, 2], &[1.0; 16]).unwrap();
    let k = Tensor::from_f32(&[1, 2, 2, 2], &[1.0; 8]).unwrap();
    let v = Tensor::from_f32(&[1, 2, 2, 2], &[2.0; 8]).unwrap();
    let gqa_out = gqa_sess.run(&[("q", &q), ("k", &k), ("v", &v)]).unwrap();
    assert_close(&gqa_out[0].to_vec_f32(), &[2.0; 16], 1e-4);
}

#[test]
fn unflatten_copies_the_prefix_only_for_positive_last_axis_splits() {
    for (shape, dim, sizes, output, copy) in [
        ([2, 3, 12], -1, [3, 4], vec![2, 3, 3, 4], true),
        ([0, 3, 12], 2, [3, 4], vec![0, 3, 3, 4], true),
        ([2, 3, 0], 2, [0, 4], vec![2, 3, 0, 4], false),
        ([2, 6, 4], 1, [2, 3], vec![2, 2, 3, 4], false),
    ] {
        let tensor = |name: &str| json!({"as_tensor":{"name":name}});
        let ep = wrap_ep(
            json!({
                "inputs":[tensor("x")], "outputs":[tensor("y")],
                "nodes":[{"target":"torch.ops.aten.unflatten.int","inputs":[
                    {"name":"self","arg":tensor("x"),"kind":1},
                    {"name":"dim","arg":{"as_int":dim},"kind":1},
                    {"name":"sizes","arg":{"as_ints":sizes},"kind":1}],
                    "outputs":[tensor("y")],"metadata":{},"name":"unflatten"}],
                "tensor_values":{"x":dense_meta(7,&shape),"y":dense_meta(7,&output)},
                "sym_int_values":{}, "sym_bool_values":{}
            }),
            json!({
                "input_specs":[{"user_input":{"arg":tensor("x")}}],
                "output_specs":[{"user_output":{"arg":tensor("y")}}]
            }),
            Some(vec!["x"]),
        );
        let mut b = Pt2FixtureBuilder::new("package/");
        b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
        let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
        let nodes = imported.graph().nodes();
        let reshape = nodes.values().find(|n| n.op_type == "Reshape").unwrap();
        if copy {
            assert_eq!(nodes.len(), 1);
        }
        assert_eq!(reshape.attr("allowzero").is_none(), copy);
        let shape = shape.map(|d| d as usize);
        let data: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|v| v as f32)
            .collect();
        let x = Tensor::from_f32(&shape, &data).unwrap();
        let outs = native_cpu_session(imported).run(&[("x", &x)]).unwrap();
        assert_eq!(
            outs[0].shape,
            output.iter().map(|&v| v as usize).collect::<Vec<_>>()
        );
        assert_eq!(outs[0].to_vec_f32(), data);
    }
}

#[test]
fn flatten_uses_one_node_for_matrix_and_vector_results() {
    for (shape, start, end, output, axis) in [
        ([2, 3, 4], 0, -2, vec![6, 4], Some(2)),
        ([2, 3, 4], -2, -1, vec![2, 12], Some(1)),
        ([0, 3, 4], 1, 2, vec![0, 12], Some(1)),
        ([2, 0, 4], 0, 1, vec![0, 4], Some(2)),
        ([2, 3, 4], 0, -1, vec![24], None),
        ([2, 0, 4], 0, -1, vec![0], None),
    ] {
        let tensor = |name: &str| json!({"as_tensor":{"name":name}});
        let ep = wrap_ep(
            json!({
                "inputs":[tensor("x")], "outputs":[tensor("y")],
                "nodes":[{"target":"torch.ops.aten.flatten.using_ints","inputs":[
                    {"name":"self","arg":tensor("x"),"kind":1},
                    {"name":"start_dim","arg":{"as_int":start},"kind":1},
                    {"name":"end_dim","arg":{"as_int":end},"kind":1}],
                    "outputs":[tensor("y")],"metadata":{},"name":"flatten"}],
                "tensor_values":{"x":dense_meta(7,&shape),"y":dense_meta(7,&output)},
                "sym_int_values":{}, "sym_bool_values":{}
            }),
            json!({
                "input_specs":[{"user_input":{"arg":tensor("x")}}],
                "output_specs":[{"user_output":{"arg":tensor("y")}}]
            }),
            Some(vec!["x"]),
        );
        let mut b = Pt2FixtureBuilder::new("package/");
        b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
        let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
        let nodes = imported.graph().nodes();
        assert_eq!(nodes.len(), 1);
        let node = nodes.values().next().unwrap();
        if let Some(axis) = axis {
            assert_eq!(node.op_type, "Flatten");
            assert_eq!(
                node.attr("axis").and_then(nxrt_ir::Attribute::as_int),
                Some(axis)
            );
        } else {
            assert_eq!(node.op_type, "Reshape");
        }
        let shape = shape.map(|d| d as usize);
        let data: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|v| v as f32)
            .collect();
        let x = Tensor::from_f32(&shape, &data).unwrap();
        let outs = native_cpu_session(imported).run(&[("x", &x)]).unwrap();
        assert_eq!(
            outs[0].shape,
            output.iter().map(|&v| v as usize).collect::<Vec<_>>()
        );
        assert_eq!(outs[0].to_vec_f32(), data);
    }
}

#[test]
fn boolean_selection_flattens_only_full_masks_and_expands_only_for_broadcast() {
    for (index, axis, xs, ms, expands, expected) in [
        (true, 0, vec![2, 2], vec![2, 2], 0, vec![1., 4.]),
        (true, 0, vec![2, 2, 2], vec![2, 2], 0, vec![1., 2., 7., 8.]),
        (
            true,
            0,
            vec![2, 2, 1, 2],
            vec![2, 2],
            0,
            vec![1., 2., 7., 8.],
        ),
        (true, 0, vec![2, 2], vec![2, 2], 0, vec![]),
        (true, 1, vec![2, 2, 2], vec![2, 2], 0, vec![1., 4., 5., 8.]),
        (
            true,
            1,
            vec![2, 2, 2, 1],
            vec![2, 2],
            0,
            vec![1., 4., 5., 8.],
        ),
        (
            true,
            2,
            vec![1, 2, 2, 2],
            vec![2, 2],
            0,
            vec![1., 4., 5., 8.],
        ),
        (true, 1, vec![0, 2, 2, 1], vec![2, 2], 0, vec![]),
        (false, 0, vec![2], vec![2], 0, vec![1.]),
        (false, 0, vec![2, 2], vec![2], 1, vec![1., 3.]),
        (false, 0, vec![2, 1], vec![1, 2], 2, vec![1., 2.]),
    ] {
        let tensor = |name: &str| json!({"as_tensor":{"name":name}});
        let (target, mask_arg) = if index {
            let mut indices = vec![json!({"as_none":true}); axis];
            indices.push(tensor("mask"));
            (
                "torch.ops.aten.index.Tensor",
                json!({"name":"indices","arg":{"as_optional_tensors":indices},"kind":1}),
            )
        } else {
            (
                "torch.ops.aten.masked_select.default",
                json!({"name":"mask","arg":tensor("mask"),"kind":1}),
            )
        };
        let partial = index && xs.len() > ms.len();
        let output = if partial {
            [&xs[..axis], &[2][..], &xs[axis + ms.len()..]].concat()
        } else {
            vec![expected.len() as i64]
        };
        let ep = wrap_ep(
            json!({
                "inputs":[tensor("x"),tensor("mask")], "outputs":[tensor("y")],
                "nodes":[{"target":target,"inputs":[
                    {"name":"self","arg":tensor("x"),"kind":1},
                    mask_arg],
                    "outputs":[tensor("y")],"metadata":{},"name":"select"}],
                "tensor_values":{"x":dense_meta(7,&xs),"mask":dense_meta(12,&ms),"y":dense_meta(7,&output)},
                "sym_int_values":{}, "sym_bool_values":{}
            }),
            json!({
                "input_specs":(["x","mask"].map(|n| json!({"user_input":{"arg":tensor(n)}}))),
                "output_specs":[{"user_output":{"arg":tensor("y")}}]
            }),
            Some(vec!["x", "mask"]),
        );
        let mut b = Pt2FixtureBuilder::new("package/");
        b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
        let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
        let nodes = imported.graph().nodes();
        assert_eq!(
            nodes.values().filter(|n| n.op_type == "Expand").count(),
            expands
        );
        if partial {
            if xs.contains(&0) {
                assert!(
                    !nodes
                        .values()
                        .any(|n| matches!(n.op_type.as_str(), "NonZero" | "GatherND"))
                );
            } else {
                assert_eq!(nodes.len(), 3);
            }
            assert!(nodes.values().any(|n| n.op_type == "Compress"
                && matches!(n.attr("axis"), Some(nxrt_ir::Attribute::Int(n)) if *n == axis as i64)));
        } else {
            assert!(
                nodes
                    .values()
                    .any(|n| n.op_type == "Compress" && n.attr("axis").is_none())
            );
            if index {
                assert_eq!(nodes.len(), 2);
            } else if expands == 0 {
                assert_eq!(nodes.len(), 1);
            }
        }
        let mut session = native_cpu_session(imported);
        let xs: Vec<_> = xs.iter().map(|&n| n as usize).collect();
        let x = Tensor::from_f32(
            &xs,
            &[1., 2., 3., 4., 5., 6., 7., 8.][..xs.iter().product()],
        )
        .unwrap();
        let mask = Tensor::from_raw(
            DataType::Bool,
            ms.iter().map(|&n| n as usize).collect(),
            if expected.is_empty() && !partial {
                &[0; 4]
            } else if index {
                &[1, 0, 0, 1]
            } else {
                &[1, 0]
            },
        )
        .unwrap();
        let outs = session.run(&[("x", &x), ("mask", &mask)]).unwrap();
        assert_eq!(
            outs[0].shape,
            output.iter().map(|&d| d as usize).collect::<Vec<_>>()
        );
        assert_eq!(outs[0].to_vec_f32(), expected);
    }
}

#[test]
fn opset29_imports_private_gates_and_floor_remainders() {
    let tensor = |name: &str| json!({"as_tensor":{"name":name}});
    let arg = |name: &str, value: &str| json!({"name":name,"arg":tensor(value),"kind":1});
    let node = |target: &str, inputs: Vec<Value>, name: &str| {
        json!({
            "target":target, "inputs":inputs, "outputs":[tensor(name)], "metadata":{}, "name":name
        })
    };
    let inputs = ["a", "b"];
    let outputs = ["product", "rem", "prims_rem", "python_mod", "trunc"];
    let meta = inputs
        .into_iter()
        .chain(outputs)
        .chain(["gate"])
        .map(|name| (name.to_string(), dense_meta(7, &[4])))
        .collect::<serde_json::Map<_, _>>();
    let ep = wrap_ep(
        json!({
            "inputs":inputs.map(tensor), "outputs":outputs.map(tensor),
            "nodes":[
                node("torch.ops.aten.silu.default", vec![arg("self","a")], "gate"),
                node("torch.ops.aten.mul.Tensor", vec![arg("self","b"),arg("other","gate")],"product"),
                node("torch.ops.aten.remainder.Tensor", vec![arg("self","a"),arg("other","b")],"rem"),
                node("torch.ops.prims.remainder.default", vec![arg("a","a"),arg("b","b")],"prims_rem"),
                node("operator.mod", vec![arg("a","a"),arg("b","b")],"python_mod"),
                node("torch.ops.aten.fmod.Tensor", vec![arg("self","a"),arg("other","b")],"trunc")
            ],
            "tensor_values":meta, "sym_int_values":{}, "sym_bool_values":{}
        }),
        json!({
            "input_specs": inputs.map(|n| json!({"user_input":{"arg":tensor(n)}})),
            "output_specs": outputs.map(|n| json!({"user_output":{"arg":tensor(n)}}))
        }),
        Some(inputs.to_vec()),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let ops: Vec<_> = imported
        .graph()
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert!(ops.contains(&"SwiGLU"), "{ops:?}");
    assert!(
        !ops.iter()
            .any(|op| matches!(*op, "Swish" | "Xor" | "Less" | "And")),
        "{ops:?}"
    );
    let mut session = native_cpu_session(imported);
    let a = [-3.5_f32, 5.5, -4., 4.];
    let b = [2., -2., 2., -2.];
    let outs = session
        .run(&[
            ("a", &Tensor::from_f32(&[4], &a).unwrap()),
            ("b", &Tensor::from_f32(&[4], &b).unwrap()),
        ])
        .unwrap();
    let want: Vec<_> = a
        .into_iter()
        .zip(b)
        .map(|(x, y)| x / (1. + (-x).exp()) * y)
        .collect();
    assert_close(&outs[0].to_vec_f32(), &want, 1e-5);
    for (output, expected) in outs[1..].iter().zip([
        [0.5_f32, -0.5, -0., 0.],
        [0.5, -0.5, -0., 0.],
        [0.5, -0.5, 0., -0.],
        [-1.5, 1.5, -0., 0.],
    ]) {
        assert_eq!(
            output
                .to_vec_f32()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected.map(f32::to_bits)
        );
    }
}

#[test]
fn exact_int64_floor_div_float_rem_complex_mul_and_bool_ops() {
    let big_i64: i64 = (1i64 << 53) + 1;
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "a_i64"}},
                {"as_tensor": {"name": "f_a"}},
                {"as_tensor": {"name": "f_b"}},
                {"as_tensor": {"name": "c_a"}},
                {"as_tensor": {"name": "c_b"}},
                {"as_tensor": {"name": "b_a"}},
                {"as_tensor": {"name": "b_b"}},
                {"as_tensor": {"name": "f_truth"}},
                {"as_tensor": {"name": "empty_f"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "big_sum"}},
                {"as_tensor": {"name": "signed_fdiv"}},
                {"as_tensor": {"name": "float_fdiv"}},
                {"as_tensor": {"name": "float_rem"}},
                {"as_tensor": {"name": "c_prod"}},
                {"as_tensor": {"name": "b_add"}},
                {"as_tensor": {"name": "b_mul"}},
                {"as_tensor": {"name": "truth_all"}},
                {"as_tensor": {"name": "empty_all"}},
                {"as_tensor": {"name": "empty_any"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.add.Scalar",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "a_i64"}}, "kind": 1},
                        {"name": "other", "arg": {"as_int": big_i64}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "big_sum"}}],
                    "metadata": {},
                    "name": "big_sum"
                },
                {
                    "target": "torch.ops.aten.floor_divide.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "a_i64"}}, "kind": 1},
                        {"name": "other", "arg": {"as_int": 2}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "signed_fdiv"}}],
                    "metadata": {},
                    "name": "signed_fdiv"
                },
                {
                    "target": "torch.ops.aten.floor_divide.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "f_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "f_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "float_fdiv"}}],
                    "metadata": {},
                    "name": "float_fdiv"
                },
                {
                    "target": "torch.ops.aten.remainder.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "f_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "f_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "float_rem"}}],
                    "metadata": {},
                    "name": "float_rem"
                },
                {
                    "target": "torch.ops.aten.mul.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "c_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "c_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "c_prod"}}],
                    "metadata": {},
                    "name": "c_prod"
                },
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "b_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "b_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "b_add"}}],
                    "metadata": {},
                    "name": "b_add"
                },
                {
                    "target": "torch.ops.aten.mul.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "b_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "b_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "b_mul"}}],
                    "metadata": {},
                    "name": "b_mul"
                },
                {
                    "target": "torch.ops.aten.all.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "f_truth"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "truth_all"}}],
                    "metadata": {},
                    "name": "truth_all"
                },
                {
                    "target": "torch.ops.aten.all.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "empty_f"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "empty_all"}}],
                    "metadata": {},
                    "name": "empty_all"
                },
                {
                    "target": "torch.ops.aten.any.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "empty_f"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "empty_any"}}],
                    "metadata": {},
                    "name": "empty_any"
                }
            ],
            "tensor_values": {
                "a_i64": dense_meta(5, &[2]),
                "f_a": dense_meta(7, &[2]),
                "f_b": dense_meta(7, &[2]),
                "c_a": dense_meta(10, &[1]),
                "c_b": dense_meta(10, &[1]),
                "b_a": dense_meta(12, &[2]),
                "b_b": dense_meta(12, &[2]),
                "f_truth": dense_meta(7, &[2]),
                "empty_f": dense_meta(7, &[0]),
                "big_sum": dense_meta(5, &[2]),
                "signed_fdiv": dense_meta(5, &[2]),
                "float_fdiv": dense_meta(7, &[2]),
                "float_rem": dense_meta(7, &[2]),
                "c_prod": dense_meta(10, &[1]),
                "b_add": dense_meta(12, &[2]),
                "b_mul": dense_meta(12, &[2]),
                "truth_all": dense_meta(12, &[]),
                "empty_all": dense_meta(12, &[]),
                "empty_any": dense_meta(12, &[])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "a_i64"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "f_a"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "f_b"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "c_a"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "c_b"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "b_a"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "b_b"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "f_truth"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "empty_f"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "big_sum"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "signed_fdiv"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "float_fdiv"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "float_rem"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "c_prod"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "b_add"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "b_mul"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "truth_all"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "empty_all"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "empty_any"}}}}
            ]
        }),
        Some(vec![
            "a_i64", "f_a", "f_b", "c_a", "c_b", "b_a", "b_b", "f_truth", "empty_f",
        ]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let mut session = native_cpu_session(imported);

    let a_i64 = Tensor::from_i64(&[2], &[-7, 0]).unwrap();
    let f_a = Tensor::from_f32(&[2], &[-3.5, 5.5]).unwrap();
    let f_b = Tensor::from_f32(&[2], &[2.0, -2.0]).unwrap();
    // (1 + 2i) * (3 + 4i) = (3 - 8) + (4 + 6)i = -5 + 10i
    let c_a = Tensor::from_f32(&[1, 2], &[1.0, 2.0]).unwrap();
    let c_b = Tensor::from_f32(&[1, 2], &[3.0, 4.0]).unwrap();
    let b_a = Tensor::from_raw(DataType::Bool, vec![2], &[1, 0]).unwrap();
    let b_b = Tensor::from_raw(DataType::Bool, vec![2], &[1, 1]).unwrap();
    let f_truth = Tensor::from_f32(&[2], &[0.5, -0.25]).unwrap();
    let empty_f = Tensor::from_f32(&[0], &[]).unwrap();

    let outs = session
        .run(&[
            ("a_i64", &a_i64),
            ("f_a", &f_a),
            ("f_b", &f_b),
            ("c_a", &c_a),
            ("c_b", &c_b),
            ("b_a", &b_a),
            ("b_b", &b_b),
            ("f_truth", &f_truth),
            ("empty_f", &empty_f),
        ])
        .unwrap();

    assert_eq!(outs[0].to_vec_i64(), vec![big_i64 - 7, big_i64]);
    assert_eq!(outs[1].to_vec_i64(), vec![-4, 0]);
    assert_close(&outs[2].to_vec_f32(), &[-2.0, -3.0], 1e-5);
    assert_close(&outs[3].to_vec_f32(), &[0.5, -0.5], 1e-5);
    assert_close(&outs[4].to_vec_f32(), &[-5.0, 10.0], 1e-5);
    assert_eq!(outs[5].as_bytes(), &[1, 1]);
    assert_eq!(outs[6].as_bytes(), &[1, 0]);
    assert_eq!(outs[7].as_bytes(), &[1]); // all([0.5, -0.25]) == True
    assert_eq!(outs[8].as_bytes(), &[1]); // all([]) == True
    assert_eq!(outs[9].as_bytes(), &[0]); // any([]) == False
}

#[test]
fn views_negative_indices_scatter_reduce_index_put_and_uint8_mask() {
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "empty3d"}},
                {"as_tensor": {"name": "vec4"}},
                {"as_tensor": {"name": "sc_dst"}},
                {"as_tensor": {"name": "sc_idx"}},
                {"as_tensor": {"name": "sc_big_src"}},
                {"as_tensor": {"name": "ip_dst"}},
                {"as_tensor": {"name": "ip_idx"}},
                {"as_tensor": {"name": "ip_vals"}},
                {"as_tensor": {"name": "u8_mask"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "flat_empty"}},
                {"as_tensor": {"name": "narrow_neg"}},
                {"as_tensor": {"name": "sel_scat_neg"}},
                {"as_tensor": {"name": "roll_neg"}},
                {"as_tensor": {"name": "sc_mean_inc"}},
                {"as_tensor": {"name": "sc_sum_exc"}},
                {"as_tensor": {"name": "ip_out"}},
                {"as_tensor": {"name": "mask_out"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.flatten.using_ints",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "empty3d"}}, "kind": 1},
                        {"name": "start_dim", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "end_dim", "arg": {"as_int": 2}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "flat_empty"}}],
                    "metadata": {},
                    "name": "flat_empty"
                },
                {
                    "target": "torch.ops.aten.narrow.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "vec4"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": -1}, "kind": 1},
                        {"name": "start", "arg": {"as_int": -1}, "kind": 1},
                        {"name": "length", "arg": {"as_int": 1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "narrow_neg"}}],
                    "metadata": {},
                    "name": "narrow_neg"
                },
                {
                    "target": "torch.ops.aten.scalar_tensor.default",
                    "inputs": [
                        {"name": "s", "arg": {"as_float": 99.0}, "kind": 1},
                        {"name": "dtype", "arg": {"as_scalar_type": 7}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "ninety_nine"}}],
                    "metadata": {},
                    "name": "c99"
                },
                {
                    "target": "torch.ops.aten.select_scatter.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "vec4"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "ninety_nine"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": -1}, "kind": 1},
                        {"name": "index", "arg": {"as_int": -1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "sel_scat_neg"}}],
                    "metadata": {},
                    "name": "sel_scat_neg"
                },
                {
                    "target": "torch.ops.aten.roll.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "vec4"}}, "kind": 1},
                        {"name": "shifts", "arg": {"as_ints": [1]}, "kind": 1},
                        {"name": "dims", "arg": {"as_ints": [-1]}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "roll_neg"}}],
                    "metadata": {},
                    "name": "roll_neg"
                },
                {
                    "target": "torch.ops.aten.scatter_reduce.two",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "sc_dst"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1},
                        {"name": "index", "arg": {"as_tensor": {"name": "sc_idx"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "sc_big_src"}}, "kind": 1},
                        {"name": "reduce", "arg": {"as_string": "mean"}, "kind": 1},
                        {"name": "include_self", "arg": {"as_bool": true}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "sc_mean_inc"}}],
                    "metadata": {},
                    "name": "sc_mean_inc"
                },
                {
                    "target": "torch.ops.aten.scatter_reduce.two",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "sc_dst"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1},
                        {"name": "index", "arg": {"as_tensor": {"name": "sc_idx"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "sc_big_src"}}, "kind": 1},
                        {"name": "reduce", "arg": {"as_string": "sum"}, "kind": 1},
                        {"name": "include_self", "arg": {"as_bool": false}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "sc_sum_exc"}}],
                    "metadata": {},
                    "name": "sc_sum_exc"
                },
                {
                    "target": "torch.ops.aten.index_put.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "ip_dst"}}, "kind": 1},
                        {"name": "indices", "arg": {"as_optional_tensors": [
                            {"as_none": true},
                            {"as_tensor": {"name": "ip_idx"}}
                        ]}, "kind": 1},
                        {"name": "values", "arg": {"as_tensor": {"name": "ip_vals"}}, "kind": 1},
                        {"name": "accumulate", "arg": {"as_bool": false}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "ip_out"}}],
                    "metadata": {},
                    "name": "ip_out"
                },
                {
                    "target": "torch.ops.aten.index.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "vec4"}}, "kind": 1},
                        {"name": "indices", "arg": {"as_optional_tensors": [
                            {"as_tensor": {"name": "u8_mask"}}
                        ]}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "mask_out"}}],
                    "metadata": {},
                    "name": "mask_out"
                }
            ],
            "tensor_values": {
                "empty3d": dense_meta(7, &[0, 2, 3]),
                "vec4": dense_meta(7, &[4]),
                "sc_dst": dense_meta(7, &[3]),
                "sc_idx": dense_meta(5, &[2]),
                "sc_big_src": dense_meta(7, &[4]),
                "ip_dst": dense_meta(7, &[2, 3]),
                "ip_idx": dense_meta(5, &[2]),
                "ip_vals": dense_meta(7, &[2, 2]),
                "u8_mask": dense_meta(1, &[4]),
                "ninety_nine": dense_meta(7, &[]),
                "flat_empty": dense_meta(7, &[0, 6]),
                "narrow_neg": dense_meta(7, &[1]),
                "sel_scat_neg": dense_meta(7, &[4]),
                "roll_neg": dense_meta(7, &[4]),
                "sc_mean_inc": dense_meta(7, &[3]),
                "sc_sum_exc": dense_meta(7, &[3]),
                "ip_out": dense_meta(7, &[2, 3]),
                "mask_out": dense_meta(7, &[2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "empty3d"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "vec4"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "sc_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "sc_idx"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "sc_big_src"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "ip_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "ip_idx"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "ip_vals"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "u8_mask"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "flat_empty"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "narrow_neg"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "sel_scat_neg"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "roll_neg"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "sc_mean_inc"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "sc_sum_exc"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "ip_out"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "mask_out"}}}}
            ]
        }),
        Some(vec![
            "empty3d",
            "vec4",
            "sc_dst",
            "sc_idx",
            "sc_big_src",
            "ip_dst",
            "ip_idx",
            "ip_vals",
            "u8_mask",
        ]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let mut session = native_cpu_session(imported);

    let empty3d = Tensor::from_f32(&[0, 2, 3], &[]).unwrap();
    let vec4 = Tensor::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    let sc_dst = Tensor::from_f32(&[3], &[10.0, 20.0, 30.0]).unwrap();
    let sc_idx = Tensor::from_i64(&[2], &[0, 0]).unwrap();
    // Oversized src [4] -> first 2 elements [2.0, 6.0] scatter into index 0.
    let sc_big_src = Tensor::from_f32(&[4], &[2.0, 6.0, 999.0, 999.0]).unwrap();
    let ip_dst = Tensor::from_f32(&[2, 3], &[0.0; 6]).unwrap();
    let ip_idx = Tensor::from_i64(&[2], &[0, 2]).unwrap();
    // Row 0 -> cols (0, 2) = [1, 2]; Row 1 -> cols (0, 2) = [3, 4]
    let ip_vals = Tensor::from_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let u8_mask = Tensor::from_raw(DataType::Uint8, vec![4], &[0, 1, 0, 1]).unwrap();

    let outs = session
        .run(&[
            ("empty3d", &empty3d),
            ("vec4", &vec4),
            ("sc_dst", &sc_dst),
            ("sc_idx", &sc_idx),
            ("sc_big_src", &sc_big_src),
            ("ip_dst", &ip_dst),
            ("ip_idx", &ip_idx),
            ("ip_vals", &ip_vals),
            ("u8_mask", &u8_mask),
        ])
        .unwrap();

    assert_eq!(outs[0].shape, vec![0, 6]);
    assert_close(&outs[1].to_vec_f32(), &[40.0], 1e-5);
    assert_close(&outs[2].to_vec_f32(), &[10.0, 20.0, 30.0, 99.0], 1e-5);
    assert_close(&outs[3].to_vec_f32(), &[40.0, 10.0, 20.0, 30.0], 1e-5);
    // mean(include_self=true): idx 0 = (10 + 2 + 6)/3 = 6.0, untouched [20, 30]
    assert_close(&outs[4].to_vec_f32(), &[6.0, 20.0, 30.0], 1e-5);
    // sum(include_self=false): idx 0 = 2 + 6 = 8.0, untouched [20, 30]
    assert_close(&outs[5].to_vec_f32(), &[8.0, 20.0, 30.0], 1e-5);
    assert_close(&outs[6].to_vec_f32(), &[1.0, 0.0, 2.0, 3.0, 0.0, 4.0], 1e-5);
    assert_close(&outs[7].to_vec_f32(), &[20.0, 40.0], 1e-5);
}

#[test]
fn sdpa_signed_scale_fully_masked_rows_and_live_aux_outputs() {
    // 1. 3-D SDPA fallback with negative scale + fully masked row + live native_group_norm stats.
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}},
                {"as_tensor": {"name": "mask"}},
                {"as_tensor": {"name": "gn_x"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "sdpa_out"}},
                {"as_tensor": {"name": "gn_y"}},
                {"as_tensor": {"name": "gn_mean"}},
                {"as_tensor": {"name": "gn_rstd"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_tensor": {"name": "mask"}}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": -1.0}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "sdpa_out"}}],
                    "metadata": {},
                    "name": "sdpa_neg"
                },
                {
                    "target": "torch.ops.aten.native_group_norm.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "gn_x"}}, "kind": 1},
                        {"name": "weight", "arg": {"as_none": true}, "kind": 1},
                        {"name": "bias", "arg": {"as_none": true}, "kind": 1},
                        {"name": "N", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "C", "arg": {"as_int": 2}, "kind": 1},
                        {"name": "HxW", "arg": {"as_int": 2}, "kind": 1},
                        {"name": "group", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "eps", "arg": {"as_float": 0.0}, "kind": 1}
                    ],
                    "outputs": [
                        {"as_tensor": {"name": "gn_y"}},
                        {"as_tensor": {"name": "gn_mean"}},
                        {"as_tensor": {"name": "gn_rstd"}}
                    ],
                    "metadata": {},
                    "name": "gn"
                }
            ],
            "tensor_values": {
                "q": dense_meta(7, &[1, 2, 2]),
                "k": dense_meta(7, &[1, 2, 2]),
                "v": dense_meta(7, &[1, 2, 2]),
                "mask": dense_meta(12, &[2, 2]),
                "gn_x": dense_meta(7, &[1, 2, 2]),
                "sdpa_out": dense_meta(7, &[1, 2, 2]),
                "gn_y": dense_meta(7, &[1, 2, 2]),
                "gn_mean": dense_meta(7, &[1, 1]),
                "gn_rstd": dense_meta(7, &[1, 1])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "mask"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "gn_x"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "sdpa_out"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_mean"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_rstd"}}}}
            ]
        }),
        Some(vec!["q", "k", "v", "mask", "gn_x"]),
    );

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let mut session = native_cpu_session(imported);

    let q = Tensor::from_f32(&[1, 2, 2], &[1.0, 0.0, 1.0, 0.0]).unwrap();
    let k = Tensor::from_f32(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let v = Tensor::from_f32(&[1, 2, 2], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    // Row 0 fully masked (all false -> zero output, no NaN); Row 1 unmasked (all true, scale=-1.0).
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 2], &[0, 0, 1, 1]).unwrap();
    // gn_x = [1, 3, 5, 7] -> mean = 4.0, var = 5.0, rstd = 1/sqrt(5)
    let gn_x = Tensor::from_f32(&[1, 2, 2], &[1.0, 3.0, 5.0, 7.0]).unwrap();

    let outs = session
        .run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("mask", &mask),
            ("gn_x", &gn_x),
        ])
        .unwrap();
    let sdpa_vals = outs[0].to_vec_f32();
    assert!(
        sdpa_vals.iter().all(|v| v.is_finite()),
        "no NaNs: {sdpa_vals:?}"
    );
    assert_close(&sdpa_vals[0..2], &[0.0, 0.0], 1e-5);
    assert_close(&outs[2].to_vec_f32(), &[4.0], 1e-4);
    assert_close(&outs[3].to_vec_f32(), &[1.0 / 5.0_f32.sqrt()], 1e-4);
}

#[test]
fn flash_dead_slots_efficient_attn_negative_scale_and_cpu_flash_lse() {
    // 1. Flash attention with serialized named-tuple dead slots 1..=8 uses native Attention
    //    and succeeds without rejecting dead slots.
    let flash_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten._scaled_dot_product_flash_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "y"}},
                    {"as_tensor": {"name": "dead_lse"}},
                    {"as_tensor": {"name": "dead_cum_q"}},
                    {"as_tensor": {"name": "dead_cum_k"}},
                    {"as_sym_int": {"as_name": "dead_max_q"}},
                    {"as_sym_int": {"as_name": "dead_max_k"}},
                    {"as_tensor": {"name": "dead_rng"}},
                    {"as_tensor": {"name": "dead_unused"}},
                    {"as_tensor": {"name": "dead_debug"}}
                ],
                "metadata": {},
                "name": "flash"
            }],
            "tensor_values": {
                "q": dense_meta(7, &[1, 1, 2, 2]),
                "k": dense_meta(7, &[1, 1, 2, 2]),
                "v": dense_meta(7, &[1, 1, 2, 2]),
                "y": dense_meta(7, &[1, 1, 2, 2]),
                "dead_lse": dense_meta(7, &[1, 1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model(
        "model",
        &flash_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let ops: Vec<&str> = imp
        .graph()
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(ops, vec!["Attention"]);

    // 2. Efficient attention forwards attn_bias at slot 3 and honors dropout_p/is_causal/scale
    //    at slots 5/6/7; 4-D negative scale routes away from native Attention; CPU flash zeroes
    //    live logsumexp on all-masked rows.
    let combo_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}},
                {"as_tensor": {"name": "bias"}},
                {"as_tensor": {"name": "mask"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "eff_y"}},
                {"as_tensor": {"name": "neg_y"}},
                {"as_tensor": {"name": "cpu_y"}},
                {"as_tensor": {"name": "cpu_lse"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten._scaled_dot_product_efficient_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "attn_bias", "arg": {"as_tensor": {"name": "bias"}}, "kind": 1},
                        {"name": "compute_log_sumexp", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": 1.0}, "kind": 2}
                    ],
                    "outputs": [
                        {"as_tensor": {"name": "eff_y"}},
                        {"as_tensor": {"name": "eff_dead_lse"}},
                        {"as_tensor": {"name": "eff_dead_seed"}},
                        {"as_tensor": {"name": "eff_dead_off"}}
                    ],
                    "metadata": {},
                    "name": "eff_attn"
                },
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": -1.0}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "neg_y"}}],
                    "metadata": {},
                    "name": "neg_sdpa"
                },
                {
                    "target": "torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_tensor": {"name": "mask"}}, "kind": 2}
                    ],
                    "outputs": [
                        {"as_tensor": {"name": "cpu_y"}},
                        {"as_tensor": {"name": "cpu_lse"}}
                    ],
                    "metadata": {},
                    "name": "cpu_flash"
                }
            ],
            "tensor_values": {
                "q": dense_meta(7, &[1, 1, 2, 2]),
                "k": dense_meta(7, &[1, 1, 2, 2]),
                "v": dense_meta(7, &[1, 1, 2, 2]),
                "bias": dense_meta(7, &[1, 1, 2, 2]),
                "mask": dense_meta(7, &[1, 1, 2, 2]),
                "eff_y": dense_meta(7, &[1, 1, 2, 2]),
                "neg_y": dense_meta(7, &[1, 1, 2, 2]),
                "cpu_y": dense_meta(7, &[1, 1, 2, 2]),
                "cpu_lse": dense_meta(7, &[1, 1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "bias"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "mask"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "eff_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "neg_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "cpu_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "cpu_lse"}}}}
            ]
        }),
        Some(vec!["q", "k", "v", "bias", "mask"]),
    );
    let mut b2 = Pt2FixtureBuilder::new("package/");
    b2.add_model(
        "model",
        &combo_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp2 = import_pt2_bytes(&b2.build(), &ImportOptions::default()).unwrap();
    let mut sess = native_cpu_session(imp2);

    let q = Tensor::from_f32(&[1, 1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let k = Tensor::from_f32(&[1, 1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let v = Tensor::from_f32(&[1, 1, 2, 2], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    // Large bias on col 1 forces row 0 to select v[1] = [30, 40] cleanly.
    let bias = Tensor::from_f32(&[1, 1, 2, 2], &[0.0, 100.0, 100.0, 0.0]).unwrap();
    // Row 0 all -inf -> cpu_y[0] == [0, 0] and cpu_lse[0] == 0.0!
    let mask = Tensor::from_f32(
        &[1, 1, 2, 2],
        &[f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, 0.0],
    )
    .unwrap();
    let outs = sess
        .run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("bias", &bias),
            ("mask", &mask),
        ])
        .unwrap();
    assert_close(&outs[0].to_vec_f32(), &[30.0, 40.0, 10.0, 20.0], 1e-4);
    assert!(outs[1].to_vec_f32().iter().all(|x| x.is_finite()));
    assert_close(&outs[2].to_vec_f32()[0..2], &[0.0, 0.0], 1e-5);
    assert_close(&outs[3].to_vec_f32()[0..1], &[0.0], 1e-5);
    assert!(outs[3].to_vec_f32()[1].is_finite());

    // 3. FP16 SDPA fallback computes in Float32 opmath so large Q/K magnitudes don't overflow
    //    intermediate FP16 products (400 * 400 = 160000 > 65504 FP16 max, scaled by -1e-4 -> -16).
    let fp16_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.scaled_dot_product_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                    {"name": "scale", "arg": {"as_float": -1e-4}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "fp16_sdpa"
            }],
            "tensor_values": {
                "q": dense_meta(6, &[1, 1, 1, 2]),
                "k": dense_meta(6, &[1, 1, 2, 2]),
                "v": dense_meta(6, &[1, 1, 2, 2]),
                "y": dense_meta(6, &[1, 1, 1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut b3 = Pt2FixtureBuilder::new("package/");
    b3.add_model(
        "model",
        &fp16_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp3 = import_pt2_bytes(&b3.build(), &ImportOptions::default()).unwrap();
    let mut sess3 = native_cpu_session(imp3);
    let f16_bits_to_f32 = |h: u16| -> f32 {
        let s = ((h >> 15) as u32) << 31;
        let e = ((h >> 10) & 0x1F) as u32;
        let m = (h & 0x3FF) as u32;
        let bits = match e {
            0 if m == 0 => s,
            0 => {
                let mut frac = m;
                let mut exp = 127 - 14;
                while (frac & 0x400) == 0 {
                    frac <<= 1;
                    exp -= 1;
                }
                s | (exp << 23) | ((frac & 0x3FF) << 13)
            }
            31 => s | (0xFF << 23) | (m << 13),
            _ => s | ((e + 112) << 23) | (m << 13),
        };
        f32::from_bits(bits)
    };
    let u16s_to_bytes =
        |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    // IEEE-754 f16 bit patterns: 400.0 = 0x5E40, 0.0 = 0x0000, 1.0 = 0x3C00, 2.0 = 0x4000,
    // 10.0 = 0x4900, 20.0 = 0x4D00.
    let q16 = Tensor::from_raw(
        DataType::Float16,
        vec![1, 1, 1, 2],
        &u16s_to_bytes(&[0x5E40, 0x0000]),
    )
    .unwrap();
    let k16 = Tensor::from_raw(
        DataType::Float16,
        vec![1, 1, 2, 2],
        &u16s_to_bytes(&[0x5E40, 0x0000, 0x0000, 0x0000]),
    )
    .unwrap();
    let v16 = Tensor::from_raw(
        DataType::Float16,
        vec![1, 1, 2, 2],
        &u16s_to_bytes(&[0x3C00, 0x4000, 0x4900, 0x4D00]),
    )
    .unwrap();
    let out16 = sess3.run(&[("q", &q16), ("k", &k16), ("v", &v16)]).unwrap();
    // Score 0 = -16.0, Score 1 = 0.0 -> weight on v[1] = [10, 20] is ~1.0 (not NaN from FP16 inf!).
    let vals16: Vec<f32> = out16[0]
        .as_bytes()
        .chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    assert!(vals16.iter().all(|x| x.is_finite()), "got {vals16:?}");
    assert_close(&vals16, &[10.0, 20.0], 0.1);
}

#[test]
fn math_alpha_empty_dims_int8_scatter_gn_and_complex_copy() {
    let big_alpha: i64 = 9_007_199_254_740_993; // 2^53 + 1
    let exact_f64: f64 = 1.234_567_890_123_456_7;
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "f_special"}},
                {"as_tensor": {"name": "f_two"}},
                {"as_tensor": {"name": "b_x"}},
                {"as_tensor": {"name": "b_y"}},
                {"as_tensor": {"name": "i64_x"}},
                {"as_tensor": {"name": "i64_y"}},
                {"as_tensor": {"name": "truth_in"}},
                {"as_tensor": {"name": "i8_dst"}},
                {"as_tensor": {"name": "i8_idx"}},
                {"as_tensor": {"name": "i8_src"}},
                {"as_tensor": {"name": "gn_empty"}},
                {"as_tensor": {"name": "c_dst"}},
                {"as_tensor": {"name": "r_src"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "fdiv_special"}},
                {"as_tensor": {"name": "b_add_false"}},
                {"as_tensor": {"name": "i64_big_alpha"}},
                {"as_tensor": {"name": "all_empty_dim"}},
                {"as_tensor": {"name": "any_empty_dim"}},
                {"as_tensor": {"name": "i8_sc_mean"}},
                {"as_tensor": {"name": "gn_y"}},
                {"as_tensor": {"name": "gn_mean"}},
                {"as_tensor": {"name": "gn_rstd"}},
                {"as_tensor": {"name": "int_isnan"}},
                {"as_tensor": {"name": "int_isinf"}},
                {"as_tensor": {"name": "int_isfinite"}},
                {"as_tensor": {"name": "c_copied"}},
                {"as_float": exact_f64}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.floor_divide.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "f_special"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "f_two"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "fdiv_special"}}],
                    "metadata": {},
                    "name": "fdiv_special"
                },
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "b_x"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "b_y"}}, "kind": 1},
                        {"name": "alpha", "arg": {"as_bool": false}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "b_add_false"}}],
                    "metadata": {},
                    "name": "b_add_false"
                },
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "i64_x"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "i64_y"}}, "kind": 1},
                        {"name": "alpha", "arg": {"as_int": big_alpha}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "i64_big_alpha"}}],
                    "metadata": {},
                    "name": "i64_big_alpha"
                },
                {
                    "target": "torch.ops.aten.all.dims",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "truth_in"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_ints": []}, "kind": 1},
                        {"name": "keepdim", "arg": {"as_bool": false}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "all_empty_dim"}}],
                    "metadata": {},
                    "name": "all_empty_dim"
                },
                {
                    "target": "torch.ops.aten.any.dims",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "truth_in"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_ints": []}, "kind": 1},
                        {"name": "keepdim", "arg": {"as_bool": false}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "any_empty_dim"}}],
                    "metadata": {},
                    "name": "any_empty_dim"
                },
                {
                    "target": "torch.ops.aten.scatter_reduce.two",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "i8_dst"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1},
                        {"name": "index", "arg": {"as_tensor": {"name": "i8_idx"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "i8_src"}}, "kind": 1},
                        {"name": "reduce", "arg": {"as_string": "mean"}, "kind": 1},
                        {"name": "include_self", "arg": {"as_bool": false}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "i8_sc_mean"}}],
                    "metadata": {},
                    "name": "i8_sc_mean"
                },
                {
                    "target": "torch.ops.aten.native_group_norm.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "gn_empty"}}, "kind": 1},
                        {"name": "weight", "arg": {"as_none": true}, "kind": 1},
                        {"name": "bias", "arg": {"as_none": true}, "kind": 1},
                        {"name": "N", "arg": {"as_int": 0}, "kind": 1},
                        {"name": "C", "arg": {"as_int": 4}, "kind": 1},
                        {"name": "HxW", "arg": {"as_int": 2}, "kind": 1},
                        {"name": "group", "arg": {"as_int": 2}, "kind": 1},
                        {"name": "eps", "arg": {"as_float": 1e-5}, "kind": 1}
                    ],
                    "outputs": [
                        {"as_tensor": {"name": "gn_y"}},
                        {"as_tensor": {"name": "gn_mean"}},
                        {"as_tensor": {"name": "gn_rstd"}}
                    ],
                    "metadata": {},
                    "name": "gn_empty"
                },
                {
                    "target": "torch.ops.aten.isnan.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "i64_x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "int_isnan"}}],
                    "metadata": {},
                    "name": "int_isnan"
                },
                {
                    "target": "torch.ops.aten.isinf.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "i64_x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "int_isinf"}}],
                    "metadata": {},
                    "name": "int_isinf"
                },
                {
                    "target": "torch.ops.aten.isfinite.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "b_x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "int_isfinite"}}],
                    "metadata": {},
                    "name": "int_isfinite"
                },
                {
                    "target": "torch.ops.aten.copy.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "c_dst"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "r_src"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "c_copied"}}],
                    "metadata": {},
                    "name": "c_copied"
                }
            ],
            "tensor_values": {
                "f_special": dense_meta(7, &[2]),
                "f_two": dense_meta(7, &[2]),
                "b_x": dense_meta(12, &[2]),
                "b_y": dense_meta(12, &[2]),
                "i64_x": dense_meta(5, &[1]),
                "i64_y": dense_meta(5, &[1]),
                "truth_in": dense_meta(7, &[2]),
                "i8_dst": dense_meta(2, &[2]),
                "i8_idx": dense_meta(5, &[256]),
                "i8_src": dense_meta(2, &[256]),
                "gn_empty": dense_meta(7, &[0, 4, 2]),
                "c_dst": dense_meta(10, &[2]),
                "r_src": dense_meta(7, &[2]),
                "fdiv_special": dense_meta(7, &[2]),
                "b_add_false": dense_meta(12, &[2]),
                "i64_big_alpha": dense_meta(5, &[1]),
                "all_empty_dim": dense_meta(12, &[2]),
                "any_empty_dim": dense_meta(12, &[2]),
                "i8_sc_mean": dense_meta(2, &[2]),
                "gn_y": dense_meta(7, &[0, 4, 2]),
                "gn_mean": dense_meta(7, &[0, 2]),
                "gn_rstd": dense_meta(7, &[0, 2]),
                "int_isnan": dense_meta(12, &[1]),
                "int_isinf": dense_meta(12, &[1]),
                "int_isfinite": dense_meta(12, &[2]),
                "c_copied": dense_meta(10, &[2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "f_special"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "f_two"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "b_x"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "b_y"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i64_x"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i64_y"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "truth_in"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i8_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i8_idx"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i8_src"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "gn_empty"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "c_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "r_src"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "fdiv_special"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "b_add_false"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "i64_big_alpha"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "all_empty_dim"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "any_empty_dim"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "i8_sc_mean"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_mean"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_rstd"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "int_isnan"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "int_isinf"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "int_isfinite"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "c_copied"}}}},
                {"user_output": {"arg": {"as_float": exact_f64}}}
            ]
        }),
        Some(vec![
            "f_special",
            "f_two",
            "b_x",
            "b_y",
            "i64_x",
            "i64_y",
            "truth_in",
            "i8_dst",
            "i8_idx",
            "i8_src",
            "gn_empty",
            "c_dst",
            "r_src",
        ]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    assert_eq!(imported.signature.user_outputs[13].dtype, DataType::Float64);

    let src = imported.graph().inputs()[9];
    assert!(
        imported
            .graph()
            .nodes()
            .values()
            .any(|n| n.op_type == "ScatterElements" && n.inputs()[2] == Some(src))
    );
    let mut session = native_cpu_session(imported);

    let f_special = Tensor::from_f32(&[2], &[f32::INFINITY, -0.0]).unwrap();
    let f_two = Tensor::from_f32(&[2], &[2.0, 2.0]).unwrap();
    let b_x = Tensor::from_raw(DataType::Bool, vec![2], &[0, 1]).unwrap();
    let b_y = Tensor::from_raw(DataType::Bool, vec![2], &[1, 1]).unwrap();
    let i64_x = Tensor::from_i64(&[1], &[0]).unwrap();
    let i64_y = Tensor::from_i64(&[1], &[1]).unwrap();
    let truth_in = Tensor::from_f32(&[2], &[0.0, 0.5]).unwrap();
    let i8_dst = Tensor::from_raw(DataType::Int8, vec![2], &[0, 0]).unwrap();
    let i8_idx = Tensor::from_i64(&[256], &[0; 256]).unwrap();
    let mut i8_src_bytes = vec![1u8; 256];
    i8_src_bytes[255] = 3; // sum = 258 -> int8(2), count = 256 -> int8(0) -> guarded to 1 -> 2
    let i8_src = Tensor::from_raw(DataType::Int8, vec![256], &i8_src_bytes).unwrap();
    let gn_empty = Tensor::from_f32(&[0, 4, 2], &[]).unwrap();
    let c_dst = Tensor::from_f32(&[2, 2], &[0.0; 4]).unwrap();
    let r_src = Tensor::from_f32(&[2], &[3.0, 4.0]).unwrap();

    let outs = session
        .run(&[
            ("f_special", &f_special),
            ("f_two", &f_two),
            ("b_x", &b_x),
            ("b_y", &b_y),
            ("i64_x", &i64_x),
            ("i64_y", &i64_y),
            ("truth_in", &truth_in),
            ("i8_dst", &i8_dst),
            ("i8_idx", &i8_idx),
            ("i8_src", &i8_src),
            ("gn_empty", &gn_empty),
            ("c_dst", &c_dst),
            ("r_src", &r_src),
        ])
        .unwrap();

    // floor_divide(+inf, 2) == NaN, floor_divide(-0.0, 2) == -0.0
    let fdiv = outs[0].to_vec_f32();
    assert!(
        fdiv[0].is_nan(),
        "expected NaN for +inf // 2, got {}",
        fdiv[0]
    );
    assert_eq!(fdiv[1].to_bits(), (-0.0f32).to_bits(), "expected -0.0");

    // add(bool, bool, alpha=False) == self
    assert_eq!(outs[1].as_bytes(), &[0, 1]);

    // add(0, 1, alpha=2^53+1) == exact 2^53+1
    assert_eq!(outs[2].to_vec_i64(), vec![big_alpha]);

    // all/any with explicit dim=[] -> elementwise [False, True]
    assert_eq!(outs[3].as_bytes(), &[0, 1]);
    assert_eq!(outs[4].as_bytes(), &[0, 1]);

    // 256 int8 scatter_reduce mean (include_self=false) -> [2, 0] (no div-by-0!)
    assert_eq!(outs[5].as_bytes(), &[2, 0]);

    // Empty-batch native_group_norm -> [0, 4, 2], [0, 2], [0, 2]
    assert_eq!(outs[6].shape, vec![0, 4, 2]);
    assert_eq!(outs[7].shape, vec![0, 2]);
    assert_eq!(outs[8].shape, vec![0, 2]);

    // Integral/bool isnan/isinf/isfinite
    assert_eq!(outs[9].as_bytes(), &[0]);
    assert_eq!(outs[10].as_bytes(), &[0]);
    assert_eq!(outs[11].as_bytes(), &[1, 1]);

    // Complex copy lifts real [3.0, 4.0] -> [[3.0, 0.0], [4.0, 0.0]]
    assert_close(&outs[12].to_vec_f32(), &[3.0, 0.0, 4.0, 0.0], 1e-5);

    // Float scalar UserOutput retains full f64 precision
    assert_eq!(outs[13].dtype, DataType::Float64);
    let out_f64 = f64::from_le_bytes(outs[13].as_bytes().try_into().unwrap());
    assert_eq!(out_f64, exact_f64);

    // Complex-to-real aten.copy.default is explicitly rejected rather than corrupting shape.
    let bad_copy_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "r_dst"}},
                {"as_tensor": {"name": "c_src"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.copy.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "r_dst"}}, "kind": 1},
                    {"name": "src", "arg": {"as_tensor": {"name": "c_src"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "bad_copy"
            }],
            "tensor_values": {
                "r_dst": dense_meta(7, &[2]),
                "c_src": dense_meta(10, &[2]),
                "y": dense_meta(7, &[2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "r_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "c_src"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["r_dst", "c_src"]),
    );
    let mut b_bad = Pt2FixtureBuilder::new("package/");
    b_bad.add_model(
        "model",
        &bad_copy_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b_bad.build(), &ImportOptions::default())
        .err()
        .expect("complex-to-real copy must fail");
    assert!(
        err.to_string().contains("complex"),
        "unexpected error: {err}"
    );
}

#[test]
fn sdpa_zero_scale_split_scale_causal_plus_mask_and_efficient_lse_rejection() {
    // 1. Explicit scale == 0.0 on 4D SDPA routes through fallback (not native Attention) and
    //    produces exact uniform average of V (all scores == 0.0).
    let zero_scale_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.scaled_dot_product_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                    {"name": "scale", "arg": {"as_float": 0.0}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "sdpa_zero"
            }],
            "tensor_values": {
                "q": dense_meta(7, &[1, 1, 1, 2]),
                "k": dense_meta(7, &[1, 1, 2, 2]),
                "v": dense_meta(7, &[1, 1, 2, 2]),
                "y": dense_meta(7, &[1, 1, 1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut b0 = Pt2FixtureBuilder::new("package/");
    b0.add_model(
        "model",
        &zero_scale_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp0 = import_pt2_bytes(&b0.build(), &ImportOptions::default()).unwrap();
    assert!(
        !imp0
            .graph()
            .nodes()
            .values()
            .any(|n| n.op_type == "Attention"),
        "scale == 0.0 must not use native Attention"
    );
    let mut sess0 = native_cpu_session(imp0);
    let q0 = Tensor::from_f32(&[1, 1, 1, 2], &[100.0, 0.0]).unwrap();
    let k0 = Tensor::from_f32(&[1, 1, 2, 2], &[100.0, 0.0, -100.0, 0.0]).unwrap();
    let v0 = Tensor::from_f32(&[1, 1, 2, 2], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    let out0 = sess0.run(&[("q", &q0), ("k", &k0), ("v", &v0)]).unwrap();
    assert_close(&out0[0].to_vec_f32(), &[20.0, 30.0], 1e-4);

    // Rectangular Torch SDPA masks from the upper left. ONNX is_causal
    // would allow both keys for this single query.
    let mut rectangular = zero_scale_ep.clone();
    let inputs = &mut rectangular["graph_module"]["graph"]["nodes"][0]["inputs"];
    inputs[5]["arg"] = json!({"as_bool": true});
    inputs[6]["arg"] = json!({"as_float": 1.0});
    let mut fixture = Pt2FixtureBuilder::new("package/");
    fixture.add_model(
        "model",
        &rectangular,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imported = import_pt2_bytes(&fixture.build(), &ImportOptions::default()).unwrap();
    let nodes = imported.graph().nodes();
    assert!(
        !nodes
            .values()
            .any(|n| matches!(n.op_type.as_str(), "MatMul" | "Softmax" | "Transpose"))
    );
    let attention = nodes.values().find(|n| n.op_type == "Attention").unwrap();
    assert_eq!(
        attention.attr("is_causal").and_then(|v| v.as_int()),
        Some(0)
    );
    assert_eq!(
        imported
            .graph()
            .value(attention.inputs()[3].unwrap())
            .dtype(),
        nxrt_ir::DataType::Bool
    );
    let mut session = native_cpu_session(imported);
    let query = Tensor::from_f32(&[1, 1, 1, 2], &[0.0, 0.0]).unwrap();
    let outputs = session
        .run(&[("q", &query), ("k", &k0), ("v", &v0)])
        .unwrap();
    assert_close(&outputs[0].to_vec_f32(), &[10.0, 20.0], 1e-4);

    // 2. Native and fallback split sqrt(abs(scale)) across Q and K prevents overflow on large Q * tiny K
    //    with large scale (Q=1e25, K=1e-25, scale=1e15 on 3D; negative scale -1e15 on 4D).
    let split_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q3"}},
                {"as_tensor": {"name": "k3"}},
                {"as_tensor": {"name": "v3"}},
                {"as_tensor": {"name": "mask3"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "y_split_pos"}},
                {"as_tensor": {"name": "y_split_neg"}},
                {"as_tensor": {"name": "y_causal_mask"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q3"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k3"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v3"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": 1e15}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_split_pos"}}],
                    "metadata": {},
                    "name": "split_pos"
                },
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q3"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k3"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v3"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": -1e15}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_split_neg"}}],
                    "metadata": {},
                    "name": "split_neg"
                },
                {
                    // 3. is_causal=true AND explicit attn_mask are both applied independently.
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q3"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k3"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v3"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_tensor": {"name": "mask3"}}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": true}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": 0.0}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_causal_mask"}}],
                    "metadata": {},
                    "name": "causal_plus_mask"
                }
            ],
            "tensor_values": {
                "q3": dense_meta(7, &[1, 2, 2]),
                "k3": dense_meta(7, &[1, 2, 2]),
                "v3": dense_meta(7, &[1, 2, 2]),
                "mask3": dense_meta(7, &[2, 2]),
                "y_split_pos": dense_meta(7, &[1, 2, 2]),
                "y_split_neg": dense_meta(7, &[1, 2, 2]),
                "y_causal_mask": dense_meta(7, &[1, 2, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q3"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k3"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v3"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "mask3"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "y_split_pos"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_split_neg"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_causal_mask"}}}}
            ]
        }),
        Some(vec!["q3", "k3", "v3", "mask3"]),
    );
    let mut b1 = Pt2FixtureBuilder::new("package/");
    b1.add_model(
        "model",
        &split_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp1 = import_pt2_bytes(&b1.build(), &ImportOptions::default()).unwrap();
    assert_eq!(
        imp1.graph()
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
            .count(),
        1
    );
    let mut sess1 = native_cpu_session(imp1);
    let q3 = Tensor::from_f32(&[1, 2, 2], &[1e25, 0.0, 1e25, 0.0]).unwrap();
    let k3 = Tensor::from_f32(&[1, 2, 2], &[1e-25, 0.0, 0.0, 0.0]).unwrap();
    let v3 = Tensor::from_f32(&[1, 2, 2], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    // Row 0: causal blocks col 1 despite +100 bias -> [10, 20].
    // Row 1: causal allows cols 0 & 1, mask suppresses col 0 (-100) -> [30, 40].
    let mask3 = Tensor::from_f32(&[2, 2], &[0.0, 100.0, -100.0, 0.0]).unwrap();
    let outs1 = sess1
        .run(&[("q3", &q3), ("k3", &k3), ("v3", &v3), ("mask3", &mask3)])
        .unwrap();
    // Positive split scale: score col 0 = +1e15, col 1 = 0 -> selects v[0] = [10, 20] (no overflow NaN!).
    assert_close(&outs1[0].to_vec_f32(), &[10.0, 20.0, 10.0, 20.0], 1e-4);
    // Negative split scale: score col 0 = -1e15, col 1 = 0 -> selects v[1] = [30, 40].
    assert_close(&outs1[1].to_vec_f32(), &[30.0, 40.0, 30.0, 40.0], 1e-4);
    // Combined causal + explicit attn_mask:
    assert_close(&outs1[2].to_vec_f32(), &[10.0, 20.0, 30.0, 40.0], 1e-4);

    // 4. Efficient attention rejects live logsumexp output explicitly.
    let eff_live_lse_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "y"}},
                {"as_tensor": {"name": "lse"}}
            ],
            "nodes": [{
                "target": "torch.ops.aten._scaled_dot_product_efficient_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "attn_bias", "arg": {"as_none": true}, "kind": 1},
                    {"name": "compute_log_sumexp", "arg": {"as_bool": true}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "y"}},
                    {"as_tensor": {"name": "lse"}},
                    {"as_tensor": {"name": "dead_seed"}},
                    {"as_tensor": {"name": "dead_off"}}
                ],
                "metadata": {},
                "name": "eff_live_lse"
            }],
            "tensor_values": {
                "q": dense_meta(7, &[1, 1, 2, 2]),
                "k": dense_meta(7, &[1, 1, 2, 2]),
                "v": dense_meta(7, &[1, 1, 2, 2]),
                "y": dense_meta(7, &[1, 1, 2, 2]),
                "lse": dense_meta(7, &[1, 1, 32])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "lse"}}}}
            ]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut b2 = Pt2FixtureBuilder::new("package/");
    b2.add_model(
        "model",
        &eff_live_lse_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b2.build(), &ImportOptions::default())
        .err()
        .expect("live efficient_attention logsumexp must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("logsumexp") && msg.contains("32-element"),
        "unexpected error: {msg}"
    );
}

#[test]
fn embedding_shared_opset29_and_native_results() {
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits, Module, Parameter},
        component::TensorBinding,
        models::embedding::TokenEmbedding,
    };

    fn gather(graph: &Graph) -> &nxrt_ir::Node {
        let node = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Gather")
            .unwrap();
        assert!(node.is_default_domain());
        assert_eq!(graph.effective_opset(node), Some(29));
        assert_eq!(node.attr("axis").and_then(Attribute::as_int), Some(0));
        let rows = graph.value(node.outputs()[0].unwrap());
        assert_eq!(rows.tensor_dtype(), Some(DataType::Float16));
        assert_eq!(rows.shape(), &[2.into(), 2.into(), 2.into()]);
        node
    }

    let table = f16_input(&[3, 2], &[1., -2., 3., 4., -5., 6.]);
    let expected = [-5., 6., 1., -2., 3., 4., -5., 6.];
    let expected_half = f16_input(&[2, 2, 2], &expected);
    let ids = [2, 0, 1, 2];
    let ids64 = Tensor::from_i64(&[2, 2], &ids.map(i64::from)).unwrap();
    let ids32 = Tensor::from_raw(
        DataType::Int32,
        vec![2, 2],
        &ids.map(i32::to_ne_bytes).concat(),
    )
    .unwrap();
    let ids16 = Tensor::from_raw(
        DataType::Int16,
        vec![2, 2],
        &ids.map(|i| (i as i16).to_ne_bytes()).concat(),
    )
    .unwrap();

    for (source_dtype, indices, gather_dtype) in [
        (4, &ids32, DataType::Int32),
        (5, &ids64, DataType::Int64),
        (3, &ids16, DataType::Int64),
    ] {
        let torch = import_pt2_bytes(
            &single_node_fixture(
                "torch.ops.aten.embedding.default",
                &[tensor_arg("weight", "table"), tensor_arg("indices", "ids")],
                &[
                    ("table", dense_meta(6, &[3, 2])),
                    ("ids", dense_meta(source_dtype, &[2, 2])),
                ],
                dense_meta(6, &[2, 2, 2]),
            ),
            &ImportOptions {
                optimize: false,
                ..Default::default()
            },
        )
        .unwrap();
        let node = gather(torch.graph());
        assert_eq!(node.inputs()[0], Some(torch.graph().inputs()[0]));
        let index = node.inputs()[1].unwrap();
        assert_eq!(torch.graph().value(index).dtype(), gather_dtype);
        assert_eq!(index == torch.graph().inputs()[1], source_dtype != 3);

        let output = native_cpu_session(torch)
            .run(&[("table", &table), ("ids", indices)])
            .unwrap();
        assert_eq!(output[0].dtype, DataType::Float16);
        assert_eq!(output[0].shape, [2, 2, 2]);
        assert_eq!(output[0].as_bytes(), expected_half.as_bytes());
    }

    let mut mobius = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 64,
    });
    let input = mobius
        .input("ids", DataType::Int64, vec![2.into(), 2.into()])
        .unwrap();
    let parameter = Parameter::new(TensorBinding {
        name: "table".into(),
        storage_dtype: DataType::Float16,
        storage_shape: vec![3, 2],
        logical_shape: vec![3, 2],
        packed_format: None,
    });
    let rows = TokenEmbedding::new(parameter)
        .unwrap()
        .forward(&mut mobius.ops(), input)
        .unwrap();
    mobius.output("rows", &rows).unwrap();
    let mut mobius = mobius.finish().unwrap();
    let node = gather(&mobius);
    let &[Some(weight), Some(index)] = node.inputs() else {
        panic!("expected Gather of the original table and indices");
    };
    assert_eq!(mobius.inputs(), &[index]);
    assert_eq!(mobius.value(weight).name.as_deref(), Some("table"));
    let cast = mobius
        .nodes()
        .values()
        .find(|node| node.op_type == "Cast")
        .unwrap();
    assert_eq!(cast.inputs(), node.outputs());
    assert_eq!(cast.outputs()[0], Some(mobius.outputs()[0]));
    mobius.set_initializer(
        weight,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float16, vec![3, 2], table.as_bytes().to_vec()).into(),
        ),
    );
    let output = InferenceSession::builder()
        .model_graph(mobius, WeightStore::new().into())
        .device(DevicePreference::Cpu)
        .build()
        .unwrap()
        .run(&[("ids", &ids64)])
        .unwrap();
    assert_eq!(output[0].dtype, DataType::Float32);
    assert_eq!(output[0].shape, [2, 2, 2]);
    assert_eq!(output[0].to_vec_f32(), expected);
}

#[test]
fn embedding_shared_geometry_uses_a_row_axis_not_a_matrix_requirement() {
    use nxrt_mobius::{
        builder::{GraphBuilder, Limits},
        functional::embedding,
    };

    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let table = graph
        .input(
            "table",
            DataType::Float32,
            vec![4.into(), 2.into(), 3.into()],
        )
        .unwrap();
    let scalar = graph.input("scalar", DataType::Float32, vec![]).unwrap();
    let index = graph.input("index", DataType::Int32, vec![]).unwrap();
    let mut op = graph.ops();
    let error = embedding(&mut op, &scalar, &index).unwrap_err();
    assert!(error.to_string().contains("embedding table has rank 0"));
    let float_index = op.cast(&index, DataType::Float32).unwrap();
    let error = embedding(&mut op, &table, &float_index).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("supply Int32 or Int64 row indices")
    );
    let row = embedding(&mut op, &table, &index).unwrap();
    graph.output("row", &row).unwrap();
    let graph = graph.finish().unwrap();
    assert_eq!(
        graph.value(graph.outputs()[0]).shape(),
        &[2.into(), 3.into()]
    );
}

#[test]
fn embedding_renorm_keeps_index_width_and_prefix() {
    for (dtype, shape) in [(4, vec![1, 2]), (5, vec![2])] {
        let tensor = |name: &str| json!({"as_tensor":{"name":name}});
        let ep = wrap_ep(
            json!({
                "inputs":[tensor("w"),tensor("i")], "outputs":[tensor("y")],
                "nodes":[{"target":"torch.ops.aten.embedding_renorm.default","inputs":[
                    {"name":"self","arg":tensor("w"),"kind":1},
                    {"name":"indices","arg":tensor("i"),"kind":1},
                    {"name":"max_norm","arg":{"as_float":1.0},"kind":1}],
                    "outputs":[tensor("y")],"metadata":{},"name":"renorm"}],
                "tensor_values":{"w":dense_meta(7,&[3,2]),"i":dense_meta(dtype,&shape),"y":dense_meta(7,&[3,2])},
                "sym_int_values":{}, "sym_bool_values":{}
            }),
            json!({
                "input_specs":(["w","i"].map(|n| json!({"user_input":{"arg":tensor(n)}}))),
                "output_specs":[{"user_output":{"arg":tensor("y")}}]
            }),
            Some(vec!["w", "i"]),
        );
        let mut b = Pt2FixtureBuilder::new("package/");
        b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
        let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
        let nodes = imported.graph().nodes();
        assert!(nodes.values().any(|n| n.op_type == "ScatterND"));
        assert!(
            !nodes
                .values()
                .any(|n| matches!(n.op_type.as_str(), "Cast" | "Reshape"))
        );
        let mut session = native_cpu_session(imported);
        let w = Tensor::from_f32(&[3, 2], &[3., 4., 2., 3., 0., 0.5]).unwrap();
        let i = if dtype == 4 {
            Tensor::from_raw(
                DataType::Int32,
                vec![1, 2],
                &[0_i32, 2].map(i32::to_le_bytes).concat(),
            )
            .unwrap()
        } else {
            Tensor::from_i64(&[2], &[0, 2]).unwrap()
        };
        let outs = session.run(&[("w", &w), ("i", &i)]).unwrap();
        for (v, e) in outs[0].to_vec_f32().iter().zip([0.6, 0.8, 2., 3., 0., 0.5]) {
            assert!((v - e).abs() < 1e-6, "{v} vs {e}");
        }
    }
}

#[test]
fn advanced_indexing_broadcasts_only_missing_dimensions() {
    for (rows, cols, output, col_dtype, expected) in [
        (vec![2], vec![2], vec![2], 4, vec![2., 3.]),
        (vec![2, 1], vec![2], vec![2, 2], 4, vec![2., 1., 4., 3.]),
        (vec![2], vec![1], vec![2], 5, vec![2., 4.]),
    ] {
        let tensor = |n: &str| json!({"as_tensor":{"name":n}});
        let indices = json!({"name":"indices","arg":{"as_optional_tensors":[tensor("r"),tensor("c")]},"kind":1});
        let x = json!({"name":"self","arg":tensor("x"),"kind":1});
        let ep = wrap_ep(
            json!({
                "inputs":[tensor("x"),tensor("r"),tensor("c"),tensor("v")],"outputs":[tensor("y"),tensor("z")],
                "nodes":[
                    {"target":"torch.ops.aten.index.Tensor","inputs":[x,indices],"outputs":[tensor("y")],"metadata":{},"name":"read"},
                    {"target":"torch.ops.aten.index_put.default","inputs":[x,indices,{"name":"values","arg":tensor("v"),"kind":1}],"outputs":[tensor("z")],"metadata":{},"name":"write"}
                ],
                "tensor_values":{"x":dense_meta(7,&[2,2]),"r":dense_meta(4,&rows),"c":dense_meta(col_dtype,&cols),"v":dense_meta(7,&[1]),"y":dense_meta(7,&output),"z":dense_meta(7,&[2,2])},
                "sym_int_values":{},"sym_bool_values":{}
            }),
            json!({
                "input_specs":(["x","r","c","v"].map(|n| json!({"user_input":{"arg":tensor(n)}}))),
                "output_specs":(["y","z"].map(|n| json!({"user_output":{"arg":tensor(n)}})))
            }),
            Some(vec!["x", "r", "c", "v"]),
        );
        let mut b = Pt2FixtureBuilder::new("package/");
        b.add_model("model", &ep, &json!({"config":{}}), &json!({"config":{}}));
        let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
        let nodes = imported.graph().nodes();
        assert!(
            !nodes
                .values()
                .any(|n| matches!(n.op_type.as_str(), "Mul" | "Add"))
        );
        if col_dtype == 4 {
            assert!(!nodes.values().any(|n| n.op_type == "Cast"));
        }
        if rows == cols {
            assert_eq!(nodes.values().filter(|n| n.op_type == "Expand").count(), 1);
        }
        let mut session = native_cpu_session(imported);
        let x = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.]).unwrap();
        let v = Tensor::from_f32(&[1], &[9.]).unwrap();
        let r = Tensor::from_raw(
            DataType::Int32,
            rows.iter().map(|&n| n as usize).collect(),
            &[0i32, 1].map(i32::to_le_bytes).concat(),
        )
        .unwrap();
        let c = if col_dtype == 4 {
            Tensor::from_raw(
                DataType::Int32,
                vec![2],
                &[1i32, 0].map(i32::to_le_bytes).concat(),
            )
            .unwrap()
        } else {
            Tensor::from_i64(&[1], &[1]).unwrap()
        };
        let out = session
            .run(&[("x", &x), ("r", &r), ("c", &c), ("v", &v)])
            .unwrap();
        assert_eq!(out[0].to_vec_f32(), expected);
        let mut written = [1., 2., 3., 4.];
        for item in expected {
            written[item as usize - 1] = 9.;
        }
        assert_eq!(out[1].to_vec_f32(), written);
    }
}

#[test]
fn unique_inverse_only_restores_flattened_non_vectors() {
    for (shape, axis, values_shape, inverse_shape, inverse) in [
        (vec![4], None, vec![2], vec![4], vec![1, 0, 1, 0]),
        (vec![2, 2], None, vec![2], vec![2, 2], vec![1, 0, 1, 0]),
        (vec![2, 2], Some(-1), vec![2, 2], vec![2], vec![1, 0]),
    ] {
        let tensor = |name: &str| json!({"as_tensor":{"name":name}});
        let mut args = vec![json!({"name":"self","arg":tensor("x"),"kind":1})];
        let target = if let Some(dim) = axis {
            args.push(json!({"name":"dim","arg":{"as_int":dim},"kind":1}));
            "torch.ops.aten.unique_dim.default"
        } else {
            "torch.ops.aten._unique2.default"
        };
        for (name, value) in [
            ("sorted", true),
            ("return_inverse", true),
            ("return_counts", false),
        ] {
            args.push(json!({"name":name,"arg":{"as_bool":value},"kind":1}));
        }
        let ep = wrap_ep(
            json!({
                "inputs":[tensor("x")], "outputs":[tensor("y"),tensor("inv")],
                "nodes":[{"target":target,"inputs":args,"outputs":[tensor("y"),tensor("inv"),{"as_none":true}],
                    "metadata":{},"name":"unique"}],
                "tensor_values":{"x":dense_meta(5,&shape),"y":dense_meta(5,&values_shape),"inv":dense_meta(5,&inverse_shape)},
                "sym_int_values":{}, "sym_bool_values":{}
            }),
            json!({
                "input_specs":[{"user_input":{"arg":tensor("x")}}],
                "output_specs":(["y","inv"].map(|n| json!({"user_output":{"arg":tensor(n)}})))
            }),
            Some(vec!["x"]),
        );
        let mut b = Pt2FixtureBuilder::new("package/");
        b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
        let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
        let nodes = imported.graph().nodes();
        assert!(nodes.values().any(|n| n.op_type == "Unique"));
        if axis.is_some() || shape.len() == 1 {
            assert_eq!(nodes.len(), 1);
        }
        let mut session = native_cpu_session(imported);
        let dims: Vec<_> = shape.iter().map(|&n| n as usize).collect();
        let x = Tensor::from_i64(&dims, &[2, 1, 2, 1]).unwrap();
        let outs = session.run(&[("x", &x)]).unwrap();
        assert_eq!(
            outs[1].shape,
            inverse_shape
                .iter()
                .map(|&n| n as usize)
                .collect::<Vec<_>>()
        );
        assert_eq!(outs[1].to_vec_i64(), inverse);
        let repeated = Tensor::from_i64(&dims, &[7; 4]).unwrap();
        let next = session.run(&[("x", &repeated)]).unwrap();
        assert_eq!(
            next[0].shape,
            if axis.is_some() { vec![2, 1] } else { vec![1] }
        );
        assert_eq!(next[1].to_vec_i64(), vec![0; inverse.len()]);
        assert_eq!(session.run(&[("x", &x)]).unwrap()[1].to_vec_i64(), inverse);
    }
}

#[test]
fn log_corrections_survive_below_float32_unit_roundoff() {
    let tensor = |name: &str| json!({"as_tensor":{"name":name}});
    for (op, weighted, expected) in [
        ("logaddexp", false, (-30.0_f32).exp().ln_1p()),
        (
            "logaddexp2",
            false,
            2.0_f32.powi(-30).ln_1p() / std::f32::consts::LN_2,
        ),
        (
            "binary_cross_entropy_with_logits",
            false,
            (-30.0_f32).exp().ln_1p(),
        ),
        (
            "binary_cross_entropy_with_logits",
            true,
            2.0 * (-30.0_f32).exp().ln_1p(),
        ),
    ] {
        let bce = op == "binary_cross_entropy_with_logits";
        let second = if bce { "target" } else { "other" };
        let names = if weighted {
            vec!["x", "y", "pw"]
        } else {
            vec!["x", "y"]
        };
        let mut args = vec![
            json!({"name":"self","arg":tensor("x"),"kind":1}),
            json!({"name":second,"arg":tensor("y"),"kind":1}),
        ];
        if bce {
            args.push(json!({"name":"weight","arg":{"as_none":true},"kind":2}));
            let pw = if weighted {
                tensor("pw")
            } else {
                json!({"as_none":true})
            };
            args.push(json!({"name":"pos_weight","arg":pw,"kind":2}));
            args.push(json!({"name":"reduction","arg":{"as_int":0},"kind":2}));
        }
        let meta = dense_meta(7, &[1]);
        let ep = wrap_ep(
            json!({
                "inputs":names.iter().map(|n|tensor(n)).collect::<Vec<_>>(), "outputs":[tensor("out")],
                "nodes":[{"target":format!("torch.ops.aten.{op}.default"),"inputs":args,
                          "outputs":[tensor("out")],"metadata":{},"name":"loss"}],
                "tensor_values":{"x":meta,"y":meta,"pw":meta,"out":meta},
                "sym_int_values":{},"sym_bool_values":{}
            }),
            json!({
                "input_specs":names.iter().map(|n|json!({"user_input":{"arg":tensor(n)}})).collect::<Vec<_>>(),
                "output_specs":[{"user_output":{"arg":tensor("out")}}]
            }),
            Some(names),
        );
        let mut b = Pt2FixtureBuilder::new("package/");
        b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
        let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
        let nodes = imported.graph().nodes();
        assert_eq!(nodes.values().filter(|n| n.op_type == "Log1p").count(), 1);
        assert!(!nodes.values().any(|n| n.op_type == "Log"));
        let mut session = native_cpu_session(imported);
        let x = Tensor::from_f32(&[1], &[if bce { 30.0 } else { -30.0 }]).unwrap();
        let y = Tensor::from_f32(&[1], &[if bce { 1.0 } else { 0.0 }]).unwrap();
        let pw = Tensor::from_f32(&[1], &[2.0]).unwrap();
        let mut feeds = vec![("x", &x), ("y", &y)];
        if weighted {
            feeds.push(("pw", &pw));
        }
        let actual = session.run(&feeds).unwrap()[0].to_vec_f32()[0];
        assert!(
            (actual / expected - 1.0).abs() < 1e-5,
            "{op} weighted={weighted} got {actual}, expected {expected}"
        );
    }
}

#[test]
fn one_hot_uses_native_depth_and_typed_values() {
    for classes in [Some(3), None, Some(-1), Some(0)] {
        let tensor = |name: &str| json!({"as_tensor":{"name":name}});
        let mut args = vec![json!({"name":"self","arg":tensor("x"),"kind":1})];
        if let Some(n) = classes {
            args.push(json!({"name":"num_classes","arg":{"as_int":n},"kind":1}));
        }
        let ep = wrap_ep(
            json!({
                "inputs":[tensor("x")], "outputs":[tensor("y")],
                "nodes":[{"target":"torch.ops.aten.one_hot.default","inputs":args,"outputs":[tensor("y")],
                    "metadata":{},"name":"one_hot"}],
                "tensor_values":{"x":dense_meta(5,&[2,2]),"y":dense_meta(5,&[2,2,3])},
                "sym_int_values":{}, "sym_bool_values":{}
            }),
            json!({
                "input_specs":[{"user_input":{"arg":tensor("x")}}],
                "output_specs":[{"user_output":{"arg":tensor("y")}}]
            }),
            Some(vec!["x"]),
        );
        let mut b = Pt2FixtureBuilder::new("package/");
        b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
        let imported = import_pt2_bytes(&b.build(), &ImportOptions::default());
        if classes == Some(0) {
            assert!(imported.is_err());
            continue;
        }
        let imported = imported.unwrap();
        let nodes = imported.graph().nodes();
        assert!(nodes.values().any(|n| n.op_type == "OneHot"));
        assert_eq!(nodes.len(), if classes == Some(3) { 1 } else { 3 });
        let mut session = native_cpu_session(imported);
        let x = Tensor::from_i64(&[2, 2], &[2, 0, 1, 2]).unwrap();
        let outs = session.run(&[("x", &x)]).unwrap();
        assert_eq!(outs[0].shape, [2, 2, 3]);
        assert_eq!(outs[0].to_vec_i64(), [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1]);
    }
}

#[test]
fn roll_uses_static_offsets_or_one_floor_mod() {
    for (dynamic, shift, dims) in [
        (false, 1, vec![-1]),
        (false, 5, vec![0]),
        (true, -7, vec![0]),
        (true, 1, vec![0]),
        (true, -1, vec![0]),
        (true, 0, vec![0]),
        (true, i64::MIN, vec![0]),
        (false, -1, vec![]),
    ] {
        let tensor = |n: &str| json!({"as_tensor":{"name":n}});
        let mut meta = dense_meta(7, &[5]);
        if dynamic {
            meta["sizes"][0] = json!({"as_expr":{"expr_str":"Symbol('s0')"}});
        }
        let ep = wrap_ep(
            json!({
                "inputs":[tensor("x")],"outputs":[tensor("y")],
                "nodes":[{"target":"torch.ops.aten.roll.default","inputs":[
                    {"name":"self","arg":tensor("x"),"kind":1},
                    {"name":"shifts","arg":{"as_ints":[shift]},"kind":1},
                    {"name":"dims","arg":{"as_ints":dims},"kind":1}],
                    "outputs":[tensor("y")],"metadata":{},"name":"roll"}],
                "tensor_values":{"x":meta,"y":meta},"sym_int_values":{},"sym_bool_values":{}
            }),
            json!({"input_specs":[{"user_input":{"arg":tensor("x")}}],
                   "output_specs":[{"user_output":{"arg":tensor("y")}}]}),
            Some(vec!["x"]),
        );
        let import = |model: &Value| {
            let mut b = Pt2FixtureBuilder::new("package/");
            b.add_model("model", model, &json!({"config":{}}), &json!({"config":{}}));
            import_pt2_bytes(&b.build(), &ImportOptions::default())
        };
        if dims.is_empty() {
            for (axes, message) in [
                (vec![], "exactly one shift"),
                (vec![0], "one shift per dimension"),
            ] {
                let mut invalid = ep.clone();
                let inputs = &mut invalid["graph_module"]["graph"]["nodes"][0]["inputs"];
                inputs[1]["arg"] = json!({"as_ints":[1,2]});
                inputs[2]["arg"] = json!({"as_ints":axes});
                let error = import(&invalid)
                    .err()
                    .expect("malformed roll must fail")
                    .to_string();
                assert!(error.contains(message), "{error}");
            }
        }
        let imported = import(&ep).unwrap();
        let count = |op: &str| {
            imported
                .graph()
                .nodes()
                .values()
                .filter(|n| n.op_type == op)
                .count()
        };
        assert_eq!(
            count("Mod"),
            usize::from(dynamic && shift.unsigned_abs() > 1)
        );
        assert_eq!(count("Where"), 0);
        if shift == 5 || shift == 0 {
            assert_eq!(count("Slice"), 0);
        }
        let mut session = native_cpu_session(imported);
        for n in if dynamic { vec![5, 0, 1, 3] } else { vec![5] } {
            let mut values = (0..n).map(|i| i as f32).collect::<Vec<_>>();
            let x = Tensor::from_f32(&[n], &values).unwrap();
            let out = session.run(&[("x", &x)]).unwrap();
            values.rotate_right(shift.rem_euclid(n.max(1) as i64) as usize);
            assert_eq!(out[0].to_vec_f32(), values);
        }
    }
}
