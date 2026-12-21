use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, TensorLayout, static_shape};
use nxrt_session::{InferenceSession, SessionError, Tensor};
use std::sync::{Arc, Mutex};

#[path = "support/half_tree.rs"]
mod half_tree;
#[path = "support/legacy_ml_classifier.rs"]
mod legacy_ml_classifier;

#[test]
fn strict_ml_float16_tree_preserves_native_score_rounding_on_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    half_tree::check_half_tree(|graph| {
        Ok(InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(nxrt_session::DevicePreference::Cpu)
            .option("opset_conversion", "strict")
            .build()?)
    })
}

#[test]
fn strict_ml_float64_legacy_classifier_preserves_scores_and_labels_on_cpu()
-> Result<(), Box<dyn std::error::Error>> {
    legacy_ml_classifier::check_converted_classifier(|graph| {
        Ok(InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(nxrt_session::DevicePreference::Cpu)
            .option("opset_conversion", "strict")
            .build()?)
    })
}

struct ReluVersionProvider {
    cpu: Arc<nxrt_ep_cpu::CpuExecutionProvider>,
    seen: Arc<Mutex<Vec<u64>>>,
    compiled: Arc<Mutex<Vec<u64>>>,
    max_opset: u64,
    optimize: bool,
}

impl nxrt_ep_api::ExecutionProvider for ReluVersionProvider {
    fn optimize_graph(
        &self,
        graph: &mut Graph,
        ctx: &nxrt_ir::graph_rewrite::PassContext,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        if self.optimize {
            nxrt_ep_ops::optimize::standard(graph, ctx, self)?;
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "relu-version-test"
    }
    fn device_type(&self) -> nxrt_ir::DeviceType {
        self.cpu.device_type()
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.cpu.device_id()
    }
    fn initialize(&mut self, _: &nxrt_ep_api::EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[nxrt_ir::Shape],
        dtypes: &[DataType],
        layouts: &[nxrt_ir::TensorLayout],
    ) -> nxrt_ep_api::KernelMatch {
        if node.op_type == "Relu" {
            if layouts != [TensorLayout::contiguous()] {
                return nxrt_ep_api::KernelMatch::unsupported(
                    "test provider needs one contiguous Relu input layout",
                );
            }
            self.seen.lock().unwrap().push(opset);
            if opset > self.max_opset {
                return nxrt_ep_api::KernelMatch::unsupported(
                    "test provider only implements Relu through opset 28; select a provider supporting 29",
                );
            }
        }
        self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        if node.op_type == "Relu" {
            self.compiled.lock().unwrap().push(opset);
        }
        self.cpu.get_kernel(node, shapes, opset)
    }
    fn allocate(
        &self,
        size: usize,
        alignment: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: nxrt_ep_api::DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate(buffer)
    }
    fn copy(
        &self,
        source: &nxrt_ep_api::DeviceBuffer,
        target: &mut nxrt_ep_api::DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(source, target, size)
    }
    fn copy_async(
        &self,
        source: &nxrt_ep_api::DeviceBuffer,
        target: &mut nxrt_ep_api::DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::Fence> {
        self.cpu.copy_async(source, target, size)
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.cpu.sync()
    }
}

fn softmax_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 3]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]));
    graph
}

fn map_type(keys: DataType, values: DataType) -> nxrt_ir::onnx::TypeProto {
    use nxrt_ir::onnx::{TypeProto, type_proto};
    TypeProto {
        value: Some(type_proto::Value::MapType(Box::new(type_proto::Map {
            key_type: keys.to_onnx(),
            value_type: Some(Box::new(TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: values.to_onnx(),
                    shape: None,
                })),
                ..Default::default()
            })),
        }))),
        ..Default::default()
    }
}

#[test]
fn strict_ml_zip_map_returns_typed_maps_without_tensor_encoding() {
    use nxrt_ir::onnx::{TypeProto, type_proto};
    use nxrt_session::map_sequence::MapKeys;

    for (name, keys, shape, scores, expected_rows) in [
        (
            "classlabels_int64s",
            Attribute::Ints(vec![i64::MAX, i64::MIN, i64::MAX]),
            vec![2, 3],
            vec![1.0, -0.0, f32::from_bits(0x7fc0_0007), 4.0, 5.0, 6.0],
            2,
        ),
        (
            "classlabels_strings",
            Attribute::Strings(vec![b"z".to_vec(), b"a".to_vec(), b"z".to_vec()]),
            vec![3],
            vec![1.0, -0.0, f32::from_bits(0x7fc0_0007)],
            1,
        ),
        (
            "classlabels_int64s",
            Attribute::Ints(vec![i64::MAX, i64::MIN, i64::MAX]),
            vec![0, 3],
            vec![],
            0,
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("scores", DataType::Float32, static_shape(shape.clone()));
        let y = graph.create_named_value("maps", DataType::Undefined, vec![]);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "ZipMap", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.insert(name.into(), keys);
        graph.insert_node(node);
        let builder = InferenceSession::builder().option("opset_conversion", "strict");
        let builder = if name == "classlabels_strings" {
            graph.ir_version = Some(10);
            let value = TypeProto {
                value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                    elem_type: DataType::Float32.to_onnx(),
                    shape: None,
                })),
                ..Default::default()
            };
            let map = TypeProto {
                value: Some(type_proto::Value::MapType(Box::new(type_proto::Map {
                    key_type: DataType::String.to_onnx(),
                    value_type: Some(Box::new(value)),
                }))),
                ..Default::default()
            };
            graph.value_mut(y).set_declared_type(Some(TypeProto {
                value: Some(type_proto::Value::SequenceType(Box::new(
                    type_proto::Sequence {
                        elem_type: Some(Box::new(map)),
                    },
                ))),
                ..Default::default()
            }));
            let model = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
            builder.model_bytes(model)
        } else {
            builder.model_graph(graph, Default::default())
        };
        let mut session = builder.build().unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let tensor = Tensor::from_f32(&shape, &scores).unwrap();
        let output = session.run_outputs(&[("scores", &tensor)]).unwrap();
        let maps = output[0].as_map_sequence().expect("typed map sequence");
        match maps.keys() {
            MapKeys::Int64(keys) => assert_eq!(keys, &[i64::MIN, i64::MAX]),
            MapKeys::String(keys) => assert_eq!(keys, &["a", "z"]),
        }
        assert_eq!(maps.len(), expected_rows);
        if expected_rows > 0 {
            let row = maps.values_at(0).unwrap();
            assert_eq!(row[0].to_bits(), (-0.0f32).to_bits());
            assert_eq!(row[1].to_bits(), 0x7fc0_0007);
        }
        if expected_rows == 2 {
            assert_eq!(maps.values_at(1), Some([5.0, 6.0].as_slice()));
            let error = session.run(&[("scores", &tensor)]).unwrap_err();
            assert!(error.to_string().contains("run_outputs"), "{error}");
        }
        assert!(maps.values_at(expected_rows).is_none());
    }
}

#[test]
fn zip_map_declines_unsupported_map_sequence_mutation_at_construction() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("scores", DataType::Float32, static_shape([1, 2]));
    let maps = graph.create_named_value("maps", DataType::Undefined, vec![]);
    let remaining = graph.create_named_value("remaining", DataType::Undefined, vec![]);
    graph.add_input(x);
    graph.add_output(remaining);
    let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(x)], vec![maps]);
    zip.set_domain("ai.onnx.ml");
    zip.attributes
        .insert("classlabels_int64s".into(), Attribute::Ints(vec![0, 1]));
    graph.insert_node(zip);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceErase",
        vec![Some(maps)],
        vec![remaining],
    ));
    let error = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "off")
        .build()
        .err()
        .expect("unsupported map consumers must not receive a tensor buffer");
    assert!(
        error.to_string().contains("terminal graph output"),
        "{error}"
    );
}

#[test]
fn strict_ml_vectorizes_typed_map_inputs() {
    use nxrt_session::map_sequence::{MapKeys, MapSequence, MapValue, MapValues, MapValuesRef};

    for (keys, vocabulary, vocabulary_attr) in [
        (
            MapKeys::Int64(vec![42, -2, 42]),
            Attribute::Ints(vec![-2, 7, 42, -2]),
            "int64_vocabulary",
        ),
        (
            MapKeys::String(vec!["z".into(), "a".into(), "z".into()]),
            Attribute::Strings(vec![
                b"a".to_vec(),
                b"unknown".to_vec(),
                b"z".to_vec(),
                b"a".to_vec(),
            ]),
            "string_vocabulary",
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let map = graph.create_named_value("map", DataType::Undefined, vec![]);
        let echo = graph.create_named_value("echo", DataType::Int64, vec![]);
        let y = graph.create_named_value("vector", DataType::Float32, static_shape([1, 4]));
        graph
            .value_mut(map)
            .set_declared_type(Some(map_type(keys.dtype(), DataType::Float32)));
        graph.set_inputs(vec![map, echo]);
        graph.set_outputs(vec![map, y, echo]);
        let mut vectorize = Node::new(NodeId(0), "DictVectorizer", vec![Some(map)], vec![y]);
        vectorize.set_domain("ai.onnx.ml");
        vectorize
            .attributes
            .insert(vocabulary_attr.into(), vocabulary);
        let vectorizer_id = graph.insert_node(vectorize);
        let missing_key = (vocabulary_attr == "int64_vocabulary").then(|| {
            let mut graph = graph.clone();
            graph
                .node_mut(vectorizer_id)
                .attributes_mut()
                .insert(vocabulary_attr.into(), Attribute::Ints(vec![0, 7, 42, 0]));
            graph
        });
        let builder = InferenceSession::builder().option("opset_conversion", "strict");
        let builder = if vocabulary_attr == "string_vocabulary" {
            graph.ir_version = Some(10);
            builder
                .model_bytes(nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap())
        } else {
            builder.model_graph(graph, Default::default())
        };
        let mut session = builder.build().unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        let nan = f32::from_bits(0x7fc0_0031);
        let maps = MapSequence::from_columns(keys, 2, vec![1.0, 2.0, 3.0, 4.0, -0.0, nan]).unwrap();
        let input = maps.at(-1).unwrap();
        let echo = Tensor::from_i64(&[], &[23]).unwrap();
        let tensors = [("echo", &echo)];
        let last = session
            .run_outputs_with_maps(&tensors, &[("map", &input)])
            .unwrap();
        let map = last[0].as_map().unwrap();
        let MapValuesRef::Float32(values) = map.values() else {
            panic!("expected Float32 map values");
        };
        let MapValuesRef::Float32(input_values) = input.values() else {
            panic!("expected ZipMap row values");
        };
        assert_eq!(
            values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0x8000_0000, 0x7fc0_0031]
        );
        let vector = last[1].as_tensor().unwrap();
        assert_eq!(vector.shape, [1, 4]);
        assert_eq!(
            vector
                .to_vec_f32()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [0x8000_0000, 0, 0x7fc0_0031, 0x8000_0000]
        );
        assert!(std::ptr::eq(values, input_values));
        assert_eq!(
            last[2].as_tensor().unwrap().as_bytes(),
            23_i64.to_le_bytes()
        );
        assert!(maps.at(2).is_err());
        let wrong_keys = match maps.keys() {
            MapKeys::Int64(_) => MapKeys::String(vec!["a".into()]),
            MapKeys::String(_) => MapKeys::Int64(vec![0]),
        };
        let wrong =
            MapValue::from_entries(wrong_keys, MapValues::Float32(vec![1.0].into())).unwrap();
        let error = session
            .run_outputs_with_maps(&tensors, &[("map", &wrong)])
            .unwrap_err();
        assert!(error.to_string().contains("key and value types"), "{error}");
        if vocabulary_attr == "int64_vocabulary" {
            let wrong_dtype = MapValue::from_entries(
                MapKeys::Int64(vec![-2]),
                MapValues::Float64(vec![1.0].into()),
            )
            .unwrap();
            let error = session
                .run_outputs_with_maps(&tensors, &[("map", &wrong_dtype)])
                .unwrap_err();
            assert!(error.to_string().contains("Float64"), "{error}");
        }
        let first_map = maps.at(0).unwrap();
        drop(maps);
        let first = session
            .run_outputs_with_maps(&tensors, &[("map", &first_map)])
            .unwrap();
        assert_eq!(
            first[1].as_tensor().unwrap().to_vec_f32(),
            [2.0, 0.0, 3.0, 2.0]
        );
        assert_eq!(values[1].to_bits(), nan.to_bits());
        if let Some(graph) = missing_key {
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .option("opset_conversion", "strict")
                .build()
                .unwrap();
            let error = session
                .run_outputs_with_maps(&tensors, &[("map", &first_map)])
                .unwrap_err();
            assert!(
                error.to_string().contains("absent from the vocabulary"),
                "{error}"
            );
        }
    }
}

#[test]
fn strict_ml_vectorizer_preserves_the_remaining_map_value_types() {
    use nxrt_session::map_sequence::{MapKeys, MapValue, MapValues};

    let wide_nan = f64::from_bits(0x7ff8_0000_0000_0007);
    let wide = 16_777_217.0f64;
    let double = || MapValues::Float64(vec![wide_nan, wide].into());
    let expected_double = || {
        Tensor::from_raw(
            DataType::Float64,
            vec![1, 3],
            &[wide, 0.0, wide_nan].map(f64::to_le_bytes).concat(),
        )
        .unwrap()
    };
    let int_keys = || MapKeys::Int64(vec![2, 1]);
    let string_keys = || MapKeys::String(vec!["z".into(), "a".into()]);
    let ints = || ("int64_vocabulary", Attribute::Ints(vec![1, 3, 2]));
    let strings = || {
        (
            "string_vocabulary",
            Attribute::Strings(vec![b"a".to_vec(), b"x".to_vec(), b"z".to_vec()]),
        )
    };
    for (keys, values, (attr, vocab), expected) in [
        (int_keys(), double(), ints(), expected_double()),
        (string_keys(), double(), strings(), expected_double()),
        (
            string_keys(),
            MapValues::Int64(vec![i64::MAX, i64::MIN + 1].into()),
            strings(),
            Tensor::from_i64(&[1, 3], &[i64::MIN + 1, 0, i64::MAX]).unwrap(),
        ),
        (
            int_keys(),
            MapValues::String(vec!["end".into(), "\u{96ea}".into()].into()),
            ints(),
            Tensor::from_strings(vec![1, 3], vec!["\u{96ea}".into(), "".into(), "end".into()])
                .unwrap(),
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("map", DataType::Undefined, vec![]);
        let y = graph.create_named_value("vector", expected.dtype, static_shape([1, 3]));
        graph
            .value_mut(x)
            .set_declared_type(Some(map_type(keys.dtype(), values.dtype())));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "DictVectorizer", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.insert(attr.into(), vocab);
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let map = MapValue::from_entries(keys, values).unwrap();
        let outputs = session
            .run_outputs_with_maps(&[], &[("map", &map)])
            .unwrap();
        let result = outputs[0].as_tensor().unwrap();
        assert_eq!(result.shape, expected.shape);
        assert_eq!(result.dtype, expected.dtype);
        if let Some(strings) = expected.as_strings() {
            assert_eq!(result.as_strings(), Some(strings));
        } else {
            assert_eq!(result.as_bytes(), expected.as_bytes());
        }
    }
}

#[test]
fn strict_ml_cast_map_packs_typed_maps() {
    use nxrt_session::map_sequence::{MapKeys, MapValue, MapValues};

    let make_session = |target, input_dtype, dtype, sparse| {
        let mut graph = Graph::new();
        graph.ir_version = Some(10);
        graph.set_opset_import("ai.onnx.ml", 1);
        let map = graph.create_named_value("map", DataType::Undefined, vec![]);
        graph
            .value_mut(map)
            .set_declared_type(Some(map_type(DataType::Int64, input_dtype)));
        let width = if sparse {
            Dim::Static(4)
        } else {
            Dim::Symbolic(graph.intern_symbol("map_width"))
        };
        let shape = if dtype == DataType::String {
            vec![width]
        } else {
            vec![Dim::Static(1), width]
        };
        let output = graph.create_named_value("output", dtype, shape);
        graph.set_inputs(vec![map]);
        graph.set_outputs(vec![output]);
        let mut node = Node::new(NodeId(0), "CastMap", vec![Some(map)], vec![output]);
        node.set_domain("ai.onnx.ml");
        if let Some(target) = target {
            node.attributes
                .insert("cast_to".into(), Attribute::String(target));
        }
        if sparse {
            node.attributes
                .insert("map_form".into(), Attribute::String(b"SPARSE".to_vec()));
            node.attributes.insert("max_map".into(), Attribute::Int(4));
        }
        graph.insert_node(node);
        let model = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
        let session = InferenceSession::builder()
            .model_bytes(model)
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        assert!(session.execution_provider_fallback_report().is_none());
        session
    };
    let map = |keys, values: Vec<f32>| {
        MapValue::from_entries(MapKeys::Int64(keys), MapValues::Float32(values.into())).unwrap()
    };
    let nan = f32::from_bits(0x7fc0_0007);
    let mut dense = make_session(None, DataType::Float32, DataType::Float32, false);
    let cast = dense
        .run_outputs_with_maps(
            &[],
            &[("map", &map(vec![42, -7, 42], vec![1.0, -0.0, nan]))],
        )
        .unwrap();
    let out = cast[0].as_tensor().unwrap();
    assert_eq!(out.shape, [1, 2]);
    assert_eq!(
        out.as_bytes(),
        [-0.0f32, nan].map(f32::to_le_bytes).concat()
    );
    let cast = dense
        .run_outputs_with_maps(&[], &[("map", &map(vec![], vec![]))])
        .unwrap();
    assert_eq!(cast[0].as_tensor().unwrap().shape, [1, 0]);

    let mut sparse = make_session(
        Some(b"TO_INT64".to_vec()),
        DataType::Float32,
        DataType::Int64,
        true,
    );
    let cast = sparse
        .run_outputs_with_maps(&[], &[("map", &map(vec![3, 0], vec![-2.75, 7.99]))])
        .unwrap();
    let out = cast[0].as_tensor().unwrap();
    assert_eq!(out.shape, [1, 4]);
    assert_eq!(
        out.as_bytes(),
        [7i64, 0, 0, -2].map(i64::to_le_bytes).concat()
    );
    for key in [-1, 4, i64::MAX] {
        let error = sparse
            .run_outputs_with_maps(&[], &[("map", &map(vec![key], vec![1.0]))])
            .unwrap_err();
        assert!(error.to_string().contains("outside 0..4"), "{error}");
    }
    let error = sparse
        .run_outputs_with_maps(&[], &[("map", &map(vec![0], vec![f32::INFINITY]))])
        .unwrap_err();
    assert!(
        error.to_string().contains("outside the TO_INT64 range"),
        "{error}"
    );

    let mut strings = make_session(
        Some(b"TO_STRING".to_vec()),
        DataType::Float32,
        DataType::String,
        true,
    );
    let cast = strings
        .run_outputs_with_maps(&[], &[("map", &map(vec![1, 3], vec![-0.0, 1.25]))])
        .unwrap();
    let out = cast[0].as_tensor().unwrap();
    assert_eq!(out.shape, [4]);
    assert_eq!(
        out.as_strings().unwrap(),
        &["0.f", "-0.000000", "0.f", "1.250000"]
    );

    let text_map = |keys, values: Vec<&str>| {
        MapValue::from_entries(
            MapKeys::Int64(keys),
            MapValues::String(
                values
                    .into_iter()
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
                    .into(),
            ),
        )
        .unwrap()
    };
    let mut text_float = make_session(None, DataType::String, DataType::Float32, false);
    let cast = text_float
        .run_outputs_with_maps(
            &[],
            &[("map", &text_map(vec![9, -1], vec!["-0", " 1.25 "]))],
        )
        .unwrap();
    assert_eq!(
        cast[0].as_tensor().unwrap().as_bytes(),
        [1.25f32, -0.0].map(f32::to_le_bytes).concat()
    );
    for bad in ["12junk", "1e100"] {
        let error = text_float
            .run_outputs_with_maps(&[], &[("map", &text_map(vec![1], vec![bad]))])
            .unwrap_err();
        assert!(
            error.to_string().contains("valid Float32 literal"),
            "{error}"
        );
    }

    let mut text_int = make_session(
        Some(b"TO_INT64".to_vec()),
        DataType::String,
        DataType::Int64,
        true,
    );
    let cast = text_int
        .run_outputs_with_maps(
            &[],
            &[("map", &text_map(vec![2], vec!["9223372036854775807"]))],
        )
        .unwrap();
    assert_eq!(
        cast[0].as_tensor().unwrap().as_bytes(),
        [0i64, 0, i64::MAX, 0].map(i64::to_le_bytes).concat()
    );
    let error = text_int
        .run_outputs_with_maps(
            &[],
            &[("map", &text_map(vec![1], vec!["9223372036854775808"]))],
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("valid decimal Int64 literal"),
        "{error}"
    );

    let mut text = make_session(
        Some(b"TO_STRING".to_vec()),
        DataType::String,
        DataType::String,
        false,
    );
    let cast = text
        .run_outputs_with_maps(
            &[],
            &[("map", &text_map(vec![9, -1], vec![" keep ", "\u{96ea}"]))],
        )
        .unwrap();
    assert_eq!(
        cast[0].as_tensor().unwrap().as_strings().unwrap(),
        &["\u{96ea}", " keep "]
    );
}

#[test]
fn strict_ml_only_session_converts_legacy_labels_in_both_directions() {
    for (from, to, default, input) in [
        (
            DataType::String,
            DataType::Int64,
            ("default_int64", Attribute::Int(-9)),
            Tensor::from_strings(vec![3], vec!["blue".into(), "other".into(), "red".into()])
                .unwrap(),
        ),
        (
            DataType::Int64,
            DataType::String,
            ("default_string", Attribute::String(b"other".to_vec())),
            Tensor::from_i64(&[3], &[1, -3, 0]).unwrap(),
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("x", from, static_shape([3]));
        let y = graph.create_named_value("y", to, static_shape([3]));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.insert(
            "classes_strings".into(),
            Attribute::Strings(vec![b"red".to_vec(), b"blue".to_vec()]),
        );
        node.attributes.insert(default.0.into(), default.1);
        graph.insert_node(node);
        for (policy, version) in [("none", 1), ("strict", 5)] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .option("opset_conversion", policy)
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(version));
            let values = session.run(&[("x", &input)]).unwrap();
            if to == DataType::Int64 {
                assert_eq!(values[0].to_vec_i64(), [1, -9, 0]);
            } else {
                assert_eq!(values[0].as_strings().unwrap(), ["blue", "other", "red"]);
            }
        }
    }
}

#[test]
fn strict_ml_float_label_upgrade_preserves_signed_zero_and_nan_payloads() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 26);
    graph.set_opset_import("ai.onnx.ml", 2);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([6]));
    let y = graph.create_named_value("y", DataType::Int64, static_shape([6]));
    graph.add_input(x);
    graph.add_output(y);
    let mut label = Node::new(NodeId(0), "LabelEncoder", vec![Some(x)], vec![y]);
    label.set_domain("ai.onnx.ml");
    let a = f32::from_bits(0x7fc0_0007);
    let b = f32::from_bits(0xffc0_0008);
    label.attributes.insert(
        "keys_floats".into(),
        Attribute::Floats(vec![0.0, -0.0, a, b]),
    );
    label.attributes.insert(
        "values_int64s".into(),
        Attribute::Ints(vec![11, 12, 21, 22]),
    );
    graph.insert_node(label);
    let input = Tensor::from_f32(&[6], &[0.0, -0.0, a, b, f32::NAN, 1.0]).unwrap();
    for (policy, version) in [("none", 2), ("strict", 5)] {
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("opset_conversion", policy)
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(version));
        if policy == "strict" {
            assert!(
                session
                    .graph()
                    .nodes()
                    .values()
                    .any(|node| node.op_type == "BitCast")
            );
        }
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [11, 12, 21, 22, -1, -1]
        );
    }
}

#[test]
fn strict_ml_upgrade_maps_categories_in_both_directions() {
    let wide = 9_007_199_254_740_992;
    for (input, output_dtype, default) in [
        (
            Tensor::from_strings(
                vec![2, 2],
                ["red", "blue", "last", "?"].map(String::from).to_vec(),
            )
            .unwrap(),
            DataType::Int64,
            Some(("default_int64", Attribute::Int(-9))),
        ),
        (
            Tensor::from_i64(&[2, 2], &[wide, wide + 1, wide + 2, 7]).unwrap(),
            DataType::String,
            None,
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("x", input.dtype, static_shape([2, 2]));
        let y = graph.create_named_value("y", DataType::Undefined, static_shape([2, 2]));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "CategoryMapper", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.insert(
            "cats_strings".into(),
            Attribute::Strings(
                [b"red".as_slice(), b"blue", b"red", b"last"]
                    .map(<[u8]>::to_vec)
                    .to_vec(),
            ),
        );
        node.attributes.insert(
            "cats_int64s".into(),
            Attribute::Ints(vec![wide, wide, 7, wide + 1]),
        );
        if let Some((name, value)) = default {
            node.attributes.insert(name.into(), value);
        }
        graph.insert_node(node);
        for (policy, version) in [("none", 1), ("strict", 5)] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .option("opset_conversion", policy)
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(version));
            let output = session.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].dtype, output_dtype);
            assert_eq!(output[0].shape, [2, 2]);
            if output_dtype == DataType::Int64 {
                assert_eq!(output[0].to_vec_i64(), [7, wide, wide + 1, -9]);
            } else {
                assert_eq!(
                    output[0].as_strings().unwrap(),
                    ["blue", "last", "_Unused", "red"]
                );
            }
        }
    }
}

#[test]
fn strict_ml_upgrade_one_hot_preserves_duplicate_columns_and_unknown_policy() {
    let f64_bytes = |values: &[f64]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let numeric =
        |values| Tensor::from_raw(DataType::Float64, vec![2, 2], &f64_bytes(values)).unwrap();
    let strings = |values: [&str; 4]| {
        Tensor::from_strings(vec![2, 2], values.map(String::from).to_vec()).unwrap()
    };
    for (known, unknown, categories) in [
        (
            numeric(&[-2.9, i64::MIN as f64, -2.0, -2.5]),
            numeric(&[
                -2.0,
                9_223_372_036_854_775_808.0,
                f64::NAN,
                f64::NEG_INFINITY,
            ]),
            (
                "cats_int64s",
                Attribute::Ints(vec![-2, i64::MIN, -2, i64::MAX]),
            ),
        ),
        (
            strings(["red", "blue", "red", "red"]),
            strings(["red", "?", "", "unknown"]),
            (
                "cats_strings",
                Attribute::Strings(vec![
                    b"red".to_vec(),
                    b"blue".to_vec(),
                    b"red".to_vec(),
                    b"green".to_vec(),
                ]),
            ),
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("x", known.dtype, static_shape([2, 2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2, 4]));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "OneHotEncoder", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes.insert(categories.0.into(), categories.1);
        for allow_unknown in [true, false] {
            let mut graph = graph.clone();
            let mut node = node.clone();
            if !allow_unknown {
                node.attributes.insert("zeros".into(), Attribute::Int(0));
            }
            graph.insert_node(node);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .option("opset_conversion", "strict")
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            let output = session.run(&[("x", &known)]).unwrap();
            assert_eq!(output[0].shape, [2, 2, 4]);
            assert_eq!(
                output[0].to_vec_f32(),
                [
                    0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 1., 0.
                ]
            );
            let result = session.run(&[("x", &unknown)]);
            if allow_unknown {
                assert_eq!(
                    result.unwrap()[0].to_vec_f32(),
                    [
                        0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.
                    ]
                );
            } else {
                let err = result.expect_err("zeros=0 rejects unknown categories");
                assert!(
                    err.to_string()
                        .contains("unknown category at flattened input index 1"),
                    "{err}"
                );
            }
        }
    }
}

#[test]
fn strict_ml_upgrade_extracts_numeric_and_string_features() {
    let bytes = |values: &[f64]| {
        values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    for (input, shape, dtype, output_shape) in [
        (
            Tensor::from_raw(
                DataType::Float64,
                vec![1, 2, 3],
                &bytes(&[
                    -0.0,
                    7.0,
                    f64::from_bits(0x7ff8_0000_0000_0005),
                    1.0,
                    2.0,
                    3.0,
                ]),
            )
            .unwrap(),
            vec![1, 2, 3],
            DataType::Float64,
            vec![1, 2, 2],
        ),
        (
            Tensor::from_strings(
                vec![3],
                vec!["first".into(), "middle".into(), "last".into()],
            )
            .unwrap(),
            vec![3],
            DataType::String,
            vec![1, 2],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("x", dtype, static_shape(shape));
        let i = graph.create_named_value("indices", DataType::Int64, static_shape([2, 1]));
        let y = graph.create_named_value("y", dtype, static_shape(output_shape.clone()));
        graph.add_input(x);
        graph.add_input(i);
        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "ArrayFeatureExtractor",
            vec![Some(x), Some(i)],
            vec![y],
        );
        node.set_domain("ai.onnx.ml");
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let indices = Tensor::from_i64(&[2, 1], &[2, 0]).unwrap();
        let output = session
            .run(&[("x", &input), ("indices", &indices)])
            .unwrap();
        assert_eq!(output[0].shape, output_shape);
        if dtype == DataType::String {
            assert_eq!(output[0].as_strings().unwrap(), ["last", "first"]);
        } else {
            assert_eq!(
                output[0].as_bytes(),
                bytes(&[f64::from_bits(0x7ff8_0000_0000_0005), -0.0, 3.0, 1.0])
            );
        }
        let invalid = Tensor::from_i64(&[2, 1], &[0, -1]).unwrap();
        let err = session
            .run(&[("x", &input), ("indices", &invalid)])
            .expect_err("ML indices cannot wrap");
        assert!(err.to_string().contains("indices[1]=-1"), "{err}");
    }
}

#[test]
fn strict_ml_upgrade_vectorizes_features_with_per_input_truncation_and_padding() {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let a = graph.create_named_value("a", DataType::Int64, static_shape([2, 3]));
    let b = graph.create_named_value("b", DataType::Int64, static_shape([2, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 5]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        "FeatureVectorizer",
        vec![Some(a), Some(b)],
        vec![y],
    );
    node.set_domain("ai.onnx.ml");
    node.attributes
        .insert("inputdimensions".into(), Attribute::Ints(vec![2, 3]));
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    let a = Tensor::from_i64(&[2, 3], &[16_777_217, -2, 99, 4, 5, 98]).unwrap();
    let b = Tensor::from_i64(&[2, 1], &[7, 8]).unwrap();
    let output = session.run(&[("a", &a), ("b", &b)]).unwrap();
    assert_eq!(
        output[0].to_vec_f32(),
        [16_777_216.0, -2.0, 7.0, 0.0, 0.0, 4.0, 5.0, 8.0, 0.0, 0.0],
    );
}

#[test]
fn strict_ml_linear_regression_keeps_double_feature_precision() {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "LinearRegressor", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    for (name, value) in [
        (
            "coefficients",
            Attribute::Floats(vec![1.0, -1.0, -1.0, 1.0]),
        ),
        ("targets", Attribute::Int(2)),
        ("intercepts", Attribute::Floats(vec![0.25, 2.0])),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    let bytes = [16_777_217.0f64, 16_777_216.0]
        .map(f64::to_le_bytes)
        .concat();
    let input = Tensor::from_raw(DataType::Float64, vec![2], &bytes).unwrap();
    let output = session.run(&[("x", &input)]).unwrap();
    assert_eq!(output[0].shape, [1, 2]);
    assert_eq!(output[0].to_vec_f32(), [1.25, 1.0]);
}

#[test]
fn strict_ml_linear_classifier_picks_string_labels_before_score_masking() {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::String, static_shape([3]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([3, 3]));
    graph.add_input(x);
    graph.add_output(y);
    graph.add_output(z);
    let mut node = Node::new(NodeId(0), "LinearClassifier", vec![Some(x)], vec![y, z]);
    node.set_domain("ai.onnx.ml");
    for (name, value) in [
        (
            "coefficients",
            Attribute::Floats(vec![-1000.0, -1001.0, 0.0]),
        ),
        (
            "classlabels_strings",
            Attribute::Strings(vec![
                b"first".to_vec(),
                b"second".to_vec(),
                b"masked".to_vec(),
            ]),
        ),
        (
            "post_transform",
            Attribute::String(b"SOFTMAX_ZERO".to_vec()),
        ),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    let input = Tensor::from_f32(&[3, 1], &[1.0, -1.0, 0.0]).unwrap();
    let output = session.run(&[("x", &input)]).unwrap();
    assert_eq!(
        output[0].as_strings().unwrap(),
        ["masked", "second", "first"]
    );
    let scores = output[1].to_vec_f32();
    for (actual, expected) in
        scores[..6]
            .iter()
            .zip([0.731_058_6, 0.268_941_4, 0., 0.268_941_4, 0.731_058_6, 0.])
    {
        assert!((actual - expected).abs() <= 1e-6, "{scores:?}");
    }
    assert!(scores[6..].iter().all(|score| score.is_nan()));
}

#[test]
fn strict_ml_linear_binary_margin_preserves_label_threshold_and_score_columns() {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Int64, static_shape([3]));
    let z = graph.create_named_value("z", DataType::Float32, static_shape([3, 2]));
    graph.add_input(x);
    graph.add_output(y);
    graph.add_output(z);
    let mut node = Node::new(NodeId(0), "LinearClassifier", vec![Some(x)], vec![y, z]);
    node.set_domain("ai.onnx.ml");
    node.attributes
        .insert("coefficients".into(), Attribute::Floats(vec![1.0]));
    node.attributes.insert(
        "classlabels_ints".into(),
        Attribute::Ints(vec![i64::MIN, i64::MAX]),
    );
    let input = Tensor::from_i64(&[3, 1], &[-1, 0, 1]).unwrap();
    for (transform, expected) in [
        ("NONE", [2., -1., 1., 0., 0., 1.]),
        ("SOFTMAX", [2., -1., 1., 0., 0., 1.]),
        (
            "LOGISTIC",
            [0.731_058_6, 0.268_941_4, 0.5, 0.5, 0.268_941_4, 0.731_058_6],
        ),
    ] {
        let mut graph = graph.clone();
        let mut node = node.clone();
        node.attributes.insert(
            "post_transform".into(),
            Attribute::String(transform.as_bytes().to_vec()),
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].to_vec_i64(), [i64::MIN, i64::MIN, i64::MAX]);
        assert_eq!(output[1].shape, [3, 2]);
        let scores = output[1].to_vec_f32();
        for (actual, expected) in scores.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-6, "{scores:?}");
        }
    }
    node.attributes.insert(
        "post_transform".into(),
        Attribute::String(b"PROBIT".to_vec()),
    );
    graph.insert_node(node);
    let error = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .err()
        .expect("one-margin PROBIT must not silently return complementary scores");
    assert!(error.to_string().contains("one-margin PROBIT"), "{error}");
}

#[test]
fn strict_ml_svm_regressor_executes_all_support_kernels() {
    let sigmoid_margin = 0.75 * 1.75f32.tanh() - 0.25 * (-0.25f32).tanh() - 0.25;
    for (kernel, transform, expected) in [
        ("LINEAR", "NONE", 2.25),
        (
            "POLY",
            "NONE",
            0.75 * 1.75f32.powi(3) - 0.25 * (-0.25f32).powi(3) - 0.25,
        ),
        (
            "RBF",
            "NONE",
            0.75 * (-0.5f32).exp() - 0.25 * (-4.0f32).exp() - 0.25,
        ),
        ("SIGMOID", "LOGISTIC", 1.0 / (1.0 + (-sigmoid_margin).exp())),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("x", DataType::Int32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1]));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "SVMRegressor", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        for (name, value) in [
            ("coefficients", Attribute::Floats(vec![0.75, -0.25])),
            ("rho", Attribute::Floats(vec![-0.25])),
            ("n_supports", Attribute::Int(2)),
            (
                "support_vectors",
                Attribute::Floats(vec![1.0, 1.0, -1.0, 0.0]),
            ),
            ("kernel_type", Attribute::String(kernel.into())),
            ("kernel_params", Attribute::Floats(vec![0.5, 0.25, 3.0])),
            ("post_transform", Attribute::String(transform.into())),
        ] {
            node.attributes.insert(name.into(), value);
        }
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let bytes = [1i32, 2].map(i32::to_le_bytes).concat();
        let input = Tensor::from_raw(DataType::Int32, vec![2], &bytes).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].shape, [1, 1]);
        let actual = output[0].to_vec_f32()[0];
        assert!(
            (actual - expected).abs() < 1e-6,
            "{kernel}: {actual}, expected {expected}"
        );
    }
}

#[test]
fn strict_ml_direct_one_class_svm_uses_double_margin_without_transform() {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 1);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 1]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "SVMRegressor", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    for (name, value) in [
        ("coefficients", Attribute::Floats(vec![1.0, -1.0])),
        ("rho", Attribute::Floats(vec![0.0])),
        // With no supports this is a direct linear model. Kernel parameters are unused.
        ("kernel_type", Attribute::String(b"RBF".to_vec())),
        ("one_class", Attribute::Int(1)),
        ("post_transform", Attribute::String(b"LOGISTIC".to_vec())),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    let bytes = [16_777_217.0f64, 16_777_216.0, 1.0, 1.0, 1.0, 2.0]
        .map(f64::to_le_bytes)
        .concat();
    let input = Tensor::from_raw(DataType::Float64, vec![3, 2], &bytes).unwrap();
    let output = session.run(&[("x", &input)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), [1.0, -1.0, -1.0]);
}

#[test]
fn strict_ml_svm_classifier_runs_direct_and_binary_support_models() {
    let labels = [i64::MIN + 7, i64::MAX - 3];
    let build = |rows, attributes: Vec<(&str, Attribute)>| {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([rows, 1]));
        let y = graph.create_named_value("y", DataType::Int64, static_shape([rows]));
        let z = graph.create_named_value("z", DataType::Float32, static_shape([rows, 2]));
        graph.add_input(x);
        graph.add_output(y);
        graph.add_output(z);
        let mut node = Node::new(NodeId(0), "SVMClassifier", vec![Some(x)], vec![y, z]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("classlabels_ints".into(), Attribute::Ints(labels.to_vec()));
        node.attributes
            .insert("rho".into(), Attribute::Floats(vec![0.0]));
        for (name, value) in attributes {
            node.attributes.insert(name.into(), value);
        }
        graph.insert_node(node);
        let session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        session
    };

    let mut direct = build(2, vec![("coefficients", Attribute::Floats(vec![1.0, 0.0]))]);
    let input = Tensor::from_f32(&[2, 1], &[0.25, 0.5]).unwrap();
    let output = direct.run(&[("x", &input)]).unwrap();
    assert_eq!(output[0].to_vec_i64(), labels);
    assert_eq!(output[1].to_vec_f32(), [0.25, 0., 0.5, 0.]);
    let mut direct_with_probability_attributes = build(
        2,
        vec![
            ("coefficients", Attribute::Floats(vec![1.0, 0.0])),
            ("prob_a", Attribute::Floats(vec![1.0])),
            ("prob_b", Attribute::Floats(vec![0.0])),
        ],
    );
    let output = direct_with_probability_attributes
        .run(&[("x", &input)])
        .unwrap();
    assert_eq!(output[0].to_vec_i64(), [labels[0]; 2]);
    assert_eq!(output[1].to_vec_f32(), [0.25, 0., 0.5, 0.]);

    for calibrated in [false, true] {
        let mut attributes = vec![
            ("coefficients", Attribute::Floats(vec![1.0, -1.0])),
            ("vectors_per_class", Attribute::Ints(vec![1, 1])),
            ("support_vectors", Attribute::Floats(vec![1.0, -1.0])),
        ];
        if calibrated {
            attributes.extend([
                ("prob_a", Attribute::Floats(vec![1.0])),
                ("prob_b", Attribute::Floats(vec![0.0])),
            ]);
        }
        let mut session = build(3, attributes);
        let input = Tensor::from_f32(&[3, 1], &[-1.0, 0.0, 1.0]).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].to_vec_i64(), [labels[1], labels[1], labels[0]]);
        let scores = output[1].to_vec_f32();
        if calibrated {
            for (pair, margin) in scores.chunks_exact(2).zip([-2.0f32, 0.0, 2.0]) {
                let probability = 1.0 / (1.0 + margin.exp());
                assert!((pair[0] - probability).abs() < 0.004, "{scores:?}");
                assert!((pair[0] + pair[1] - 1.0).abs() < 1e-6, "{scores:?}");
            }
        } else {
            assert_eq!(scores, [2., -2., 0., 0., -2., 2.]);
        }
    }
}

#[test]
fn strict_ml_svm_classifier_preserves_pair_order_and_multiclass_probability_width() {
    let probabilities = [0.1f32, 0.4, 0.3, 0.2];
    for calibrated in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("x", DataType::Int64, static_shape([2, 1]));
        let y = graph.create_named_value("y", DataType::String, static_shape([2]));
        let columns = if calibrated { 4 } else { 6 };
        let z = graph.create_named_value("z", DataType::Float32, static_shape([2, columns]));
        graph.add_input(x);
        graph.add_output(y);
        graph.add_output(z);
        let mut node = Node::new(NodeId(0), "SVMClassifier", vec![Some(x)], vec![y, z]);
        node.set_domain("ai.onnx.ml");
        for (name, value) in [
            (
                "classlabels_strings",
                Attribute::Strings(
                    ["alpha", "beta", "gamma", "delta"]
                        .map(|v| v.as_bytes().to_vec())
                        .to_vec(),
                ),
            ),
            (
                "coefficients",
                Attribute::Floats((1..=9).map(|v| v as f32).collect()),
            ),
            ("rho", Attribute::Floats(vec![0.0; 6])),
            ("support_vectors", Attribute::Floats(vec![1.0, 2.0, -2.0])),
            ("vectors_per_class", Attribute::Ints(vec![1, 0, 1, 1])),
        ] {
            node.attributes.insert(name.into(), value);
        }
        if calibrated {
            let biases = probabilities
                .iter()
                .enumerate()
                .flat_map(|(i, &p_i)| {
                    probabilities[i + 1..]
                        .iter()
                        .map(move |&p_j| (p_j / p_i).ln())
                })
                .collect();
            node.attributes
                .insert("prob_a".into(), Attribute::Floats(vec![0.0; 6]));
            node.attributes
                .insert("prob_b".into(), Attribute::Floats(biases));
        }
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let x = Tensor::from_i64(&[2, 1], &[1, -1]).unwrap();
        let output = session.run(&[("x", &x)]).unwrap();
        assert_eq!(output[0].as_strings().unwrap(), ["alpha", "gamma"]);
        assert_eq!(output[1].shape, [2, columns]);
        let scores = output[1].to_vec_f32();
        if calibrated {
            for row in scores.chunks_exact(4) {
                assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6, "{row:?}");
                for (&actual, expected) in row.iter().zip(probabilities) {
                    assert!((actual - expected).abs() < 0.004, "{row:?}");
                }
            }
        } else {
            assert_eq!(
                scores,
                [1., 8., 1., 10., -12., -2., -1., -8., -1., -10., 12., 2.]
            );
        }
    }
}

#[test]
fn strict_ml_upgrade_executes_native_preprocessing() {
    let f64_bytes = |data: &[f64]| {
        data.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let fp_bytes = |data: &[f32]| {
        data.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let int_bytes = |data: &[i64]| {
        data.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let bits = f64::from_bits(0x7ff8_0000_0000_0042);
    for (op, input, shape, dtype, output_dtype, attrs, expected) in [
        (
            "Binarizer",
            int_bytes(&[16_777_216, 16_777_217, i64::MAX]),
            vec![3],
            DataType::Int64,
            DataType::Int64,
            vec![("threshold", Attribute::Float(16_777_216.0))],
            int_bytes(&[0, 1, 1]),
        ),
        (
            "Binarizer",
            int_bytes(&[-2, -1, 0]),
            vec![3],
            DataType::Int64,
            DataType::Int64,
            vec![("threshold", Attribute::Float(-1.5))],
            int_bytes(&[0, 1, 1]),
        ),
        (
            "Normalizer",
            fp_bytes(&[-2.0, -1.0, -3.0, -0.0, 0.0, 0.0]),
            vec![2, 3],
            DataType::Float32,
            DataType::Float32,
            vec![],
            fp_bytes(&[2.0, 1.0, 3.0, -0.0, 0.0, 0.0]),
        ),
        (
            "Normalizer",
            f64_bytes(&[3.0, 4.0]),
            vec![2],
            DataType::Float64,
            DataType::Float32,
            vec![("norm", Attribute::String(b"L2".to_vec()))],
            fp_bytes(&[0.6, 0.8]),
        ),
        (
            "Scaler",
            int_bytes(&[1, 2, 3, 4, 5, 6]),
            vec![2, 3],
            DataType::Int64,
            DataType::Float32,
            vec![
                ("offset", Attribute::Floats(vec![2.0, -1.0, 0.0])),
                ("scale", Attribute::Floats(vec![0.5])),
            ],
            fp_bytes(&[-0.5, 1.5, 1.5, 1.0, 3.0, 3.0]),
        ),
        (
            "Imputer",
            f64_bytes(&[bits, -0.0, f64::INFINITY, bits]),
            vec![2, 2],
            DataType::Float64,
            DataType::Float64,
            vec![
                ("imputed_value_floats", Attribute::Floats(vec![7.0, 9.0])),
                ("replaced_value_float", Attribute::Float(f32::NAN)),
            ],
            f64_bytes(&[7.0, -0.0, f64::INFINITY, 9.0]),
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("ai.onnx.ml", 1);
        let x = graph.create_named_value("x", dtype, static_shape(shape.iter().copied()));
        let y = graph.create_named_value("y", output_dtype, static_shape(shape.iter().copied()));
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), op, vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .extend(attrs.into_iter().map(|(name, value)| (name.into(), value)));
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let input = Tensor::from_raw(dtype, shape, &input).unwrap();
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].dtype, output_dtype, "{op}");
        assert_eq!(output[0].as_bytes(), expected, "{op}");
    }
}

#[test]
fn strict_ml_tree_regressor_upgrade_executes_sparse_targets_and_constant_tree() {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0, 1]),
        ("nodes_nodeids", vec![0, 3, 4, 0]),
        ("nodes_featureids", vec![0, 0, 0, 0]),
        ("nodes_truenodeids", vec![3, 0, 0, 0]),
        ("nodes_falsenodeids", vec![4, 0, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0, 0]),
        ("target_treeids", vec![0, 0, 1]),
        ("target_nodeids", vec![3, 4, 0]),
        ("target_ids", vec![0, 1, 1]),
    ] {
        node.attributes.insert(name.into(), Attribute::Ints(data));
    }
    node.attributes
        .insert("n_targets".into(), Attribute::Int(2));
    node.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    node.attributes.insert(
        "nodes_values".into(),
        Attribute::Floats(vec![0.5, 0.0, 0.0, 0.0]),
    );
    node.attributes.insert(
        "target_weights".into(),
        Attribute::Floats(vec![-2.0, 4.0, 1.0]),
    );
    for (dtype, input) in [
        (
            DataType::Float32,
            Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap(),
        ),
        (
            DataType::Int64,
            Tensor::from_i64(&[3, 1], &[0, 1, i64::MIN]).unwrap(),
        ),
    ] {
        for (aggregate, expected) in [
            ("SUM", [-2.0, 1.0, 0.0, 5.0, -2.0, 1.0]),
            ("MIN", [-2.0, 1.0, f32::MAX, 1.0, -2.0, 1.0]),
            ("MAX", [-2.0, 1.0, -f32::MAX, 4.0, -2.0, 1.0]),
        ] {
            let mut graph = graph.clone();
            if dtype == DataType::Int64 {
                graph.set_opset_import("", 13);
                graph.value_mut(x).set_dtype(dtype);
            }
            let mut node = node.clone();
            node.attributes.insert(
                "aggregate_function".into(),
                Attribute::String(aggregate.as_bytes().to_vec()),
            );
            graph.insert_node(node);
            let mut session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .option("opset_conversion", "strict")
                .build()
                .unwrap();
            assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
            assert!(
                session
                    .graph()
                    .nodes()
                    .values()
                    .any(|node| node.op_type == "TreeEnsemble")
            );
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                expected,
                "{dtype:?} {aggregate}"
            );
        }
    }
    graph.set_opset_import("", 13);
    graph.value_mut(x).set_dtype(DataType::Int64);
    node.attributes.insert(
        "nodes_values".into(),
        Attribute::Floats(vec![16_777_216.0, 0.0, 0.0, 0.0]),
    );
    graph.insert_node(node);
    let error = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .err()
        .expect("large integer splits must preserve their precision");
    assert!(
        error
            .to_string()
            .contains("safe Float32 comparison interval"),
        "{error}"
    );
}

#[test]
fn strict_ml_fp64_regressor_keeps_split_and_score_precision_until_the_output() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 1]));
    graph.add_input(x);
    graph.add_output(y);
    let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0, 1]),
        ("nodes_nodeids", vec![0, 1, 2, 0]),
        ("nodes_featureids", vec![0, 0, 0, 0]),
        ("nodes_truenodeids", vec![1, 0, 0, 0]),
        ("nodes_falsenodeids", vec![2, 0, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0, 0]),
        ("target_treeids", vec![0, 0, 0, 0, 1]),
        ("target_nodeids", vec![1, 1, 1, 2, 0]),
        ("target_ids", vec![0, 0, 0, 0, 0]),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    let threshold = f64::from_bits(1.0f64.to_bits() + 1);
    let next = f64::from_bits(threshold.to_bits() + 1);
    let bytes = |data: &[f64]| {
        data.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    for (name, data) in [
        ("nodes_values_as_tensor", &[threshold, 0.0, 0.0, 0.0][..]),
        (
            "target_weights_as_tensor",
            &[16_777_217.0, 0.5, -16_777_216.0, 3.0, 4.0][..],
        ),
    ] {
        tree.attributes.insert(
            name.into(),
            Attribute::Tensor(nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![data.len()],
                bytes(data),
            )),
        );
    }
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(1));
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    let input = Tensor::from_raw(
        DataType::Float64,
        vec![3, 1],
        &bytes(&[threshold, next, f64::NAN]),
    )
    .unwrap();
    for (mode, expected) in [("SUM", [5.5, 7.0, 5.5]), ("AVERAGE", [3.0, 3.75, 3.0])] {
        let mut graph = graph.clone();
        let mut tree = tree.clone();
        tree.attributes.insert(
            "aggregate_function".into(),
            Attribute::String(mode.as_bytes().to_vec()),
        );
        if mode == "AVERAGE" {
            tree.attributes.insert(
                "base_values_as_tensor".into(),
                Attribute::Tensor(nxrt_ir::TensorData::from_raw(
                    DataType::Float64,
                    vec![1],
                    bytes(&[0.25]),
                )),
            );
        }
        graph.insert_node(tree);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].dtype, DataType::Float32);
        assert_eq!(output[0].to_vec_f32(), expected, "{mode}");
    }
}

#[test]
fn strict_ml_tree_leaf_votes_keep_order_and_average_original_trees() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    node.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0, 1]),
        ("nodes_nodeids", vec![0, 1, 2, 0]),
        ("nodes_featureids", vec![0, 0, 0, 0]),
        ("nodes_truenodeids", vec![1, 0, 0, 0]),
        ("nodes_falsenodeids", vec![2, 0, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0, 0]),
        ("target_treeids", vec![0, 0, 0, 0, 0, 1]),
        ("target_nodeids", vec![1, 1, 1, 1, 2, 0]),
        ("target_ids", vec![0, 0, 0, 1, 0, 1]),
    ] {
        node.attributes.insert(name.into(), Attribute::Ints(data));
    }
    node.attributes
        .insert("n_targets".into(), Attribute::Int(2));
    node.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    node.attributes.insert(
        "nodes_values".into(),
        Attribute::Floats(vec![0.5, 0.0, 0.0, 0.0]),
    );
    node.attributes.insert(
        "target_weights".into(),
        Attribute::Floats(vec![16_777_216.0, 1.0, -16_777_216.0, 4.0, 8.0, 6.0]),
    );
    node.attributes.insert(
        "aggregate_function".into(),
        Attribute::String(b"AVERAGE".to_vec()),
    );
    node.attributes
        .insert("base_values".into(), Attribute::Floats(vec![0.5, -1.0]));
    let x = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    let raw = [0.5f32, 4.0, 4.5, 2.0, 0.5, 4.0];
    for transform in ["NONE", "LOGISTIC", "SOFTMAX"] {
        let mut graph = graph.clone();
        let mut node = node.clone();
        node.attributes.insert(
            "post_transform".into(),
            Attribute::String(transform.as_bytes().to_vec()),
        );
        graph.insert_node(node);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let actual = session.run(&[("x", &x)]).unwrap()[0].to_vec_f32();
        if transform == "NONE" {
            assert_eq!(actual, raw);
        } else if transform == "LOGISTIC" {
            assert_eq!(actual.len(), raw.len());
            for (got, score) in actual.into_iter().zip(raw) {
                let expected = 1.0 / (1.0 + (-score).exp());
                assert!(
                    (got - expected).abs() <= 1.0e-6,
                    "score {score}: expected {expected}, got {got}"
                );
            }
        } else {
            assert_eq!(actual.len(), raw.len());
            for (row, scores) in actual.chunks_exact(2).zip(raw.chunks_exact(2)) {
                let expected = 1.0 / (1.0 + (scores[1] - scores[0]).exp());
                assert!((row[0] - expected).abs() <= 1.0e-6);
                assert!((row[0] + row[1] - 1.0).abs() <= 1.0e-6);
            }
        }
    }
}

fn legacy_regression_with_transform(
    transform: &str,
    targets: usize,
    leaves: [&[(i64, f32)]; 2],
) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 1]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3, targets]));
    graph.add_input(x);
    graph.add_output(y);
    let mut tree = Node::new(NodeId(0), "TreeEnsembleRegressor", vec![Some(x)], vec![y]);
    tree.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0]),
        ("nodes_nodeids", vec![0, 1, 2]),
        ("nodes_featureids", vec![0, 0, 0]),
        ("nodes_truenodeids", vec![1, 0, 0]),
        ("nodes_falsenodeids", vec![2, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0]),
        ("target_treeids", vec![0; leaves[0].len() + leaves[1].len()]),
        (
            "target_nodeids",
            [vec![1; leaves[0].len()], vec![2; leaves[1].len()]].concat(),
        ),
        (
            "target_ids",
            leaves.into_iter().flatten().map(|vote| vote.0).collect(),
        ),
    ] {
        tree.attributes.insert(name.into(), Attribute::Ints(data));
    }
    tree.attributes
        .insert("n_targets".into(), Attribute::Int(targets as i64));
    tree.attributes.insert(
        "post_transform".into(),
        Attribute::String(transform.as_bytes().to_vec()),
    );
    tree.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    tree.attributes.insert(
        "nodes_values".into(),
        Attribute::Floats(vec![0.5, 0.0, 0.0]),
    );
    tree.attributes.insert(
        "target_weights".into(),
        Attribute::Floats(leaves.into_iter().flatten().map(|vote| vote.1).collect()),
    );
    graph.insert_node(tree);
    graph
}

#[test]
fn strict_ml_regressor_converts_probit_and_softmax_zero_for_proven_ranges() {
    let input = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    let probit = legacy_regression_with_transform("PROBIT", 1, [&[(0, 0.25)], &[(0, 0.75)]]);
    let softmax = legacy_regression_with_transform(
        "SOFTMAX_ZERO",
        3,
        [&[(1, -2.0), (2, 1.0)], &[(1, -1.0), (2, 3.0)]],
    );
    let q = 0.674_574_2f32;
    let first = 1.0 / (1.0 + 3.0f32.exp());
    let second = 1.0 / (1.0 + 4.0f32.exp());
    for (graph, mode, expected) in [
        (probit, 4, vec![-q, q, -q]),
        (
            softmax,
            3,
            vec![
                0.0,
                first,
                1.0 - first,
                0.0,
                second,
                1.0 - second,
                0.0,
                first,
                1.0 - first,
            ],
        ),
    ] {
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let tree = session.graph().nodes().values().next().unwrap();
        assert_eq!(tree.op_type, "TreeEnsemble");
        assert_eq!(
            tree.attr("post_transform").and_then(Attribute::as_int),
            Some(mode)
        );
        let actual = session.run(&[("x", &input)]).unwrap()[0].to_vec_f32();
        assert_eq!(actual.len(), expected.len());
        for (got, want) in actual.into_iter().zip(expected) {
            assert!(
                (got - want).abs() <= 1e-6,
                "mode {mode}: got {got}, want {want}"
            );
        }
    }
}

#[test]
fn strict_ml_regressor_declines_ambiguous_probit_and_softmax_zero_ranges() {
    for (graph, expected) in [
        (
            legacy_regression_with_transform("PROBIT", 1, [&[(0, 0.0)], &[(0, 1.0)]]),
            "not provably inside",
        ),
        (
            legacy_regression_with_transform("PROBIT", 1, [&[(0, 1e-9)], &[(0, 0.25)]]),
            "Float32 rounding",
        ),
        (
            legacy_regression_with_transform(
                "PROBIT",
                1,
                [
                    &[(0, 16_777_216.0), (0, 0.5), (0, -16_777_216.0)],
                    &[(0, 0.5)],
                ],
            ),
            "Float32 rounding",
        ),
        (
            legacy_regression_with_transform(
                "SOFTMAX_ZERO",
                2,
                [&[(0, 5e-8), (1, 1.0)], &[(1, 2.0)]],
            ),
            "near-zero interval",
        ),
        (
            legacy_regression_with_transform("SOFTMAX_ZERO", 2, [&[(0, -1000.0)], &[(0, -1001.0)]]),
            "provably positive unmasked score",
        ),
    ] {
        let err = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .err()
            .expect("unproven score profiles must be rejected");
        assert!(err.to_string().contains(expected), "{err}");
    }
}

fn ml_tree_classifier_graph(classes: Attribute, class_ids: Vec<i64>, weights: Vec<f32>) -> Graph {
    let (label_attr, label_dtype, count) = match &classes {
        Attribute::Ints(values) => ("classlabels_int64s", DataType::Int64, values.len()),
        Attribute::Strings(values) => ("classlabels_strings", DataType::String, values.len()),
        _ => panic!("test requires integer or string class labels"),
    };
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    graph.set_opset_import("ai.onnx.ml", 3);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([3, 1]));
    let labels = graph.create_named_value("labels", label_dtype, static_shape([3]));
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([3, count]));
    graph.add_input(x);
    graph.set_outputs(vec![labels, scores]);
    let mut node = Node::new(
        NodeId(0),
        "TreeEnsembleClassifier",
        vec![Some(x)],
        vec![labels, scores],
    );
    node.set_domain("ai.onnx.ml");
    for (name, data) in [
        ("nodes_treeids", vec![0, 0, 0]),
        ("nodes_nodeids", vec![0, 3, 4]),
        ("nodes_featureids", vec![0, 0, 0]),
        ("nodes_truenodeids", vec![3, 0, 0]),
        ("nodes_falsenodeids", vec![4, 0, 0]),
        ("nodes_missing_value_tracks_true", vec![1, 0, 0]),
        ("class_treeids", vec![0, 0, 0]),
        ("class_nodeids", vec![3, 3, 4]),
        ("class_ids", class_ids),
    ] {
        node.attributes.insert(name.into(), Attribute::Ints(data));
    }
    node.attributes.insert(
        "nodes_modes".into(),
        Attribute::Strings(
            ["BRANCH_LEQ", "LEAF", "LEAF"]
                .map(|s| s.as_bytes().to_vec())
                .into(),
        ),
    );
    node.attributes.insert(
        "nodes_values".into(),
        Attribute::Floats(vec![0.5, 0.0, 0.0]),
    );
    node.attributes.insert(label_attr.into(), classes);
    node.attributes
        .insert("class_weights".into(), Attribute::Floats(weights));
    graph.insert_node(node);
    graph
}

#[test]
fn strict_ml_tree_classifier_upgrade_preserves_scores_and_first_ties() {
    let graph = ml_tree_classifier_graph(
        Attribute::Ints(vec![100, 300, 500]),
        vec![2, 0, 1],
        vec![2.0, 1.0, -4.0],
    );
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .any(|node| node.op_type == "TreeEnsemble")
    );
    let x = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    let values = session.run(&[("x", &x)]).unwrap();
    assert_eq!(values[0].to_vec_i64(), [500, 100, 500]);
    assert_eq!(
        values[1].to_vec_f32(),
        [1., 0., 2., 0., -4., 0., 1., 0., 2.]
    );
}

#[test]
fn strict_ml_integer_classifier_preserves_legacy_float32_threshold_rounding() {
    let graph = ml_tree_classifier_graph(
        Attribute::Ints(vec![10, 20]),
        vec![0, 0, 0],
        vec![0.25, 0.25, 0.75],
    );
    let x = graph.inputs()[0];
    let tree = graph.nodes().values().next().unwrap().id();
    for (dtype, input) in [
        (
            DataType::Int32,
            Tensor::from_raw(
                DataType::Int32,
                vec![3, 1],
                &[16_777_216i32, 16_777_217, 16_777_218]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        ),
        (
            DataType::Int64,
            Tensor::from_i64(&[3, 1], &[16_777_216, 16_777_217, 16_777_218]).unwrap(),
        ),
    ] {
        let mut graph = graph.clone();
        graph.value_mut(x).set_dtype(dtype);
        graph.node_mut(tree).attributes_mut().insert(
            "nodes_values".into(),
            Attribute::Floats(vec![16_777_216.0, 0.0, 0.0]),
        );
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let results = session.run(&[("x", &input)]).unwrap();
        assert_eq!(results[0].to_vec_i64(), [10, 10, 20]);
        assert_eq!(results[1].to_vec_f32(), [0.5, 0.5, 0.5, 0.5, 0.25, 0.75]);
    }
}

#[test]
fn strict_ml_multiclass_transforms_scores_without_reselecting_the_label() {
    let mut graph = ml_tree_classifier_graph(
        Attribute::Ints(vec![100, 300, 500]),
        vec![2, 0, 1],
        vec![2.0, 1.0, -4.0],
    );
    let id = graph.nodes().values().next().unwrap().id();
    graph.node_mut(id).attributes_mut().insert(
        "base_values_as_tensor".into(),
        Attribute::Tensor(nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![3],
            [100.25f32, 104.0, 100.5]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )),
    );
    let x = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    let logits = [
        101.25f32, 104.0, 102.5, 100.25, 100.0, 100.5, 101.25, 104.0, 102.5,
    ];
    for (transform, expected) in [
        ("NONE", logits),
        ("LOGISTIC", [1.0; 9]),
        ("SOFTMAX", {
            let mut probabilities = logits;
            for row in probabilities.chunks_exact_mut(3) {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp = [row[0], row[1], row[2]].map(|score| (score - max).exp());
                let sum = exp.into_iter().sum::<f32>();
                row.copy_from_slice(&exp.map(|term| term / sum));
            }
            probabilities
        }),
    ] {
        let mut graph = graph.clone();
        graph.node_mut(id).attributes_mut().insert(
            "post_transform".into(),
            Attribute::String(transform.as_bytes().to_vec()),
        );
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let values = session.run(&[("x", &x)]).unwrap();
        assert_eq!(values[0].to_vec_i64(), [300, 500, 300], "{transform}");
        let scores = values[1].to_vec_f32();
        assert_eq!(scores.len(), expected.len());
        for (got, want) in scores.into_iter().zip(expected) {
            assert!(
                (got - want).abs() <= 1.0e-6,
                "{transform}: got {got}, want {want}"
            );
        }
    }
}

#[test]
fn strict_ml_classifier_probit_converts_only_proven_interior_probabilities() {
    let mut graph = ml_tree_classifier_graph(
        Attribute::Ints(vec![100, 300, 500]),
        vec![0, 2, 2],
        vec![0.125, 0.25, -0.25],
    );
    let id = graph.nodes().values().next().unwrap().id();
    let mut tree = graph.node_mut(id);
    tree.attributes_mut().insert(
        "post_transform".into(),
        Attribute::String(b"PROBIT".to_vec()),
    );
    tree.attributes_mut().insert(
        "base_values".into(),
        Attribute::Floats(vec![0.25, 0.5, 0.5]),
    );
    let mut session = InferenceSession::builder()
        .model_graph(graph.clone(), Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert_eq!(
        session
            .graph()
            .nodes()
            .values()
            .filter(|n| n.op_type == "TreeEnsemble")
            .count(),
        1
    );
    let input = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    let output = session.run(&[("x", &input)]).unwrap();
    assert_eq!(output[0].to_vec_i64(), [500, 300, 500]);
    let yes = [-0.318_639f32, 0.0, 0.674_49];
    let no = [-0.674_49f32, 0.0, -0.674_49];
    let scores = output[1].to_vec_f32();
    assert_eq!(scores.len(), 9);
    for (got, want) in scores.into_iter().zip([yes, no, yes].concat()) {
        assert!((got - want).abs() <= 1.0e-4, "got {got}, want {want}");
    }

    graph.node_mut(id).attributes_mut().insert(
        "base_values".into(),
        Attribute::Floats(vec![0.25, 0.5, 0.75]),
    );
    let error = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .err()
        .expect("a possible legacy endpoint cannot be rewritten");
    assert!(error.to_string().contains("not provably inside"), "{error}");
}

#[test]
fn strict_ml_classifier_softmax_zero_masks_exact_zeros_without_reselecting_labels() {
    let input = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    let first = 1.0 / (1.0 + 5.0f32.exp());
    let second = 1.0 / (1.0 + 6.0f32.exp());
    for (class_ids, weights, base, expected) in [
        (
            vec![0, 2, 2],
            vec![0.0, 1.0, 1.5],
            None,
            [0.0, 0.0, 1.0].repeat(3),
        ),
        (
            vec![0, 0, 1],
            vec![1.0, 0.0, 0.0],
            Some(vec![-4.0, 0.0, 2.0]),
            vec![
                first,
                0.0,
                1.0 - first,
                second,
                0.0,
                1.0 - second,
                first,
                0.0,
                1.0 - first,
            ],
        ),
    ] {
        let mut graph =
            ml_tree_classifier_graph(Attribute::Ints(vec![100, 300, 500]), class_ids, weights);
        let id = graph.nodes().values().next().unwrap().id();
        let mut tree = graph.node_mut(id);
        tree.attributes_mut().insert(
            "post_transform".into(),
            Attribute::String(b"SOFTMAX_ZERO".to_vec()),
        );
        if let Some(base) = base {
            tree.attributes_mut()
                .insert("base_values".into(), Attribute::Floats(base));
        }
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].to_vec_i64(), [500, 500, 500]);
        let scores = output[1].to_vec_f32();
        assert_eq!(scores.len(), expected.len());
        for (got, want) in scores.into_iter().zip(expected) {
            if want == 0.0 {
                assert_eq!(got, 0.0);
            } else {
                assert!((got - want).abs() <= 1e-6, "got {got}, want {want}");
            }
        }
    }
}

#[test]
fn strict_ml_classifier_softmax_zero_proves_ranges_after_base_values() {
    let mut graph = ml_tree_classifier_graph(
        Attribute::Ints(vec![100, 300, 500]),
        vec![0, 0, 1],
        vec![0.0, 0.0, 0.0],
    );
    let id = graph.nodes().values().next().unwrap().id();
    let mut tree = graph.node_mut(id);
    tree.attributes_mut().insert(
        "post_transform".into(),
        Attribute::String(b"SOFTMAX_ZERO".to_vec()),
    );
    tree.attributes_mut().insert(
        "base_values".into(),
        Attribute::Floats(vec![1e-8, 0.0, 2.0]),
    );
    let error = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .err()
        .expect("a near-zero base changes the legacy mask behavior");
    assert!(error.to_string().contains("near-zero interval"), "{error}");
}

#[test]
fn strict_ml_multiclass_requires_class_coverage_for_transform_without_base() {
    let mut graph = ml_tree_classifier_graph(
        Attribute::Ints(vec![100, 300, 500]),
        vec![2, 0, 1],
        vec![-2.0, -1.0, -4.0],
    );
    let id = graph.nodes().values().next().unwrap().id();
    graph.node_mut(id).attributes_mut().insert(
        "post_transform".into(),
        Attribute::String(b"LOGISTIC".to_vec()),
    );
    let error = InferenceSession::builder()
        .model_graph(graph.clone(), Default::default())
        .option("opset_conversion", "strict")
        .build()
        .err()
        .expect("cannot prove that each class participates in label selection");
    assert!(
        error
            .to_string()
            .contains("guaranteed vote for every class"),
        "{error}"
    );

    let mut tree = graph.node_mut(id);
    for (name, data) in [
        ("class_treeids", vec![0; 6]),
        ("class_nodeids", vec![3, 3, 3, 4, 4, 4]),
        ("class_ids", vec![0, 1, 2, 0, 1, 2]),
    ] {
        tree.attributes_mut()
            .insert(name.into(), Attribute::Ints(data));
    }
    tree.attributes_mut().insert(
        "class_weights".into(),
        Attribute::Floats(vec![0.0, 1.0, -2.0, -1.0, -2.0, 0.0]),
    );
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    let x = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    let result = session.run(&[("x", &x)]).unwrap();
    assert_eq!(result[0].to_vec_i64(), [300, 500, 300]);
    assert_eq!(result[1].to_vec_f32()[0], 0.5);
}

#[test]
fn strict_ml_multiclass_declines_ambiguous_base_accumulation_order() {
    let mut graph = ml_tree_classifier_graph(
        Attribute::Ints(vec![100, 300, 500]),
        vec![0, 0, 1],
        vec![16_777_216.0, -16_777_216.0, 4.0],
    );
    let id = graph.nodes().values().next().unwrap().id();
    graph
        .node_mut(id)
        .attributes_mut()
        .insert("base_values".into(), Attribute::Floats(vec![1.0, 0.0, 0.0]));
    let error = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .err()
        .expect("ambiguous base order must not silently change the scores");
    assert!(error.to_string().contains("legacy base order"), "{error}");
}

#[test]
fn strict_ml_binary_probability_classifier_preserves_strings_and_both_scores() {
    let graph = ml_tree_classifier_graph(
        Attribute::Strings(vec![b"negative".to_vec(), b"positive".to_vec()]),
        vec![0, 0, 0],
        vec![0.25, 0.25, 0.75],
    );
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
    assert!(session.graph().nodes().values().any(|node| {
        node.op_type == "TreeEnsemble"
            && node.attr("n_targets").and_then(Attribute::as_int) == Some(1)
    }));
    let x = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    let values = session.run(&[("x", &x)]).unwrap();
    assert_eq!(
        values[0].as_strings().unwrap(),
        ["negative", "positive", "negative"]
    );
    assert_eq!(values[1].to_vec_f32(), [0.5, 0.5, 0.25, 0.75, 0.5, 0.5]);
}

#[test]
fn strict_ml_binary_tree_logistic_preserves_legacy_margins_and_ties() {
    let input = Tensor::from_f32(&[3, 1], &[0.5, 0.75, f32::NAN]).unwrap();
    for (weights, labels, expected) in [
        (
            [-0.25, 0.0, 0.75],
            [i64::MAX, i64::MIN, i64::MAX],
            [[0.562_176_5, 0.437_823_5], [0.320_821_3, 0.679_178_7]],
        ),
        (
            [-0.75, 0.75, 32.0],
            [i64::MAX, i64::MIN, i64::MAX],
            [[0.5, 0.5], [0.0, 1.0]],
        ),
        (
            [0.0, 0.0, 0.75],
            [i64::MAX, i64::MIN, i64::MAX],
            [[0.5, 0.5], [0.320_821_3, 0.679_178_7]],
        ),
    ] {
        let mut graph = ml_tree_classifier_graph(
            Attribute::Ints(vec![i64::MAX, i64::MIN]),
            vec![0; 3],
            weights.to_vec(),
        );
        let tree = graph.nodes().values().next().unwrap().id();
        graph.node_mut(tree).attributes_mut().insert(
            "post_transform".into(),
            Attribute::String("LOGISTIC".into()),
        );
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .device(nxrt_session::DevicePreference::Cpu)
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(5));
        let outputs = session.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].to_vec_i64(), labels);
        assert_eq!(outputs[1].shape, [3, 2]);
        let [left, right] = expected;
        for (got, want) in outputs[1]
            .to_vec_f32()
            .into_iter()
            .zip([left, right, left].into_iter().flatten())
        {
            if matches!(want, 0.0 | 0.5 | 1.0) {
                assert_eq!(got, want);
            } else {
                assert!((got - want).abs() <= 1e-6, "{got} != {want}");
            }
        }
    }
}

#[test]
fn strict_ml_binary_tree_logistic_rejects_an_ambiguous_label() {
    let tiny = 2f32.powi(-25);
    for (weights, reason) in [
        ([0.0, 0.0, 0.5], "legacy 0.5 label threshold"),
        ([-tiny, 0.0, tiny], "round opposite margins to a tie"),
    ] {
        let mut graph =
            ml_tree_classifier_graph(Attribute::Ints(vec![17, 91]), vec![0; 3], weights.to_vec());
        let tree = graph.nodes().values().next().unwrap().id();
        graph.node_mut(tree).attributes_mut().insert(
            "post_transform".into(),
            Attribute::String("LOGISTIC".into()),
        );
        let Err(error) = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
        else {
            panic!("accepted a binary LOGISTIC graph with ambiguous labels");
        };
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
fn strict_ml_binary_classifier_declines_ambiguous_score_layouts() {
    for (class_ids, weights) in [
        (vec![0, 0, 0], vec![0.25, 0.25, -0.75]),
        (vec![0, 0, 1], vec![0.25, 0.25, 0.75]),
        (vec![1, 1, 1], vec![0.25, 0.25, 0.75]),
    ] {
        let graph = ml_tree_classifier_graph(Attribute::Ints(vec![100, 300]), class_ids, weights);
        let error = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .err()
            .expect("conversion must refuse an ambiguous binary score layout");
        assert!(
            error.to_string().contains("binary probability conversion"),
            "{error}"
        );
    }
}

#[test]
fn strict_conversion_runs_before_native_fusion_and_preserves_softmax_semantics() {
    let graph = softmax_graph();
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let mut baseline = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("optimization", "none")
        .build()
        .unwrap();
    let mut converted = InferenceSession::builder()
        .model_graph(graph, weights)
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(converted.graph().opset_import(""), Some(29));
    let tensor = Tensor::from_f32(&[1, 2, 3], &[0.5, -1.0, 2.0, -0.5, 1.5, 0.25]).unwrap();
    let reference = baseline.run(&[("x", &tensor)]).unwrap();
    let actual = converted.run(&[("x", &tensor)]).unwrap();
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].shape, reference[0].shape);
    for (actual, reference) in actual[0].to_vec_f32().iter().zip(reference[0].to_vec_f32()) {
        assert!(
            (actual - reference).abs() <= 1e-6,
            "{actual} != {reference}"
        );
    }
    assert!((actual[0].to_vec_f32().iter().sum::<f32>() - 1.0).abs() <= 1e-6);
}

#[test]
fn strict_softmax_conversion_preserves_empty_static_and_dynamic_shapes() {
    for symbolic in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 12);
        let mut shape = static_shape([2, 3, 0, 4, 5]);
        if symbolic {
            shape[2] = Dim::Symbolic(graph.intern_symbol("extent"));
        }
        let x = graph.create_named_value("x", DataType::Float32, shape.clone());
        let y = graph.create_named_value("y", DataType::Float32, shape);
        graph.add_input(x);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]);
        node.attributes.insert("axis".into(), Attribute::Int(3));
        graph.insert_node(node);
        let weights = Arc::new(nxrt_loader::WeightStore::new());
        let mut baseline = InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .option("optimization", "none")
            .build()
            .unwrap();
        let mut converted = InferenceSession::builder()
            .model_graph(graph, weights)
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(converted.graph().opset_import(""), Some(29));
        let extents: &[usize] = if symbolic { &[0, 1, 0] } else { &[0] };
        for &extent in extents {
            let shape = [2, 3, extent, 4, 5];
            let data = (0..shape.iter().product())
                .map(|i| (i % 20) as f32 * 0.1)
                .collect::<Vec<_>>();
            let input = Tensor::from_f32(&shape, &data).unwrap();
            let expected = baseline.run(&[("x", &input)]).unwrap();
            let actual = converted.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].shape, shape);
            assert_eq!(actual[0].shape, expected[0].shape);
            for (actual, expected) in actual[0].to_vec_f32().iter().zip(expected[0].to_vec_f32()) {
                assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
            }
        }
    }
}

#[test]
fn strict_unknown_node_reports_scope_and_invalid_policy_is_explicit() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "FutureOp", vec![Some(x)], vec![y]);
    node.name = "future".into();
    graph.insert_node(node);
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let error = match InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("opset_conversion", "strict")
        .build()
    {
        Err(error) => error,
        Ok(_) => panic!("strict conversion must reject an unknown standard operator"),
    };
    assert!(
        matches!(error, SessionError::OpsetConversion { diagnostics } if diagnostics.contains("model/future") && diagnostics.contains("FutureOp"))
    );
    assert!(matches!(
        InferenceSession::builder().model_graph(graph, weights).option("opset_conversion", "invalid").build(),
        Err(SessionError::InvalidOption { key, .. }) if key == "opset_conversion"
    ));
}

#[test]
fn hamming_window_conversion_keeps_legacy_coefficients_bit_exact() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([8]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "HammingWindow",
        vec![Some(x)],
        vec![y],
    ));
    let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
    let mut baseline = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("optimization", "none")
        .build()
        .unwrap();
    let mut converted = InferenceSession::builder()
        .model_graph(graph, weights)
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(converted.graph().opset_import(""), Some(29));
    let node = converted
        .graph()
        .nodes()
        .values()
        .find(|node| node.op_type == "HammingWindow")
        .unwrap();
    assert_eq!(
        node.attr("alpha").and_then(Attribute::as_float),
        Some((25.0f64 / 46.0) as f32)
    );
    let input = Tensor::from_raw(DataType::Int64, vec![], &8i64.to_le_bytes()).unwrap();
    let old = baseline.run(&[("x", &input)]).unwrap();
    let new = converted.run(&[("x", &input)]).unwrap();
    assert_eq!(old[0].to_vec_f32(), new[0].to_vec_f32());
}

#[test]
fn strict_group_norm_upgrade_retains_double_stash_and_affine() {
    let make_graph = |opset, affine_width| {
        let mut graph = Graph::new();
        graph.set_opset_import("", opset);
        let x = graph.create_named_value("x", DataType::Float64, static_shape([1, 2, 2]));
        let scale =
            graph.create_named_value("scale", DataType::Float64, static_shape([affine_width]));
        let bias =
            graph.create_named_value("bias", DataType::Float64, static_shape([affine_width]));
        let y = graph.create_named_value("y", DataType::Float64, static_shape([1, 2, 2]));
        graph.set_inputs(vec![x, scale, bias]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(scale), Some(bias)],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(1));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(0.75));
        graph.insert_node(node);
        graph
    };
    let double = |shape, values: &[f64]| {
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        Tensor::from_raw(DataType::Float64, shape, &bytes).unwrap()
    };
    let x = double(
        vec![1, 2, 2],
        &[16_777_216.0, 16_777_217.0, 16_777_216.0, 16_777_217.0],
    );
    let scale = double(vec![1], &[2.0]);
    let bias = double(vec![1], &[-0.25]);
    let feeds = [("x", &x), ("scale", &scale), ("bias", &bias)];
    let mut baseline = InferenceSession::builder()
        .model_graph(make_graph(18, 1), Default::default())
        .option("opset_conversion", "off")
        .build()
        .unwrap();
    let mut upgraded = InferenceSession::builder()
        .model_graph(make_graph(18, 1), Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(upgraded.graph().opset_import(""), Some(29));
    let node = upgraded
        .graph()
        .nodes()
        .values()
        .find(|node| node.op_type == "GroupNormalization")
        .unwrap();
    assert_eq!(
        node.attr("stash_type").and_then(Attribute::as_int),
        Some(11)
    );
    let upgraded = upgraded.run(&feeds).unwrap();
    assert_eq!(
        upgraded[0].as_bytes(),
        [-1.25f64, 0.75, -1.25, 0.75].map(f64::to_le_bytes).concat(),
    );
    assert_eq!(
        upgraded[0].as_bytes(),
        baseline.run(&feeds).unwrap()[0].as_bytes()
    );

    let mut default_stash = InferenceSession::builder()
        .model_graph(make_graph(29, 2), Default::default())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    let scale = double(vec![2], &[2.0, 3.0]);
    let bias = double(vec![2], &[-0.25, 16_777_217.0]);
    let output = default_stash
        .run(&[("x", &x), ("scale", &scale), ("bias", &bias)])
        .unwrap();
    assert_eq!(
        output[0].as_bytes(),
        [-0.25f64, -0.25, 16_777_217.0, 16_777_217.0]
            .map(f64::to_le_bytes)
            .concat(),
    );
}

#[test]
fn strict_group_norm_upgrade_retains_low_precision_stashes() {
    for (dtype, input, epsilon, expected) in [
        (DataType::Float16, [0.0, 300.0], 0.75, [0.25, 0.25]),
        (
            DataType::BFloat16,
            [16.0, 17.0],
            0.75,
            [
                0.25 - half::bf16::from_f32(0.5 / half::bf16::from_f32(0.75f32.sqrt()).to_f32())
                    .to_f32(),
                0.25 + half::bf16::from_f32(0.5 / half::bf16::from_f32(0.75f32.sqrt()).to_f32())
                    .to_f32(),
            ],
        ),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 18);
        let x = graph.create_named_value("x", dtype, static_shape([1, 2, 1]));
        let scale = graph.create_named_value("scale", dtype, static_shape([1]));
        let bias = graph.create_named_value("bias", dtype, static_shape([1]));
        let y = graph.create_named_value("y", dtype, static_shape([1, 2, 1]));
        for value in [x, scale, bias] {
            graph.add_input(value);
        }

        graph.add_output(y);
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(scale), Some(bias)],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(1));
        node.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
        graph.insert_node(node);
        let mut baseline = InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("opset_conversion", "off")
            .build()
            .unwrap();
        let mut strict = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("opset_conversion", "strict")
            .build()
            .unwrap();
        assert_eq!(strict.graph().opset_import(""), Some(29));
        let node = strict
            .graph()
            .nodes()
            .values()
            .find(|node| node.op_type == "GroupNormalization")
            .unwrap();
        assert_eq!(
            node.attr("stash_type").and_then(Attribute::as_int),
            Some(dtype as i64)
        );
        let encode = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|&value| match dtype {
                    DataType::Float16 => half::f16::from_f32(value).to_le_bytes(),
                    _ => half::bf16::from_f32(value).to_le_bytes(),
                })
                .collect()
        };
        let x = Tensor::from_raw(dtype, vec![1, 2, 1], &encode(&input)).unwrap();
        let scale = Tensor::from_raw(dtype, vec![1], &encode(&[1.0])).unwrap();
        let bias = Tensor::from_raw(dtype, vec![1], &encode(&[0.25])).unwrap();
        let feeds = [("x", &x), ("scale", &scale), ("bias", &bias)];
        let output = strict.run(&feeds).unwrap();
        assert_eq!(output[0].as_bytes(), encode(&expected), "{dtype:?}");
        assert_eq!(
            output[0].as_bytes(),
            baseline.run(&feeds).unwrap()[0].as_bytes(),
            "{dtype:?}"
        );
    }
}

fn relu_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]);
    node.name = "relu".into();
    graph.insert_node(node);
    graph
}

#[test]
fn compatible_opset_bumps_keep_layout_sensitive_primary() {
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let compiled = Arc::new(Mutex::new(Vec::new()));
    let primary = Arc::new(ReluVersionProvider {
        optimize: true,
        cpu: cpu.clone(),
        seen: Default::default(),
        compiled: compiled.clone(),
        max_opset: 29,
    });
    for policy in ["auto", "strict"] {
        compiled.lock().unwrap().clear();
        let mut session = InferenceSession::builder()
            .model_graph(relu_graph(), Arc::new(nxrt_loader::WeightStore::new()))
            .execution_providers(
                nxrt_session::ExecutionProviderOrder::new(primary.clone()).then(cpu.clone()),
            )
            .option("opset_conversion", policy)
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import(""), Some(29));
        let input = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            &[0.0, 2.0]
        );
        assert!(
            compiled.lock().unwrap().contains(&29),
            "{policy}: primary did not compile Relu at opset 29"
        );
    }
}

#[test]
fn compatible_opset_bumps_check_primary_and_additional_provider_claims() {
    let graph = relu_graph();
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let primary = Arc::new(ReluVersionProvider {
        optimize: true,
        cpu: cpu.clone(),
        seen: seen.clone(),
        compiled: Default::default(),
        max_opset: 28,
    });
    let auto = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(primary.clone())
        .build()
        .unwrap();
    assert_eq!(auto.graph().opset_import(""), Some(11));
    assert!(seen.lock().unwrap().contains(&29));
    seen.lock().unwrap().clear();
    let strict = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(primary.clone())
        .option("opset_conversion", "strict")
        .build();
    assert!(
        matches!(strict, Err(SessionError::OpsetConversion { diagnostics }) if diagnostics.contains("relu") && diagnostics.contains("opset 29") && diagnostics.contains("through opset 28"))
    );
    let order = nxrt_session::ExecutionProviderOrder::new(primary).then(cpu);
    let auto = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(order.clone())
        .build()
        .unwrap();
    assert_eq!(auto.graph().opset_import(""), Some(11));
    seen.lock().unwrap().clear();
    let mut ordered = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(order)
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(ordered.graph().opset_import(""), Some(29));
    let queries = seen.lock().unwrap().clone();
    assert!(queries.contains(&29));
    assert!(
        queries.contains(&11),
        "baseline primary claim must be queried before reporting provider movement"
    );
    let input = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
    assert_eq!(
        ordered.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        &[0.0, 2.0]
    );
}

#[test]
fn configured_cpu_fallback_participates_in_opset_checks() {
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let limited = |max_opset| {
        Arc::new(ReluVersionProvider {
            optimize: true,
            cpu: cpu.clone(),
            seen: Default::default(),
            compiled: Default::default(),
            max_opset,
        })
    };
    for (additional_limit, policy, want_opset) in
        [(0, "strict", 29), (0, "auto", 29), (28, "auto", 11)]
    {
        let order =
            nxrt_session::ExecutionProviderOrder::new(limited(0)).then(limited(additional_limit));
        let mut session = InferenceSession::builder()
            .model_graph(relu_graph(), Arc::new(nxrt_loader::WeightStore::new()))
            .execution_providers(order)
            .cpu_fallback_provider(cpu.clone())
            .option("opset_conversion", policy)
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import(""), Some(want_opset));
        let x = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            &[0.0, 2.0]
        );
    }
}

#[test]
fn strict_conversion_checks_if_bodies_but_does_not_require_an_if_kernel() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(condition);
    graph.add_input(x);
    graph.add_output(y);
    let choose = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
    for (attribute, op) in [("then_branch", "Relu"), ("else_branch", "Neg")] {
        let mut branch = Graph::new();
        let captured = branch.create_named_value("x", DataType::Float32, static_shape([2]));
        let out = branch.create_named_value("out", DataType::Float32, static_shape([2]));
        branch.add_output(out);
        branch.insert_node(Node::new(NodeId(0), op, vec![Some(captured)], vec![out]));
        graph.set_subgraph(choose, attribute, branch);
    }

    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let mut session = InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .option("opset_conversion", "strict")
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import(""), Some(29));
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let x = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
    assert_eq!(
        session
            .run(&[("condition", &condition), ("x", &x)])
            .unwrap()[0]
            .to_vec_f32(),
        &[0.0, 2.0]
    );

    let limited = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(Arc::new(ReluVersionProvider {
            optimize: true,
            cpu: Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            seen: Default::default(),
            compiled: Default::default(),
            max_opset: 28,
        }))
        .option("opset_conversion", "strict")
        .build();
    assert!(matches!(
        limited, Err(SessionError::OpsetConversion { diagnostics })
            if diagnostics.contains("attribute then_branch") && diagnostics.contains("Relu opset 29")
    ));
}

#[test]
fn source_provider_retains_imports_attributes_optional_slots_and_dead_nodes() {
    let mut g = relu_graph();
    let x = g.inputs()[0];
    let unused = g.create_named_value("unused", DataType::Float32, static_shape([2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Clip",
        vec![Some(x), None],
        vec![unused],
    ));
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let source = Arc::new(ReluVersionProvider {
        cpu: cpu.clone(),
        seen: seen.clone(),
        compiled: Default::default(),
        max_opset: 29,
        optimize: false,
    });
    for level in ["all", "basic", "none"] {
        let session = InferenceSession::builder()
            .model_graph(g.clone(), Default::default())
            .option("optimization", level)
            .execution_providers(
                nxrt_session::ExecutionProviderOrder::new(source.clone()).then(cpu.clone()),
            )
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import(""), Some(11));
        assert!(!seen.lock().unwrap().contains(&29));
        let clip = session
            .graph()
            .nodes()
            .values()
            .find(|n| n.op_type == "Clip")
            .unwrap_or_else(|| panic!("{level} removed the source Clip before provider selection"));
        assert_eq!(clip.inputs(), &[Some(x), None]);
        assert!(clip.attributes.is_empty());
    }
}

#[test]
fn declined_candidate_does_not_upgrade_the_next_provider() {
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let first = Arc::new(ReluVersionProvider {
        cpu: cpu.clone(),
        seen: Default::default(),
        compiled: Default::default(),
        max_opset: 0,
        optimize: true,
    });
    let second = Arc::new(ReluVersionProvider {
        cpu,
        seen: Default::default(),
        compiled: Default::default(),
        max_opset: 29,
        optimize: false,
    });
    // Folding removes this dead node even if version conversion declines.
    // The next candidate must receive both original nodes.
    let mut graph = relu_graph();
    let x = graph.inputs()[0];
    let unused = graph.create_named_value("unused", DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![unused]));
    let session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_providers(
            nxrt_session::ExecutionProviderOrder::new(first.clone()).then(second.clone()),
        )
        .build()
        .unwrap();
    assert_eq!(session.graph().num_nodes(), 2);
    assert!(first.seen.lock().unwrap().contains(&29));
    assert!(!second.seen.lock().unwrap().contains(&29));
    assert_eq!(session.graph().opset_import(""), Some(11));
}

#[test]
fn raw_schema_decline_allows_later_upgrade() {
    let mut g = Graph::new();
    g.set_opset_import("", 23);
    let x = g.create_named_value("x", DataType::BFloat16, static_shape([2]));
    let k = g.create_named_value("k", DataType::Int64, static_shape([1]));
    g.add_input(x);
    g.add_input(k);
    let values = g.create_named_value("values", DataType::BFloat16, static_shape([1]));
    let indices = g.create_named_value("indices", DataType::Int64, static_shape([1]));
    g.insert_node(Node::new(
        NodeId(0),
        "TopK",
        vec![Some(x), Some(k)],
        vec![values, indices],
    ));
    g.add_output(values);
    g.add_output(indices);
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let raw = Arc::new(ReluVersionProvider {
        cpu: cpu.clone(),
        seen: Default::default(),
        compiled: Default::default(),
        max_opset: 29,
        optimize: false,
    });
    let session = InferenceSession::builder()
        .model_graph(g, Default::default())
        .execution_providers(nxrt_session::ExecutionProviderOrder::new(raw).then(cpu))
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import(""), Some(29));
}

#[test]
fn mandatory_opset_conversion_is_independent_of_folding() {
    for (level, policy, folded) in [
        ("none", "none", false),
        ("basic", "none", true),
        ("basic", "auto", true),
        ("all", "none", true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 17);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
        let y = graph.create_named_value("y", DataType::Int64, static_shape([2]));
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![y]));
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .option("optimization", level)
            .option("opset_conversion", policy)
            .build()
            .unwrap();
        assert_eq!(session.graph().opset_import(""), Some(29));
        assert_eq!(session.graph().is_initializer(y), folded, "{level}");
        assert_eq!(session.graph().num_nodes(), usize::from(!folded), "{level}");
        let x = Tensor::from_f32(&[2, 3], &[0.; 6]).unwrap();
        let result = session.run(&[("x", &x)]).unwrap();
        assert_eq!(result[0].to_vec_i64(), [2, 3]);
    }
}

#[test]
fn required_conversion_checks_unselected_bodies_and_keeps_failure_atomic() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 1]));
    graph.add_input(cond);
    graph.add_input(x);
    graph.add_output(y);
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![y]));
    for name in ["then_branch", "else_branch"] {
        let mut body = Graph::new();
        let capture = body.create_named_value("x", DataType::Float32, static_shape([2]));
        let out = body.create_named_value("out", DataType::Float32, static_shape([2, 1]));
        let mut expand = Node::new(NodeId(0), "Unsqueeze", vec![Some(capture)], vec![out]);
        expand.version = Some(11);
        expand
            .attributes
            .insert("axes".into(), Attribute::Ints(vec![1]));
        body.insert_node(expand);
        body.add_output(out);
        graph.set_subgraph(owner, name, body);
    }
    let mut invalid = graph.clone();
    let branch = nxrt_ir::GraphAttribute::single("else_branch");
    invalid
        .subgraph_mut(owner, &branch)
        .unwrap()
        .node_mut(NodeId(0))
        .set_version(Some(30));
    let error = onnx_std::pipeline::require_current_opset(&mut invalid)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("30") && error.contains("else_branch"),
        "{error}"
    );
    assert!(
        invalid
            .subgraphs()
            .values()
            .all(|body| body.node(NodeId(0)).attr("axes").is_some())
    );
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .option("optimization", "none")
        .option("opset_conversion", "none")
        .build()
        .unwrap();
    for body in session.graph().subgraphs().values() {
        let node = body.node(NodeId(0));
        assert!(node.attr("axes").is_none());
        assert!(body.is_constant_initializer(node.inputs()[1].unwrap()));
    }
    for selected in [true, false] {
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(selected)]).unwrap();
        let input = Tensor::from_f32(&[2], &[2., 3.]).unwrap();
        let outputs = session.run(&[("cond", &condition), ("x", &input)]).unwrap();
        assert_eq!(outputs[0].shape, [2, 1]);
        assert_eq!(outputs[0].to_vec_f32(), [2., 3.]);
    }
}

enum Behavior {
    /// Claims a node only where the predicate holds, then probes the current version.
    Probe(fn(&Graph, &Node) -> bool),
    /// Cannot prepare any candidate.
    Declines,
}

struct OptimizingProvider {
    inner: ReluVersionProvider,
    behavior: Behavior,
}

impl OptimizingProvider {
    fn new(behavior: Behavior) -> Arc<Self> {
        Arc::new(Self {
            inner: ReluVersionProvider {
                cpu: Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
                seen: Default::default(),
                compiled: Default::default(),
                max_opset: 29,
                optimize: false,
            },
            behavior,
        })
    }
}

impl nxrt_ep_api::ExecutionProvider for OptimizingProvider {
    fn optimize_graph(
        &self,
        graph: &mut Graph,
        ctx: &nxrt_ir::graph_rewrite::PassContext,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        match self.behavior {
            Behavior::Probe(_) => nxrt_ep_ops::optimize::upgrade_when_claims_grow(graph, ctx, self),
            Behavior::Declines => {
                return Err(nxrt_ir::graph_rewrite::OptimizerError::RequiredRewrite {
                    provider: self.name().into(),
                    requirement: "a graph this test provider can read".into(),
                    source: "test provider declines every graph".into(),
                });
            }
        }
        Ok(())
    }
    fn claim_source_graph(
        &self,
        graph: &Graph,
        _: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
    ) -> nxrt_ep_api::Result<Vec<NodeId>> {
        let Behavior::Probe(claims) = self.behavior else {
            return Ok(Vec::new());
        };
        Ok(graph
            .nodes()
            .iter()
            .filter(|(_, node)| claims(graph, node))
            .map(|(id, _)| id)
            .collect())
    }
    fn name(&self) -> &str {
        "optimizing-test"
    }
    fn device_type(&self) -> nxrt_ir::DeviceType {
        self.inner.device_type()
    }
    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.inner.device_id()
    }
    fn initialize(&mut self, _: &nxrt_ep_api::EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[nxrt_ir::Shape],
        dtypes: &[DataType],
        layouts: &[nxrt_ir::TensorLayout],
    ) -> nxrt_ep_api::KernelMatch {
        self.inner.supports_op(node, opset, shapes, dtypes, layouts)
    }
    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        self.inner.get_kernel(node, shapes, opset)
    }
    fn allocate(
        &self,
        size: usize,
        alignment: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: nxrt_ep_api::DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.inner.deallocate(buffer)
    }
    fn copy(
        &self,
        source: &nxrt_ep_api::DeviceBuffer,
        target: &mut nxrt_ep_api::DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.inner.copy(source, target, size)
    }
    fn copy_async(
        &self,
        source: &nxrt_ep_api::DeviceBuffer,
        target: &mut nxrt_ep_api::DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::Fence> {
        self.inner.copy_async(source, target, size)
    }
    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.inner.sync()
    }
}

fn reads_current_version_only(graph: &Graph, node: &Node) -> bool {
    graph.effective_opset(node) == Some(29)
}

fn reads_every_version(_: &Graph, _: &Node) -> bool {
    true
}

fn reads_legacy_versions_only(graph: &Graph, node: &Node) -> bool {
    graph.effective_opset(node).is_some_and(|opset| opset < 29)
}

/// Like a plugin that declines an operand whose rank it cannot see.
fn reads_current_version_with_known_ranks(graph: &Graph, node: &Node) -> bool {
    graph.effective_opset(node) == Some(29)
        && node.input_values().all(|input| {
            graph
                .try_value(input)
                .is_some_and(|value| value.rank().is_some())
        })
}

#[test]
fn claim_probe_sees_inferred_ranks_on_converted_helpers() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 3, 4]));
    graph.add_input(x);
    graph.add_output(y);
    let mut softmax = Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]);
    softmax.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(softmax);

    // Softmax-11 over axis 1 becomes Flatten, Softmax and Reshape, whose
    // intermediate values only gain a rank from shape inference.
    let session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(OptimizingProvider::new(Behavior::Probe(
            reads_current_version_with_known_ranks,
        )))
        .build()
        .unwrap();
    assert_eq!(session.graph().opset_import(""), Some(29));
}

#[test]
fn claim_probe_adopts_the_current_version_only_when_claims_grow() {
    for (claims, want_opset) in [
        (reads_current_version_only as fn(&Graph, &Node) -> bool, 29),
        (reads_every_version, 11),
        (reads_legacy_versions_only, 11),
    ] {
        // The probe is the provider's own requirement, so no caller limit applies.
        for (level, policy) in [("all", "auto"), ("none", "none")] {
            let provider = OptimizingProvider::new(Behavior::Probe(claims));
            let mut session = InferenceSession::builder()
                .model_graph(relu_graph(), Default::default())
                .execution_provider(provider)
                .option("optimization", level)
                .option("opset_conversion", policy)
                .build()
                .unwrap();
            assert_eq!(
                session.graph().opset_import(""),
                Some(want_opset),
                "{level}/{policy}"
            );
            let x = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                &[0.0, 2.0]
            );
        }
    }
}

#[test]
fn required_rewrite_failure_declines_only_an_ordered_probe() {
    let declined = || OptimizingProvider::new(Behavior::Declines);
    let error = InferenceSession::builder()
        .model_graph(relu_graph(), Default::default())
        .execution_provider(declined())
        .build()
        .err()
        .expect("a lone provider that cannot prepare the graph must fail the build");
    assert!(
        error.to_string().contains("optimizing-test"),
        "unexpected error: {error}"
    );
    let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let mut session = InferenceSession::builder()
        .model_graph(relu_graph(), Default::default())
        .execution_providers(nxrt_session::ExecutionProviderOrder::new(declined()).then(cpu))
        .build()
        .unwrap();
    let x = Tensor::from_f32(&[2], &[-1.0, 2.0]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        &[0.0, 2.0]
    );
}
