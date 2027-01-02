//! Public nn modules: real SafeTensors binding and CPU Native execution.
//! Source-only candidate: execution must be positively discovered by its runner.
#[path = "support/stateless_linear.rs"]
mod stateless_linear;

use nxrt_ep_api::ExecutionProvider;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, Graph, WeightRef, static_shape};
use nxrt_loader::{KeyedWeightFile, OnnxLoadLimits, WeightStore, bind_graph_keyed_weights};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter, Value},
    component::TensorBinding,
    functional::{WeightOrientation, linear},
    nn::{Activation, GatedMlp, LayerNorm, Linear, Mlp, RmsNorm},
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

const INPUT: [f32; 4] = [0.75, -1.25, -0.4, 0.9];
const EPS: f32 = 0.0001;
struct Stored {
    shape: Vec<usize>,
    values: Vec<f32>,
    bytes: Vec<u8>,
}
struct Fixture {
    dtype: DataType,
    values: BTreeMap<String, Stored>,
}
impl Fixture {
    fn new(dtype: DataType) -> Self {
        let mut values = BTreeMap::new();
        for (name, shape, raw) in [
            ("up", vec![3, 2], vec![0.31, -0.7, 0.6, 0.21, -0.42, 0.84]),
            ("gate", vec![3, 2], vec![-0.2, 0.8, 0.73, -0.17, 0.54, 0.29]),
            (
                "down",
                vec![4, 3],
                vec![
                    0.3, -0.2, 0.7, -0.9, 0.4, 0.12, 0.27, 0.51, -0.36, -0.61, 0.13, 0.77,
                ],
            ),
            ("up_bias", vec![3], vec![0.12, -0.23, 0.37]),
            ("down_bias", vec![4], vec![-0.21, 0.13, 0.26, -0.34]),
            ("scale", vec![4], vec![0.7, 1.2, 0.9, 1.5]),
            ("offset", vec![4], vec![-0.2, 0.1, 0.3, -0.4]),
        ] {
            // The oracle reads the actual rounded representation, not original
            // unrounded literals; every Native compute operation remains F32.
            let bytes: Vec<u8> = raw
                .iter()
                .flat_map(|&x| match dtype {
                    DataType::Float16 => half::f16::from_f32(x).to_bits().to_le_bytes().to_vec(),
                    DataType::BFloat16 => half::bf16::from_f32(x).to_bits().to_le_bytes().to_vec(),
                    _ => x.to_le_bytes().to_vec(),
                })
                .collect();
            let rounded = match dtype {
                DataType::Float16 => bytes
                    .chunks_exact(2)
                    .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                    .collect(),
                DataType::BFloat16 => bytes
                    .chunks_exact(2)
                    .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                    .collect(),
                _ => raw,
            };
            values.insert(
                name.into(),
                Stored {
                    shape,
                    values: rounded,
                    bytes,
                },
            );
        }
        Self { dtype, values }
    }
    fn parameter(&self, name: &str) -> Parameter {
        let stored = &self.values[name];
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: self.dtype,
            storage_shape: stored.shape.clone(),
            logical_shape: stored.shape.clone(),
            packed_format: None,
        })
    }
    fn write(&self, path: &Path) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, stored) in &self.values {
            let start = data.len();
            data.extend_from_slice(&stored.bytes);
            let dtype = match self.dtype {
                DataType::Float16 => "F16",
                DataType::BFloat16 => "BF16",
                _ => "F32",
            };
            header.insert(name.clone(),serde_json::json!({"dtype":dtype,"shape":stored.shape,"data_offsets":[start,data.len()]}));
        }
        let mut encoded = serde_json::to_vec(&header).unwrap();
        encoded.resize(encoded.len().next_multiple_of(8), b' ');
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend(encoded);
        bytes.extend(data);
        std::fs::write(path, bytes).unwrap();
    }
    fn linear(&self, input: &[f32], name: &str, bias: Option<&str>) -> Vec<f32> {
        let weight = &self.values[name];
        let width = weight.shape[1];
        input
            .chunks_exact(width)
            .flat_map(|row| {
                (0..weight.shape[0]).map(move |out| {
                    row.iter()
                        .zip(&weight.values[out * width..(out + 1) * width])
                        .map(|(x, w)| x * w)
                        .sum::<f32>()
                        + bias.map_or(0., |key| self.values[key].values[out])
                })
            })
            .collect()
    }
    fn expected(&self) -> BTreeMap<&'static str, Vec<f32>> {
        let first = self.linear(&INPUT, "up", Some("up_bias"));
        let activated = first
            .iter()
            .map(|x| x / (1. + (-x).exp()))
            .collect::<Vec<_>>();
        let mlp = self.linear(&activated, "down", Some("down_bias"));
        let gate = self.linear(&INPUT, "gate", None);
        let gated = gate
            .iter()
            .zip(&first)
            .map(|(g, u)| g / (1. + (-g).exp()) * u)
            .collect::<Vec<_>>();
        let gated = self.linear(&gated, "down", Some("down_bias"));
        let mut rms = vec![];
        let mut layer = vec![];
        for row in mlp.chunks_exact(4) {
            let mean = row.iter().sum::<f32>() / 4.;
            let inv_rms = (row.iter().map(|v| v * v).sum::<f32>() / 4. + EPS)
                .sqrt()
                .recip();
            let inv_std = (row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4. + EPS)
                .sqrt()
                .recip();
            for (i, &value) in row.iter().enumerate() {
                rms.push(value * inv_rms * self.values["scale"].values[i]);
                layer.push(
                    (value - mean) * inv_std * self.values["scale"].values[i]
                        + self.values["offset"].values[i],
                );
            }
        }
        BTreeMap::from([
            ("linear0", first.clone()),
            ("linear1", first),
            ("mlp1", mlp.clone()),
            ("mlp", mlp),
            ("gated", gated),
            ("rms", rms),
            ("layer", layer),
        ])
    }
}
struct Modules {
    linear: Linear,
    mlp: Mlp,
    gated: GatedMlp,
    rms: RmsNorm,
    layer: LayerNorm,
}
impl Modules {
    fn new(f: &Fixture) -> Self {
        let up = Linear::new(
            f.parameter("up"),
            Some(f.parameter("up_bias")),
            DataType::Float32,
        )
        .unwrap();
        let down = Linear::new(
            f.parameter("down"),
            Some(f.parameter("down_bias")),
            DataType::Float32,
        )
        .unwrap();
        Self {
            linear: up.clone(),
            mlp: Mlp::new(up.clone(), down.clone(), Activation::Silu).unwrap(),
            gated: GatedMlp::new(
                nxrt_mobius::nn::ProjectionPair::separate(
                    Linear::new(f.parameter("gate"), None, DataType::Float32).unwrap(),
                    up,
                )
                .unwrap(),
                down,
                Activation::Silu,
            )
            .unwrap(),
            rms: RmsNorm::new(f.parameter("scale"), EPS, DataType::Float32).unwrap(),
            layer: LayerNorm::new(
                f.parameter("scale"),
                Some(f.parameter("offset")),
                EPS,
                DataType::Float32,
            )
            .unwrap(),
        }
    }
    fn graph(&self, foreign: Option<&Value>) -> (Graph, Value) {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 200,
            max_inline_bytes: 4096,
        });
        let x = graph
            .input("input", DataType::Float32, vec![2.into(), 2.into()])
            .unwrap();
        if let Some(foreign) = foreign {
            let error = graph.ops().add(&x, foreign).unwrap_err();
            assert!(error.to_string().contains("graph"), "{error}");
        }
        let mut op = graph.ops();
        let a = self.linear.forward(&mut op, x.clone()).unwrap();
        let b = self.linear.forward(&mut op, x.clone()).unwrap();
        let mlp = self.mlp.forward(&mut op, x.clone()).unwrap();
        let mlp1 = self.mlp.forward(&mut op, x.clone()).unwrap();
        let gated = self.gated.forward(&mut op, x.clone()).unwrap();
        let rms = self.rms.forward(&mut op, mlp.clone()).unwrap();
        let layer = self.layer.forward(&mut op, mlp.clone()).unwrap();
        for (name, value) in [
            ("linear0", a),
            ("linear1", b),
            ("mlp", mlp),
            ("mlp1", mlp1),
            ("gated", gated),
            ("rms", rms),
            ("layer", layer),
        ] {
            graph.output(name, &value).unwrap();
        }
        (graph.finish().unwrap(), x)
    }
}
fn assert_execution(session: &mut InferenceSession, fixture: &Fixture) {
    let input = Tensor::from_f32(&[2, 2], &INPUT).unwrap();
    let names = session
        .outputs()
        .iter()
        .map(|o| o.name.clone())
        .collect::<Vec<_>>();
    let expected = fixture.expected();
    for (name, output) in names
        .into_iter()
        .zip(session.run(&[("input", &input)]).unwrap())
    {
        let values = output.to_vec_f32();
        assert_eq!(values.len(), expected[name.as_str()].len());
        for (i, (&actual, &wanted)) in values.iter().zip(&expected[name.as_str()]).enumerate() {
            assert!(
                (actual - wanted).abs() < 3e-5,
                "{name}[{i}] actual={actual} expected={wanted} dtype={:?}",
                fixture.dtype
            );
        }
    }
}
fn run(dtype: DataType) {
    let fixture = Fixture::new(dtype);
    let modules = Modules::new(&fixture);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source.safetensors");
    fixture.write(&path);
    let (graph, foreign) = modules.graph(None);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            quality::comparison(graph),
            vec![KeyedWeightFile::safetensors(&path)],
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    assert_execution(&mut session, &fixture);
    let mut provenance = None;
    for name in fixture.values.keys() {
        let store = session.initializer_store();
        let weight = store.named_initializer(name).unwrap();
        let actual = store
            .external_mmap_provenance(weight.weight())
            .expect("actual original SafeTensors mapping")
            .0;
        if let Some(original) = provenance {
            assert_eq!(actual, original);
        } else {
            provenance = Some(actual);
        }
    }
    // Reuse the same modules in a different graph, after a rejected foreign
    // Value. Bind its unresolved original names to the first graph's actual
    // canonical WeightRefs and retain that exact loaded store, not a reload.
    let (mut second, _) = modules.graph(Some(&foreign));
    let refs = session
        .graph()
        .initializers()
        .iter()
        .filter_map(|(id, weight)| {
            session
                .graph()
                .value(*id)
                .name
                .as_ref()
                .map(|name| (name.clone(), weight.clone()))
        })
        .collect::<BTreeMap<_, _>>();
    let unresolved = second.initializers().keys().copied().collect::<Vec<_>>();
    for id in unresolved {
        let name = second.value(id).name.as_ref().unwrap();
        let bound = refs[name].clone();
        second.set_initializer(id, bound);
    }
    let store = Arc::clone(session.initializer_store());
    let mut sibling = InferenceSession::builder()
        .model_graph(second, Arc::clone(&store))
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    assert!(Arc::ptr_eq(
        session.initializer_store(),
        sibling.initializer_store()
    ));
    assert_execution(&mut sibling, &fixture);
    drop(session);
    drop(store);
    assert_execution(&mut sibling, &fixture); // actual last session owner remains
}
#[test]
fn tiled_fp8_keeps_original_storage_and_applies_each_rectangular_scale_native() {
    use nxrt_mobius::nn::TiledFp8Weight;
    let parameter = |name: &str, dtype, shape: &[usize]| {
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: dtype,
            storage_shape: shape.to_vec(),
            logical_shape: shape.to_vec(),
            packed_format: None,
        })
    };
    let weight = parameter("fp8", DataType::Float8E4M3FN, &[4, 6]);
    let scale = parameter("tile_scale", DataType::Float32, &[2, 2]);
    let tile = [2, 3].map(|n| NonZeroUsize::new(n).unwrap());
    let bad = parameter("bad_scale", DataType::Float32, &[1, 4]);
    let error = TiledFp8Weight::new(weight.clone(), bad, tile)
        .err()
        .unwrap();
    assert!(error.to_string().contains("row/column scale grid"));
    let tiled = TiledFp8Weight::new(weight, scale, tile).unwrap();
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 128,
        max_inline_bytes: 4096,
    });
    let input = graph
        .input("x", DataType::Float32, vec![1.into(), 6.into()])
        .unwrap();
    let tokens = graph.symbol("tokens").unwrap();
    let dynamic_input = graph
        .input(
            "narrow_x",
            DataType::BFloat16,
            vec![1.into(), tokens, 6.into()],
        )
        .unwrap();
    let op = &mut graph.ops();
    let matrix = tiled.dequantize(op).unwrap();
    let y = op.matmul_transposed_rhs(&input, &matrix).unwrap();
    let dynamic = tiled.project_dynamic(op, &dynamic_input).unwrap();
    graph.output("w", &matrix).unwrap();
    graph.output("y", &y).unwrap();
    graph.output("dynamic_y", &dynamic).unwrap();
    // The dequantized reference and dynamic projection read the same FP8 bank.
    let graph = quality::comparison(graph.finish().unwrap());
    assert_eq!(graph.opset_import(""), Some(29));
    let external = graph
        .initializers()
        .iter()
        .filter(|(_, weight)| matches!(weight, WeightRef::Unresolved { .. }))
        .map(|(&id, _)| graph.value(id).name.as_deref().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(external, ["fp8", "tile_scale"].into_iter().collect());

    let fp8: [u8; 24] = [
        0x38, 0x40, 0x30, 0xb8, 0x38, 0x00, 0x40, 0x30, 0x00, 0x38, 0xb8, 0x40, 0x30, 0xb8, 0x40,
        0x40, 0x30, 0x38, 0x00, 0x38, 0xb8, 0x30, 0x40, 0xb8,
    ];
    let scales: [f32; 4] = [0.5, 3., 5., 0.125];
    let scale_bytes = scales
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let header = serde_json::json!({
        "fp8": {"dtype": "F8_E4M3", "shape": [4,6], "data_offsets": [0,24]},
        "tile_scale": {"dtype": "F32", "shape": [2,2], "data_offsets": [24,40]}
    });
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let bytes = [
        (header.len() as u64).to_le_bytes().as_slice(),
        &header,
        &fp8,
        &scale_bytes,
    ]
    .concat();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tile.safetensors");
    std::fs::write(&path, bytes).unwrap();
    let (graph, weights) = bind_graph_keyed_weights(
        graph,
        &[KeyedWeightFile::safetensors(&path)],
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    for (name, expected) in [
        ("fp8", fp8.as_slice()),
        ("tile_scale", scale_bytes.as_slice()),
    ] {
        let w = weights.named_initializer(name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), expected);
    }
    let mut native = InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let x = Tensor::from_f32(&[1, 6], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let input = [1., 0.47, -0.33, -2., 0.92, 0.1, 0., 0., 0., 1., -0.5, 0.25];
    let narrow = input
        .into_iter()
        .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
        .collect::<Vec<_>>();
    let narrow = Tensor::from_raw(DataType::BFloat16, vec![1, 2, 6], &narrow).unwrap();
    let out = native.run(&[("x", &x), ("narrow_x", &narrow)]).unwrap();
    let expected = [
        0.5, 1., 0.25, -3., 3., 0., 1., 0.25, 0., 3., -3., 6., 2.5, -5., 10., 0.25, 0.0625, 0.125,
        0., 5., -5., 0.0625, 0.25, -0.125,
    ];
    assert_eq!(out[0].shape, [4, 6]);
    assert_eq!(out[0].to_vec_f32(), expected);
    let projected = expected
        .chunks_exact(6)
        .map(|row| {
            row.iter()
                .zip([1., 2., 3., 4., 5., 6.])
                .map(|(w, x)| *w * x)
                .sum::<f32>()
        })
        .collect::<Vec<_>>();
    assert_eq!(out[1].to_vec_f32(), projected);
    assert_eq!(out[2].shape, [1, 2, 4]);
    assert_eq!(out[2].dtype, DataType::BFloat16);
    let q = [
        (
            [448., 208., -144., -448., 208., 22.],
            [1. / 448., 2. / 448.],
        ),
        ([0., 0., 0., 448., -224., 112.], [0., 1. / 448.]),
    ];
    let dynamic_expected = q
        .into_iter()
        .flat_map(|(a, a_scale)| {
            expected
                .chunks_exact(6)
                .enumerate()
                .flat_map(move |(row, weight)| {
                    let mut result = 0.;
                    for (k, activation_scale) in a_scale.into_iter().enumerate() {
                        let weight_scale = scales[(row / 2) * 2 + k];
                        let dot = (k * 3..(k + 1) * 3)
                            .map(|i| a[i] * (weight[i] / weight_scale))
                            .sum::<f32>();
                        result += dot * activation_scale * weight_scale;
                    }
                    half::bf16::from_f32(result).to_le_bytes()
                })
        })
        .collect::<Vec<_>>();
    assert_eq!(out[2].as_bytes(), dynamic_expected);
}

#[test]
fn linear_opset29_keeps_original_external_parameters_and_native_results() {
    let input = Tensor::from_f32(&[2, 3], &stateless_linear::INPUT).unwrap();
    for with_bias in [false, true] {
        let graph = stateless_linear::graph(with_bias);
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.model_metadata_props.is_empty());
        assert_eq!(graph.nodes().len(), 1);
        assert_eq!(graph.initializers().len(), 1 + usize::from(with_bias));
        let &[x] = graph.inputs() else {
            panic!("expected only x")
        };
        let &[y] = graph.outputs() else {
            panic!("expected only out")
        };
        assert_eq!(graph.value(x).name.as_deref(), Some("x"));
        assert_eq!(graph.value(y).name.as_deref(), Some("out"));
        let gemm = graph.node(graph.value(y).producer().unwrap());
        assert_eq!(graph.effective_opset(gemm), Some(29));
        assert_eq!(nxrt_ir::gemm::linear_trans_b(&graph, gemm), Some(true));
        assert_eq!(gemm.inputs().len(), 2 + usize::from(with_bias));
        assert_eq!(gemm.inputs()[0], Some(x));
        let weight = gemm.inputs()[1].unwrap();
        let mut shapes = vec![static_shape([2, 3]), static_shape([4, 3])];
        if with_bias {
            let bias = gemm.inputs()[2].unwrap();
            assert_eq!(graph.value(bias).name.as_deref(), Some("bias"));
            assert!(matches!(
                graph.initializer(bias),
                Some(WeightRef::Unresolved { .. })
            ));
            shapes.push(static_shape([4]));
        }
        let cpu = CpuExecutionProvider::new().unwrap();
        let claim = cpu.supports_op(
            gemm,
            29,
            &shapes,
            &vec![DataType::Float32; shapes.len()],
            &[],
        );
        assert!(claim.is_supported(), "{claim:?}");
        assert_eq!(graph.value(weight).name.as_deref(), Some("weight"));
        assert!(matches!(
            graph.initializer(weight),
            Some(WeightRef::Unresolved { .. })
        ));

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("linear.safetensors");
        std::fs::write(&path, stateless_linear::safetensors(with_bias)).unwrap();
        let (graph, store) = bind_graph_keyed_weights(
            graph,
            &[KeyedWeightFile::safetensors(&path)],
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
        for (name, shape, values) in stateless_linear::parameters(with_bias) {
            let entry = store.named_initializer(name).unwrap();
            let weight = entry.weight();
            let expected: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!((weight.dtype(), weight.dims()), (DataType::Float32, shape));
            assert_eq!(entry.bytes(), Some(expected.as_slice()));
            assert!(store.external_mmap_provenance(weight).is_some());
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), Arc::clone(&store))
                .device(DevicePreference::Cpu)
                .execution_provider(std::sync::Arc::new({
                    let cpu = nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(
                        Default::default(),
                    )
                    .unwrap();
                    if optimization == "none" {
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
            assert_eq!(output.to_vec_f32(), stateless_linear::expected(with_bias));
        }
    }
}

#[test]
fn functional_linear_preserves_orientation_and_symbolic_projection_shape() {
    use WeightOrientation::{InputOutput, OutputInput};

    for (prefix, orientation, dims, weight, expected_row) in [
        (
            &[][..],
            InputOutput,
            [2, 3],
            &[1., 2., 3., 4., 5., 6.][..],
            [9., 12., 15.],
        ),
        (
            &[2][..],
            InputOutput,
            [3, 3],
            &[1., 2., 3., 4., 5., 6., 7., 8., 9.][..],
            [30., 36., 42.],
        ),
        (
            &[2, 1][..],
            OutputInput,
            [3, 3],
            &[1., 2., 3., 4., 5., 6., 7., 8., 9.][..],
            [14., 32., 50.],
        ),
    ] {
        let mut builder = GraphBuilder::new(Limits {
            max_nodes: 4,
            max_inline_bytes: 0,
        });
        let k = builder.symbol("features").unwrap();
        let n = builder.symbol("outputs").unwrap();
        let prefix_symbols: Vec<_> = (0..prefix.len())
            .map(|axis| builder.symbol(&format!("batch_{axis}")).unwrap())
            .collect();
        let mut input_shape = prefix_symbols.clone();
        input_shape.push(k);
        let mut output_shape = prefix_symbols;
        output_shape.push(n);
        let x = builder.input("x", DataType::Float32, input_shape).unwrap();
        let w = builder
            .input(
                "w",
                DataType::Float32,
                match orientation {
                    InputOutput => vec![k, n],
                    OutputInput => vec![n, k],
                },
            )
            .unwrap();
        let y = linear(&mut builder.ops(), &x, &w, None, orientation).unwrap();
        builder.output("y", &y).unwrap();
        let graph = builder.finish().unwrap();
        let &[xid, wid] = graph.inputs() else {
            panic!("expected runtime x and w")
        };
        assert!(graph.initializers().is_empty());
        assert_eq!(graph.nodes().len(), 1);
        let y = graph.value(graph.outputs()[0]);
        assert_eq!(y.shape(), output_shape);
        let gemm = graph.node(y.producer().unwrap());
        assert_eq!(gemm.inputs(), [Some(xid), Some(wid)]);
        assert_eq!(
            nxrt_ir::gemm::projection_trans_b(&graph, gemm),
            Some(orientation == OutputInput)
        );

        let k = dims[usize::from(orientation == OutputInput)];
        let rows: usize = prefix.iter().product();
        let mut x_dims = prefix.to_vec();
        x_dims.push(k);
        let activation: Vec<_> = (1..=k).map(|n| n as f32).collect();
        let x = Tensor::from_f32(&x_dims, &activation.repeat(rows)).unwrap();
        let w = Tensor::from_f32(&dims, weight).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(WeightStore::new()))
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let result = session.run(&[("x", &x), ("w", &w)]).unwrap();
        assert_eq!(result[0].to_vec_f32(), expected_row.repeat(rows));
    }
}

#[test]
fn functional_linear_rejects_non_equivalent_geometry_and_foreign_values() {
    use WeightOrientation::OutputInput;

    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let n = builder.symbol("outputs").unwrap();
    let x = builder
        .input("x", DataType::Float32, static_shape([2, 3]))
        .unwrap();
    let scalar = builder.input("scalar", DataType::Float32, vec![]).unwrap();
    let vector = builder
        .input("vector", DataType::Float32, static_shape([3]))
        .unwrap();
    let wrong_k = builder
        .input("wrong_k", DataType::Float32, static_shape([4, 2]))
        .unwrap();
    let w = builder
        .input("w", DataType::Float32, vec![n, 3.into()])
        .unwrap();
    let expanding = builder
        .input("expanding", DataType::Float32, static_shape([4]))
        .unwrap();
    let wrong_dtype = builder.input("half", DataType::Float16, vec![n]).unwrap();
    let mut foreign = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let foreign = foreign
        .input("foreign", DataType::Float32, static_shape([2, 3]))
        .unwrap();
    for (input, weight, bias, message) in [
        (&scalar, &w, None, "rank at least 1"),
        (&x, &vector, None, "rank 2"),
        (&x, &wrong_k, None, "contraction"),
        (&x, &w, Some(&expanding), "without expanding"),
        (&x, &w, Some(&wrong_dtype), "bias compute type"),
        (&foreign, &w, None, "belongs to a different graph"),
    ] {
        let error = linear(&mut builder.ops(), input, weight, bias, OutputInput).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }

    let bias = builder.input("bias", DataType::Float32, vec![n]).unwrap();
    let y = linear(&mut builder.ops(), &x, &w, Some(&bias), OutputInput).unwrap();
    builder.output("y", &y).unwrap();
    let graph = builder.finish().unwrap();
    assert_eq!(
        graph.nodes().len(),
        2,
        "rejected operands must not emit nodes"
    );
    let y = graph.value(graph.outputs()[0]);
    assert_eq!(y.shape(), [2.into(), n]);
    assert_eq!(graph.node(y.producer().unwrap()).op_type, "Add");
}

#[test]
fn modules_f32_reuse_nonresidual_geometry_and_full_scalar_outputs() {
    run(DataType::Float32);
}
#[test]
fn modules_f16_storage_explicit_f32_compute_and_original_backing() {
    run(DataType::Float16);
}
#[test]
fn modules_bf16_storage_explicit_f32_compute_and_original_backing() {
    run(DataType::BFloat16);
}

#[test]
fn module_foreign_input_refuses_before_coarse_node_limit_then_native_retry() {
    let fixture = Fixture::new(DataType::Float32);
    let modules = Modules::new(&fixture);
    let mut other = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let foreign = other
        .input("foreign", DataType::Float32, vec![2.into(), 2.into()])
        .unwrap();
    let mut task = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let input = task
        .input("input", DataType::Float32, vec![2.into(), 2.into()])
        .unwrap();
    // All public nn entries must reject a foreign origin without registering
    // a parameter or consuming the retry's one-node allowance.
    for error in [
        modules
            .linear
            .forward(&mut task.ops(), foreign.clone())
            .unwrap_err(),
        modules
            .mlp
            .forward(&mut task.ops(), foreign.clone())
            .unwrap_err(),
        modules
            .gated
            .forward(&mut task.ops(), foreign.clone())
            .unwrap_err(),
        modules
            .rms
            .forward(&mut task.ops(), foreign.clone())
            .unwrap_err(),
        modules
            .layer
            .forward(&mut task.ops(), foreign.clone())
            .unwrap_err(),
        Activation::Silu
            .forward(&mut task.ops(), foreign)
            .unwrap_err(),
    ] {
        assert!(error.to_string().contains("different graph"), "{error}");
    }
    let linear = Linear::new(fixture.parameter("up"), None, DataType::Float32).unwrap();
    let output = linear.forward(&mut task.ops(), input).unwrap();
    task.output("linear", &output).unwrap();
    let graph = task.finish().unwrap();
    assert_eq!(graph.num_nodes(), 1, "only the retry's Gemm");
    assert_eq!(
        graph.initializers().len(),
        1,
        "only healthy source parameter"
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parameters.safetensors");
    fixture.write(&path);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            quality::checked(graph),
            vec![KeyedWeightFile::safetensors(path)],
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[2, 2], &INPUT).unwrap();
    let result = session.run(&[("input", &input)]).unwrap();
    let expected = fixture.linear(&INPUT, "up", None);
    let actual = result[0].to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(&expected) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn unpacked_parameter_geometry_refuses_before_registration_then_native_retry() {
    let fixture = Fixture::new(DataType::Float32);
    let mut task = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let input = task
        .input("input", DataType::Float32, vec![2.into(), 2.into()])
        .unwrap();
    let mut bad = fixture.parameter("up").binding().clone();
    bad.logical_shape = vec![2, 4]; // A row-major view must retain all six original elements.
    let bad = Parameter::new(bad);
    let error = task.ops().parameter(&bad).unwrap_err();
    assert!(
        error.to_string().contains("unpacked parameter")
            && error.to_string().contains("storage shape"),
        "{error}"
    );
    assert!(Linear::new(bad, None, DataType::Float32).is_err());
    let mut bad_scale = fixture.parameter("scale").binding().clone();
    bad_scale.logical_shape = vec![2];
    let bad_scale = Parameter::new(bad_scale);
    assert!(RmsNorm::new(bad_scale.clone(), 0.00001, DataType::Float32).is_err());
    assert!(LayerNorm::new(bad_scale, None, 0.00001, DataType::Float32).is_err());
    // Same source key now realizes with its correct descriptor, without a
    // rejected initializer or operation consuming the one-node bound.
    let linear = Linear::new(fixture.parameter("up"), None, DataType::Float32).unwrap();
    let output = linear.forward(&mut task.ops(), input).unwrap();
    task.output("linear", &output).unwrap();
    let graph = task.finish().unwrap();
    assert_eq!(graph.num_nodes(), 1, "only the retry's Gemm");
    assert_eq!(
        graph.initializers().len(),
        1,
        "only healthy source parameter"
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parameters.safetensors");
    fixture.write(&path);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            quality::checked(graph),
            vec![KeyedWeightFile::safetensors(path)],
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[2, 2], &INPUT).unwrap();
    let result = session.run(&[("input", &input)]).unwrap();
    let expected = fixture.linear(&INPUT, "up", None);
    let actual = result[0].to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(&expected) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

fn original_activation_views(dtype: DataType) {
    use nxrt_mobius::nn::{
        ExpertGateUp, ExpertLinear, GroupedRmsNorm, HeadwiseGateProjection, ScaleConvention,
    };
    let mut fixture = Fixture::new(dtype);
    // Reuse the actual rounded source bytes, but concatenate rows in the
    // authored original file (not runtime repacking or a fabricated binding).
    let rows = fixture.values["up"].values.clone();
    let bytes = fixture.values["up"].bytes.clone();
    fixture.values.insert(
        "combined".into(),
        Stored {
            shape: vec![6, 2],
            values: rows.repeat(2),
            bytes: bytes.repeat(2),
        },
    );
    let expert_values: Vec<f32> = (0..3)
        .flat_map(|e| {
            rows.iter()
                .chain(rows.iter().rev())
                .map(move |v| v * (e + 1) as f32)
        })
        .collect();
    let expert_bytes: Vec<u8> = expert_values
        .iter()
        .flat_map(|v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(*v).to_bits().to_le_bytes().to_vec()
            } else {
                v.to_le_bytes().to_vec()
            }
        })
        .collect();
    let expert_values = if dtype == DataType::Float16 {
        expert_bytes
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect()
    } else {
        expert_values
    };
    fixture.values.insert(
        "expert_combined".into(),
        Stored {
            shape: vec![3, 6, 2],
            values: expert_values,
            bytes: expert_bytes,
        },
    );
    fixture.values.get_mut("scale").unwrap().shape = vec![2, 2];
    // Every original source in this file must be used by the keyed binder.
    fixture
        .values
        .retain(|name, _| ["combined", "expert_combined", "scale"].contains(&name.as_str()));
    let projection = HeadwiseGateProjection::new(
        Linear::new(fixture.parameter("combined"), None, DataType::Float32).unwrap(),
        2,
        1 + 2,
    )
    .err()
    .unwrap();
    assert!(projection.to_string().contains("width"));
    let projection = HeadwiseGateProjection::new(
        Linear::new(fixture.parameter("combined"), None, DataType::Float32).unwrap(),
        3,
        1,
    )
    .unwrap();
    let experts = ExpertGateUp::concatenated(
        ExpertLinear::new(fixture.parameter("expert_combined")).unwrap(),
        3,
    )
    .unwrap();
    let norm = GroupedRmsNorm::new(
        fixture.parameter("scale"),
        2,
        EPS,
        ScaleConvention::Effective,
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("views.safetensors");
    fixture.write(&path);
    let mut foreign = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 128,
    });
    let other = foreign
        .input("foreign", DataType::Float32, vec![2.into(), 2.into()])
        .unwrap();
    for _ in 0..2 {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 96,
            max_inline_bytes: 4096,
        });
        let x = graph
            .input("x", DataType::Float32, vec![2.into(), 2.into()])
            .unwrap();
        let n = graph
            .input("n", DataType::Float32, vec![2.into(), 4.into()])
            .unwrap();
        let ids = graph
            .input("ids", DataType::Int64, vec![2.into(), 2.into()])
            .unwrap();
        assert!(projection.forward(&mut graph.ops(), other.clone()).is_err());
        assert!(
            experts
                .forward(&mut graph.ops(), (x.clone(), other.clone()))
                .is_err()
        );
        assert!(norm.forward(&mut graph.ops(), other.clone()).is_err());
        let first = projection.forward(&mut graph.ops(), x.clone()).unwrap();
        let repeated = projection.forward(&mut graph.ops(), x.clone()).unwrap();
        let pair = experts.forward(&mut graph.ops(), (x, ids)).unwrap();
        let normalized = norm.forward(&mut graph.ops(), n).unwrap();
        for (name, v) in [
            ("q", first.query),
            ("g", first.gate),
            ("repeat", repeated.query),
            ("repeat_gate", repeated.gate),
            ("eg", pair.gate),
            ("eu", pair.up),
            ("norm", normalized),
        ] {
            graph.output(name, &v).unwrap();
        }
        let graph = graph.finish().unwrap();
        assert_eq!(
            graph
                .initializers()
                .values()
                .filter(|w| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
                .count(),
            3
        );
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                quality::comparison(graph),
                vec![KeyedWeightFile::safetensors(&path)],
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let x = Tensor::from_f32(&[2, 2], &INPUT).unwrap();
        let nv = [0.3f32, -0.7, 1.1, 0.4, -0.8, 0.2, 0.6, -1.2];
        let n = Tensor::from_f32(&[2, 4], &nv).unwrap();
        let ids = Tensor::from_i64(&[2, 2], &[2, 0, 1, 2]).unwrap();
        let out = session.run(&[("x", &x), ("n", &n), ("ids", &ids)]).unwrap();
        let all = fixture.linear(&INPUT, "combined", None);
        let query: Vec<f32> = all
            .chunks_exact(6)
            .flat_map(|r| [r[0], r[2], r[4]])
            .collect();
        let gate: Vec<f32> = all
            .chunks_exact(6)
            .flat_map(|r| [r[1], r[3], r[5]])
            .collect();
        let wrong: Vec<f32> = all.chunks_exact(6).flat_map(|r| r[..3].to_vec()).collect();
        let near = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            for (&a, &b) in a.iter().zip(b) {
                assert!((a - b).abs() <= 2e-5 * (1. + b.abs()), "{a} != {b}");
            }
        };
        assert!(
            query
                .iter()
                .zip(&wrong)
                .any(|(a, b)| (a - b).abs() > 2e-5 * (1. + b.abs()))
        );
        near(&out[0].to_vec_f32(), &query);
        near(&out[1].to_vec_f32(), &gate);
        near(&out[2].to_vec_f32(), &query);
        near(&out[3].to_vec_f32(), &gate);
        let mut eg = vec![];
        let mut eu = vec![];
        for (row, chosen) in INPUT.chunks_exact(2).zip([[2usize, 0], [1, 2]]) {
            for expert in chosen {
                for d in 0..3 {
                    let base = (expert * 6 + d) * 2;
                    eg.push(
                        row.iter()
                            .zip(&fixture.values["expert_combined"].values[base..base + 2])
                            .map(|(x, w)| x * w)
                            .sum::<f32>(),
                    );
                    let base = (expert * 6 + 3 + d) * 2;
                    eu.push(
                        row.iter()
                            .zip(&fixture.values["expert_combined"].values[base..base + 2])
                            .map(|(x, w)| x * w)
                            .sum::<f32>(),
                    );
                }
            }
        }
        assert!(
            eg.iter()
                .zip(&eu)
                .any(|(a, b)| (a - b).abs() > 2e-5 * (1. + b.abs()))
        );
        near(&out[4].to_vec_f32(), &eg);
        near(&out[5].to_vec_f32(), &eu);
        let mut normalized = vec![];
        for row in nv.chunks_exact(4) {
            for (g, chunk) in row.chunks_exact(2).enumerate() {
                let inv = (chunk.iter().map(|v| v * v).sum::<f32>() / 2. + EPS)
                    .sqrt()
                    .recip();
                for (d, v) in chunk.iter().enumerate() {
                    normalized.push(v * inv * fixture.values["scale"].values[g * 2 + d]);
                }
            }
        }
        near(&out[6].to_vec_f32(), &normalized);
        let store = session.initializer_store();
        let mut origin = None;
        for name in fixture.values.keys() {
            let w = store.named_initializer(name).unwrap();
            let mapping = store.external_mmap_provenance(w.weight()).unwrap().0;
            if let Some(first) = origin {
                assert_eq!(mapping, first);
            } else {
                origin = Some(mapping);
            }
        }
    }
}
#[test]
fn original_f32_activation_views_match_independent_scalar() {
    original_activation_views(DataType::Float32);
}
#[test]
fn original_half_activation_views_match_rounded_scalar() {
    original_activation_views(DataType::Float16);
}

#[test]
fn concatenated_gated_mlp_keeps_whole_original_affine_and_both_biases() {
    use nxrt_mobius::nn::ProjectionPair;
    let mut fixture = Fixture::new(DataType::Float32);
    let mut insert = |name: &str, shape: Vec<usize>, values: Vec<f32>| {
        let bytes = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        fixture.values.insert(
            name.into(),
            Stored {
                shape,
                values,
                bytes,
            },
        );
    };
    insert("gate_bias", vec![3], vec![0.43, -0.18, 0.27]);
    let mut whole_weight = fixture.values["gate"].values.clone();
    whole_weight.extend_from_slice(&fixture.values["up"].values);
    let mut whole_bias = fixture.values["gate_bias"].values.clone();
    whole_bias.extend_from_slice(&fixture.values["up_bias"].values);
    fixture.values.insert(
        "original_gate_up".into(),
        Stored {
            shape: vec![6, 2],
            bytes: whole_weight.iter().flat_map(|x| x.to_le_bytes()).collect(),
            values: whole_weight,
        },
    );
    fixture.values.insert(
        "original_gate_up_bias".into(),
        Stored {
            shape: vec![6],
            bytes: whole_bias.iter().flat_map(|x| x.to_le_bytes()).collect(),
            values: whole_bias,
        },
    );
    let affine = |name: &str, bias: &str| {
        Linear::new(
            fixture.parameter(name),
            Some(fixture.parameter(bias)),
            DataType::Float32,
        )
        .unwrap()
    };
    let separate = GatedMlp::new(
        ProjectionPair::separate(affine("gate", "gate_bias"), affine("up", "up_bias")).unwrap(),
        affine("down", "down_bias"),
        Activation::Silu,
    )
    .unwrap();
    assert!(
        ProjectionPair::concatenated(affine("original_gate_up", "original_gate_up_bias"), [3, 2])
            .is_err()
    );
    assert!(
        ProjectionPair::concatenated(affine("original_gate_up", "original_gate_up_bias"), [0, 6])
            .is_err()
    );
    assert!(
        ProjectionPair::concatenated(
            affine("original_gate_up", "original_gate_up_bias"),
            [usize::MAX, 1]
        )
        .is_err()
    );
    let fused = GatedMlp::new(
        ProjectionPair::concatenated(affine("original_gate_up", "original_gate_up_bias"), [3, 3])
            .unwrap(),
        affine("down", "down_bias"),
        Activation::Silu,
    )
    .unwrap();
    // Expected math reads the actual separate original scalar rows/biases,
    // never the new pair module or concatenated activation implementation.
    let gate = fixture.linear(&INPUT, "gate", Some("gate_bias"));
    let up = fixture.linear(&INPUT, "up", Some("up_bias"));
    let product = gate
        .iter()
        .zip(up)
        .map(|(&g, u)| g / (1. + (-g).exp()) * u)
        .collect::<Vec<_>>();
    let expected = fixture.linear(&product, "down", Some("down_bias"));
    let unbiased_gate = fixture.linear(&INPUT, "gate", None);
    let wrong = unbiased_gate
        .iter()
        .zip(fixture.linear(&INPUT, "up", Some("up_bias")))
        .map(|(&g, u)| g / (1. + (-g).exp()) * u)
        .collect::<Vec<_>>();
    let wrong = fixture.linear(&wrong, "down", Some("down_bias"));
    assert!(
        expected
            .iter()
            .zip(&wrong)
            .any(|(a, b)| (a - b).abs() > 3e-5),
        "gate bias must be numerically observed"
    );
    let unbiased_up = fixture.linear(&INPUT, "up", None);
    let wrong_up = gate
        .iter()
        .zip(unbiased_up)
        .map(|(&g, u)| g / (1. + (-g).exp()) * u)
        .collect::<Vec<_>>();
    let wrong_up = fixture.linear(&wrong_up, "down", Some("down_bias"));
    assert!(
        expected
            .iter()
            .zip(&wrong_up)
            .any(|(a, b)| (a - b).abs() > 3e-5),
        "up bias must be numerically observed"
    );
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 200,
        max_inline_bytes: 4096,
    });
    let input = graph
        .input("input", DataType::Float32, vec![2.into(), 2.into()])
        .unwrap();
    for (name, module) in [
        ("separate0", &separate),
        ("fused0", &fused),
        ("separate1", &separate),
        ("fused1", &fused),
    ] {
        let value = module.forward(&mut graph.ops(), input.clone()).unwrap();
        graph.output(name, &value).unwrap();
    }
    let graph = graph.finish().unwrap();
    let actual_names = graph
        .initializers()
        .iter()
        .filter(|(_, w)| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
        .map(|(id, _)| graph.value(*id).name.clone().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    let names = [
        "gate",
        "gate_bias",
        "up",
        "up_bias",
        "down",
        "down_bias",
        "original_gate_up",
        "original_gate_up_bias",
    ];
    assert_eq!(actual_names, names.into_iter().map(String::from).collect());
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("whole-original.safetensors");
    fixture.write(&path);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            quality::comparison(graph),
            vec![KeyedWeightFile::safetensors(&path)],
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let mut owner = None;
    for name in names {
        let store = session.initializer_store();
        let weight = store.named_initializer(name).unwrap();
        let mapping = store
            .external_mmap_provenance(weight.weight())
            .expect("each complete original affine/bias retains source mmap")
            .0;
        if let Some(prior) = owner {
            assert_eq!(prior, mapping);
        } else {
            owner = Some(mapping);
        }
    }
    let input = Tensor::from_f32(&[2, 2], &INPUT).unwrap();
    let outputs = session.run(&[("input", &input)]).unwrap();
    assert_eq!(outputs.len(), 4);
    for output in outputs {
        let values = output.to_vec_f32();
        assert_eq!(values.len(), expected.len());
        for (a, b) in values.iter().zip(&expected) {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() < 3e-5,
                "actual={a} expected={b}"
            );
        }
    }
}

#[test]
fn non_affine_layer_norm_and_original_head_scales_execute_with_one_shared_scalar() {
    let mut fixture = Fixture::new(DataType::Float32);
    let head_scale = vec![0.5f32, 1., 1.5, 2., -0.75, 0.25, 1.25, -1.];
    fixture.values.insert(
        "head_scale".into(),
        Stored {
            shape: vec![2, 4],
            bytes: head_scale.iter().flat_map(|v| v.to_le_bytes()).collect(),
            values: head_scale.clone(),
        },
    );
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 4,
    });
    let batch = graph.symbol("batch").unwrap();
    let x = graph
        .input(
            "input",
            DataType::Float32,
            vec![batch, 1.into(), 2.into(), 4.into()],
        )
        .unwrap();
    let unit = LayerNorm::without_affine(EPS, DataType::Float32).unwrap();
    let a = unit.forward(&mut graph.ops(), x.clone()).unwrap();
    let b = unit.forward(&mut graph.ops(), x.clone()).unwrap();
    let affine = LayerNorm::new(
        fixture.parameter("scale"),
        Some(fixture.parameter("offset")),
        EPS,
        DataType::Float32,
    )
    .unwrap()
    .forward(&mut graph.ops(), x.clone())
    .unwrap();
    let head = nxrt_mobius::nn::HeadLayerNorm::new(fixture.parameter("head_scale"), EPS)
        .unwrap()
        .forward(&mut graph.ops(), x)
        .unwrap();
    for (name, value) in [
        ("unit0", a),
        ("unit1", b),
        ("affine", affine),
        ("heads", head),
    ] {
        graph.output(name, &value).unwrap();
    }
    let graph = graph.finish().unwrap();
    let inline = graph
        .initializers()
        .values()
        .filter_map(|w| {
            if let nxrt_ir::WeightRef::Inline(t) = w {
                Some(t.data.len())
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(
        inline,
        vec![4],
        "shared scalar unit, not a counterfeit original norm parameter or feature-sized vector"
    );
    assert!(
        graph
            .nodes()
            .iter()
            .all(|(_, node)| node.op_type != "Expand")
    );
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("norms.safetensors");
    fixture.write(&path);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            // Repeated unit normalization on separate outputs tests scalar interning.
            quality::comparison(graph),
            vec![KeyedWeightFile::safetensors(&path)],
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let mut owner = None;
    for name in ["scale", "offset", "head_scale"] {
        let store = session.initializer_store();
        let parameter = store.named_initializer(name).unwrap();
        let identity = store
            .external_mmap_provenance(parameter.weight())
            .unwrap()
            .0;
        if let Some(prior) = owner {
            assert_eq!(prior, identity);
        } else {
            owner = Some(identity);
        }
    }
    for (batch, raw) in [
        (1, vec![1., 2., 4., 8., 3., 3., 3., 3.]),
        (
            2,
            vec![
                1., 2., 4., 8., 3., 3., 3., 3., 4., 0., -2., 6., -1., 1., 3., 7.,
            ],
        ),
    ] {
        let input = Tensor::from_f32(&[batch, 1, 2, 4], &raw).unwrap();
        let names = session
            .outputs()
            .iter()
            .map(|o| o.name.clone())
            .collect::<Vec<_>>();
        let actual = names
            .into_iter()
            .zip(session.run(&[("input", &input)]).unwrap())
            .collect::<BTreeMap<_, _>>();
        let mut expected = BTreeMap::<&str, Vec<f32>>::new();
        for (row, values) in raw.chunks_exact(4).enumerate() {
            let mean = values.iter().sum::<f32>() / 4.;
            let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.;
            for (j, &value) in values.iter().enumerate() {
                let normalized = (value - mean) / (variance + EPS).sqrt();
                for name in ["unit0", "unit1"] {
                    expected.entry(name).or_default().push(normalized);
                }
                expected.entry("affine").or_default().push(
                    normalized * fixture.values["scale"].values[j]
                        + fixture.values["offset"].values[j],
                );
                expected
                    .entry("heads")
                    .or_default()
                    .push(normalized * head_scale[(row % 2) * 4 + j]);
            }
        }
        for (name, value) in actual {
            assert_eq!(value.dtype, DataType::Float32);
            assert_eq!(value.shape, vec![batch, 1, 2, 4]);
            for (i, (&actual, &expected)) in value
                .to_vec_f32()
                .iter()
                .zip(&expected[name.as_str()])
                .enumerate()
            {
                assert!(
                    actual.is_finite() && expected.is_finite() && (actual - expected).abs() < 3e-5,
                    "batch={batch} {name}[{i}] actual={actual} expected={expected}"
                );
            }
        }
    }
    // Computation dtype is real, not merely a rounded source-weight format.
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 8,
            max_inline_bytes: 4,
        });
        let batch = graph.symbol("batch").unwrap();
        let x = graph.input("x", dtype, vec![batch, 4.into()]).unwrap();
        let y = LayerNorm::without_affine(EPS, dtype)
            .unwrap()
            .forward(&mut graph.ops(), x)
            .unwrap();
        graph.output("y", &y).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                quality::checked(graph.finish().unwrap()),
                Vec::<KeyedWeightFile>::new(),
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        for batch in [1, 2] {
            let raw = if batch == 1 {
                vec![-1f32, 1., -1., 1.]
            } else {
                vec![-1f32, 1., -1., 1., 3., 3., 3., 3.]
            };
            let encoded = raw
                .iter()
                .flat_map(|&v| match dtype {
                    DataType::Float16 => half::f16::from_f32(v).to_bits().to_le_bytes().to_vec(),
                    DataType::BFloat16 => half::bf16::from_f32(v).to_bits().to_le_bytes().to_vec(),
                    _ => v.to_le_bytes().to_vec(),
                })
                .collect::<Vec<_>>();
            let input = Tensor::from_raw(dtype, vec![batch, 4], &encoded).unwrap();
            let output = session.run(&[("x", &input)]).unwrap().remove(0);
            assert_eq!(output.dtype, dtype);
            assert_eq!(output.shape, vec![batch, 4]);
            let actual = match dtype {
                DataType::Float16 => output
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                    .collect::<Vec<_>>(),
                DataType::BFloat16 => output
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                    .collect::<Vec<_>>(),
                _ => output.to_vec_f32(),
            };
            let expected = raw
                .chunks_exact(4)
                .flat_map(|row| {
                    let mean = row.iter().sum::<f32>() / 4.;
                    let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.;
                    row.iter().map(move |v| {
                        let x = (v - mean) / (variance + EPS).sqrt();
                        match dtype {
                            DataType::Float16 => half::f16::from_f32(x).to_f32(),
                            DataType::BFloat16 => half::bf16::from_f32(x).to_f32(),
                            _ => x,
                        }
                    })
                })
                .collect::<Vec<_>>();
            for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    a.is_finite() && e.is_finite() && (a - e).abs() < 3e-5,
                    "actualcompute {dtype:?} batch={batch} [{i}] actual={a} expected={e}"
                );
            }
        }
    }
    // Symbolic normalized feature extent is real standard-op geometry, not a
    // promise of positivity made by cold graph construction.
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 4,
    });
    let batch = graph.symbol("batch").unwrap();
    let width = graph.symbol("features").unwrap();
    let x = graph
        .input("x", DataType::Float32, vec![batch, width])
        .unwrap();
    let y = LayerNorm::without_affine(EPS, DataType::Float32)
        .unwrap()
        .forward(&mut graph.ops(), x)
        .unwrap();
    graph.output("y", &y).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            quality::checked(graph.finish().unwrap()),
            Vec::<KeyedWeightFile>::new(),
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    for (batch, width, raw) in [
        (2, 2, vec![-1f32, 1., 1., -1.]),
        (1, 5, vec![-2f32, -1., 0., 1., 2.]),
    ] {
        let input = Tensor::from_f32(&[batch, width], &raw).unwrap();
        let output = session.run(&[("x", &input)]).unwrap().remove(0);
        assert_eq!(output.shape, vec![batch, width]);
        let expected = raw
            .chunks_exact(width)
            .flat_map(|row| {
                let mean = row.iter().sum::<f32>() / width as f32;
                let variance =
                    row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
                row.iter()
                    .map(move |v| (v - mean) / (variance + EPS).sqrt())
            })
            .collect::<Vec<_>>();
        for (&a, &e) in output.to_vec_f32().iter().zip(&expected) {
            assert!(
                a.is_finite() && (a - e).abs() < 3e-5,
                "dynamic feature width={width} actual={a} expected={e}"
            );
        }
    }
    let empty_feature = Tensor::zeros(DataType::Float32, vec![2, 0]).unwrap();
    let error = session.run(&[("x", &empty_feature)]).err().unwrap();
    assert!(
        error.to_string().contains("normalization axis"),
        "actual zero feature extent: {error}"
    );
    let healthy = Tensor::from_f32(&[1, 2], &[-1., 1.]).unwrap();
    let values = session
        .run(&[("x", &healthy)])
        .unwrap()
        .remove(0)
        .to_vec_f32();
    let expected = 1f32 / (1. + EPS).sqrt();
    assert!((values[0] + expected).abs() < 3e-5 && (values[1] - expected).abs() < 3e-5);
    let empty_groups = Tensor::zeros(DataType::Float32, vec![0, 2]).unwrap();
    let output = session.run(&[("x", &empty_groups)]).unwrap().remove(0);
    assert_eq!(output.shape, vec![0, 2]);
    assert!(output.to_vec_f32().is_empty());
}

include!("support/position_distance_native.rs");

#[test]
fn unit_spatial_fold_preserves_batch_and_patch_order_without_reordering() {
    let fixture = Fixture::new(DataType::Float32);
    let graph = nxrt_mobius::models::spatial_fold_projection::SpatialFoldProjection {
        channels: 2,
        factor: 1,
        projection: Linear::new(fixture.parameter("up"), None, DataType::Float32).unwrap(),
        dtype: DataType::Float32,
    }
    .build(Limits {
        max_nodes: 16,
        max_inline_bytes: 1024,
    })
    .unwrap();
    assert!(
        !graph
            .nodes()
            .values()
            .any(|node| matches!(node.op_type.as_str(), "Shape" | "Div" | "Transpose"))
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("projection.safetensors");
    fixture.write(&path);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            quality::checked(graph),
            vec![KeyedWeightFile::safetensors(path)],
        )
        .execution_provider(CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let pixels: Vec<_> = (0..16).map(|i| i as f32 / 16.).collect();
    let x = Tensor::from_f32(&[2, 2, 2, 2], &pixels).unwrap();
    let result = session.run(&[("vision_features", &x)]).unwrap();
    assert_eq!(result[0].shape, [2, 4, 3]);
    for (actual, expected) in result[0]
        .to_vec_f32()
        .iter()
        .zip(fixture.linear(&pixels, "up", None))
    {
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[path = "support/quality.rs"]
mod quality;

#[test]
fn packed_linear_keeps_bias_through_native_cpu_streaming() {
    let weight = Parameter::new(TensorBinding {
        name: "proj.weight".into(),
        storage_dtype: DataType::Uint8,
        storage_shape: vec![68],
        logical_shape: vec![2, 32],
        packed_format: Some("gguf:q8_0".into()),
    });
    let bias = Parameter::new(TensorBinding {
        name: "proj.bias".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![2],
        logical_shape: vec![2],
        packed_format: None,
    });
    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let x = builder
        .input("x", DataType::Float32, static_shape([1, 32]))
        .unwrap();
    let y = Linear::new(weight, Some(bias), DataType::Float32)
        .unwrap()
        .forward(&mut builder.ops(), x)
        .unwrap();
    builder.output("y", &y).unwrap();
    let mut graph = builder.finish_component().unwrap().into_parts().0;
    let gemm = graph.node(graph.value(graph.outputs()[0]).producer().unwrap());
    assert_eq!(gemm.op_type, "Gemm");
    let c = gemm.inputs()[2].unwrap();
    let dq = graph.node(graph.value(gemm.inputs()[1].unwrap()).producer().unwrap());
    let w = dq.inputs()[0].unwrap();
    let mut bytes = vec![1; 68];
    for block in bytes.chunks_exact_mut(34) {
        block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
    }
    graph.set_initializer(
        w,
        WeightRef::Inline(nxrt_ir::TensorData::from_raw(DataType::Uint8, vec![68], bytes).into()),
    );
    graph.set_initializer(
        c,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [1f32, -2.].into_iter().flat_map(f32::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let mut session = InferenceSession::from_graph(graph).unwrap();
    let compiled = session.graph();
    let fused = compiled.node(compiled.value(compiled.outputs()[0]).producer().unwrap());
    assert_eq!(fused.op_type, "BlockQuantizedMatMul");
    assert_eq!(fused.inputs().len(), 3);
    assert_eq!(compiled.num_nodes(), 1);
    let input = Tensor::from_f32(&[1, 32], &[1.; 32]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [33., 30.]
    );
}

#[test]
fn packed_draft_scorer_selects_strided_bf16_rows_before_rescoring() {
    use nxrt_mobius::nn::DraftProjection;
    let full = Linear::new(
        Parameter::new(TensorBinding {
            name: "full".into(),
            storage_dtype: DataType::BFloat16,
            storage_shape: vec![5, 128],
            logical_shape: vec![5, 128],
            packed_format: None,
        }),
        None,
        DataType::Float32,
    )
    .unwrap();
    let scorer = Parameter::new(TensorBinding {
        name: "coarse".into(),
        storage_dtype: DataType::Uint8,
        storage_shape: vec![90],
        logical_shape: vec![5, 128],
        packed_format: Some("gguf:q1_0".into()),
    });
    let head = DraftProjection::full(full)
        .with_strided_buckets(scorer, 2)
        .unwrap();
    let mut builder = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 1024,
    });
    let x = builder
        .input("x", DataType::Float32, static_shape([1, 2, 128]))
        .unwrap();
    let y = head.forward(&mut builder.ops(), x).unwrap();
    builder.output("y", &y).unwrap();
    let mut graph = builder.finish_component().unwrap().into_parts().0;
    let mut packed = vec![];
    for scale in [1., 2., 3., 2., 1.] {
        packed.extend(half::f16::from_f32(scale).to_le_bytes());
        packed.extend([255u8; 16]);
    }
    let mut dense = vec![];
    for weight in [5., 4., 3., 2., 1.] {
        dense.extend(half::bf16::from_f32(weight).to_le_bytes().repeat(128));
    }
    for id in graph.initializers().keys().copied().collect::<Vec<_>>() {
        let tensor = match graph.value(id).name.as_deref() {
            Some("full") => {
                nxrt_ir::TensorData::from_raw(DataType::BFloat16, vec![5, 128], dense.clone())
            }
            Some("coarse") => {
                nxrt_ir::TensorData::from_raw(DataType::Uint8, vec![90], packed.clone())
            }
            _ => continue,
        };
        graph.set_initializer(id, WeightRef::Inline(Arc::new(tensor)));
    }
    let mut session = InferenceSession::from_graph(quality::checked(graph)).unwrap();
    let mut input = vec![0.; 256];
    input[0] = 1.;
    input[128] = -1.;
    let input = Tensor::from_f32(&[1, 2, 128], &input).unwrap();
    let logits = session.run(&[("x", &input)]).unwrap()[0].to_vec_f32();
    let mask = f32::MIN;
    // Positive row chooses 2 and 1. Negative row ties break to 0 and 1.
    assert_eq!(
        logits,
        [mask, 4., 3., mask, mask, -5., -4., mask, mask, mask]
    );
}
