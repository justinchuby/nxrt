use super::*;
use crate::{
    builder::{GraphBuilder, Limits, Parameter},
    component::TensorBinding,
    models::spatial_conv::SpatialProjection,
};
use nxrt_session::{InferenceSession, Tensor};
use std::collections::BTreeMap;

const FLOAT: DataType = DataType::Float32;

fn values(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 11) as f32 - 5.) / 16.).collect()
}

fn conv(name: &str, k: usize) -> SpatialProjection {
    SpatialProjection {
        weight: format!("{name}.weight"),
        bias: format!("{name}.bias"),
        padding: k / 2,
        stride: 1,
        groups: 1,
    }
}
fn norm(name: &str) -> GroupNorm {
    GroupNorm {
        scale: format!("{name}.weight"),
        bias: format!("{name}.bias"),
        groups: 1,
        epsilon: 1e-5,
    }
}

#[test]
fn spatial_residual_matches_conditioned_and_decoder_reference() {
    // Diffusers 0.35.2 ResnetBlock2D on CPU, two groups of inputs with
    // non-square spatial axes. Every tensor uses values(numel).reshape(shape).
    let references: [[f32; 48]; 2] = [
        [
            -0.5332613, -0.5122507, -0.5231873, -0.6811243, -0.7612659, -0.6227573, -0.4062778,
            -0.424926, -0.3893728, -0.498105, -0.4614695, -0.3708435, -0.4533787, -0.4736896,
            -0.4622754, -0.3242465, -0.3272698, -0.2760915, -0.2377087, -0.2236023, -0.251026,
            -0.3244725, -0.3291583, -0.3880566, -0.5356371, -0.5387303, -0.5745625, -0.7139084,
            -0.6333976, -0.6488786, -0.4376688, -0.4417393, -0.3642785, -0.4848558, -0.3863865,
            -0.4065937, -0.4450409, -0.5066071, -0.4687296, -0.3400126, -0.328458, -0.2353722,
            -0.2529598, -0.2387807, -0.2479259, -0.3005096, -0.4323884, -0.3788859,
        ],
        [
            -0.5332663, -0.5068401, -0.5154338, -0.6723157, -0.7569723, -0.6259636, -0.4055862,
            -0.4379196, -0.3847596, -0.49811, -0.4560588, -0.36309, -0.4640298, -0.4834616,
            -0.4752987, -0.323555, -0.3402633, -0.2714784, -0.2305867, -0.2089763, -0.2377404,
            -0.3351235, -0.3389304, -0.40108, -0.5677593, -0.5644292, -0.5815525, -0.6763355,
            -0.5689627, -0.5991651, -0.4526569, -0.4964362, -0.3817382, -0.516978, -0.4120855,
            -0.4135838, -0.4195739, -0.4872354, -0.4807034, -0.3550006, -0.3831549, -0.2528319,
            -0.2371937, -0.194313, -0.2074401, -0.2750427, -0.4130167, -0.3908597,
        ],
    ];
    for (conditioned, expected) in [true, false].into_iter().zip(references) {
        let mut tensors = BTreeMap::new();
        for (name, shape) in [
            ("norm1", vec![2]),
            ("norm2", vec![4]),
            ("conv1", vec![4, 2, 3, 3]),
            ("conv2", vec![4, 4, 3, 3]),
            ("skip", vec![4, 2, 1, 1]),
            ("time", vec![4, 3]),
        ] {
            if !conditioned && name == "time" {
                continue;
            }
            let out = shape[0];
            for (suffix, dims) in [("weight", shape), ("bias", vec![out])] {
                let key = format!("{name}.{suffix}");
                tensors.insert(
                    key.clone(),
                    TensorBinding {
                        name: key,
                        storage_dtype: FLOAT,
                        storage_shape: dims.clone(),
                        logical_shape: dims,
                        packed_format: None,
                    },
                );
            }
        }
        let linear = conditioned.then(|| {
            Linear::new(
                Parameter::new(tensors["time.weight"].clone()),
                Some(Parameter::new(tensors["time.bias"].clone())),
                FLOAT,
            )
            .unwrap()
        });
        let block = ResidualBlock {
            norms: [norm("norm1"), norm("norm2")],
            convolutions: super::ResidualConvs::Dense([conv("conv1", 3), conv("conv2", 3)]),
            shortcut: Some(conv("skip", 1)),
            time: linear,
        };
        let ctx = SpatialContext {
            tensors: &tensors,
            dtype: FLOAT,
        };
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 64,
            max_inline_bytes: 1024,
        });
        let x = graph
            .input(
                "input",
                FLOAT,
                [2usize, 2, 2, 3].into_iter().map(Into::into).collect(),
            )
            .unwrap();
        let activated = conditioned.then(|| {
            let t = graph
                .input("time", FLOAT, vec![2.into(), 3.into()])
                .unwrap();
            Activation::Silu.forward(&mut graph.ops(), t).unwrap()
        });
        let (out, width) = block
            .forward(&mut graph.ops(), &ctx, &x, 2, activated.as_ref())
            .unwrap();
        assert_eq!(width, 4);
        graph.output("out", &out).unwrap();
        let (_dir, mut session) = session(graph, &tensors, values);
        let input = Tensor::from_f32(&[2, 2, 2, 3], &values(24)).unwrap();
        let t = Tensor::from_f32(&[2, 3], &values(6)).unwrap();
        let mut inputs = vec![("input", &input)];
        if conditioned {
            inputs.push(("time", &t));
        }
        let outputs = session.run(&inputs).unwrap();
        assert_eq!(outputs[0].shape, [2, 4, 2, 3]);
        for (i, (a, b)) in outputs[0]
            .to_vec_f32()
            .into_iter()
            .zip(expected)
            .enumerate()
        {
            assert!(
                (a - b).abs() < 2e-5,
                "conditioned={conditioned} element {i}: {a} vs {b}"
            );
        }
    }
}

fn session(
    graph: GraphBuilder,
    tensors: &BTreeMap<String, TensorBinding>,
    generate: fn(usize) -> Vec<f32>,
) -> (tempfile::TempDir, InferenceSession) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (key, tensor) in tensors {
        let start = payload.len();
        payload.extend(
            generate(tensor.storage_shape.iter().product())
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        header.insert(
            key.clone(),
            serde_json::json!({
                "dtype":"F32","shape":tensor.storage_shape,"data_offsets":[start,payload.len()]
            }),
        );
    }
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("weights.safetensors");
    let header = serde_json::to_vec(&header).unwrap();
    std::fs::write(
        &file,
        [
            (header.len() as u64).to_le_bytes().to_vec(),
            header,
            payload,
        ]
        .concat(),
    )
    .unwrap();
    let session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            graph.finish().unwrap(),
            vec![nxrt_loader::KeyedWeightFile::safetensors(file)],
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();

    (dir, session)
}

fn data(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 13) as f32 - 6.) / 12.).collect()
}
fn context_block() -> (ContextBlock, BTreeMap<String, TensorBinding>) {
    use crate::{
        models::spatial_prompt_encoder::PromptAttention,
        nn::{LayerNorm, ProjectionPair},
    };
    let mut tensors = BTreeMap::new();
    let mut param = |name: String, dims: Vec<usize>| {
        let p = TensorBinding {
            name: name.clone(),
            storage_dtype: FLOAT,
            storage_shape: dims.clone(),
            logical_shape: dims,
            packed_format: None,
        };
        tensors.insert(name, p.clone());
        Parameter::new(p)
    };
    let norms = ["a", "b", "c"].map(|n| {
        LayerNorm::new(
            param(format!("{n}.scale"), vec![4]),
            Some(param(format!("{n}.bias"), vec![4])),
            1e-5,
            FLOAT,
        )
        .unwrap()
    });
    let mut linear = |name: String, i: usize, o: usize, bias: bool| {
        Linear::new(
            param(format!("{name}.weight"), vec![o, i]),
            bias.then(|| param(format!("{name}.bias"), vec![o])),
            FLOAT,
        )
        .unwrap()
    };
    let mut attention = |name: &str, d| PromptAttention {
        query: linear(format!("{name}.q"), 4, 4, false),
        key: linear(format!("{name}.k"), d, 4, false),
        value: linear(format!("{name}.v"), d, 4, false),
        output: linear(format!("{name}.o"), 4, 4, true),
    };
    let block = ContextBlock {
        frame_layout: None,
        heads: 2.try_into().unwrap(),
        norms,
        spatial: Some(attention("self", 4).into()),
        context: attention("cross", 6).into(),
        value_gate: ProjectionPair::concatenated(linear("fc".into(), 4, 32, true), [16, 16])
            .unwrap(),
        output: linear("down".into(), 16, 4, true),
    };
    (block, tensors)
}
#[test]
fn cross_attention_matches_reference_with_value_before_gate() {
    let (block, tensors) = context_block();
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 96,
        max_inline_bytes: 1024,
    });
    let x = graph
        .input("rows", FLOAT, vec![2.into(), 3.into(), 4.into()])
        .unwrap();
    let txt = graph
        .input("text", FLOAT, vec![2.into(), 5.into(), 6.into()])
        .unwrap();
    let out = block.forward(&mut graph.ops(), (x, txt)).unwrap();
    graph.output("out", &out).unwrap();
    let (_dir, mut session) = session(graph, &tensors, data);
    let input = Tensor::from_f32(&[2, 3, 4], &data(24)).unwrap();
    let text = Tensor::from_f32(&[2, 5, 6], &data(60)).unwrap();
    let y = session.run(&[("rows", &input), ("text", &text)]).unwrap();
    // Diffusers 0.35.2 BasicTransformerBlock with two heads and GEGLU.
    let expected: [f32; 24] = [
        -2.30364, -1.607032, -1.068071, -0.6705323, -1.9703064, -1.2736986, -0.7347376, -0.3371989,
        -1.6369731, -0.9403653, -0.4014043, -0.0038656, -1.1871295, -1.7530707, -1.5240045,
        -0.6694847, -2.0193543, -1.4035559, -0.9498459, -0.3271293, -1.6860211, -1.0702225,
        -0.6165125, 0.006204,
    ];
    assert_eq!(y[0].shape, [2, 3, 4]);
    for (i, (a, b)) in y[0].to_vec_f32().into_iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5, "element {i}: {a} vs {b}");
    }
}

#[test]
fn raster_projection_matches_both_transformer2d_layouts() {
    // Diffusers 0.35.2 Transformer2DModel, identical flattened 1x1 and linear weights.
    let expected: [f32; 48] = [
        1.2022951, 1.3951842, 1.4173373, 1.4380608, 1.4566344, 1.4730352, 0.0799441, 0.1642841,
        0.2205813, 0.2766091, 0.3322955, 0.3876623, -1.0424072, -2.1499493, -2.0595083, -1.9681759,
        -1.8753767, -1.781044, 0.2189611, 0.1725059, 0.3719001, 0.5719011, 0.771472, 0.9699116,
        2.022376, 2.0377553, 1.1994967, 1.3881112, 1.4131025, 1.4364438, -0.2991353, -0.2440025,
        0.0686515, 0.152858, 0.2108145, 0.2684759, -1.5373132, -1.4424269, -1.0621938, -2.1657286,
        -2.074807, -1.9828254, 0.6908811, 0.8826858, 0.2834449, 0.2452807, 0.4385404, 0.6316451,
    ];
    for affine in [false, true] {
        let (block, mut tensors) = context_block();
        let mut add = |name: &str, shape: Vec<usize>| {
            for (suffix, dims) in [("weight", shape), ("bias", vec![4])] {
                let name = format!("{name}.{suffix}");
                tensors.insert(
                    name.clone(),
                    TensorBinding {
                        name,
                        storage_dtype: FLOAT,
                        storage_shape: dims.clone(),
                        logical_shape: dims,
                        packed_format: None,
                    },
                );
            }
        };
        add("norm", vec![4]);
        let names = ["in", "out"];
        for n in names {
            add(n, if affine { vec![4, 4] } else { vec![4, 4, 1, 1] });
        }
        let projections = if affine {
            RasterProjection::Affine(names.map(|n| {
                Linear::new(
                    Parameter::new(tensors[&format!("{n}.weight")].clone()),
                    Some(Parameter::new(tensors[&format!("{n}.bias")].clone())),
                    FLOAT,
                )
                .unwrap()
            }))
        } else {
            RasterProjection::Pointwise(names.map(|n| conv(n, 1)))
        };
        let transformer = SpatialTransformer {
            temporal: None,
            norm: GroupNorm {
                epsilon: 1e-6,
                ..norm("norm")
            },
            projections,
            layers: vec![block],
        };
        let ctx = SpatialContext {
            tensors: &tensors,
            dtype: FLOAT,
        };
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 128,
            max_inline_bytes: 2048,
        });
        let x = graph
            .input("x", FLOAT, vec![2.into(), 4.into(), 2.into(), 3.into()])
            .unwrap();
        let text = graph
            .input("text", FLOAT, vec![2.into(), 5.into(), 6.into()])
            .unwrap();
        let out = transformer
            .forward(&mut graph.ops(), &ctx, &x, 4, &text)
            .unwrap();
        graph.output("out", &out).unwrap();
        let (_dir, mut session) = session(graph, &tensors, data);
        let input = Tensor::from_f32(&[2, 4, 2, 3], &data(48)).unwrap();
        let text = Tensor::from_f32(&[2, 5, 6], &data(60)).unwrap();
        let y = session.run(&[("x", &input), ("text", &text)]).unwrap();
        assert_eq!(y[0].shape, [2, 4, 2, 3]);
        for (i, (a, b)) in y[0].to_vec_f32().into_iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() < 2e-5,
                "affine={affine} element {i}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn unet_resizes_to_odd_skip_extents_and_consumes_each_skip_once() {
    // Diffusers 0.35.2 UNet2DConditionModel, two plain stages, one residual
    // per down block and UNetMidBlock2D. Identical shapes share test weights.
    let mut tensors = BTreeMap::new();
    for (n, shape) in [
        ("n", vec![4]),
        ("wide", vec![8]),
        ("c", vec![4, 4, 3, 3]),
        ("join", vec![4, 8, 3, 3]),
        ("skip", vec![4, 8, 1, 1]),
        ("t", vec![4, 16]),
        ("in", vec![16, 4]),
        ("out", vec![16, 16]),
    ] {
        let width = shape[0];
        for (suffix, dims) in [("weight", shape), ("bias", vec![width])] {
            let name = format!("{n}.{suffix}");
            tensors.insert(
                name.clone(),
                TensorBinding {
                    name,
                    storage_dtype: FLOAT,
                    storage_shape: dims.clone(),
                    logical_shape: dims,
                    packed_format: None,
                },
            );
        }
    }
    let linear = |n: &str| {
        Linear::new(
            Parameter::new(tensors[&format!("{n}.weight")].clone()),
            Some(Parameter::new(tensors[&format!("{n}.bias")].clone())),
            FLOAT,
        )
        .unwrap()
    };
    let layer = |up: bool| ConditionedLayer {
        temporal: None,
        motion: None,
        residual: ResidualBlock {
            norms: [norm(if up { "wide" } else { "n" }), norm("n")],
            convolutions: super::ResidualConvs::Dense([
                conv(if up { "join" } else { "c" }, 3),
                conv("c", 3),
            ]),
            time: Some(linear("t")),
            shortcut: up.then(|| conv("skip", 1)),
        },
        attention: None,
    };
    let stages = |up: bool| {
        [true, false]
            .into_iter()
            .map(|resize| ResolutionStage {
                layers: (0..if up { 2 } else { 1 }).map(|_| layer(up)).collect(),
                transition: resize.then(|| SpatialProjection {
                    stride: if up { 1 } else { 2 },
                    ..conv("c", 3)
                }),
            })
            .collect()
    };
    let mut model = ConditionalUnet {
        clips: None,
        output_channels: 4,
        encoder: UnetEncoder {
            channels: 4,
            input: conv("c", 3),
            time: TimeEmbedding {
                features: TimeFeatures {
                    width: 4,
                    frequency_shift: 0.,
                    max_period: 10000.,
                    cosine_first: true,
                },
                input: linear("in"),
                output: linear("out"),
                dtype: FLOAT,
            },
            down: stages(false),
            middle: vec![layer(false)],
        },
        up: stages(true),
        norm: norm("n"),
        output: conv("c", 3),
    };
    let ctx = SpatialContext {
        tensors: &tensors,
        dtype: FLOAT,
    };
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 512,
        max_inline_bytes: 8192,
    });
    let x = graph
        .input(
            "sample",
            FLOAT,
            vec![1.into(), 4.into(), 3.into(), 5.into()],
        )
        .unwrap();
    let t = graph.input("t", FLOAT, vec![1.into()]).unwrap();
    let text = graph
        .input("text", FLOAT, vec![1.into(), 2.into(), 6.into()])
        .unwrap();
    model.up[0].layers.pop();
    assert!(
        model
            .forward(&mut graph.ops(), &ctx, &x, t.clone(), Some(&text), None)
            .is_err()
    );
    model.up[0].layers.push(layer(true));
    let out = model
        .forward(&mut graph.ops(), &ctx, &x, t, Some(&text), None)
        .unwrap();
    graph.output("prediction", &out).unwrap();
    let (_dir, mut session) = session(graph, &tensors, values);
    let input = Tensor::from_f32(&[1, 4, 3, 5], &values(60)).unwrap();
    let text = Tensor::from_f32(&[1, 2, 6], &values(12)).unwrap();
    let t = Tensor::from_f32(&[1], &[23.]).unwrap();
    let y = session
        .run(&[("sample", &input), ("t", &t), ("text", &text)])
        .unwrap();
    let expected: [f32; 60] = [
        -0.436808, -0.366106, -0.278808, -0.227947, -0.205665, -0.219885, -0.08624, -0.093646,
        -0.143127, -0.210458, -0.244593, -0.13251, -0.200416, -0.207168, -0.226597, -0.333285,
        -0.3748, -0.372382, -0.303398, -0.299812, -0.448647, -0.413388, -0.328436, -0.266936,
        -0.261643, -0.3016, -0.265318, -0.259585, -0.271407, -0.262647, -0.119312, -0.178604,
        -0.253045, -0.265617, -0.323864, -0.164453, -0.22689, -0.269098, -0.18953, -0.219246,
        -0.279396, -0.271091, -0.247739, -0.234045, -0.248208, 0.018245, 0.109404, 0.110128,
        0.049069, -0.04758, -0.058839, -0.079012, -0.115935, -0.11861, -0.209315, -0.053814,
        -0.1155, -0.144417, -0.073493, -0.152491,
    ];
    assert_eq!(y[0].shape, [1, 4, 3, 5]);
    for (i, (a, b)) in y[0].to_vec_f32().into_iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5, "element {i}: {a} vs {b}");
    }
}

#[test]
fn latent_decoder_matches_reference_with_and_without_post_quant() {
    use crate::models::spatial_prompt_encoder::PromptAttention;
    // Diffusers 0.35.2 AutoencoderKL.decode, two resolutions, one group,
    // one attention head, values(numel) for all parameters and inputs.
    let references: [[f32; 72]; 2] = [
        [
            -0.276948, -0.229109, -0.243535, -0.239919, -0.253051, -0.241923, -0.262983, -0.215176,
            -0.23651, -0.281049, -0.302836, -0.359909, -0.331058, -0.346747, -0.294886, -0.249483,
            -0.152843, -0.118588, -0.259225, -0.213494, -0.205858, -0.219859, -0.247997, -0.310726,
            -0.152914, -0.164754, -0.217471, -0.267555, -0.305067, -0.298477, -0.384158, -0.287754,
            -0.208971, -0.115339, -0.071667, -0.089033, -0.23934, -0.275918, -0.389066, -0.418958,
            -0.441401, -0.391075, -0.240134, -0.271858, -0.243912, -0.217383, -0.216027, -0.260512,
            -0.299432, -0.291071, -0.278467, -0.252848, -0.226958, -0.296065, -0.160078, -0.186397,
            -0.246032, -0.26645, -0.27898, -0.291602, -0.158445, -0.13732, -0.141181, -0.169604,
            -0.219892, -0.305559, -0.179281, -0.143379, -0.145957, -0.13784, -0.139254, -0.126317,
        ],
        [
            -0.273399, -0.218509, -0.236842, -0.238587, -0.252927, -0.241925, -0.263466, -0.217666,
            -0.245221, -0.295762, -0.319208, -0.363416, -0.339313, -0.369727, -0.329896, -0.2643,
            -0.149181, -0.122304, -0.253868, -0.20088, -0.176947, -0.197345, -0.244132, -0.315568,
            -0.152282, -0.167693, -0.228431, -0.280417, -0.308364, -0.296736, -0.391197, -0.323536,
            -0.221085, -0.11873, -0.076881, -0.09466, -0.219285, -0.22812, -0.34649, -0.400783,
            -0.44167, -0.395189, -0.228268, -0.275896, -0.263837, -0.228662, -0.208764, -0.253113,
            -0.31995, -0.300168, -0.261191, -0.240765, -0.227039, -0.295365, -0.148962, -0.163342,
            -0.230984, -0.257587, -0.271408, -0.290312, -0.157603, -0.154482, -0.166863, -0.177119,
            -0.212614, -0.297663, -0.19334, -0.159944, -0.159253, -0.148081, -0.142275, -0.128227,
        ],
    ];
    for (post, expected) in [true, false].into_iter().zip(references) {
        let mut tensors = BTreeMap::new();
        for (name, shape) in [
            ("post", vec![2, 2, 1, 1]),
            ("in", vec![4, 2, 3, 3]),
            ("n4", vec![4]),
            ("n2", vec![2]),
            ("c44", vec![4, 4, 3, 3]),
            ("c42", vec![2, 4, 3, 3]),
            ("c22", vec![2, 2, 3, 3]),
            ("skip", vec![2, 4, 1, 1]),
            ("linear", vec![4, 4]),
            ("out", vec![3, 2, 3, 3]),
        ] {
            if name == "post" && !post {
                continue;
            }
            let out = shape[0];
            for (suffix, dims) in [("weight", shape), ("bias", vec![out])] {
                let name = format!("{name}.{suffix}");
                tensors.insert(
                    name.clone(),
                    TensorBinding {
                        name,
                        storage_dtype: FLOAT,
                        storage_shape: dims.clone(),
                        logical_shape: dims,
                        packed_format: None,
                    },
                );
            }
        }
        let group = |c| GroupNorm {
            epsilon: 1e-6,
            ..norm(&format!("n{c}"))
        };
        let residual = |i: usize, o: usize| ResidualBlock {
            norms: [group(i), group(o)],
            convolutions: super::ResidualConvs::Dense([
                conv(&format!("c{i}{o}"), 3),
                conv(&format!("c{o}{o}"), 3),
            ]),
            shortcut: (i != o).then(|| conv("skip", 1)),
            time: None,
        };
        let linear = || {
            Linear::new(
                Parameter::new(tensors["linear.weight"].clone()),
                Some(Parameter::new(tensors["linear.bias"].clone())),
                FLOAT,
            )
            .unwrap()
        };
        let model = LatentDecoder {
            latent_channels: 2,
            post_quant: post.then(|| conv("post", 1)),
            input: conv("in", 3),
            middle: [residual(4, 4), residual(4, 4)],
            attention: Some((
                group(4),
                PromptAttention {
                    query: linear(),
                    key: linear(),
                    value: linear(),
                    output: linear(),
                },
            )),
            stages: vec![
                DecoderStage {
                    layers: vec![residual(4, 4), residual(4, 4)],
                    upsample: Some(conv("c44", 3)),
                },
                DecoderStage {
                    layers: vec![residual(4, 2), residual(2, 2)],
                    upsample: None,
                },
            ],
            norm: group(2),
            output: conv("out", 3),
        };
        let ctx = SpatialContext {
            tensors: &tensors,
            dtype: FLOAT,
        };
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 512,
            max_inline_bytes: 8192,
        });
        let x = graph
            .input(
                "latent",
                FLOAT,
                vec![1.into(), 2.into(), 2.into(), 3.into()],
            )
            .unwrap();
        let out = model.forward(&mut graph.ops(), &ctx, &x).unwrap();
        graph.output("image", &out).unwrap();
        let (_dir, mut session) = session(graph, &tensors, values);
        let latent = Tensor::from_f32(&[1, 2, 2, 3], &values(12)).unwrap();
        let y = session.run(&[("latent", &latent)]).unwrap();
        assert_eq!(y[0].shape, [1, 3, 4, 6]);
        for (i, (a, b)) in y[0].to_vec_f32().into_iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 2e-5, "post={post} element {i}: {a} vs {b}");
        }
    }
}
