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
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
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
                let start = payload.len();
                payload.extend(
                    values(dims.iter().product())
                        .into_iter()
                        .flat_map(f32::to_le_bytes),
                );
                header.insert(key.clone(),serde_json::json!({"dtype":"F32","shape":dims,"data_offsets":[start,payload.len()]}));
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
            convolutions: [conv("conv1", 3), conv("conv2", 3)],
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
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                graph.finish().unwrap(),
                vec![nxrt_loader::KeyedWeightFile::safetensors(file)],
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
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
