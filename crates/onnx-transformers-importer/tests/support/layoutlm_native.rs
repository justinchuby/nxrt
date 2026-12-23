use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB,
    Weights, gelu_exact, linear, norm, reference_blocks_with_bias, weights,
    write_mapped_checkpoint,
};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_layoutlm_checkpoint};
use serde_json::{Value, json};
use std::{num::NonZeroUsize, sync::Arc};

const SPATIAL: usize = 7;
const X: &str = "embeddings.x_position_embeddings.weight";
const Y: &str = "embeddings.y_position_embeddings.weight";
const HEIGHT: &str = "embeddings.h_position_embeddings.weight";
const WIDTH: &str = "embeddings.w_position_embeddings.weight";

fn fixture() -> Weights {
    let mut weights = weights();
    for (seed, (key, shape)) in [
        (X, &[SPATIAL, HIDDEN][..]),
        (Y, &[SPATIAL, HIDDEN]),
        (HEIGHT, &[SPATIAL, HIDDEN]),
        (WIDTH, &[SPATIAL, HIDDEN]),
        ("pooler.dense.weight", &[HIDDEN, HIDDEN]),
        ("pooler.dense.bias", &[HIDDEN]),
    ]
    .into_iter()
    .enumerate()
    {
        let values = (0..shape.iter().product())
            .map(|index| {
                let i = index + 1;
                let t = (i * i * (seed + 2) + i * (11 - seed) + 7 * seed) % 31;
                (t as f32 - 15.) * 0.051
            })
            .collect();
        weights.insert(
            key.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }
    weights
}

fn config() -> Value {
    json!({
        "model_type": "layoutlm",
        "architectures": ["LayoutLMModel"],
        "torch_dtype": "float32",
        "hidden_size": HIDDEN,
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "intermediate_size": INTERMEDIATE,
        "vocab_size": VOCAB,
        "max_position_embeddings": POSITIONS,
        "max_2d_position_embeddings": SPATIAL,
        "type_vocab_size": 2,
        "hidden_act": "gelu",
        "layer_norm_eps": EPSILON,
    })
}

#[derive(Clone, Copy)]
struct Inputs<'a> {
    ids: &'a [i64],
    boxes: &'a [[i64; 4]],
    types: &'a [i64],
    positions: &'a [i64],
    mask: &'a [f32],
}

fn run(
    session: &mut InferenceSession,
    batch: usize,
    inputs: Inputs<'_>,
) -> anyhow::Result<Vec<Tensor>> {
    let seq = inputs.ids.len() / batch;
    let shape = [batch, seq];
    let ids = Tensor::from_i64(&shape, inputs.ids).unwrap();
    let boxes = Tensor::from_i64(&[batch, seq, 4], inputs.boxes.as_flattened()).unwrap();
    let types = Tensor::from_i64(&shape, inputs.types).unwrap();
    let positions = Tensor::from_i64(&shape, inputs.positions).unwrap();
    let mask = Tensor::from_f32(&shape, inputs.mask).unwrap();
    session
        .run(&[
            ("input_ids", &ids),
            ("bbox", &boxes),
            ("attention_mask", &mask),
            ("token_type_ids", &types),
            ("position_ids", &positions),
        ])
        .map_err(Into::into)
}

fn reference(weights: &Weights, batch: usize, input: Inputs<'_>) -> (Vec<f32>, Vec<f32>) {
    let seq = input.ids.len() / batch;
    let mut hidden = Vec::new();
    let mut pool = Vec::new();
    let visible = vec![1; seq];
    for start in (0..input.ids.len()).step_by(seq) {
        let rows = (start..start + seq)
            .map(|i| {
                let [x0, y0, x1, y1] = input.boxes[i].map(|x| x as usize);
                let indices = [
                    ("embeddings.word_embeddings.weight", input.ids[i] as usize),
                    (
                        "embeddings.position_embeddings.weight",
                        input.positions[i] as usize,
                    ),
                    (X, x0),
                    (Y, y0),
                    (X, x1),
                    (Y, y1),
                    (HEIGHT, y1 - y0),
                    (WIDTH, x1 - x0),
                    (
                        "embeddings.token_type_embeddings.weight",
                        input.types[i] as usize,
                    ),
                ];
                let sum: Vec<_> = (0..HIDDEN)
                    .map(|feature| {
                        indices
                            .iter()
                            .map(|(key, row)| weights[*key].values[*row * HIDDEN + feature])
                            .sum()
                    })
                    .collect();
                norm(weights, "embeddings.LayerNorm", &sum, EPSILON)
            })
            .collect();
        let rows = reference_blocks_with_bias(
            weights,
            rows,
            &visible,
            EPSILON,
            gelu_exact,
            0..LAYERS,
            |_, _, key| (1. - input.mask[start + key]) * f32::MIN,
        );
        pool.extend(
            linear(weights, "pooler.dense", &rows[0])
                .into_iter()
                .map(f32::tanh),
        );
        hidden.extend(rows.into_iter().flatten());
    }
    (hidden, pool)
}

#[test]
fn layoutlm_matches_box_feature_and_pooler_oracle_and_preserves_original_ranges() {
    let root = tempfile::tempdir().unwrap();
    let weights = fixture();
    let source_key = |key: &str| format!("layoutlm.{key}");
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(),
        |key| Some(source_key(key)),
        &[],
    );
    let model = import_layoutlm_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions {
            context_limit: NonZeroUsize::new(POSITIONS - 1),
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.max_sequence_length, POSITIONS - 1);
    assert_eq!(model.max_2d_position_embeddings, SPATIAL);
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert!(
        model
            .graph
            .nodes()
            .values()
            .all(|node| node.is_default_domain())
    );
    let bytes = std::fs::read(root.path().join("model.safetensors")).unwrap();
    let header_end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..header_end]).unwrap();
    for (key, original) in &weights {
        let name = source_key(key);
        let parameter = model.weights.named_initializer(&name).unwrap();
        let parameter = parameter.weight();
        let range = header[&name]["data_offsets"].as_array().unwrap();
        let start = header_end + range[0].as_u64().unwrap() as usize;
        let end = header_end + range[1].as_u64().unwrap() as usize;
        let (_, offset, length) = model.weights.external_mmap_provenance(parameter).unwrap();
        assert_eq!((offset, length), (start, end - start), "{name}");
        assert_eq!(
            model.weights.bytes(parameter).unwrap(),
            &bytes[start..end],
            "{name}"
        );
        assert_eq!(parameter.dtype(), DataType::Float32, "{name}");
        assert_eq!(parameter.dims(), original.shape, "{name}");
    }

    let sample = Inputs {
        ids: &[2, 4, 1, 2, 4, 1],
        types: &[1, 0, 1, 1, 0, 1],
        positions: &[4, 1, 3, 4, 1, 3],
        mask: &[1., 0., 1., 0., 0., 0.],
        boxes: &[
            [1, 2, 5, 6],
            [0, 3, 3, 4],
            [2, 0, 6, 2],
            [1, 2, 5, 6],
            [0, 3, 3, 4],
            [2, 0, 6, 2],
        ],
    };
    let shifted = Inputs {
        boxes: &[
            [0, 1, 3, 5],
            [2, 3, 5, 4],
            [2, 1, 5, 2],
            [0, 1, 3, 5],
            [2, 3, 5, 4],
            [2, 1, 5, 2],
        ],
        ..sample
    };
    let short = Inputs {
        ids: &[1, 3],
        types: &[0, 1],
        positions: &[2, 0],
        mask: &[1., 1.],
        boxes: &[[0, 0, 0, 0], [1, 4, 5, 5]],
    };
    let (original, _) = reference(&weights, 2, sample);
    let (moved, _) = reference(&weights, 2, shifted);
    assert!(
        original
            .iter()
            .zip(&moved)
            .any(|(a, b)| (a - b).abs() > 0.01)
    );

    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(model.graph.clone(), model.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", optimization)
            .build()
            .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(session.inputs().iter().map(|p| p.name.as_str()).eq([
            "input_ids",
            "bbox",
            "attention_mask",
            "token_type_ids",
            "position_ids",
        ]));
        assert!(
            session
                .outputs()
                .iter()
                .map(|p| p.name.as_str())
                .eq(["last_hidden_state", "pooler_output"])
        );
        for (batch, inputs) in [(2, sample), (2, shifted), (1, short)] {
            let (hidden, pool) = reference(&weights, batch, inputs);
            let outputs = run(&mut session, batch, inputs).unwrap();
            let seq = inputs.ids.len() / batch;
            assert_eq!(outputs.len(), 2);
            for (output, expected, shape) in [
                (&outputs[0], hidden, &[batch, seq, HIDDEN][..]),
                (&outputs[1], pool, &[batch, HIDDEN][..]),
            ] {
                assert_eq!(output.shape, shape);
                let actual = output.to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{optimization} batch={batch} seq={seq} element={i}: native={a}, scalar={b}"
                    );
                }
            }
        }
        for invalid in [
            [-1, 0, 1, 1],
            [0, 0, SPATIAL as i64, 1],
            [4, 0, 3, 1],
            [0, 4, 1, 3],
        ] {
            let boxes = [invalid, short.boxes[1]];
            assert!(
                run(
                    &mut session,
                    1,
                    Inputs {
                        boxes: &boxes,
                        ..short
                    }
                )
                .is_err(),
                "{invalid:?}"
            );
        }
    }
}

#[test]
fn layoutlm_rejects_nonbase_configs_and_missing_spatial_parameters() {
    let root = tempfile::tempdir().unwrap();
    let error = || {
        import_layoutlm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("unsupported LayoutLM checkpoint must be rejected")
    };
    for (field, value, diagnostic) in [
        (
            "architectures",
            json!(["LayoutLMForMaskedLM"]),
            "not a task head",
        ),
        ("torch_dtype", json!("float16"), "half-precision inference"),
        (
            "output_attentions",
            json!(true),
            "disable output_hidden_states and output_attentions",
        ),
        (
            "chunk_size_feed_forward",
            json!(2),
            "chunk_size_feed_forward",
        ),
    ] {
        let mut config = config();
        config[field] = value;
        std::fs::write(root.path().join("config.json"), config.to_string()).unwrap();
        let error = format!("{:#}", error());
        assert!(error.contains(diagnostic), "{field}: {error}");
    }
    let mut weights = fixture();
    weights.remove(HEIGHT);
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(),
        |key| Some(key.to_owned()),
        &[],
    );
    assert!(format!("{:#}", error()).contains(HEIGHT));
}
