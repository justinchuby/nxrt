use super::*;
use onnx_transformers_importer::{import_lilt_checkpoint, import_lilt_embeddings_checkpoint};

const IDS: [i64; 3] = [2, 1, 3];
const SEGMENTS: [i64; 3] = [1, 0, 1];
const BOXES: [[i64; 4]; 3] = [[1, 0, 3, 2], [0, 0, 0, 0], [0, 1, 1, 3]];

fn norm(v: Vec<f32>) -> Vec<f32> {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    let d = (v.iter().map(|a| (a - m).powi(2)).sum::<f32>() / v.len() as f32 + 0.25).sqrt();
    v.into_iter().map(|a| (a - m) / d).collect()
}

fn embeddings_fixture() -> (Value, Vec<SourceTensor>, [Vec<f32>; 2]) {
    let config = json!({
        "model_type":"lilt","architectures":["LiltForTokenClassification"],
        "vocab_size":4,"hidden_size":6,"max_position_embeddings":6,"type_vocab_size":2,
        "channel_shrink_ratio":2,"max_2d_position_embeddings":4,"pad_token_id":1,
        "layer_norm_eps":0.25,"dtype":"float32"
    });
    let mut tensors = Vec::new();
    let x = [0., 1., 3., 7.];
    let y = [1., 2., 4., 8.];
    let h = [0., 1., 2., 4.];
    let w = [0., 2., 4., 8.];
    let words = (0..24)
        .map(|i| (i * 7 % 13) as f32 / 4.)
        .collect::<Vec<_>>();
    let pos = (0..36)
        .map(|i| (i * 5 % 17) as f32 / 8.)
        .collect::<Vec<_>>();
    let types = (0..12)
        .map(|i| (i * 11 % 7) as f32 / 4.)
        .collect::<Vec<_>>();
    let box_pos = (0..18)
        .map(|i| (i * 3 % 11) as f32 / 8.)
        .collect::<Vec<_>>();
    let projection = [
        [1., 0., 0.5, 0., 0., 0.],
        [0., 1., 0., 1., 0., 0.],
        [0., 0., 0., 0., 1., -0.5],
    ];
    for (role, shape, values) in [
        (
            "embeddings.word_embeddings.weight",
            vec![4, 6],
            words.as_slice(),
        ),
        (
            "embeddings.position_embeddings.weight",
            vec![6, 6],
            pos.as_slice(),
        ),
        (
            "embeddings.token_type_embeddings.weight",
            vec![2, 6],
            types.as_slice(),
        ),
        ("embeddings.LayerNorm.weight", vec![6], &[1.; 6]),
        ("embeddings.LayerNorm.bias", vec![6], &[0.; 6]),
        (
            "layout_embeddings.box_position_embeddings.weight",
            vec![6, 3],
            box_pos.as_slice(),
        ),
        (
            "layout_embeddings.x_position_embeddings.weight",
            vec![4, 1],
            &x,
        ),
        (
            "layout_embeddings.y_position_embeddings.weight",
            vec![4, 1],
            &y,
        ),
        (
            "layout_embeddings.h_position_embeddings.weight",
            vec![4, 1],
            &h,
        ),
        (
            "layout_embeddings.w_position_embeddings.weight",
            vec![4, 1],
            &w,
        ),
        (
            "layout_embeddings.box_linear_embeddings.weight",
            vec![3, 6],
            projection.as_flattened(),
        ),
        (
            "layout_embeddings.box_linear_embeddings.bias",
            vec![3],
            &[0.25, -0.25, 0.5],
        ),
        ("layout_embeddings.LayerNorm.weight", vec![3], &[1.; 3]),
        ("layout_embeddings.LayerNorm.bias", vec![3], &[0.; 3]),
    ] {
        tensors.push(SourceTensor {
            name: format!("lilt.{role}"),
            shape,
            dtype: "F32",
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    }
    tensors.push(SourceTensor {
        name: "lilt.embeddings.position_ids".into(),
        shape: vec![1, 6],
        dtype: "I64",
        bytes: (0i64..6).flat_map(i64::to_le_bytes).collect(),
    });
    let mut wanted_text = Vec::new();
    let mut wanted_layout = Vec::new();
    for (i, p) in [2, 1, 3].into_iter().enumerate() {
        wanted_text.extend(norm(
            (0..6)
                .map(|j| {
                    words[IDS[i] as usize * 6 + j]
                        + types[SEGMENTS[i] as usize * 6 + j]
                        + pos[p * 6 + j]
                })
                .collect(),
        ));
        let [l, t, r, b] = BOXES[i].map(|n| n as usize);
        let spatial = [x[l], y[t], x[r], y[b], h[b - t], w[r - l]];
        wanted_layout.extend(norm(
            (0..3)
                .map(|j| {
                    projection[j]
                        .iter()
                        .zip(spatial)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        + [0.25, -0.25, 0.5][j]
                        + box_pos[p * 3 + j]
                })
                .collect(),
        ));
    }
    (config, tensors, [wanted_text, wanted_layout])
}

#[test]
fn lilt_embedding_streams_match_padding_and_box_projection_reference() {
    let root = tempfile::tempdir().unwrap();
    let (config, mut tensors, [wanted_text, wanted_layout]) = embeddings_fixture();
    tensors.push(SourceTensor {
        name: "classifier.weight".into(),
        shape: vec![2, 6],
        dtype: "F32",
        bytes: vec![0; 48],
    });
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    let model = import_lilt_embeddings_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.max_sequence_length, 4);
    assert!(
        model
            .weights
            .named_initializer("classifier.weight")
            .is_none()
    );
    let key = "lilt.layout_embeddings.box_linear_embeddings.weight";
    let initializer = model.weights.named_initializer(key).unwrap();
    let WeightRef::External {
        path, offset, dims, ..
    } = initializer.weight()
    else {
        panic!("expected external projection");
    };
    assert_eq!((path, *offset), (&windows[key].0, windows[key].1));
    assert_eq!(dims, &[3, 6]);
    let text = Tensor::from_i64(&[1, 3], &IDS).unwrap();
    let segment = Tensor::from_i64(&[1, 3], &SEGMENTS).unwrap();
    let boxes = Tensor::from_i64(&[1, 3, 4], BOXES.as_flattened()).unwrap();
    super::quality::assert_clean(&model.graph);
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("input_ids", &text),
            ("token_type_ids", &segment),
            ("bbox", &boxes),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [1, 3, 6]);
    assert_eq!(out[1].shape, [1, 3, 3]);
    near(&out[0].to_vec_f32(), &wanted_text, "LiLT text embeddings");
    near(
        &out[1].to_vec_f32(),
        &wanted_layout,
        "LiLT layout embeddings",
    );
}

fn matrix_entry(seed: usize, row: usize, column: usize) -> f32 {
    ((seed * 11 + row * (row + seed + 3) + column * (row + 7)) as f32 % 19. - 9.) / 15.
}

fn bias_entry(seed: usize, row: usize) -> f32 {
    ((row * 7 + seed * 3) as f32 % 11. - 5.) / 17.
}

fn add_tensor(
    tensors: &mut Vec<SourceTensor>,
    name: String,
    shape: Vec<usize>,
    values: impl Iterator<Item = f32>,
) {
    tensors.push(SourceTensor {
        name,
        shape,
        dtype: "F32",
        bytes: values.flat_map(f32::to_le_bytes).collect(),
    });
}

fn add_linear(
    tensors: &mut Vec<SourceTensor>,
    stem: &str,
    seed: usize,
    output: usize,
    input: usize,
) {
    add_tensor(
        tensors,
        format!("{stem}.weight"),
        vec![output, input],
        (0..output).flat_map(|row| (0..input).map(move |column| matrix_entry(seed, row, column))),
    );
    add_tensor(
        tensors,
        format!("{stem}.bias"),
        vec![output],
        (0..output).map(|row| bias_entry(seed, row)),
    );
}

fn project(x: &[f32], output: usize, seed: usize) -> Vec<f32> {
    (0..output)
        .map(|row| {
            bias_entry(seed, row)
                + x.iter()
                    .enumerate()
                    .map(|(column, value)| value * matrix_entry(seed, row, column))
                    .sum::<f32>()
        })
        .collect()
}

fn add_layers(tensors: &mut Vec<SourceTensor>) {
    for layer in 0..2 {
        let stem = format!("lilt.encoder.layer.{layer}");
        for (stream, prefix, width, inner) in [(0, "", 6, 8), (1, "layout_", 3, 4)] {
            let seed = layer * 20 + stream * 10;
            for (index, role) in ["query", "key", "value"].into_iter().enumerate() {
                add_linear(
                    tensors,
                    &format!("{stem}.attention.self.{prefix}{role}"),
                    seed + index,
                    width,
                    width,
                );
            }
            add_linear(
                tensors,
                &format!("{stem}.attention.{prefix}output.dense"),
                seed + 3,
                width,
                width,
            );
            add_linear(
                tensors,
                &format!("{stem}.{prefix}intermediate.dense"),
                seed + 4,
                inner,
                width,
            );
            add_linear(
                tensors,
                &format!("{stem}.{prefix}output.dense"),
                seed + 5,
                width,
                inner,
            );
            for name in [
                format!("{stem}.attention.{prefix}output.LayerNorm"),
                format!("{stem}.{prefix}output.LayerNorm"),
            ] {
                add_tensor(
                    tensors,
                    format!("{name}.weight"),
                    vec![width],
                    (0..width).map(|_| 1.),
                );
                add_tensor(
                    tensors,
                    format!("{name}.bias"),
                    vec![width],
                    (0..width).map(|_| 0.),
                );
            }
        }
    }
}

fn reference_encoder(embeddings: &[Vec<f32>; 2], keep: [bool; 3]) -> Vec<Vec<f32>> {
    let mut text = embeddings[0]
        .chunks_exact(6)
        .map(<[_]>::to_vec)
        .collect::<Vec<_>>();
    let mut layout = embeddings[1]
        .chunks_exact(3)
        .map(<[_]>::to_vec)
        .collect::<Vec<_>>();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    for layer in 0..2 {
        let seed = layer * 20;
        let mut probs = [[0.; 3]; 3];
        for (q, row) in probs.iter_mut().enumerate() {
            let tq = project(&text[q], 6, seed);
            let lq = project(&layout[q], 3, seed + 10);
            let scores = std::array::from_fn::<_, 3, _>(|k| {
                if keep[k] {
                    dot(&tq, &project(&text[k], 6, seed + 1)) / 6f32.sqrt()
                        + dot(&lq, &project(&layout[k], 3, seed + 11)) / 3f32.sqrt()
                } else {
                    f32::MIN
                }
            });
            let max = scores.into_iter().fold(f32::MIN, f32::max);
            let exps = scores.map(|x| (x - max).exp());
            let total = exps.iter().sum::<f32>();
            *row = exps.map(|x| x / total);
        }
        let advance = |rows: &[Vec<f32>], width, inner, seed| {
            let values = rows
                .iter()
                .map(|x| project(x, width, seed + 2))
                .collect::<Vec<_>>();
            rows.iter()
                .zip(probs)
                .map(|(residual, p)| {
                    let mut context = vec![0.; width];
                    for (v, prob) in values.iter().zip(p) {
                        for (c, x) in context.iter_mut().zip(v) {
                            *c += x * prob;
                        }
                    }
                    let y = project(&context, width, seed + 3);
                    let x = norm(residual.iter().zip(y).map(|(r, y)| r + y).collect());
                    let up = project(&x, inner, seed + 4)
                        .into_iter()
                        .map(|x| x.max(0.))
                        .collect::<Vec<_>>();
                    let y = project(&up, width, seed + 5);
                    norm(x.iter().zip(y).map(|(r, y)| r + y).collect())
                })
                .collect()
        };
        text = advance(&text, 6, 8, seed);
        layout = advance(&layout, 3, 4, seed + 10);
    }
    text
}

#[test]
fn lilt_shared_attention_and_each_checkpoint_head_match_scalar_reference() {
    let ids = Tensor::from_i64(&[2, 3], &[IDS, IDS].concat()).unwrap();
    let types = Tensor::from_i64(&[2, 3], &[SEGMENTS, SEGMENTS].concat()).unwrap();
    let bbox = Tensor::from_i64(&[2, 3, 4], [BOXES, BOXES].as_flattened().as_flattened()).unwrap();
    let mask = Tensor::from_i64(&[2, 3], &[1, 0, 1, 0, 1, 0]).unwrap();
    for arch in [
        "LiltModel",
        "LiltForSequenceClassification",
        "LiltForTokenClassification",
        "LiltForQuestionAnswering",
    ] {
        let (mut cfg, mut tensors, embeddings) = embeddings_fixture();
        cfg["architectures"] = json!([arch]);
        cfg["num_hidden_layers"] = json!(2);
        cfg["num_attention_heads"] = json!(1);
        cfg["intermediate_size"] = json!(8);
        cfg["hidden_act"] = json!("relu");
        add_layers(&mut tensors);
        let reference = [
            reference_encoder(&embeddings, [true, false, true]),
            reference_encoder(&embeddings, [false, true, false]),
        ];
        let pool = |rows: &[Vec<f32>]| {
            project(&rows[0], 6, 51)
                .into_iter()
                .map(f32::tanh)
                .collect::<Vec<_>>()
        };
        let per_token = || {
            reference
                .iter()
                .flatten()
                .flat_map(|x| project(x, 2, 52))
                .collect::<Vec<_>>()
        };
        let expected = match arch {
            "LiltModel" => {
                for tensor in &mut tensors {
                    tensor.name = tensor.name.strip_prefix("lilt.").unwrap().into();
                }
                add_linear(&mut tensors, "pooler.dense", 51, 6, 6);
                vec![
                    (
                        vec![2, 3, 6],
                        reference.iter().flatten().flatten().copied().collect(),
                    ),
                    (
                        vec![2, 6],
                        reference.iter().flat_map(|rows| pool(rows)).collect(),
                    ),
                ]
            }
            "LiltForSequenceClassification" => {
                add_linear(&mut tensors, "classifier.dense", 51, 6, 6);
                add_linear(&mut tensors, "classifier.out_proj", 52, 2, 6);
                vec![(
                    vec![2, 2],
                    reference
                        .iter()
                        .flat_map(|rows| project(&pool(rows), 2, 52))
                        .collect(),
                )]
            }
            "LiltForTokenClassification" => {
                add_linear(&mut tensors, "classifier", 52, 2, 6);
                vec![(vec![2, 3, 2], per_token())]
            }
            _ => {
                add_linear(&mut tensors, "qa_outputs", 52, 2, 6);
                let logits = per_token();
                (0..2)
                    .map(|i| {
                        (
                            vec![2, 3],
                            logits.iter().skip(i).step_by(2).copied().collect(),
                        )
                    })
                    .collect()
            }
        };
        let root = tempfile::tempdir().unwrap();
        write_checkpoint(root.path(), &cfg, &tensors, true);
        let model = import_lilt_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{arch}: {e:#}"));
        super::quality::assert_clean(&model.graph);
        let out = session(model.graph, model.weights, "none")
            .run(&[
                ("input_ids", &ids),
                ("token_type_ids", &types),
                ("bbox", &bbox),
                ("attention_mask", &mask),
            ])
            .unwrap_or_else(|e| panic!("{arch}: {e:#}"));
        assert_eq!(out.len(), expected.len(), "{arch}");
        for (actual, (shape, values)) in out.iter().zip(expected) {
            assert_eq!(actual.shape, shape, "{arch}");
            near(&actual.to_vec_f32(), &values, arch);
        }
    }
}
