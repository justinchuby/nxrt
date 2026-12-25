use super::{Admission, SourceTensor, Weights, add, norm, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_muse_vision_checkpoint};
use serde_json::json;
use std::{fs, sync::Arc};

const H: usize = 4;
const PW: usize = 6;
const SIDE: usize = 2;
const ROWS: usize = 16;
const PATCH: &str = "patch_embedder.patch_embedding.weight";
const POS: &str = "patch_embedder.position_embedding_table.weight";

fn fixture(round: impl Fn(f32) -> f32) -> Weights {
    let mut w = Weights::new();
    let mut put = |name: String, shape: &[usize], values: Vec<f32>| {
        w.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                values: values.into_iter().map(&round).collect(),
            },
        );
    };
    let wave = |n: usize, phase: f32| {
        (0..n)
            .map(|i| (0.51 * i as f32 + phase).sin() * 0.6)
            .collect()
    };
    put(PATCH.into(), &[H, PW], wave(H * PW, 0.3));
    put(POS.into(), &[SIDE * SIDE, H], wave(SIDE * SIDE * H, 1.5));
    for norm in [
        "ln_pre",
        "ln_post",
        "layers.0.norm1",
        "layers.0.norm2",
        "layers.1.norm1",
        "layers.1.norm2",
    ] {
        put(format!("{norm}.weight"), &[H], vec![0.85, 1.25, 1., 0.95]);
        put(format!("{norm}.bias"), &[H], vec![0.03, 0.21, -0.12, 0.07]);
    }
    for i in 0..2 {
        for (role, out, inp) in [
            ("attn.q_proj", H, H),
            ("attn.k_proj", H, H),
            ("attn.v_proj", H, H),
            ("attn.proj", H, H),
            ("mlp.fc1", 5, H),
            ("mlp.fc2", H, 5),
        ] {
            let values = if role.starts_with("attn.") {
                (0..H * H)
                    .map(|k| {
                        if k / H == k % H {
                            0.7 + i as f32 * 0.1
                        } else {
                            0.
                        }
                    })
                    .collect()
            } else {
                vec![0.; out * inp]
            };
            put(format!("layers.{i}.{role}.weight"), &[out, inp], values);
            put(format!("layers.{i}.{role}.bias"), &[out], vec![0.; out]);
        }
    }
    w
}

#[test]
fn muse_vision_preserves_window_and_frame_isolation_and_channel_major_merge() {
    let grids = [[2, 2, 4]];
    let input: Vec<_> = (0..ROWS * PW).map(|i| (0.27 * i as f32).cos()).collect();
    let pixels = Tensor::from_f32(&[ROWS, PW], &input).unwrap();
    for parent in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let dtype = if parent {
            DataType::BFloat16
        } else {
            DataType::Float32
        };
        let narrow = |v| {
            if parent {
                bf16::from_f32(v).to_f32()
            } else {
                v
            }
        };
        let prefix = if parent { "model.vision_tower." } else { "" };
        let c = json!({
            "model_type":if parent {"muse_spark_vision"} else {"muse_glimmer_vision"},
            "hidden_size":H, "intermediate_size":5, "num_attention_heads":1,"num_hidden_layers":2,
            "layer_types":["window_attention","full_attention"], "patch_size":1,"patch_temporal":2,
            "pos_emb_height":SIDE,"pos_emb_width":SIDE,"merge_size":2,
            "rope_parameters":{"rope_type":"axial"}
        });
        let w = fixture(narrow);
        if parent {
            let config = json!({"model_type":"muse_spark","architectures":["MuseSparkForConditionalGeneration"],
                "dtype":"bfloat16","vision_config":c});
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            for (key, tensor) in &w {
                let start = data.len();
                data.extend(
                    tensor
                        .values
                        .iter()
                        .flat_map(|&v| bf16::from_f32(v).to_le_bytes()),
                );
                header.insert(
                    format!("{prefix}{key}"),
                    json!({"dtype":"BF16","shape":tensor.shape,"data_offsets":[start,data.len()]}),
                );
            }
            let mut header = serde_json::to_vec(&header).unwrap();
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(data);
            fs::write(root.path().join("model.safetensors"), bytes).unwrap();
            fs::write(
                root.path().join("config.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
        } else {
            let mut config = c;
            config["dtype"] = json!("float32");
            config["architectures"] = json!(["MuseGlimmerVisionModel"]);
            write_mapped_checkpoint(root.path(), &w, &config, |n| Some(n.into()), &[]);
        }
        let m = import_muse_vision_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{parent}: {e:#}"));
        let p = m.layout.plan([ROWS, PW], &grids, ROWS * ROWS).unwrap();
        assert!(m.layout.plan([ROWS, PW], &grids, ROWS * ROWS - 1).is_err());
        assert_eq!(&p.position_ids[..8], &[1, 1, 2, 1, 3, 1, 4, 1]);
        let window_ids = p.window_ids.as_ref().unwrap();
        assert_eq!(&window_ids[..8], &[0, 0, 1, 1, 0, 0, 1, 1]);
        let permutation = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
        assert_eq!(p.shuffle_indices, permutation);
        assert_eq!(
            (m.layout.patch_width, m.layout.output_width, m.dtype),
            (PW, H * 4, dtype)
        );
        assert_eq!(m.graph.opset_import(""), Some(29));
        assert!(m.graph.nodes().values().all(|n| n.is_default_domain()));
        let anchor = m
            .weights
            .named_initializer(&format!("{prefix}{PATCH}"))
            .unwrap();
        assert_eq!(
            m.weights
                .external_mmap_provenance(anchor.weight())
                .unwrap()
                .2,
            H * PW * if parent { 2 } else { 4 }
        );

        let normalize = |role: &str, x: &[f32]| {
            norm(&w, role, x, 1e-5)
                .into_iter()
                .map(narrow)
                .collect::<Vec<_>>()
        };
        let mut rows: Vec<_> = input
            .chunks_exact(PW)
            .enumerate()
            .map(|(i, x)| {
                let i = i % 8;
                // With table width and target height both two, only the first
                // (transposed height) axis interpolates for the 2x4 raster.
                let (a, b) = [(0.75, 0.), (0.75, 0.25), (0.25, 0.75), (0., 0.75)][i / 2];
                let col = i % 2;
                let table = &w[POS].values;
                let y: Vec<_> = w[PATCH]
                    .values
                    .chunks_exact(PW)
                    .enumerate()
                    .map(|(h, weight)| {
                        let sum: f32 = weight.iter().zip(x).map(|(&a, &b)| a * narrow(b)).sum();
                        let position =
                            narrow(a * table[col * H + h] + b * table[(2 + col) * H + h]);
                        narrow(narrow(sum) + position)
                    })
                    .collect();
                normalize("ln_pre", &y)
            })
            .collect();
        for i in 0..2 {
            let scale = narrow(0.7 + i as f32 * 0.1);
            let v: Vec<_> = rows
                .iter()
                .map(|x| {
                    normalize(&format!("layers.{i}.norm1"), x)
                        .into_iter()
                        .map(|x| narrow(x * scale))
                        .collect::<Vec<_>>()
                })
                .collect();
            let rotated: Vec<_> = v
                .iter()
                .enumerate()
                .map(|(j, v)| {
                    let mut x = [0.; H];
                    for (i, angle) in [(j % 4 + 1) as f32, ((j % 8) / 4 + 1) as f32]
                        .into_iter()
                        .enumerate()
                    {
                        let (sin, cos) = angle.sin_cos();
                        let (sin, cos) = (narrow(sin), narrow(cos));
                        x[i] = narrow(v[i] * cos - v[i + 2] * sin);
                        x[i + 2] = narrow(v[i + 2] * cos + v[i] * sin);
                    }
                    x
                })
                .collect();
            for (q, x) in rows.iter_mut().enumerate() {
                let mut avg = [0.; H];
                let scores: Vec<_> = rotated
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| k / 8 == q / 8 && (i == 1 || (k % 4) / 2 == (q % 4) / 2))
                    .map(|(k, key)| {
                        let dot: f32 = rotated[q].iter().zip(key).map(|(a, b)| a * b).sum();
                        (k, narrow(narrow(dot) * 0.5).exp())
                    })
                    .collect();
                let den: f32 = scores.iter().map(|(_, s)| s).sum();
                for (k, score) in scores {
                    let p = narrow(score / den);
                    for (a, v) in avg.iter_mut().zip(&v[k]) {
                        *a += v * p;
                    }
                }
                let update = avg.map(|v| narrow(narrow(v) * scale));
                *x = add(x, &update).into_iter().map(narrow).collect();
            }
        }
        let rows: Vec<_> = rows.iter().map(|x| normalize("ln_post", x)).collect();
        let expected: Vec<_> = permutation
            .chunks_exact(4)
            .flat_map(|g| {
                let rows = &rows;
                (0..H).flat_map(move |c| g.iter().map(move |&k| rows[k as usize][c]))
            })
            .collect();
        let pos = Tensor::from_i64(&[ROWS, 2], &p.position_ids).unwrap();
        let frames = Tensor::from_i64(&[ROWS], &p.frame_ids).unwrap();
        let windows = Tensor::from_i64(&[ROWS], window_ids).unwrap();
        let idx = Tensor::from_i64(&[ROWS, 4], &p.interp_indices).unwrap();
        let coeff = Tensor::from_f32(&[ROWS, 4], &p.interp_weights).unwrap();
        let shuffle = Tensor::from_i64(&[ROWS], &p.shuffle_indices).unwrap();
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(m.graph.clone(), m.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            let y = session
                .run(&[
                    ("pixel_values", &pixels),
                    ("position_ids", &pos),
                    ("frame_ids", &frames),
                    ("window_ids", &windows),
                    ("interp_indices", &idx),
                    ("interp_weights", &coeff),
                    ("shuffle_indices", &shuffle),
                ])
                .unwrap();
            assert_eq!(y[0].shape, [4, H * 4]);
            assert_eq!(y[0].dtype, dtype);
            let actual = if parent {
                y[0].as_bytes()
                    .chunks_exact(2)
                    .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
                    .collect()
            } else {
                y[0].to_vec_f32()
            };
            for (a, b) in actual.into_iter().zip(&expected) {
                assert!(
                    (a - b).abs() <= if parent { 0.018 } else { 5e-5 },
                    "{dtype:?} {opt}: got {a}, expected {b}"
                );
            }
        }
    }
}
