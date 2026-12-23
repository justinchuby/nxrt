use super::{Admission, SourceTensor, Weights, norm, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{f64::consts::TAU, fs, sync::Arc};

const CHANNELS: usize = 3;
const HEIGHT: usize = 4;
const WIDTH: usize = 3;
const PATCH_H: usize = 2;
const PATCH_W: usize = 1;
const ROWS: usize = HEIGHT / PATCH_H;
const COLS: usize = WIDTH / PATCH_W;
const REGISTERS: usize = 2;
const PREFIX: usize = 1 + REGISTERS;
const TOKENS: usize = PREFIX + ROWS * COLS;
const HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const HIDDEN: usize = HEADS * HEAD_DIM;
const INNER: usize = 19;
const EPS: f32 = 1e-5;
const THETA: f32 = 7.;

fn config(gated: bool) -> Value {
    json!({
        "model_type":"dinov3_vit", "architectures":["DINOv3ViTModel"],
        "image_size":[HEIGHT, WIDTH], "patch_size":[PATCH_H, PATCH_W],
        "num_channels":CHANNELS, "hidden_size":HIDDEN, "intermediate_size":INNER,
        "num_hidden_layers":1, "num_attention_heads":HEADS, "num_register_tokens":REGISTERS,
        "layer_norm_eps":EPS, "rope_theta":THETA, "torch_dtype":"float32",
        "use_gated_mlp":gated, "hidden_act":if gated {"silu"} else {"gelu"},
        "query_bias":!gated, "key_bias":gated, "proj_bias":true, "value_bias":true,
        "mlp_bias":!gated, "pos_embed_shift":0.1, "pos_embed_jitter":1.1,
        "pos_embed_rescale":2., "attention_dropout":0.3, "drop_path_rate":0.4,
    })
}

fn source(gated: bool, encoder: &str) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0x5b23_f00du32;
    let mut put = |name: &str, dims: &[usize], offset: f32| {
        let values = (0..dims.iter().product())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                offset + ((state >> 16) as f32 / 65535. - 0.5) * 0.65
            })
            .collect();
        weights.insert(
            name.into(),
            SourceTensor {
                shape: dims.to_vec(),
                values,
            },
        );
    };
    put(
        "embeddings.patch_embeddings.weight",
        &[HIDDEN, CHANNELS, PATCH_H, PATCH_W],
        0.,
    );
    put("embeddings.patch_embeddings.bias", &[HIDDEN], 0.);
    put("embeddings.cls_token", &[1, 1, HIDDEN], 0.);
    put("embeddings.register_tokens", &[1, REGISTERS, HIDDEN], 0.);
    put("embeddings.mask_token", &[1, 1, HIDDEN], 10.);
    for stem in [
        "norm".into(),
        format!("{encoder}.norm1"),
        format!("{encoder}.norm2"),
    ] {
        put(&format!("{stem}.weight"), &[HIDDEN], 1.);
        put(&format!("{stem}.bias"), &[HIDDEN], 0.);
    }
    for name in ["layer_scale1.lambda1", "layer_scale2.lambda1"] {
        put(&format!("{encoder}.{name}"), &[HIDDEN], 0.55);
    }
    for (name, out, inp, bias) in [
        ("attention.q_proj", HIDDEN, HIDDEN, !gated),
        ("attention.k_proj", HIDDEN, HIDDEN, gated),
        ("attention.v_proj", HIDDEN, HIDDEN, true),
        ("attention.o_proj", HIDDEN, HIDDEN, true),
        ("mlp.up_proj", INNER, HIDDEN, !gated),
        ("mlp.down_proj", HIDDEN, INNER, !gated),
        ("mlp.gate_proj", INNER, HIDDEN, false),
    ] {
        if name == "mlp.gate_proj" && !gated {
            continue;
        }
        put(&format!("{encoder}.{name}.weight"), &[out, inp], 0.);
        if bias {
            put(&format!("{encoder}.{name}.bias"), &[out], 0.);
        }
    }
    weights
}

fn dense(weights: &Weights, stem: &str, x: &[f32]) -> Vec<f32> {
    let matrix = &weights[&format!("{stem}.weight")].values;
    let bias = weights.get(&format!("{stem}.bias"));
    matrix
        .chunks_exact(x.len())
        .enumerate()
        .map(|(i, row)| {
            row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + bias.map_or(0., |b| b.values[i])
        })
        .collect()
}

fn patch_rotation(row: &mut [f32], r: usize, c: usize) {
    let half = HEAD_DIM / 2;
    let quarter = HEAD_DIM / 4;
    for head in row.chunks_exact_mut(HEAD_DIM) {
        for i in 0..half {
            let (coordinate, extent) = if i < quarter { (r, ROWS) } else { (c, COLS) };
            let centered = (2 * coordinate + 1) as f64 / extent as f64 - 1.;
            let frequency = f64::from(THETA).powf(-((i % quarter) as f64) / quarter as f64);
            let (sin, cos) = (TAU * centered * frequency).sin_cos();
            let (a, b) = (f64::from(head[i]), f64::from(head[i + half]));
            head[i] = (a * cos - b * sin) as f32;
            head[i + half] = (b * cos + a * sin) as f32;
        }
    }
}

fn gelu(x: f32) -> f32 {
    // Independent quadrature of the normal CDF; this fixture's inputs are small.
    let x = f64::from(x);
    let step = x / 128.;
    let integral: f64 = (0..128)
        .map(|i| (-0.5 * ((f64::from(i) + 0.5) * step).powi(2)).exp())
        .sum();
    (x * (0.5 + integral * step / TAU.sqrt())) as f32
}

fn reference(weights: &Weights, stem: &str, pixels: &[f32], gated: bool) -> Vec<f32> {
    let path = |name| format!("{stem}.{name}");
    let mut x = vec![weights["embeddings.cls_token"].values.clone()];
    x.extend(
        weights["embeddings.register_tokens"]
            .values
            .chunks_exact(HIDDEN)
            .map(<[f32]>::to_vec),
    );
    let patch = &weights["embeddings.patch_embeddings.weight"].values;
    let bias = &weights["embeddings.patch_embeddings.bias"].values;
    for r in 0..ROWS {
        for c in 0..COLS {
            let mut local_pixels = Vec::new();
            for ch in 0..CHANNELS {
                for dy in 0..PATCH_H {
                    for dx in 0..PATCH_W {
                        local_pixels.push(
                            pixels[(ch * HEIGHT + r * PATCH_H + dy) * WIDTH + c * PATCH_W + dx],
                        );
                    }
                }
            }
            x.push(
                patch
                    .chunks_exact(local_pixels.len())
                    .zip(bias)
                    .map(|(w, bias)| {
                        w.iter().zip(&local_pixels).map(|(w, x)| w * x).sum::<f32>() + bias
                    })
                    .collect(),
            );
        }
    }
    let normed: Vec<_> = x
        .iter()
        .map(|row| norm(weights, &path("norm1"), row, EPS))
        .collect();
    let project = |role| {
        normed
            .iter()
            .map(|row| dense(weights, &path(role), row))
            .collect::<Vec<_>>()
    };
    let (mut q, mut k, v) = (
        project("attention.q_proj"),
        project("attention.k_proj"),
        project("attention.v_proj"),
    );
    for i in 0..ROWS * COLS {
        patch_rotation(&mut q[PREFIX + i], i / COLS, i % COLS);
        patch_rotation(&mut k[PREFIX + i], i / COLS, i % COLS);
    }
    for (t, row) in x.iter_mut().enumerate() {
        let mut mixed = vec![0.; HIDDEN];
        for head in 0..HEADS {
            let offset = head * HEAD_DIM;
            let probabilities: Vec<_> = k
                .iter()
                .map(|key| {
                    let dot = (offset..offset + HEAD_DIM)
                        .map(|i| q[t][i] * key[i])
                        .sum::<f32>();
                    (dot / (HEAD_DIM as f32).sqrt()).exp()
                })
                .collect();
            let total = probabilities.iter().sum::<f32>();
            for i in offset..offset + HEAD_DIM {
                mixed[i] = v
                    .iter()
                    .zip(&probabilities)
                    .map(|(v, p)| v[i] * p / total)
                    .sum();
            }
        }
        let attn = dense(weights, &path("attention.o_proj"), &mixed);
        let scale = &weights[&path("layer_scale1.lambda1")].values;
        for i in 0..HIDDEN {
            row[i] += attn[i] * scale[i];
        }
        let m = norm(weights, &path("norm2"), row, EPS);
        let mut up = dense(weights, &path("mlp.up_proj"), &m);
        if gated {
            let gate = dense(weights, &path("mlp.gate_proj"), &m);
            for (up, gate) in up.iter_mut().zip(gate) {
                *up *= gate / (1. + (-gate).exp());
            }
        } else {
            up.iter_mut().for_each(|x| *x = gelu(*x));
        }
        let out = dense(weights, &path("mlp.down_proj"), &up);
        let scale = &weights[&path("layer_scale2.lambda1")].values;
        for i in 0..HIDDEN {
            row[i] += out[i] * scale[i];
        }
    }
    x.iter()
        .flat_map(|row| norm(weights, "norm", row, EPS))
        .collect()
}

#[test]
fn dinov3_vit_rotates_only_patches_and_keeps_original_registers_and_ranges() {
    let pixels: Vec<_> = (0..CHANNELS * HEIGHT * WIDTH)
        .map(|i| (f32::sin(i as f32 * 0.78) + (i % 7) as f32 * 0.12) * 0.82)
        .collect();
    let tensor = Tensor::from_f32(&[1, CHANNELS, HEIGHT, WIDTH], &pixels).unwrap();
    for (gated, block) in [(false, "layer.0"), (true, "model.layer.0")] {
        let weights = source(gated, block);
        let expected = reference(&weights, block, &pixels, gated);
        let root = tempfile::tempdir().unwrap();
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config(gated),
            |k| Some(k.into()),
            &[],
        );
        let imported = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.pixel_dimensions, Some((WIDTH, HEIGHT)));
        assert_eq!(
            imported.layout,
            ImageFeatureLayout::Tokens {
                sequence_length: TOKENS,
                hidden_size: HIDDEN
            }
        );
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
        for (key, original) in &weights {
            let bound = imported.weights.named_initializer(key);
            if key == "embeddings.mask_token" {
                assert!(bound.is_none());
                continue;
            }
            let weight = bound.unwrap_or_else(|| panic!("missing external parameter {key}"));
            assert_eq!(weight.weight().dtype(), DataType::Float32);
            assert_eq!(weight.weight().dims(), original.shape);
            let offsets = &header[key.as_str()]["data_offsets"];
            let begin = offsets[0].as_u64().unwrap() as usize;
            let end = offsets[1].as_u64().unwrap() as usize;
            let (path, offset, length) = imported
                .weights
                .external_backing_location(weight.weight())
                .unwrap();
            assert_eq!(
                path.canonicalize().unwrap(),
                root.path()
                    .join("model.safetensors")
                    .canonicalize()
                    .unwrap()
            );
            assert_eq!((offset, length), (start + begin, end - begin));
            assert_eq!(
                imported.weights.bytes(weight.weight()).unwrap(),
                &file[start + begin..start + end]
            );
        }
        for optimization in ["none", "all"] {
            let mut runtime = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            assert_eq!(runtime.outputs()[0].name, "hidden_states");
            let output = runtime.run(&[("pixel_values", &tensor)]).unwrap();
            let [actual] = output.as_slice() else {
                panic!("expected only final DINOv3 tokens")
            };
            assert_eq!(actual.shape, [1, TOKENS, HIDDEN]);
            let actual = actual.to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (a, b)) in actual.into_iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{block} {optimization} output[{i}]: {a} versus {b}"
                );
            }
        }
    }
}

#[test]
fn dinov3_vit_rejects_excluded_config_and_weight_profiles() {
    let root = tempfile::tempdir().unwrap();
    let run = || {
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .map(|e| format!("{e:#}"))
            .expect("excluded DINOv3 profile was admitted")
    };
    for (field, value, reason) in [
        (
            "architectures",
            json!(["DINOv3ViTBackbone"]),
            "DINOv3ViTModel",
        ),
        ("output_attentions", json!(true), "output_attentions"),
        ("num_register_tokens", json!(0), "num_register_tokens"),
        ("hidden_size", json!(14), "four rotary channels"),
        (
            "torch_dtype",
            json!("bfloat16"),
            "explicitly declared float32",
        ),
        ("use_gated_mlp", json!(true), "hidden_act"),
    ] {
        let mut cfg = config(false);
        cfg[field] = value;
        fs::write(
            root.path().join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        let error = run();
        assert!(error.contains(reason), "{field}: {error}");
    }
    let weights = source(false, "layer.0");
    let extra = [(
        "model.layer.0.attention.k_proj.bias",
        &[HIDDEN][..],
        &[0.; HIDDEN][..],
    )];
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(false),
        |k| Some(k.into()),
        &extra,
    );
    let error = run();
    assert!(
        error.contains("exactly one original encoder namespace"),
        "{error}"
    );
    let error = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .err()
    .expect("base DINOv3 ViT cannot classify");
    assert!(format!("{error:#}").contains("DINOv3ViTModel image features"));
}
