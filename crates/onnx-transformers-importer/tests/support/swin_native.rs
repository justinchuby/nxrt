use super::{Admission, SourceTensor, Weights, gelu_exact, norm, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_image_classification_checkpoint};
use serde_json::{Value, json};
use std::sync::Arc;

const H: usize = 9;
const W: usize = 19;
const CHANNELS: usize = 2;
const PATCH: [usize; 2] = [2, 3];
const WINDOW: usize = 3;
const HEADS: usize = 2;
const WIDTH: usize = 6;
const LABELS: usize = 3;
const EPS: f32 = 0.03125;
const STEM: &str = "swin.embeddings.patch_embeddings.projection";

fn config(qkv_bias: bool) -> Value {
    json!({
        "model_type": "swin", "architectures": ["SwinForImageClassification"], "torch_dtype": "float32",
        "image_size": [H, W], "patch_size": PATCH, "num_channels": CHANNELS, "window_size": WINDOW,
        "embed_dim": WIDTH, "depths": [2, 2], "num_heads": [HEADS, HEADS], "mlp_ratio": 1.5,
        "qkv_bias": qkv_bias, "layer_norm_eps": EPS, "num_labels": LABELS
    })
}

fn stage_key(i: usize) -> String {
    format!("swin.encoder.layers.{i}")
}

fn block_key(i: usize, j: usize) -> String {
    format!("{}.blocks.{j}", stage_key(i))
}

fn fixture(qkv_bias: bool) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0xbec5_9517u32;
    let mut tensor = |key: String, shape: &[usize], center: f32, radius: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (state >> 24) as f32 * (2. * radius / 255.) - radius
            })
            .collect();
        weights.insert(
            key,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    tensor(
        format!("{STEM}.weight"),
        &[WIDTH, CHANNELS, PATCH[0], PATCH[1]],
        0.,
        0.21,
    );
    tensor(format!("{STEM}.bias"), &[WIDTH], 0., 0.19);
    tensor("swin.embeddings.norm.weight".into(), &[WIDTH], 1., 0.32);
    tensor("swin.embeddings.norm.bias".into(), &[WIDTH], 0., 0.22);
    for (i, width) in [WIDTH, 2 * WIDTH].into_iter().enumerate() {
        for j in 0..2 {
            let root = block_key(i, j);
            for name in ["layernorm_before", "layernorm_after"] {
                tensor(format!("{root}.{name}.weight"), &[width], 1., 0.28);
                tensor(format!("{root}.{name}.bias"), &[width], 0., 0.24);
            }
            for (name, n, k, bias) in [
                ("attention.q_proj", width, width, qkv_bias),
                ("attention.k_proj", width, width, qkv_bias),
                ("attention.v_proj", width, width, qkv_bias),
                ("attention.o_proj", width, width, true),
                ("mlp.fc1", 3 * width / 2, width, true),
                ("mlp.fc2", width, 3 * width / 2, true),
            ] {
                tensor(format!("{root}.{name}.weight"), &[n, k], 0., 0.24);
                if bias {
                    tensor(format!("{root}.{name}.bias"), &[n], 0., 0.16);
                }
            }
            tensor(
                format!("{root}.attention.relative_position_bias.relative_position_bias_table"),
                &[(2 * WINDOW - 1).pow(2), HEADS],
                0.,
                1.1,
            );
        }
    }
    let merge = format!("{}.downsample", stage_key(0));
    tensor(format!("{merge}.norm.weight"), &[4 * WIDTH], 1., 0.31);
    tensor(format!("{merge}.norm.bias"), &[4 * WIDTH], 0., 0.23);
    tensor(
        format!("{merge}.reduction.weight"),
        &[2 * WIDTH, 4 * WIDTH],
        0.,
        0.20,
    );
    tensor("swin.layernorm.weight".into(), &[2 * WIDTH], 1., 0.31);
    tensor("swin.layernorm.bias".into(), &[2 * WIDTH], 0., 0.14);
    tensor("classifier.weight".into(), &[LABELS, 2 * WIDTH], 0., 0.25);
    tensor("classifier.bias".into(), &[LABELS], 0., 0.14);
    weights
}

fn source_key(name: &str, legacy: bool) -> String {
    if !legacy {
        return name.to_owned();
    }
    for (modern, old) in [
        ("attention.q_proj", "attention.self.query"),
        ("attention.k_proj", "attention.self.key"),
        ("attention.v_proj", "attention.self.value"),
        ("attention.o_proj", "attention.output.dense"),
        (
            "attention.relative_position_bias.relative_position_bias_table",
            "attention.self.relative_position_bias_table",
        ),
        ("mlp.fc1", "intermediate.dense"),
        ("mlp.fc2", "output.dense"),
    ] {
        if name.contains(modern) {
            return name.replace(modern, old);
        }
    }
    name.to_owned()
}

fn affine(weights: &Weights, stem: &str, x: &[f32]) -> Vec<f32> {
    let bias = weights.get(&format!("{stem}.bias"));
    weights[&format!("{stem}.weight")]
        .values
        .chunks_exact(x.len())
        .enumerate()
        .map(|(i, row)| {
            let dot = row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
            dot + bias.map_or(0., |b| b.values[i])
        })
        .collect()
}

fn stem(weights: &Weights, pixels: &[f32]) -> Vec<Vec<f32>> {
    let [ph, pw] = PATCH;
    let mut result = Vec::new();
    for row in 0..H.div_ceil(ph) {
        for col in 0..W.div_ceil(pw) {
            let mut patch = Vec::new();
            for c in 0..CHANNELS {
                for dy in 0..ph {
                    for dx in 0..pw {
                        let (y, x) = (row * ph + dy, col * pw + dx);
                        patch.push(if y < H && x < W {
                            pixels[(c * H + y) * W + x]
                        } else {
                            0.
                        });
                    }
                }
            }
            result.push(norm(
                weights,
                "swin.embeddings.norm",
                &affine(weights, STEM, &patch),
                1e-5,
            ));
        }
    }
    result
}

fn residual(x: &[f32], y: &[f32]) -> Vec<f32> {
    x.iter().zip(y).map(|(a, b)| a + b).collect()
}

fn block(
    weights: &Weights,
    root: &str,
    x: Vec<Vec<f32>>,
    [h, w]: [usize; 2],
    shift: usize,
) -> Vec<Vec<f32>> {
    let channels = x[0].len();
    let size = WINDOW;
    let ph = h.next_multiple_of(size);
    let pw = w.next_multiple_of(size);
    let pre: Vec<_> = x
        .iter()
        .map(|v| norm(weights, &format!("{root}.layernorm_before"), v, EPS))
        .collect();
    let zeros = vec![0.; channels];
    let table = &weights
        [&format!("{root}.attention.relative_position_bias.relative_position_bias_table")]
        .values;
    let head_dim = channels / HEADS;
    let mut output = Vec::new();
    for row in 0..h {
        for col in 0..w {
            let q = affine(
                weights,
                &format!("{root}.attention.q_proj"),
                &pre[row * w + col],
            );
            let (r, c) = ((row + ph - shift) % ph, (col + pw - shift) % pw);
            let mut mixed = vec![0.; channels];
            // Locate neighbors directly, independently of the graph's partition and reverse.
            let mut neighbors = Vec::new();
            for y in (r / size) * size..(r / size + 1) * size {
                for z in (c / size) * size..(c / size + 1) * size {
                    let (sy, sx) = ((y + shift) % ph, (z + shift) % pw);
                    let token = if sy < h && sx < w {
                        &pre[sy * w + sx]
                    } else {
                        &zeros
                    };
                    let k = affine(weights, &format!("{root}.attention.k_proj"), token);
                    let v = affine(weights, &format!("{root}.attention.v_proj"), token);
                    let dr = r + size - 1 - y;
                    let dc = c + size - 1 - z;
                    let crosses_wrap = (y + shift >= ph) != (r + shift >= ph)
                        || (z + shift >= pw) != (c + shift >= pw);
                    neighbors.push((k, v, dr * (2 * size - 1) + dc, crosses_wrap));
                }
            }
            for head in 0..HEADS {
                let base = head * head_dim;
                let range = base..base + head_dim;
                let scores: Vec<_> = neighbors
                    .iter()
                    .map(|(k, _, bias, wrapped)| {
                        let dot = q[range.clone()]
                            .iter()
                            .zip(&k[range.clone()])
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        dot / (head_dim as f32).sqrt()
                            + (table[*bias * HEADS + head] - if *wrapped { 100. } else { 0. })
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Vec<_> = scores.iter().map(|score| (score - max).exp()).collect();
                let denom = exp.iter().sum::<f32>();
                for ((_, v, _, _), score) in neighbors.iter().zip(exp) {
                    for f in range.clone() {
                        mixed[f] += score / denom * v[f];
                    }
                }
            }
            let attention = affine(weights, &format!("{root}.attention.o_proj"), &mixed);
            let y = residual(&x[row * w + col], &attention);
            let n = norm(weights, &format!("{root}.layernorm_after"), &y, EPS);
            let mut expanded = affine(weights, &format!("{root}.mlp.fc1"), &n);
            expanded.iter_mut().for_each(|v| *v = gelu_exact(*v));
            output.push(residual(
                &y,
                &affine(weights, &format!("{root}.mlp.fc2"), &expanded),
            ));
        }
    }
    output
}

fn reference(weights: &Weights, pixels: &[f32]) -> Vec<f32> {
    let [h, w] = [H.div_ceil(PATCH[0]), W.div_ceil(PATCH[1])];
    let mut x = stem(weights, pixels);
    for (j, shift) in [0, WINDOW / 2].into_iter().enumerate() {
        x = block(weights, &block_key(0, j), x, [h, w], shift);
    }
    let [mh, mw] = [h.div_ceil(2), w.div_ceil(2)];
    let mut merged = Vec::new();
    for row in 0..mh {
        for col in 0..mw {
            let mut patch = Vec::new();
            for (dy, dx) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (y, z) = (2 * row + dy, 2 * col + dx);
                if y < h && z < w {
                    patch.extend_from_slice(&x[y * w + z]);
                } else {
                    patch.extend([0.; WIDTH]);
                }
            }
            let stem = format!("{}.downsample", stage_key(0));
            let n = norm(weights, &format!("{stem}.norm"), &patch, 1e-5);
            merged.push(affine(weights, &format!("{stem}.reduction"), &n));
        }
    }
    // The short axis is exactly one window in stage 1; both blocks are unshifted.
    for j in 0..2 {
        merged = block(weights, &block_key(1, j), merged, [mh, mw], 0);
    }
    let mut pooled = vec![0.; 2 * WIDTH];
    for token in &merged {
        for (sum, v) in pooled
            .iter_mut()
            .zip(norm(weights, "swin.layernorm", token, EPS))
        {
            *sum += v / merged.len() as f32;
        }
    }
    affine(weights, "classifier", &pooled)
}

#[test]
fn swin_native_matches_scalar_shifted_windows_and_preserves_original_ranges() {
    for (legacy, qkv_bias) in [(false, false), (true, true)] {
        let weights = fixture(qkv_bias);
        let root = tempfile::tempdir().unwrap();
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config(qkv_bias),
            |name| Some(source_key(name, legacy)),
            &[],
        );
        let file = std::fs::read(root.path().join("model.safetensors")).unwrap();
        let data_start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..data_start]).unwrap();
        let model = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(model.pixel_dimensions, Some((W, H)));
        assert_eq!(model.num_labels, LABELS);
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(
            model
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        for (name, tensor) in &weights {
            let original = source_key(name, legacy);
            let initializer = model.weights.named_initializer(&original).unwrap();
            let binding = initializer.weight();
            assert_eq!(binding.dims(), tensor.shape);
            assert_eq!(binding.dtype(), DataType::Float32);
            let offsets = &header[original.as_str()]["data_offsets"];
            let start = offsets[0].as_u64().unwrap() as usize + data_start;
            let end = offsets[1].as_u64().unwrap() as usize + data_start;
            let (_, offset, length) = model.weights.external_mmap_provenance(binding).unwrap();
            assert_eq!((offset, length), (start, end - start), "{original}");
            assert_eq!(
                model.weights.bytes(binding).unwrap(),
                &file[start..end],
                "{original}"
            );
        }
        let pixels: Vec<_> = (0..CHANNELS * H * W)
            .map(|i| ((i * 43 + 17) % 103) as f32 * 0.017 - 0.82)
            .collect();
        let input = Tensor::from_f32(&[1, CHANNELS, H, W], &pixels).unwrap();
        let expected = reference(&weights, &pixels);
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            let output = session.run(&[("pixel_values", &input)]).unwrap();
            assert_eq!(output[0].shape, [1, LABELS]);
            for (i, (&a, &b)) in output[0].to_vec_f32().iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "{opt}, legacy={legacy}, logits[{i}]: Native={a} scalar={b}"
                );
            }
        }
    }
}

#[test]
fn swin_rejects_unsupported_source_semantics_before_mapping_weights() {
    let root = tempfile::tempdir().unwrap();
    for (field, value, reason) in [
        (
            "window_size",
            json!(4),
            "stage 1 patch grid [3, 4] is smaller than window_size=4",
        ),
        (
            "use_absolute_embeddings",
            json!(true),
            "use_absolute_embeddings=false",
        ),
        (
            "torch_dtype",
            json!("float16"),
            "original float32 storage and computation",
        ),
    ] {
        let mut cfg = config(true);
        cfg[field] = value;
        std::fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let error = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("unsupported source semantics must fail before mapping weights");
        assert!(format!("{error:#}").contains(reason), "{error:#}");
    }
}
