use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const IMAGE: usize = 80;
const WIDTHS: [usize; 3] = [8, 10, 12];
const HEADS: [usize; 3] = [2, 3, 2];
const KEYS: [usize; 3] = [2, 1, 3];
const RATIOS: [usize; 3] = [1, 2, 2];
const MLPS: [usize; 3] = [1, 0, 2];

fn config(teacher: bool) -> Value {
    let architecture = if teacher {
        "LevitForImageClassificationWithTeacher"
    } else {
        "LevitModel"
    };
    json!({
        "model_type": "levit", "architectures": [architecture], "dtype": "float32",
        "image_size": IMAGE, "num_channels": 1, "hidden_sizes": WIDTHS, "depths": [1, 1, 1],
        "num_attention_heads": HEADS, "key_dim": KEYS, "attention_ratio": RATIOS, "mlp_ratio": MLPS,
        "down_ops": [["Subsample", 2, 4, 4, 2, 2], ["Subsample", 2, 5, 4, 2, 2], [""]],
        "drop_path_rate": 0.3, "num_labels": 3
    })
}

#[derive(Default)]
struct Fixture {
    w: Weights,
    state: u32,
}

impl Fixture {
    fn add(&mut self, name: String, shape: &[usize], center: f32, radius: f32) {
        let values = (0..shape.iter().product())
            .map(|_| {
                self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (2. * (self.state >> 16) as f32 / 65535. - 1.) * radius
            })
            .collect();
        self.w.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }

    fn bn(&mut self, root: &str, width: usize) {
        for (role, center, radius) in [
            ("weight", 1., 0.2),
            ("bias", 0.03, 0.1),
            ("running_mean", 0., 0.05),
            ("running_var", 0.9, 0.15),
        ] {
            self.add(
                format!("{root}.batch_norm.{role}"),
                &[width],
                center,
                radius,
            );
        }
    }

    fn projection(&mut self, root: &str, input: usize, output: usize) {
        self.add(
            format!("{root}.linear.weight"),
            &[output, input],
            0.,
            1. / (input as f32).sqrt(),
        );
        self.bn(root, output);
    }

    fn mlp(&mut self, root: &str, input: usize, ratio: usize) {
        self.projection(&format!("{root}.linear_up"), input, input * ratio);
        self.projection(&format!("{root}.linear_down"), input * ratio, input);
    }

    fn attention(&mut self, a: &Attention) {
        let Attention {
            root,
            input,
            output,
            heads,
            key,
            value,
            side,
            stride,
        } = a;
        if *stride == 1 {
            self.projection(
                &format!("{root}.queries_keys_values"),
                *input,
                heads * (2 * key + value),
            );
        } else {
            self.projection(&format!("{root}.queries"), *input, heads * key);
            self.projection(
                &format!("{root}.keys_values"),
                *input,
                heads * (key + value),
            );
        }
        self.projection(&format!("{root}.projection"), heads * value, *output);
        self.add(
            format!("{root}.attention_biases"),
            &[*heads, side * side],
            0.,
            1.4,
        );
    }
}

struct Attention {
    root: String,
    input: usize,
    output: usize,
    heads: usize,
    key: usize,
    value: usize,
    side: usize,
    stride: usize,
}

struct Stage {
    main: Attention,
    mlp: Option<String>,
    transition: Option<(Attention, String)>,
}

fn fixture(teacher: bool) -> (Weights, Vec<Stage>) {
    let mut f = Fixture::default();
    for (i, (inp, out)) in [(1, 1), (1, 2), (2, 4), (4, 8)].into_iter().enumerate() {
        let root = format!("patch_embeddings.embedding_layer_{}", i + 1);
        f.add(
            format!("{root}.convolution.weight"),
            &[out, inp, 3, 3],
            0.25 / inp as f32,
            0.18 / inp as f32,
        );
        f.bn(&root, out);
    }
    let mut stages = Vec::new();
    for (i, side) in [5, 3, 2].into_iter().enumerate() {
        let root = format!("encoder.stages.{i}.layers");
        let width = WIDTHS[i];
        let main = Attention {
            root: format!("{root}.0.module"),
            input: width,
            output: width,
            heads: HEADS[i],
            key: KEYS[i],
            value: KEYS[i] * RATIOS[i],
            side,
            stride: 1,
        };
        f.attention(&main);
        let mlp = (MLPS[i] != 0).then(|| {
            let path = format!("{root}.1.module");
            f.mlp(&path, width, MLPS[i]);
            path
        });
        let transition = WIDTHS.get(i + 1).map(|&next| {
            let layer = if mlp.is_some() { 2 } else { 1 };
            let attention = Attention {
                root: format!("{root}.{layer}"),
                input: width,
                output: next,
                heads: width / 2,
                key: 2,
                value: 8,
                side,
                stride: 2,
            };
            f.attention(&attention);
            let mlp = format!("{root}.{}.module", layer + 1);
            f.mlp(&mlp, next, 2);
            (attention, mlp)
        });
        stages.push(Stage {
            main,
            mlp,
            transition,
        });
    }
    if teacher {
        for head in ["classifier", "classifier_distill"] {
            f.add(format!("{head}.linear.weight"), &[3, 12], 0., 0.2);
            f.add(format!("{head}.linear.bias"), &[3], 0., 0.1);
            f.bn(head, 12);
        }
    }
    (f.w, stages)
}

fn hard_swish(v: f32) -> f32 {
    if v < -3. {
        0.
    } else if v > 3. {
        v
    } else {
        v * (v + 3.) / 6.
    }
}

fn norm(w: &Weights, root: &str, c: usize, x: f32) -> f32 {
    let get = |role| w[&format!("{root}.batch_norm.{role}")].values[c];
    (x - get("running_mean")) / (get("running_var") + 1e-5).sqrt() * get("weight") + get("bias")
}

fn stem(w: &Weights, mut state: Vec<f32>) -> Vec<Vec<f32>> {
    let (mut side, mut channels) = (IMAGE, 1);
    for (stage, output) in [1, 2, 4, 8].into_iter().enumerate() {
        let root = format!("patch_embeddings.embedding_layer_{}", stage + 1);
        let kernel = &w[&format!("{root}.convolution.weight")].values;
        let next_side = side.div_ceil(2);
        let mut next = Vec::new();
        for c in 0..output {
            for y in 0..next_side {
                for x in 0..next_side {
                    let mut v = 0.;
                    for j in 0..channels {
                        for dy in 0..3 {
                            for dx in 0..3 {
                                let sy = 2 * y + dy;
                                let sx = 2 * x + dx;
                                if (1..=side).contains(&sy) && (1..=side).contains(&sx) {
                                    v += state[(j * side + sy - 1) * side + sx - 1]
                                        * kernel[((c * channels + j) * 3 + dy) * 3 + dx];
                                }
                            }
                        }
                    }
                    let v = norm(w, &root, c, v);
                    next.push(if stage == 3 { v } else { hard_swish(v) });
                }
            }
        }
        (state, side, channels) = (next, next_side, output);
    }
    let tokens = side * side;
    (0..tokens)
        .map(|token| (0..channels).map(|c| state[c * tokens + token]).collect())
        .collect()
}

fn project(w: &Weights, root: &str, input: &[f32]) -> Vec<f32> {
    w[&format!("{root}.linear.weight")]
        .values
        .chunks_exact(input.len())
        .enumerate()
        .map(|(i, weight)| {
            norm(
                w,
                root,
                i,
                input.iter().zip(weight).map(|(a, b)| a * b).sum(),
            )
        })
        .collect()
}

fn residual(x: &[f32], y: Vec<f32>) -> Vec<f32> {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a + b).collect()
}

fn mlp(w: &Weights, root: &str, rows: &mut [Vec<f32>]) {
    for row in rows {
        let mut up = project(w, &format!("{root}.linear_up"), row);
        up.iter_mut().for_each(|v| *v = hard_swish(*v));
        *row = residual(row, project(w, &format!("{root}.linear_down"), &up));
    }
}

fn attention(w: &Weights, a: &Attention, rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let n = a.side * a.side;
    let joint = a.stride == 1;
    let mut distances = std::collections::BTreeMap::new();
    let kv_root = if joint {
        "queries_keys_values"
    } else {
        "keys_values"
    };
    let kv: Vec<_> = rows
        .iter()
        .map(|row| project(w, &format!("{}.{kv_root}", a.root), row))
        .collect();
    let bias = &w[&format!("{}.attention_biases", a.root)].values;
    let mut output = Vec::new();
    for y in (0..a.side).step_by(a.stride) {
        for x in (0..a.side).step_by(a.stride) {
            let pos = y * a.side + x;
            let q = if joint {
                kv[pos].clone()
            } else {
                project(w, &format!("{}.queries", a.root), &rows[pos])
            };
            let mut context = Vec::new();
            for h in 0..a.heads {
                let kv_width = a.key + a.value + if joint { a.key } else { 0 };
                let k_start = h * kv_width + if joint { a.key } else { 0 };
                let q_start = h * if joint { kv_width } else { a.key };
                let mut score = Vec::new();
                for (i, k) in kv.iter().enumerate() {
                    let delta = (y.abs_diff(i / a.side), x.abs_diff(i % a.side));
                    let next = distances.len();
                    let index = *distances.entry(delta).or_insert(next);
                    let dot: f32 = q[q_start..q_start + a.key]
                        .iter()
                        .zip(&k[k_start..k_start + a.key])
                        .map(|(x, y)| x * y)
                        .sum();
                    score.push(dot / (a.key as f32).sqrt() + bias[h * n + index]);
                }
                let max = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Vec<_> = score.iter().map(|s| (s - max).exp()).collect();
                let total: f32 = exp.iter().sum();
                for v in 0..a.value {
                    context.push(hard_swish(
                        kv.iter()
                            .zip(&exp)
                            .map(|(k, s)| s / total * k[k_start + a.key + v])
                            .sum(),
                    ));
                }
            }
            let row = project(w, &format!("{}.projection", a.root), &context);
            output.push(if joint {
                residual(&rows[pos], row)
            } else {
                row
            });
        }
    }
    output
}

fn reference(w: &Weights, stages: &[Stage], pixels: Vec<f32>) -> Vec<f32> {
    let mut rows = stem(w, pixels);
    for stage in stages {
        rows = attention(w, &stage.main, &rows);
        if let Some(root) = &stage.mlp {
            mlp(w, root, &mut rows);
        }
        if let Some((down, root)) = &stage.transition {
            rows = attention(w, down, &rows);
            mlp(w, root, &mut rows);
        }
    }
    rows.into_iter().flatten().collect()
}

fn append_legacy_grid(path: &Path, key: &str) {
    let file = fs::read(path).unwrap();
    let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&file[8..start]).unwrap();
    let mut body = file[start..].to_vec();
    let begin = body.len();
    for qy in [0usize, 2, 4] {
        for qx in [0usize, 2, 4] {
            for ky in 0..5 {
                for kx in 0..5 {
                    let index = (qy.abs_diff(ky) * 5 + qx.abs_diff(kx)) as i64;
                    body.extend(index.to_le_bytes());
                }
            }
        }
    }
    header[key] = json!({"dtype":"I64","shape":[9,25],"data_offsets":[begin,body.len()]});
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(body);
    fs::write(path, file).unwrap();
}

#[test]
fn levit_features_preserve_bias_and_two_spatial_subsamples_against_scalar_oracle() {
    for teacher in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let (w, stages) = fixture(teacher);
        let source_key = |key: &str| {
            if teacher && !key.starts_with("classifier") {
                format!("levit.{key}")
            } else {
                key.to_owned()
            }
        };
        write_mapped_checkpoint(
            root.path(),
            &w,
            &config(teacher),
            |key| Some(source_key(key)),
            &[],
        );
        let legacy = source_key("encoder.stages.0.layers.2.attention_bias_idxs");
        let file = root.path().join("model.safetensors");
        if teacher {
            append_legacy_grid(&file, &legacy);
        }
        let imported = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(imported.pixel_dimensions, Some((IMAGE, IMAGE)));
        assert_eq!(
            imported.layout,
            ImageFeatureLayout::Tokens {
                sequence_length: 4,
                hidden_size: 12,
            }
        );
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        let source = fs::read(file).unwrap();
        let start = 8 + u64::from_le_bytes(source[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&source[8..start]).unwrap();
        for key in w.keys() {
            let source_key = source_key(key);
            let bound = imported.weights.named_initializer(&source_key);
            if key.starts_with("classifier") {
                assert!(bound.is_none(), "unused head {source_key}");
                continue;
            }
            let bound = bound.unwrap_or_else(|| panic!("missing {source_key}"));
            assert_eq!(bound.weight().dtype(), DataType::Float32);
            let offsets = &header[source_key.as_str()]["data_offsets"];
            let begin = start + offsets[0].as_u64().unwrap() as usize;
            let end = start + offsets[1].as_u64().unwrap() as usize;
            let (_, offset, len) = imported
                .weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            assert_eq!((offset, len), (begin, end - begin), "{source_key}");
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                &source[begin..end]
            );
        }
        if teacher {
            let bound = imported.weights.named_initializer(&legacy).unwrap();
            assert_eq!(bound.weight().dtype(), DataType::Int64);
            let (_, offset, len) = imported
                .weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            let begin = header[legacy.as_str()]["data_offsets"][0].as_u64().unwrap() as usize;
            assert_eq!((offset, len), (start + begin, 9 * 25 * 8));
        }

        let pixels: Vec<_> = (0..IMAGE * IMAGE)
            .map(|i| {
                0.2 + ((i / IMAGE) * 5 + (i % IMAGE) * 3) as f32 / 600.
                    + (i * 13 % 97) as f32 / 900.
            })
            .collect();
        let expected = reference(&w, &stages, pixels.clone());
        assert!(
            expected[..12]
                .iter()
                .zip(&expected[12..24])
                .any(|(a, b)| (a - b).abs() > 1e-4)
        );
        let input = Tensor::from_f32(&[1, 1, IMAGE, IMAGE], &pixels).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph(imported.graph, imported.weights)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let output = session.run(&[("pixel_values", &input)]).unwrap();
        let [output] = output.as_slice() else {
            panic!("expected only final LeViT tokens")
        };
        assert_eq!(output.shape, [1, 4, 12]);
        for (i, (actual, expected)) in output.to_vec_f32().into_iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 6e-5,
                "token value {i}: native={actual}, scalar={expected}"
            );
        }
    }
}

#[test]
fn levit_rejects_mismatched_stem_grid_and_noncanonical_downsample_config() {
    let root = tempfile::tempdir().unwrap();
    let (w, _) = fixture(false);
    let mut cfg = config(false);
    cfg["image_size"] = json!(IMAGE + 1);
    write_mapped_checkpoint(root.path(), &w, &cfg, |key| Some(key.to_owned()), &[]);
    let options = ImportOptions::default();
    let error = import_image_feature_checkpoint(root.path(), Arc::new(Admission), options)
        .err()
        .expect("ceil stem and floor encoder grids disagree");
    assert!(format!("{error:#}").contains("ceil grid"));

    cfg["image_size"] = json!(IMAGE);
    cfg["down_ops"][0][5] = json!(3);
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let error = import_image_feature_checkpoint(root.path(), Arc::new(Admission), options)
        .err()
        .expect("noncanonical down_ops must not be ignored");
    assert!(format!("{error:#}").contains("down_ops"));

    let error = import_image_classification_checkpoint(root.path(), Arc::new(Admission), options)
        .err()
        .expect("feature-only family must not emit classifier logits");
    assert!(format!("{error:#}").contains("image feature importer"));
}
