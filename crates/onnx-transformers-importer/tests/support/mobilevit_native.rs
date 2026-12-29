use super::{Admission, SourceTensor, Weights, linear, norm, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_image_classification_checkpoint, import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, sync::Arc};

const IMAGE: [usize; 2] = [64, 128];
const HEADS: usize = 2;
const PATCH: usize = 2;
const EPSILON: f32 = 0.0007;

struct Fixture {
    weights: Weights,
    state: u32,
}

impl Fixture {
    fn put(&mut self, name: String, shape: &[usize], center: f32, radius: f32) {
        let values = (0..shape.iter().product())
            .map(|_| {
                self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
                center + ((self.state >> 24) as f32 / 127.5 - 1.) * radius
            })
            .collect();
        self.weights.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }

    fn convolution(&mut self, name: &str, shape: [usize; 4], normalized: bool) {
        self.put(format!("{name}.convolution.weight"), &shape, 0.04, 0.35);
        if normalized {
            for (key, center, radius) in [
                ("weight", 1.15, 0.2),
                ("bias", 0.1, 0.35),
                ("running_mean", 0., 0.1),
                ("running_var", 0.75, 0.2),
            ] {
                self.put(
                    format!("{name}.normalization.{key}"),
                    &[shape[0]],
                    center,
                    radius,
                );
            }
        }
    }

    fn bottleneck(&mut self, name: &str, input: usize, expanded: usize) {
        self.convolution(&format!("{name}.expand_1x1"), [expanded, input, 1, 1], true);
        self.convolution(&format!("{name}.conv_3x3"), [expanded, 1, 3, 3], true);
        self.convolution(&format!("{name}.reduce_1x1"), [4, expanded, 1, 1], true);
    }

    fn affine(&mut self, name: &str, output: usize, input: usize, bias: bool) {
        self.put(format!("{name}.weight"), &[output, input], 0.03, 0.55);
        if bias {
            self.put(format!("{name}.bias"), &[output], 0., 0.20);
        }
    }

    fn norm(&mut self, name: &str, width: usize) {
        self.put(format!("{name}.weight"), &[width], 1., 0.4);
        self.put(format!("{name}.bias"), &[width], 0., 0.25);
    }
}

fn config(qkv_bias: bool) -> Value {
    json!({
        "model_type": "mobilevit",
        "architectures": ["MobileViTForImageClassification"],
        "image_size": IMAGE,
        "patch_size": PATCH,
        "num_channels": 2,
        "neck_hidden_sizes": [3, 4, 4, 4, 4, 4, 5],
        "hidden_sizes": [4, 6, 4],
        "num_attention_heads": HEADS,
        "expand_ratio": 2.5,
        "mlp_ratio": 1.5,
        "layer_norm_eps": EPSILON,
        "qkv_bias": qkv_bias,
        "num_labels": 3,
        "torch_dtype": "float32"
    })
}

fn fixture(qkv_bias: bool) -> Weights {
    let mut f = Fixture {
        weights: Weights::new(),
        state: 0x7d12_ae95,
    };
    f.convolution("mobilevit.conv_stem", [3, 2, 3, 3], true);
    f.bottleneck("mobilevit.encoder.layer.0.layer.0", 3, 8);
    for i in 0..3 {
        f.bottleneck(&format!("mobilevit.encoder.layer.1.layer.{i}"), 4, 16);
    }
    for (stage, depth, width, intermediate) in [(2, 2, 4, 6), (3, 4, 6, 9), (4, 3, 4, 6)] {
        let name = format!("mobilevit.encoder.layer.{stage}");
        f.bottleneck(&format!("{name}.downsampling_layer"), 4, 16);
        f.convolution(&format!("{name}.conv_kxk"), [4, 4, 3, 3], true);
        f.convolution(&format!("{name}.conv_1x1"), [width, 4, 1, 1], false);
        for i in 0..depth {
            let block = format!("{name}.transformer.layer.{i}");
            for p in ["query", "key", "value"] {
                f.affine(
                    &format!("{block}.attention.attention.{p}"),
                    width,
                    width,
                    qkv_bias,
                );
            }
            f.affine(
                &format!("{block}.attention.output.dense"),
                width,
                width,
                true,
            );
            f.affine(
                &format!("{block}.intermediate.dense"),
                intermediate,
                width,
                true,
            );
            f.affine(&format!("{block}.output.dense"), width, intermediate, true);
            f.norm(&format!("{block}.layernorm_before"), width);
            f.norm(&format!("{block}.layernorm_after"), width);
        }
        f.norm(&format!("{name}.layernorm"), width);
        f.convolution(&format!("{name}.conv_projection"), [4, width, 1, 1], true);
        f.convolution(&format!("{name}.fusion"), [4, 8, 3, 3], true);
    }
    f.convolution("mobilevit.conv_1x1_exp", [5, 4, 1, 1], true);
    f.affine("classifier", 3, 5, true);
    f.weights
}

struct Map {
    channels: usize,
    height: usize,
    width: usize,
    data: Vec<f32>,
}

impl Map {
    fn index(&self, c: usize, y: usize, x: usize) -> usize {
        (c * self.height + y) * self.width + x
    }
}

fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

fn convolution(
    w: &Weights,
    name: &str,
    x: &Map,
    stride: usize,
    groups: usize,
    activate: bool,
) -> Map {
    let kernel = &w[&format!("{name}.convolution.weight")];
    let [channels, per_group, k, _] = *kernel.shape.as_slice() else {
        unreachable!()
    };
    assert_eq!(x.channels, groups * per_group);
    let height = x.height.div_ceil(stride);
    let width = x.width.div_ceil(stride);
    let stat = |suffix| w.get(&format!("{name}.normalization.{suffix}"));
    let mut data = Vec::new();
    for c in 0..channels {
        let c0 = c / (channels / groups) * per_group;
        for y in 0..height {
            for col in 0..width {
                let mut out = 0.;
                for d in 0..per_group {
                    for ky in 0..k {
                        for kx in 0..k {
                            let sy = (y * stride + ky).checked_sub(k / 2);
                            let sx = (col * stride + kx).checked_sub(k / 2);
                            if let Some((sy, sx)) =
                                sy.zip(sx).filter(|&(sy, sx)| sy < x.height && sx < x.width)
                            {
                                out += x.data[x.index(c0 + d, sy, sx)]
                                    * kernel.values[((c * per_group + d) * k + ky) * k + kx];
                            }
                        }
                    }
                }
                if let Some(mean) = stat("running_mean") {
                    let variance = stat("running_var").unwrap().values[c];
                    let gain = stat("weight").unwrap().values[c];
                    let bias = stat("bias").unwrap().values[c];
                    out = (out - mean.values[c]) / (variance + 1e-5).sqrt() * gain + bias;
                }
                data.push(if activate { silu(out) } else { out });
            }
        }
    }
    Map {
        channels,
        height,
        width,
        data,
    }
}

fn bottleneck(w: &Weights, name: &str, x: Map, stride: usize) -> Map {
    let a = convolution(w, &format!("{name}.expand_1x1"), &x, 1, 1, true);
    let b = convolution(w, &format!("{name}.conv_3x3"), &a, stride, a.channels, true);
    let mut out = convolution(w, &format!("{name}.reduce_1x1"), &b, 1, 1, false);
    if stride == 1 && x.channels == out.channels {
        for (y, skip) in out.data.iter_mut().zip(x.data) {
            *y += skip;
        }
    }
    out
}

fn project(w: &Weights, name: &str, x: &[f32]) -> Vec<f32> {
    if w.contains_key(&format!("{name}.bias")) {
        linear(w, name, x)
    } else {
        w[&format!("{name}.weight")]
            .values
            .chunks_exact(x.len())
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }
}

fn transformer(w: &Weights, name: &str, tokens: &mut [Vec<f32>]) {
    let pre = format!("{name}.layernorm_before");
    let qkv = format!("{name}.attention.attention");
    let normalized: Vec<_> = tokens.iter().map(|x| norm(w, &pre, x, EPSILON)).collect();
    let [queries, keys, values] = ["query", "key", "value"].map(|p| {
        let p = format!("{qkv}.{p}");
        normalized
            .iter()
            .map(|x| project(w, &p, x))
            .collect::<Vec<_>>()
    });
    let head_width = queries[0].len() / HEADS;
    for (x, query) in tokens.iter_mut().zip(queries) {
        let mut context = Vec::new();
        for h in 0..HEADS {
            let head = h * head_width..(h + 1) * head_width;
            let scores: Vec<_> = keys
                .iter()
                .map(|key| {
                    query[head.clone()]
                        .iter()
                        .zip(&key[head.clone()])
                        .map(|(q, k)| q * k)
                        .sum::<f32>()
                        / (head_width as f32).sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let prob: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
            let total = prob.iter().sum::<f32>();
            for d in head {
                context.push(
                    prob.iter()
                        .zip(&values)
                        .map(|(p, v)| p / total * v[d])
                        .sum(),
                );
            }
        }
        for (a, b) in x.iter_mut().zip(linear(
            w,
            &format!("{name}.attention.output.dense"),
            &context,
        )) {
            *a += b;
        }
        let normalized = norm(w, &format!("{name}.layernorm_after"), x, EPSILON);
        let mlp = linear(w, &format!("{name}.intermediate.dense"), &normalized)
            .into_iter()
            .map(silu)
            .collect::<Vec<_>>();
        for (a, b) in x
            .iter_mut()
            .zip(linear(w, &format!("{name}.output.dense"), &mlp))
        {
            *a += b;
        }
    }
}

fn patch_stage(w: &Weights, name: &str, depth: usize, x: Map) -> Map {
    let mut residual = bottleneck(w, &format!("{name}.downsampling_layer"), x, 2);
    let local = convolution(w, &format!("{name}.conv_kxk"), &residual, 1, 1, true);
    let mut features = convolution(w, &format!("{name}.conv_1x1"), &local, 1, 1, false);
    let norm_name = format!("{name}.layernorm");
    // Enumerate the same offset across all spatial patches without using reshapes.
    for dy in 0..PATCH {
        for dx in 0..PATCH {
            let coords: Vec<_> = (dy..features.height)
                .step_by(PATCH)
                .flat_map(|y| (dx..features.width).step_by(PATCH).map(move |x| (y, x)))
                .collect();
            let mut rows: Vec<_> = coords
                .iter()
                .map(|&(y, x)| {
                    (0..features.channels)
                        .map(|c| features.data[features.index(c, y, x)])
                        .collect()
                })
                .collect();
            for i in 0..depth {
                transformer(w, &format!("{name}.transformer.layer.{i}"), &mut rows);
            }
            for ((y, x), row) in coords.into_iter().zip(rows) {
                for (c, a) in norm(w, &norm_name, &row, EPSILON).into_iter().enumerate() {
                    let index = features.index(c, y, x);
                    features.data[index] = a;
                }
            }
        }
    }
    let projected = convolution(w, &format!("{name}.conv_projection"), &features, 1, 1, true);
    residual.channels += projected.channels;
    residual.data.extend(projected.data);
    convolution(w, &format!("{name}.fusion"), &residual, 1, 1, true)
}

fn reference(w: &Weights, pixels: Vec<f32>) -> Vec<f32> {
    let [height, width] = IMAGE;
    let input = Map {
        channels: 2,
        height,
        width,
        data: pixels,
    };
    let x = convolution(w, "mobilevit.conv_stem", &input, 2, 1, true);
    let mut x = bottleneck(w, "mobilevit.encoder.layer.0.layer.0", x, 1);
    for (i, stride) in [2, 1, 1].into_iter().enumerate() {
        x = bottleneck(
            w,
            &format!("mobilevit.encoder.layer.1.layer.{i}"),
            x,
            stride,
        );
    }
    for (stage, depth) in [(2, 2), (3, 4), (4, 3)] {
        x = patch_stage(w, &format!("mobilevit.encoder.layer.{stage}"), depth, x);
    }
    let x = convolution(w, "mobilevit.conv_1x1_exp", &x, 1, 1, true);
    let area = x.height * x.width;
    let pool: Vec<_> = x
        .data
        .chunks_exact(area)
        .map(|v| v.iter().sum::<f32>() / area as f32)
        .collect();
    linear(w, "classifier", &pool)
}

#[test]
fn mobilevit_logits_match_scalar_interleaved_patch_attention_and_fusion() {
    for qkv_bias in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let weights = fixture(qkv_bias);
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config(qkv_bias),
            |n| Some(n.into()),
            &[],
        );
        let checkpoint = fs::read(root.path().join("model.safetensors")).unwrap();
        let data_start = 8 + u64::from_le_bytes(checkpoint[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&checkpoint[8..data_start]).unwrap();
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.pixel_dimensions, Some((IMAGE[1], IMAGE[0])));
        assert_eq!(imported.num_labels, 3);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        let nodes = imported.graph.nodes();
        assert!(nodes.values().all(|n| n.is_default_domain()));
        assert_eq!(
            nodes.values().filter(|n| n.op_type == "Attention").count(),
            9
        );
        assert_eq!(nodes.values().filter(|n| n.op_type == "Concat").count(), 3);
        for (name, tensor) in &weights {
            let bound = imported.weights.named_initializer(name).unwrap();
            let weight = bound.weight();
            assert_eq!(weight.dims(), tensor.shape);
            assert_eq!(weight.dtype(), DataType::Float32);
            let offsets = &header[name.as_str()]["data_offsets"];
            let start = data_start + offsets[0].as_u64().unwrap() as usize;
            let end = data_start + offsets[1].as_u64().unwrap() as usize;
            let (_, offset, len) = imported.weights.external_mmap_provenance(weight).unwrap();
            assert_eq!((offset, len), (start, end - start), "{name}");
            assert_eq!(
                imported.weights.bytes(weight).unwrap(),
                &checkpoint[start..end],
                "{name}"
            );
        }
        let [h, w] = IMAGE;
        let pixels: Vec<_> = (0..2 * h * w)
            .map(|i| ((i * 13 + i / 11) % 97) as f32 / 43. - 1.2)
            .collect();
        let input = Tensor::from_f32(&[1, 2, h, w], &pixels).unwrap();
        let expected = reference(&weights, pixels);
        let mut session = InferenceSession::builder()
            .model_graph(imported.graph, imported.weights)
            .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let out = session.run(&[("pixel_values", &input)]).unwrap();
        assert_eq!(out[0].shape, [1, 3]);
        for (actual, expected) in out[0].to_vec_f32().into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 5e-5,
                "{actual} != {expected} for qkv_bias={qkv_bias}"
            );
        }
    }
}

#[test]
fn mobilevit_rejects_resize_requiring_profiles_and_missing_fusion_weights() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true);
    cfg["image_size"] = json!([64, 96]);
    fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let err = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .err()
    .expect("patch resizing profile must be rejected before mapping weights");
    assert!(
        format!("{err:#}").contains("bilinear patch resizing"),
        "{err:#}"
    );
    let err =
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("classifier is not a feature route");
    assert!(format!("{err:#}").contains("logits route only"), "{err:#}");

    let missing = "mobilevit.encoder.layer.3.fusion.convolution.weight";
    write_mapped_checkpoint(
        root.path(),
        &fixture(true),
        &config(true),
        |name| (name != missing).then(|| name.to_owned()),
        &[],
    );
    let err = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .err()
    .expect("fusion parameters are mandatory");
    assert!(format!("{err:#}").contains(missing), "{err:#}");
}
