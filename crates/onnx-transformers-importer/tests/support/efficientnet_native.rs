use super::{Admission, SourceTensor, Weights, linear};
use nxrt_ir::{Attribute, DataType};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_image_classification_checkpoint, import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

const EMBED: &str = "efficientnet.embeddings";
const ENCODER: &str = "efficientnet.encoder";
const TAIL: usize = 26;
const LABELS: usize = 3;
const EPS: f32 = 0.003;
const COUNTER: &str = "efficientnet.embeddings.batchnorm.num_batches_tracked";

#[derive(Clone, Copy)]
struct Block {
    input: usize,
    output: usize,
    expanded: usize,
    kernel: usize,
    stride: usize,
    pads: [usize; 2],
    skip: bool,
}

// Independently specified after scaling. The first block omits its skip even
// though its spatial and channel shapes happen to match.
const BLOCKS: [Block; 4] = [
    Block {
        input: 1,
        output: 1,
        expanded: 1,
        kernel: 3,
        stride: 1,
        pads: [1, 1],
        skip: false,
    },
    Block {
        input: 1,
        output: 1,
        expanded: 1,
        kernel: 3,
        stride: 1,
        pads: [1, 1],
        skip: true,
    },
    Block {
        input: 1,
        output: 2,
        expanded: 2,
        kernel: 3,
        stride: 2,
        pads: [1, 1],
        skip: false,
    },
    Block {
        input: 2,
        output: 3,
        expanded: 4,
        kernel: 5,
        stride: 2,
        pads: [1, 2],
        skip: false,
    },
];

fn config(pool: &str) -> Value {
    json!({
        "model_type": "efficientnet", "architectures": ["EfficientNetForImageClassification"],
        "num_channels": 3, "image_size": [15, 22], "width_coefficient": 0.02,
        "depth_coefficient": 1.0, "depth_divisor": 1, "hidden_dim": TAIL,
        "in_channels": [32, 32, 100], "out_channels": [32, 100, 150],
        "kernel_sizes": [3, 3, 5], "strides": [1, 2, 2], "expand_ratios": [1, 2, 2],
        "num_block_repeats": [2, 1, 1], "depthwise_padding": [2],
        "squeeze_expansion_ratio": 0.5, "pooling_type": pool,
        "batch_norm_eps": EPS, "torch_dtype": "float32", "num_labels": LABELS
    })
}

struct Fixture {
    state: u32,
    weights: Weights,
}

impl Fixture {
    fn put(&mut self, name: String, shape: &[usize], center: f32, radius: f32) {
        let values = (0..shape.iter().product())
            .map(|_| {
                self.state = self.state.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (self.state >> 24) as f32 * (2. * radius / 255.) - radius
            })
            .collect();
        assert!(
            self.weights
                .insert(
                    name,
                    SourceTensor {
                        shape: shape.to_vec(),
                        values
                    }
                )
                .is_none()
        );
    }

    fn normalized(&mut self, conv: &str, norm: &str, shape: [usize; 4]) {
        self.put(format!("{conv}.weight"), &shape, 0.17, 0.23);
        for (role, center, radius) in [
            ("weight", 1.13, 0.23),
            ("bias", 0.27, 0.22),
            ("running_mean", 0.05, 0.17),
            ("running_var", 0.7, 0.25),
        ] {
            self.put(format!("{norm}.{role}"), &[shape[0]], center, radius);
        }
    }
}

fn fixture() -> Weights {
    let mut f = Fixture {
        state: 0x7842_d21b,
        weights: Weights::new(),
    };
    f.normalized(
        &format!("{EMBED}.convolution"),
        &format!("{EMBED}.batchnorm"),
        [1, 3, 3, 3],
    );
    for (i, b) in BLOCKS.iter().enumerate() {
        let path = format!("{ENCODER}.blocks.{i}");
        if b.expanded != b.input {
            f.normalized(
                &format!("{path}.expansion.expand_conv"),
                &format!("{path}.expansion.expand_bn"),
                [b.expanded, b.input, 1, 1],
            );
        }
        f.normalized(
            &format!("{path}.depthwise_conv.depthwise_conv"),
            &format!("{path}.depthwise_conv.depthwise_norm"),
            [b.expanded, 1, b.kernel, b.kernel],
        );
        // All four blocks squeeze to one channel, including the expanded four-channel block.
        for (name, output, input) in [("reduce", 1, b.expanded), ("expand", b.expanded, 1)] {
            f.put(
                format!("{path}.squeeze_excite.{name}.weight"),
                &[output, input, 1, 1],
                0.41,
                0.3,
            );
            f.put(
                format!("{path}.squeeze_excite.{name}.bias"),
                &[output],
                0.01,
                0.53,
            );
        }
        f.normalized(
            &format!("{path}.projection.project_conv"),
            &format!("{path}.projection.project_bn"),
            [b.output, b.expanded, 1, 1],
        );
    }
    f.normalized(
        &format!("{ENCODER}.top_conv"),
        &format!("{ENCODER}.top_bn"),
        [TAIL, 3, 1, 1],
    );
    f.put("classifier.weight".into(), &[LABELS, TAIL], -0.02, 0.37);
    f.put("classifier.bias".into(), &[LABELS], 0., 0.18);
    f.weights
}

fn write_checkpoint(
    root: &Path,
    weights: &Weights,
    cfg: &Value,
) -> BTreeMap<String, (usize, usize)> {
    fs::write(root.join("config.json"), serde_json::to_vec(cfg).unwrap()).unwrap();
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    let mut ranges = BTreeMap::new();
    for (name, t) in weights {
        let offset = body.len();
        body.extend(t.values.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(
            name.clone(),
            json!({
                "dtype": "F32", "shape": t.shape, "data_offsets": [offset, body.len()]
            }),
        );
        ranges.insert(name.clone(), (offset, body.len() - offset));
    }
    let offset = body.len();
    body.extend(19_i64.to_le_bytes());
    header.insert(
        COUNTER.into(),
        json!({"dtype":"I64", "shape":[], "data_offsets":[offset, body.len()]}),
    );
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    for (offset, _) in ranges.values_mut() {
        *offset += 8 + header.len();
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(body);
    fs::write(root.join("model.safetensors"), bytes).unwrap();
    ranges
}

#[derive(Clone)]
struct Map {
    h: usize,
    w: usize,
    v: Vec<f32>,
}

fn conv(
    w: &Weights,
    x: &Map,
    key: &str,
    depthwise: bool,
    stride: usize,
    [before, after]: [usize; 2],
) -> Map {
    let kernel = &w[&format!("{key}.weight")];
    let [out, inp, k, _] = *kernel.shape.as_slice() else {
        panic!("rank-four kernel")
    };
    let bias = w.get(&format!("{key}.bias"));
    let h = (x.h + before + after - k) / stride + 1;
    let width = (x.w + before + after - k) / stride + 1;
    let mut v = Vec::with_capacity(out * h * width);
    for o in 0..out {
        for y in 0..h {
            for col in 0..width {
                let mut sum = bias.map_or(0., |b| b.values[o]);
                for i in 0..inp {
                    let c = if depthwise { o } else { i };
                    for dy in 0..k {
                        for dx in 0..k {
                            let sy = (y * stride + dy).checked_sub(before);
                            let sx = (col * stride + dx).checked_sub(before);
                            if let Some((sy, sx)) =
                                sy.zip(sx).filter(|&(sy, sx)| sy < x.h && sx < x.w)
                            {
                                sum += x.v[(c * x.h + sy) * x.w + sx]
                                    * kernel.values[((o * inp + i) * k + dy) * k + dx];
                            }
                        }
                    }
                }
                v.push(sum);
            }
        }
    }
    Map { h, w: width, v }
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn norm(w: &Weights, x: &mut Map, key: &str, activate: bool) {
    let param = |name| &w[&format!("{key}.{name}")].values;
    let (a, b, m, v) = (
        param("weight"),
        param("bias"),
        param("running_mean"),
        param("running_var"),
    );
    for (c, row) in x.v.chunks_exact_mut(x.h * x.w).enumerate() {
        for value in row {
            *value = (*value - m[c]) / (v[c] + EPS).sqrt() * a[c] + b[c];
            if activate {
                *value *= sigmoid(*value);
            }
        }
    }
}

fn pool(x: &Map, max: bool) -> Map {
    let area = x.h * x.w;
    Map {
        h: 1,
        w: 1,
        v: x.v
            .chunks_exact(area)
            .map(|row| {
                if max {
                    row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                } else {
                    row.iter().sum::<f32>() / area as f32
                }
            })
            .collect(),
    }
}

fn reference(w: &Weights, pixels: Map, max: bool) -> Vec<f32> {
    let mut x = conv(
        w,
        &pixels,
        &format!("{EMBED}.convolution"),
        false,
        2,
        [0, 1],
    );
    norm(w, &mut x, &format!("{EMBED}.batchnorm"), true);
    for (i, b) in BLOCKS.iter().enumerate() {
        let path = format!("{ENCODER}.blocks.{i}");
        let input = x.clone();
        if b.expanded != b.input {
            x = conv(
                w,
                &x,
                &format!("{path}.expansion.expand_conv"),
                false,
                1,
                [0, 0],
            );
            norm(w, &mut x, &format!("{path}.expansion.expand_bn"), true);
        }
        x = conv(
            w,
            &x,
            &format!("{path}.depthwise_conv.depthwise_conv"),
            true,
            b.stride,
            b.pads,
        );
        norm(
            w,
            &mut x,
            &format!("{path}.depthwise_conv.depthwise_norm"),
            true,
        );
        let mut gate = conv(
            w,
            &pool(&x, false),
            &format!("{path}.squeeze_excite.reduce"),
            false,
            1,
            [0, 0],
        );
        for g in &mut gate.v {
            *g *= sigmoid(*g);
        }
        let gate = conv(
            w,
            &gate,
            &format!("{path}.squeeze_excite.expand"),
            false,
            1,
            [0, 0],
        );
        for (g, plane) in gate.v.iter().zip(x.v.chunks_exact_mut(x.h * x.w)) {
            for value in plane {
                *value *= sigmoid(*g);
            }
        }
        x = conv(
            w,
            &x,
            &format!("{path}.projection.project_conv"),
            false,
            1,
            [0, 0],
        );
        norm(w, &mut x, &format!("{path}.projection.project_bn"), false);
        if b.skip {
            for (value, skip) in x.v.iter_mut().zip(input.v) {
                *value += skip;
            }
        }
    }
    x = conv(w, &x, &format!("{ENCODER}.top_conv"), false, 1, [0, 0]);
    norm(w, &mut x, &format!("{ENCODER}.top_bn"), true);
    assert!(x.h <= TAIL && x.w <= TAIL);
    linear(w, "classifier", &pool(&x, max).v)
}

#[test]
fn efficientnet_native_matches_unfused_scalar_mbconv_and_pooling() {
    let weights = fixture();
    for (mode, op_type) in [("mean", "AveragePool"), ("max", "MaxPool")] {
        let root = tempfile::tempdir().unwrap();
        let ranges = write_checkpoint(root.path(), &weights, &config(mode));
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.num_labels, LABELS);
        assert_eq!(imported.pixel_dimensions, None);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        let nodes = imported.graph.nodes();
        assert!(nodes.values().all(|node| node.is_default_domain()));
        assert_eq!(
            nodes
                .values()
                .filter(|n| n.op_type == "BatchNormalization")
                .count(),
            12
        );
        let pool = nodes.values().find(|node| node.op_type == op_type).unwrap();
        assert_eq!(
            pool.attr("kernel_shape").and_then(Attribute::as_ints),
            Some(&[TAIL as i64; 2][..])
        );
        assert_eq!(pool.attr("ceil_mode").and_then(Attribute::as_int), Some(1));
        assert!(imported.weights.named_initializer(COUNTER).is_none());
        for (name, tensor) in &weights {
            let bound = imported.weights.named_initializer(name).unwrap();
            let w = bound.weight();
            assert_eq!(w.dtype(), DataType::Float32);
            assert_eq!(w.dims(), tensor.shape);
            let (_, offset, length) = imported.weights.external_mmap_provenance(w).unwrap();
            assert_eq!((offset, length), ranges[name]);
            assert_eq!(
                imported.weights.bytes(w).unwrap(),
                tensor
                    .values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
        }
        let mut session = InferenceSession::builder()
            .model_graph(imported.graph, imported.weights)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        for (h, w) in [(15, 22), (16, 17)] {
            let v: Vec<_> = (0..3 * h * w)
                .map(|i| ((i * 13 + 19) % 31) as f32 * 0.08 - 0.9)
                .collect();
            let pixels = Tensor::from_f32(&[1, 3, h, w], &v).unwrap();
            let want = reference(&weights, Map { h, w, v }, mode == "max");
            let output = session.run(&[("pixel_values", &pixels)]).unwrap();
            assert_eq!(output[0].shape, [1, LABELS]);
            for (got, want) in output[0].to_vec_f32().iter().zip(want) {
                assert!(
                    (got - want).abs() < 3e-5,
                    "{mode} {h}x{w}: Native={got}, scalar={want}"
                );
            }
        }
        // Oversized input yields more than one pool cell, which the source classifier rejects.
        let pixels = Tensor::from_f32(&[1, 3, 218, 15], &vec![0.; 3 * 218 * 15]).unwrap();
        assert!(session.run(&[("pixel_values", &pixels)]).is_err());
    }
}

#[test]
fn efficientnet_rejects_source_semantics_outside_the_classifier_profile() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = fixture();
    for (field, invalid, expected) in [
        ("hidden_act", json!("gelu"), "hidden_act"),
        ("depthwise_padding", json!([1]), "stride-two blocks"),
        ("output_hidden_states", json!(true), "logits only"),
        (
            "torch_dtype",
            json!("float16"),
            "explicitly declared float32",
        ),
        (
            "architectures",
            json!(["EfficientNetModel"]),
            "EfficientNetForImageClassification",
        ),
    ] {
        let mut cfg = config("mean");
        cfg[field] = invalid;
        write_checkpoint(root.path(), &weights, &cfg);
        let err = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("expected imported config rejection");
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
    let key = format!("{ENCODER}.blocks.3.squeeze_excite.reduce.weight");
    weights.get_mut(&key).unwrap().shape = vec![1, 1, 2, 2];
    write_checkpoint(root.path(), &weights, &config("mean"));
    let err = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .err()
    .expect("expected original squeeze kernel shape rejection");
    assert!(format!("{err:#}").contains(key.as_str()), "{err:#}");
    let err =
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("expected feature route rejection");
    assert!(
        format!("{err:#}").contains("classification only"),
        "{err:#}"
    );
}
