use super::{Admission, SourceTensor, Weights, linear, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_image_classification_checkpoint, import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, sync::Arc};

const STEM: &str = "regnet.embedder.embedder";
const LABELS: usize = 3;

struct Block {
    path: String,
    input: usize,
    output: usize,
    stride: usize,
    groups: usize,
    squeeze: Option<usize>,
}

impl Block {
    fn projects(&self) -> bool {
        self.stride != 1 || self.input != self.output
    }

    fn exit_path(&self) -> String {
        let index = if self.squeeze.is_some() { 3 } else { 2 };
        format!("{}.layer.{index}", self.path)
    }
}

fn config(se: bool) -> Value {
    let mut cfg = json!({
        "model_type": "regnet",
        "architectures": ["RegNetForImageClassification"],
        "embedding_size": 14,
        "hidden_sizes": [10, 8],
        "depths": [2, 1],
        "groups_width": 4,
        "layer_type": if se { "y" } else { "x" },
        "num_labels": LABELS,
        "torch_dtype": "float32"
    });
    if !se {
        cfg["downsample_in_first_stage"] = json!(false);
    }
    cfg
}

fn fixture(se: bool) -> (Weights, Vec<Block>) {
    // The first squeeze uses 14 input channels, not 10 output channels; these
    // round to four and two, respectively. Ten channels form two groups of five.
    let blocks: Vec<_> = [
        ("0.layers.0", 14, 10, if se { 2 } else { 1 }, 4),
        ("0.layers.1", 10, 10, 1, 2),
        ("1.layers.0", 10, 8, 2, 2),
    ]
    .into_iter()
    .map(|(suffix, input, output, stride, reduced)| Block {
        path: format!("regnet.encoder.stages.{suffix}"),
        input,
        output,
        stride,
        groups: 2,
        squeeze: se.then_some(reduced),
    })
    .collect();
    let mut weights = Weights::new();
    let mut state = 0x56fa_3621u32;
    let mut put = |name: String, shape: &[usize], center: f32, radius: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (state >> 24) as f32 * (2. * radius / 255.) - radius
            })
            .collect();
        weights.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    let mut normalized = |name: &str, input, output, kernel| {
        put(
            format!("{name}.convolution.weight"),
            &[output, input, kernel, kernel],
            0.,
            0.26,
        );
        for (role, center, radius) in [
            ("weight", 1., 0.25),
            ("bias", 0.09, 0.18),
            ("running_mean", 0., 0.12),
            ("running_var", 0.85, 0.2),
        ] {
            put(
                format!("{name}.normalization.{role}"),
                &[output],
                center,
                radius,
            );
        }
    };
    normalized(STEM, 3, 14, 3);
    for block in &blocks {
        let (input, output) = (block.input, block.output);
        normalized(&format!("{}.layer.0", block.path), input, output, 1);
        normalized(
            &format!("{}.layer.1", block.path),
            output / block.groups,
            output,
            3,
        );
        normalized(&block.exit_path(), output, output, 1);
        if block.projects() {
            normalized(&format!("{}.shortcut", block.path), input, output, 1);
        }
    }
    for block in &blocks {
        if let Some(reduced) = block.squeeze {
            for (index, input, output) in [(0, block.output, reduced), (2, reduced, block.output)] {
                let path = format!("{}.layer.2.attention.{index}", block.path);
                put(format!("{path}.weight"), &[output, input, 1, 1], 0., 0.75);
                put(format!("{path}.bias"), &[output], 0.15, 0.4);
            }
        }
    }
    put("classifier.1.weight".into(), &[LABELS, 8], 0., 0.5);
    put("classifier.1.bias".into(), &[LABELS], 0., 0.2);
    (weights, blocks)
}

#[derive(Clone)]
struct Map {
    h: usize,
    w: usize,
    cells: Vec<f32>,
}

impl Map {
    fn pool(&self) -> Vec<f32> {
        let area = self.h * self.w;
        self.cells
            .chunks_exact(area)
            .map(|plane| plane.iter().sum::<f32>() / area as f32)
            .collect()
    }
}

fn conv_bn(
    weights: &Weights,
    path: &str,
    x: &Map,
    groups: usize,
    stride: usize,
    relu: bool,
) -> Map {
    let kernel = &weights[&format!("{path}.convolution.weight")];
    let [out, per_group, k, _] = kernel.shape[..] else {
        panic!("expected rank-four convolution fixture");
    };
    let (h, w) = (x.h.div_ceil(stride), x.w.div_ceil(stride));
    let pad = (k / 2) as isize;
    let stats = |name| &weights[&format!("{path}.normalization.{name}")].values;
    let mut cells = Vec::with_capacity(out * h * w);
    for c in 0..out {
        let group = c / (out / groups);
        for y in 0..h {
            for x_out in 0..w {
                let mut sum = 0.;
                for i in 0..per_group {
                    for ky in 0..k {
                        for kx in 0..k {
                            let sy = (y * stride + ky) as isize - pad;
                            let sx = (x_out * stride + kx) as isize - pad;
                            if (0..x.h as isize).contains(&sy) && (0..x.w as isize).contains(&sx) {
                                let pixel = ((group * per_group + i) * x.h + sy as usize) * x.w
                                    + sx as usize;
                                let tap = ((c * per_group + i) * k + ky) * k + kx;
                                sum += x.cells[pixel] * kernel.values[tap];
                            }
                        }
                    }
                }
                let normalized = (sum - stats("running_mean")[c])
                    / (stats("running_var")[c] + 1e-5).sqrt()
                    * stats("weight")[c]
                    + stats("bias")[c];
                cells.push(if relu { normalized.max(0.) } else { normalized });
            }
        }
    }
    Map { h, w, cells }
}

fn reference(weights: &Weights, blocks: &[Block], input: Map) -> Vec<f32> {
    let mut x = conv_bn(weights, STEM, &input, 1, 2, true);
    for block in blocks {
        let residual = if block.projects() {
            conv_bn(
                weights,
                &format!("{}.shortcut", block.path),
                &x,
                1,
                block.stride,
                false,
            )
        } else {
            x.clone()
        };
        x = conv_bn(weights, &format!("{}.layer.0", block.path), &x, 1, 1, true);
        x = conv_bn(
            weights,
            &format!("{}.layer.1", block.path),
            &x,
            block.groups,
            block.stride,
            true,
        );
        if block.squeeze.is_some() {
            let prefix = format!("{}.layer.2.attention", block.path);
            let mut gate = linear(weights, &format!("{prefix}.0"), &x.pool());
            gate.iter_mut().for_each(|v| *v = v.max(0.));
            let gate = linear(weights, &format!("{prefix}.2"), &gate);
            for (plane, v) in x.cells.chunks_exact_mut(x.h * x.w).zip(gate) {
                let scale = 1. / (1. + (-v).exp());
                plane.iter_mut().for_each(|value| *value *= scale);
            }
        }
        x = conv_bn(weights, &block.exit_path(), &x, 1, 1, false);
        assert_eq!((x.h, x.w), (residual.h, residual.w));
        x.cells
            .iter_mut()
            .zip(residual.cells)
            .for_each(|(v, r)| *v = (*v + r).max(0.));
    }
    linear(weights, "classifier.1", &x.pool())
}

#[test]
fn regnet_x_and_y_match_grouped_scalar_classifier_and_keep_external_weights() {
    for se in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let (weights, blocks) = fixture(se);
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config(se),
            |name| Some(name.into()),
            &[],
        );
        let model = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(model.pixel_dimensions, None);
        assert_eq!(model.num_labels, LABELS);
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(model.graph.nodes().values().all(|n| n.is_default_domain()));

        let original = fs::read(root.path().join("model.safetensors")).unwrap();
        let body = 8 + u64::from_le_bytes(original[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&original[8..body]).unwrap();
        for (name, tensor) in &weights {
            let initializer = model.weights.named_initializer(name).unwrap();
            let weight = initializer.weight();
            let [start, end]: [usize; 2] =
                serde_json::from_value(header[name.as_str()]["data_offsets"].clone()).unwrap();
            assert_eq!(weight.dtype(), DataType::Float32, "{name}");
            assert_eq!(weight.dims(), tensor.shape, "{name}");
            let (_, offset, length) = model.weights.external_mmap_provenance(weight).unwrap();
            assert_eq!((offset, length), (body + start, end - start), "{name}");
            assert_eq!(
                model.weights.bytes(weight).unwrap(),
                &original[body + start..body + end],
                "{name}"
            );
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            for (h, w) in [(17, 19), (24, 18)] {
                let pixels: Vec<_> = (0..3 * h * w)
                    .map(|i| ((i * 13 + 5) % 29) as f32 * 0.08 - 0.95)
                    .collect();
                let input = Tensor::from_f32(&[1, 3, h, w], &pixels).unwrap();
                let expected = reference(
                    &weights,
                    &blocks,
                    Map {
                        h,
                        w,
                        cells: pixels,
                    },
                );
                let outputs = session.run(&[("pixel_values", &input)]).unwrap();
                let [output] = outputs.as_slice() else {
                    panic!("expected one RegNet classifier output");
                };
                assert_eq!(output.shape, [1, LABELS]);
                for (i, (actual, expected)) in output.to_vec_f32().iter().zip(expected).enumerate()
                {
                    assert!(
                        (actual - expected).abs() < 5e-5,
                        "se={se} optimization={optimization} image={h}x{w} logit {i}: native={actual}, scalar={expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn regnet_rejects_unrepresentable_classifier_configs_and_missing_gate_weights() {
    let root = tempfile::tempdir().unwrap();
    for (field, value, message) in [
        (
            "hidden_sizes",
            json!([9, 8]),
            "not divisible by the 2 groups",
        ),
        ("embedding_size", json!(2), "zero-width projection"),
        ("hidden_act", json!("silu"), "hidden_act"),
        ("output_hidden_states", json!(true), "output_hidden_states"),
        ("torch_dtype", json!("float16"), "requires original Float32"),
        (
            "num_labels",
            json!(0),
            "positive contiguous classifier rows",
        ),
    ] {
        let mut cfg = config(true);
        cfg[field] = value;
        fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let error = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("reject invalid config before opening weights");
        assert!(format!("{error:#}").contains(message), "{error:#}");
    }

    let (weights, _) = fixture(true);
    let omitted = "regnet.encoder.stages.1.layers.0.layer.2.attention.2.bias";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(true),
        |name| (name != omitted).then(|| name.to_owned()),
        &[],
    );
    let error = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .err()
    .expect("reject incomplete squeeze-excitation weights");
    assert!(format!("{error:#}").contains(omitted), "{error:#}");
    let error =
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("reject the image feature route");
    assert!(format!("{error:#}").contains("only RegNetForImageClassification logits"));
}
