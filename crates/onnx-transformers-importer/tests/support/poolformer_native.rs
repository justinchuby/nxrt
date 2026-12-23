use super::{Admission, SourceTensor, Weights, gelu_exact, linear, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

const LABELS: usize = 2;
const WIDTHS: [usize; 2] = [3, 5];

fn config(scales: bool, classifier: bool) -> Value {
    let architecture = if classifier {
        "PoolFormerForImageClassification"
    } else {
        "PoolFormerModel"
    };
    json!({
        "model_type":"poolformer", "architectures":[architecture], "torch_dtype":"float32",
        "num_channels":2, "num_encoder_blocks":2, "depths":[1,2], "hidden_sizes":WIDTHS,
        "mlp_ratio":1.5, "patch_sizes":[3,2], "strides":[2,1], "padding":[1,0],
        "pool_size":3, "use_layer_scale":scales, "num_labels":LABELS
    })
}

fn block_key(i: usize, j: usize) -> String {
    format!("encoder.block.{i}.{j}")
}

fn patch_key(i: usize) -> String {
    format!("encoder.patch_embeddings.{i}.projection")
}

fn fixture(scales: bool) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0x1a67_93d4u32;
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
    for (i, (inp, out, k, depth, inner)) in
        [(2, 3, 3, 1, 4), (3, 5, 2, 2, 7)].into_iter().enumerate()
    {
        let patch = patch_key(i);
        tensor(format!("{patch}.weight"), &[out, inp, k, k], 0., 0.3);
        tensor(format!("{patch}.bias"), &[out], 0., 0.2);
        for j in 0..depth {
            let root = block_key(i, j);
            for norm in ["before_norm", "after_norm"] {
                tensor(format!("{root}.{norm}.weight"), &[out], 1., 0.33);
                tensor(format!("{root}.{norm}.bias"), &[out], 0., 0.18);
            }
            if scales {
                tensor(format!("{root}.layer_scale_1"), &[out], 0.62, 0.29);
                tensor(format!("{root}.layer_scale_2"), &[out], 0.42, 0.31);
            }
            tensor(
                format!("{root}.output.conv1.weight"),
                &[inner, out, 1, 1],
                0.,
                0.46,
            );
            tensor(format!("{root}.output.conv1.bias"), &[inner], 0., 0.16);
            tensor(
                format!("{root}.output.conv2.weight"),
                &[out, inner, 1, 1],
                0.,
                0.4,
            );
            tensor(format!("{root}.output.conv2.bias"), &[out], 0., 0.12);
        }
    }
    tensor("norm.weight".into(), &[5], 1., 0.3);
    tensor("norm.bias".into(), &[5], 0., 0.21);
    tensor("classifier.weight".into(), &[LABELS, 5], 0., 0.6);
    tensor("classifier.bias".into(), &[LABELS], 0., 0.22);
    weights
}

struct Grid {
    channels: usize,
    h: usize,
    w: usize,
    data: Vec<f32>,
}

impl Grid {
    fn at(&self, c: usize, y: usize, x: usize) -> f32 {
        self.data[(c * self.h + y) * self.w + x]
    }

    fn norm(&self, weights: &Weights, stem: &str) -> Self {
        let n = self.data.len() as f64;
        let mean = self.data.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let variance = self
            .data
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / n;
        let scale = &weights[&format!("{stem}.weight")].values;
        let bias = &weights[&format!("{stem}.bias")].values;
        let data = self
            .data
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let c = i / (self.h * self.w);
                ((f64::from(x) - mean) / (variance + 1e-5).sqrt()) as f32 * scale[c] + bias[c]
            })
            .collect();
        Self { data, ..*self }
    }

    fn conv(&self, weights: &Weights, stem: &str, stride: usize, pad: usize) -> Self {
        let kernel = &weights[&format!("{stem}.weight")];
        let [channels, inp, k, _] = kernel.shape[..] else {
            panic!("rank-four fixture required")
        };
        assert_eq!(self.channels, inp);
        let bias = &weights[&format!("{stem}.bias")].values;
        let h = (self.h + 2 * pad - k) / stride + 1;
        let w = (self.w + 2 * pad - k) / stride + 1;
        let mut data = Vec::new();
        for (c, &b) in bias.iter().enumerate() {
            for y in 0..h {
                for x in 0..w {
                    let mut sum = b;
                    for j in 0..inp {
                        for dy in 0..k {
                            for dx in 0..k {
                                let sy = (y * stride + dy).checked_sub(pad);
                                let sx = (x * stride + dx).checked_sub(pad);
                                if let Some((sy, sx)) =
                                    sy.zip(sx).filter(|&(sy, sx)| sy < self.h && sx < self.w)
                                {
                                    sum += self.at(j, sy, sx)
                                        * kernel.values[((c * inp + j) * k + dy) * k + dx];
                                }
                            }
                        }
                    }
                    data.push(sum);
                }
            }
        }
        Self {
            channels,
            h,
            w,
            data,
        }
    }

    fn residual(&mut self, branch: Vec<f32>, scale: Option<&SourceTensor>) {
        let area = self.h * self.w;
        for (i, (value, delta)) in self.data.iter_mut().zip(branch).enumerate() {
            *value += delta * scale.map_or(1., |s| s.values[i / area]);
        }
    }

    fn pool_delta(&self) -> Vec<f32> {
        let mut delta = Vec::new();
        for c in 0..self.channels {
            for y in 0..self.h {
                for x in 0..self.w {
                    let (mut sum, mut count) = (0., 0);
                    for j in y.saturating_sub(1)..=(y + 1).min(self.h - 1) {
                        for i in x.saturating_sub(1)..=(x + 1).min(self.w - 1) {
                            sum += self.at(c, j, i);
                            count += 1;
                        }
                    }
                    delta.push(sum / count as f32 - self.at(c, y, x));
                }
            }
        }
        delta
    }
}

fn reference(weights: &Weights, mut x: Grid) -> Grid {
    for (i, (stride, pad, depth)) in [(2, 1, 1), (1, 0, 2)].into_iter().enumerate() {
        x = x.conv(weights, &patch_key(i), stride, pad);
        for j in 0..depth {
            let root = block_key(i, j);
            let y = x.norm(weights, &format!("{root}.before_norm"));
            x.residual(
                y.pool_delta(),
                weights.get(&format!("{root}.layer_scale_1")),
            );
            let mut y = x.norm(weights, &format!("{root}.after_norm")).conv(
                weights,
                &format!("{root}.output.conv1"),
                1,
                0,
            );
            y.data.iter_mut().for_each(|v| *v = gelu_exact(*v));
            let y = y.conv(weights, &format!("{root}.output.conv2"), 1, 0);
            x.residual(y.data, weights.get(&format!("{root}.layer_scale_2")));
        }
    }
    x
}

#[test]
fn poolformer_keeps_border_averages_and_classifier_only_normalization() {
    for scales in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let bare = tempfile::tempdir().unwrap();
        let weights = fixture(scales);
        let source_key = |key: &str| {
            if key.starts_with("encoder.") {
                format!("poolformer.{key}")
            } else {
                key.to_owned()
            }
        };
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config(scales, true),
            |k| Some(source_key(k)),
            &[],
        );
        write_mapped_checkpoint(
            bare.path(),
            &weights,
            &config(scales, false),
            |k| k.starts_with("encoder.").then(|| k.to_owned()),
            &[],
        );
        let logits = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let features = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let base = import_image_feature_checkpoint(
            bare.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(logits.num_labels, LABELS);
        assert_eq!(features.layout, ImageFeatureLayout::Nchw { channels: 5 });
        assert_eq!(base.layout, features.layout);
        assert!(logits.pixel_dimensions.is_none() && features.pixel_dimensions.is_none());
        assert!(features.weights.named_initializer("norm.weight").is_none());
        assert!(
            features
                .weights
                .named_initializer("classifier.weight")
                .is_none()
        );
        for graph in [&logits.graph, &features.graph, &base.graph] {
            assert_eq!(graph.opset_import(""), Some(29));
            assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        }
        for (name, tensor) in &weights {
            let bound = logits.weights.named_initializer(&source_key(name)).unwrap();
            assert_eq!(bound.weight().dims(), tensor.shape);
            assert_eq!(
                logits.weights.bytes(bound.weight()).unwrap(),
                tensor
                    .values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            assert!(
                logits
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some()
            );
        }

        for opt in ["none", "all"] {
            let mut sessions = [
                (logits.graph.clone(), logits.weights.clone()),
                (features.graph.clone(), features.weights.clone()),
                (base.graph.clone(), base.weights.clone()),
            ]
            .map(|(graph, weights)| {
                InferenceSession::builder()
                    .model_graph(graph, weights)
                    .device(DevicePreference::Cpu)
                    .option("optimization", opt)
                    .build()
                    .unwrap()
            });
            for (h, w) in [(7, 10), (4, 7)] {
                let pixels: Vec<_> = (0..2 * h * w)
                    .map(|i| ((i * 13 + 7) % 31) as f32 * 0.063 - 0.97)
                    .collect();
                let input = Tensor::from_f32(&[1, 2, h, w], &pixels).unwrap();
                let feature = reference(
                    &weights,
                    Grid {
                        channels: 2,
                        h,
                        w,
                        data: pixels,
                    },
                );
                let normalized = feature.norm(&weights, "norm");
                let area = normalized.h * normalized.w;
                let pooled: Vec<_> = normalized
                    .data
                    .chunks_exact(area)
                    .map(|c| c.iter().sum::<f32>() / area as f32)
                    .collect();
                let expected_logits = linear(&weights, "classifier", &pooled);
                for (i, session) in sessions.iter_mut().enumerate() {
                    let output = session.run(&[("pixel_values", &input)]).unwrap();
                    let (shape, expected) = if i == 0 {
                        (vec![1, LABELS], &expected_logits)
                    } else {
                        (vec![1, 5, feature.h, feature.w], &feature.data)
                    };
                    assert_eq!(output[0].shape, shape);
                    for (j, (&a, &b)) in output[0].to_vec_f32().iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() < 5e-5,
                            "{opt}, scales={scales}, {h}x{w}, graph {i}, value[{j}]: Native={a} scalar={b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn poolformer_rejects_pooling_that_cannot_preserve_the_residual_shape() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(false, false);
    cfg["pool_size"] = json!(2);
    std::fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let error =
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("non-shape-preserving pool must be rejected before mapping weights");
    assert!(error.to_string().contains("pool_size=2") && error.to_string().contains("odd"));
}
