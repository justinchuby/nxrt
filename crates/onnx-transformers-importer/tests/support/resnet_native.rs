use super::{Admission, SourceTensor, Weights, linear, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const STEM: &str = "resnet.embedder.embedder";
const LABELS: usize = 3;

#[derive(Clone)]
struct Map {
    channels: usize,
    h: usize,
    w: usize,
    values: Vec<f32>,
}

impl Map {
    fn sample(&self, c: usize, y: usize, x: usize) -> f32 {
        self.values[(c * self.h + y) * self.w + x]
    }
}

fn conv(w: &Weights, stem: &str, x: &Map, stride: usize, relu: bool) -> Map {
    let kernel = &w[&format!("{stem}.convolution.weight")];
    let [out, inp, k, _] = kernel.shape[..] else {
        panic!("expected rank-four conv fixture")
    };
    assert_eq!(inp, x.channels);
    let stats = |name| &w[&format!("{stem}.normalization.{name}")].values;
    let pad = (k / 2) as isize;
    let h = x.h.div_ceil(stride);
    let width = x.w.div_ceil(stride);
    let mut values = Vec::new();
    for channel in 0..out {
        for y in 0..h {
            for col in 0..width {
                let mut sum = 0.;
                for c in 0..inp {
                    for dy in 0..k {
                        for dx in 0..k {
                            let sy = (y * stride + dy) as isize - pad;
                            let sx = (col * stride + dx) as isize - pad;
                            if (0..x.h as isize).contains(&sy) && (0..x.w as isize).contains(&sx) {
                                let idx = ((channel * inp + c) * k + dy) * k + dx;
                                sum += x.sample(c, sy as usize, sx as usize) * kernel.values[idx];
                            }
                        }
                    }
                }
                let v = stats("weight")[channel] * (sum - stats("running_mean")[channel])
                    / (stats("running_var")[channel] + 1e-5).sqrt()
                    + stats("bias")[channel];
                values.push(if relu { v.max(0.) } else { v });
            }
        }
    }
    Map {
        channels: out,
        h,
        w: width,
        values,
    }
}

fn maxpool(x: &Map) -> Map {
    let (h, w) = (x.h.div_ceil(2), x.w.div_ceil(2));
    let mut values = Vec::new();
    for c in 0..x.channels {
        for y in 0..h {
            for col in 0..w {
                let iy = 2 * y;
                let ix = 2 * col;
                let mut max = f32::NEG_INFINITY;
                for sy in iy.saturating_sub(1)..=(iy + 1).min(x.h - 1) {
                    for sx in ix.saturating_sub(1)..=(ix + 1).min(x.w - 1) {
                        max = max.max(x.sample(c, sy, sx));
                    }
                }
                values.push(max);
            }
        }
    }
    Map {
        channels: x.channels,
        h,
        w,
        values,
    }
}

struct TestBlock {
    root: String,
    convs: Vec<(usize, usize, usize, usize)>,
    projection_stride: Option<usize>,
}

fn fixture(bottleneck: bool, early: bool) -> (Weights, Vec<TestBlock>) {
    let (first, last) = if bottleneck { (4, 8) } else { (2, 4) };
    let stages = [
        (2, first, 1, 0, 0),
        (first, first, 1, 0, 1),
        (first, last, 2, 1, 0),
    ];
    let mut blocks = Vec::new();
    for (input, output, stride, stage, index) in stages {
        let convs = if bottleneck {
            let mid = output / 4;
            vec![
                (input, mid, 1, if early { stride } else { 1 }),
                (mid, mid, 3, if early { 1 } else { stride }),
                (mid, output, 1, 1),
            ]
        } else {
            vec![(input, output, 3, stride), (output, output, 3, 1)]
        };
        blocks.push(TestBlock {
            root: format!("resnet.encoder.stages.{stage}.layers.{index}"),
            convs,
            projection_stride: (input != output || stride != 1).then_some(stride),
        });
    }
    let mut w = Weights::new();
    let mut state = 0x6c2b_a402u32;
    let mut put = |name: String, shape: &[usize], center: f32, radius: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (state >> 24) as f32 * (2. * radius / 255.) - radius
            })
            .collect();
        w.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    let mut stage = |stem: &str, inp, out, k| {
        put(
            format!("{stem}.convolution.weight"),
            &[out, inp, k, k],
            0.,
            0.11,
        );
        for (role, center, radius) in [
            ("weight", 1., 0.3),
            ("bias", 0.07, 0.12),
            ("running_mean", 0., 0.19),
            ("running_var", 0.9, 0.25),
        ] {
            put(
                format!("{stem}.normalization.{role}"),
                &[out],
                center,
                radius,
            );
        }
    };
    stage(STEM, 3, 2, 7);
    for block in &blocks {
        for (i, &(input, output, kernel, _)) in block.convs.iter().enumerate() {
            stage(&format!("{}.layer.{i}", block.root), input, output, kernel);
        }
        if block.projection_stride.is_some() {
            stage(
                &format!("{}.shortcut", block.root),
                block.convs[0].0,
                block.convs.last().unwrap().1,
                1,
            );
        }
    }
    put("classifier.1.weight".into(), &[LABELS, last], 0., 0.35);
    put("classifier.1.bias".into(), &[LABELS], 0., 0.19);
    (w, blocks)
}

fn reference(w: &Weights, blocks: &[TestBlock], input: Map) -> Map {
    let mut x = maxpool(&conv(w, STEM, &input, 2, true));
    for block in blocks {
        let residual = block.projection_stride.map_or_else(
            || x.clone(),
            |stride| conv(w, &format!("{}.shortcut", block.root), &x, stride, false),
        );
        for (i, &(_, _, _, stride)) in block.convs.iter().enumerate() {
            x = conv(
                w,
                &format!("{}.layer.{i}", block.root),
                &x,
                stride,
                i + 1 < block.convs.len(),
            );
        }
        assert_eq!(
            (x.channels, x.h, x.w),
            (residual.channels, residual.h, residual.w)
        );
        x.values
            .iter_mut()
            .zip(residual.values)
            .for_each(|(y, r)| *y = (*y + r).max(0.));
    }
    x
}

fn classify(w: &Weights, x: &Map) -> Vec<f32> {
    let size = x.h * x.w;
    let pool: Vec<_> = x
        .values
        .chunks_exact(size)
        .map(|row| row.iter().sum::<f32>() / size as f32)
        .collect();
    linear(w, "classifier.1", &pool)
}

#[test]
fn resnet_basic_and_bottleneck_classifiers_preserve_shortcut_geometry_at_two_image_sizes() {
    for (bottleneck, early) in [(false, false), (true, false), (true, true)] {
        let root = tempfile::tempdir().unwrap();
        let (w, blocks) = fixture(bottleneck, early);
        let cfg = json!({
            "model_type":"resnet", "architectures":["ResNetForImageClassification"], "embedding_size":2,
            "num_channels":3, "depths":[2,1], "hidden_sizes":if bottleneck {[4,8]} else {[2,4]},
            "layer_type":if bottleneck {"bottleneck"} else {"basic"}, "hidden_act":"relu",
            "downsample_in_first_stage":false, "downsample_in_bottleneck":early,
            "id2label":{"0":"crane","1":"crane","2":"other"}, "label2id":{"crane":1,"other":2},
            "dtype":"float32",
        });
        write_mapped_checkpoint(root.path(), &w, &cfg, |name| Some(name.into()), &[]);
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(imported.pixel_dimensions, None);
        assert_eq!(imported.num_labels, LABELS);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        for (key, tensor) in &w {
            let bound = imported.weights.named_initializer(key).unwrap();
            assert_eq!(bound.weight().dims(), tensor.shape);
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                tensor
                    .values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some()
            );
        }
        let bare = tempfile::tempdir().unwrap();
        let feature_path = if bottleneck {
            root.path()
        } else {
            let mut cfg = cfg.clone();
            cfg["architectures"] = json!(["ResNetModel"]);
            write_mapped_checkpoint(
                bare.path(),
                &w,
                &cfg,
                |name| name.strip_prefix("resnet.").map(str::to_owned),
                &[],
            );
            bare.path()
        };
        let feature = import_image_feature_checkpoint(
            feature_path,
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(feature.pixel_dimensions, None);
        assert_eq!(
            feature.layout,
            ImageFeatureLayout::Nchw {
                channels: if bottleneck { 8 } else { 4 }
            }
        );
        assert!(
            feature
                .weights
                .named_initializer("classifier.1.weight")
                .is_none()
        );
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            let mut feature_session = InferenceSession::builder()
                .model_graph(feature.graph.clone(), feature.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            for (h, width) in [(9, 11), (12, 14)] {
                let pixels: Vec<_> = (0..3 * h * width)
                    .map(|i| ((i * 13 + 5) % 29) as f32 * 0.07 - 0.85)
                    .collect();
                let input = Tensor::from_f32(&[1, 3, h, width], &pixels).unwrap();
                let expected_map = reference(
                    &w,
                    &blocks,
                    Map {
                        channels: 3,
                        h,
                        w: width,
                        values: pixels,
                    },
                );
                let expected = classify(&w, &expected_map);
                let output = session.run(&[("pixel_values", &input)]).unwrap();
                let [output] = output.as_slice() else {
                    panic!("expected one ResNet classifier output")
                };
                assert_eq!(output.shape, [1, LABELS]);
                for (i, (&a, &b)) in output.to_vec_f32().iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "{opt} classifier[{i}]: Native={a} scalar={b}"
                    );
                }
                let feature = feature_session.run(&[("pixel_values", &input)]).unwrap();
                let [feature] = feature.as_slice() else {
                    panic!("expected one ResNet feature map")
                };
                assert_eq!(
                    feature.shape,
                    [1, expected_map.channels, expected_map.h, expected_map.w]
                );
                let actual = feature.to_vec_f32();
                assert_eq!(actual.len(), expected_map.values.len());
                for (i, (&a, &b)) in actual.iter().zip(&expected_map.values).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "{opt} ResNet map[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}
