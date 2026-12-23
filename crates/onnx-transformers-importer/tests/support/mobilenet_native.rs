use super::{Admission, SourceTensor, Weights, linear, write_mapped_checkpoint};
use nxrt_ir::Attribute;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const LABELS: usize = 3;
const TAIL: usize = 64;

struct Layer {
    name: String,
    shape: [usize; 4],
    stride: usize,
    groups: usize,
    relu6: bool,
}

fn layer(
    stem: &str,
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
    relu6: bool,
) -> Layer {
    Layer {
        name: stem.into(),
        shape: [output, input / groups, kernel, kernel],
        stride,
        groups,
        relu6,
    }
}

fn fixture(stem_expands: bool) -> (Weights, Vec<Layer>, Vec<Vec<Layer>>, Layer) {
    // Independent stock schedule at multiplier .05, divisor 1, minimum 1.
    let blocks = [
        (1, 1, 2),
        (1, 1, 1),
        (1, 2, 2),
        (2, 2, 1),
        (2, 2, 1),
        (2, 3, 2),
        (3, 3, 1),
        (3, 3, 1),
        (3, 3, 1),
        (3, 5, 1),
        (5, 5, 1),
        (5, 5, 1),
        (5, 8, 2),
        (8, 8, 1),
        (8, 8, 1),
        (8, 16, 1),
    ];
    let mut stem = vec![layer("conv_stem.first_conv", 3, 2, 3, 2, 1, true)];
    if stem_expands {
        stem.push(layer("conv_stem.expand_1x1", 2, 2, 1, 1, 1, true));
    }
    stem.push(layer("conv_stem.conv_3x3", 2, 2, 3, 1, 2, true));
    stem.push(layer("conv_stem.reduce_1x1", 2, 1, 1, 1, 1, false));
    let blocks = blocks
        .into_iter()
        .enumerate()
        .map(|(i, (input, output, stride))| {
            let mid = 2 * input;
            vec![
                layer(&format!("layer.{i}.expand_1x1"), input, mid, 1, 1, 1, true),
                layer(
                    &format!("layer.{i}.conv_3x3"),
                    mid,
                    mid,
                    3,
                    stride,
                    mid,
                    true,
                ),
                layer(
                    &format!("layer.{i}.reduce_1x1"),
                    mid,
                    output,
                    1,
                    1,
                    1,
                    false,
                ),
            ]
        })
        .collect::<Vec<_>>();
    let tail = layer("conv_1x1", 16, TAIL, 1, 1, 1, true);
    let mut weights = Weights::new();
    let mut state = 0x9186_d73bu32;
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
    for spec in stem.iter().chain(blocks.iter().flatten()).chain([&tail]) {
        put(
            format!("{}.convolution.weight", spec.name),
            &spec.shape,
            0.18,
            0.32,
        );
        for (role, center, radius) in [
            ("weight", 1.15, 0.17),
            ("bias", 0.27, 0.08),
            ("running_mean", 0., 0.09),
            ("running_var", 0.9, 0.2),
        ] {
            put(
                format!("{}.normalization.{role}", spec.name),
                &[spec.shape[0]],
                center,
                radius,
            );
        }
    }
    put("classifier.weight".into(), &[LABELS, TAIL], 0., 0.19);
    put("classifier.bias".into(), &[LABELS], 0., 0.18);
    (weights, stem, blocks, tail)
}

#[derive(Clone)]
struct Map {
    channels: usize,
    h: usize,
    w: usize,
    values: Vec<f32>,
}

fn reference_layer(weights: &Weights, x: &Map, layer: &Layer, tf: bool) -> Map {
    let [channels, per_group, kernel, _] = layer.shape;
    assert_eq!(per_group * layer.groups, x.channels);
    let h = x.h.div_ceil(layer.stride);
    let w = x.w.div_ceil(layer.stride);
    let pad = |input: usize, output: usize| {
        if tf {
            ((output - 1) * layer.stride + kernel).saturating_sub(input) / 2
        } else {
            kernel / 2
        }
    };
    let (top, left) = (pad(x.h, h), pad(x.w, w));
    let weights_conv = &weights[&format!("{}.convolution.weight", layer.name)].values;
    let norm = |role| &weights[&format!("{}.normalization.{role}", layer.name)].values;
    let mut values = Vec::new();
    for d in 0..channels {
        let c0 = d / (channels / layer.groups) * per_group;
        for y in 0..h {
            for col in 0..w {
                let mut value = 0.;
                for c in 0..per_group {
                    for dy in 0..kernel {
                        for dx in 0..kernel {
                            let sy = (y * layer.stride + dy).checked_sub(top);
                            let sx = (col * layer.stride + dx).checked_sub(left);
                            if let Some((sy, sx)) =
                                sy.zip(sx).filter(|&(sy, sx)| sy < x.h && sx < x.w)
                            {
                                value += x.values[((c0 + c) * x.h + sy) * x.w + sx]
                                    * weights_conv
                                        [((d * per_group + c) * kernel + dy) * kernel + dx];
                            }
                        }
                    }
                }
                let raw = (value - norm("running_mean")[d])
                    / (norm("running_var")[d] + 1e-3).sqrt()
                    * norm("weight")[d]
                    + norm("bias")[d];
                values.push(if layer.relu6 { raw.clamp(0., 6.) } else { raw });
            }
        }
    }
    Map {
        channels,
        h,
        w,
        values,
    }
}

fn reference(
    weights: &Weights,
    mut x: Map,
    stem: &[Layer],
    blocks: &[Vec<Layer>],
    tail: &Layer,
    tf: bool,
) -> Map {
    for layer in stem {
        x = reference_layer(weights, &x, layer, tf);
    }
    for block in blocks {
        let residual = x.clone();
        for layer in block {
            x = reference_layer(weights, &x, layer, tf);
        }
        if block[1].stride == 1 && x.channels == residual.channels {
            for (out, skip) in x.values.iter_mut().zip(residual.values) {
                *out += skip;
            }
        }
    }
    reference_layer(weights, &x, tail, tf)
}

#[test]
fn mobilenet_v2_preserves_depthwise_logits_and_tensorflow_padding_at_odd_and_even_sizes() {
    for tf in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let (weights, stem, blocks, tail) = fixture(!tf);
        let cfg = json!({
            "model_type":"mobilenet_v2", "architectures":["MobileNetV2ForImageClassification"],
            "depth_multiplier":0.05, "depth_divisible_by":1, "min_depth":1, "expand_ratio":2,
            "finegrained_output":false, "first_layer_is_expansion":tf, "hidden_act":"relu6",
            "tf_padding":tf, "num_channels":3, "output_stride":32, "layer_norm_eps":0.001,
            "dtype":"float32", "num_labels":LABELS,
        });
        let key = |n: &str| {
            if n.starts_with("classifier.") {
                n.to_owned()
            } else {
                format!("mobilenet_v2.{n}")
            }
        };
        write_mapped_checkpoint(root.path(), &weights, &cfg, |n| Some(key(n)), &[]);
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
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
        for conv in imported
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Conv")
        {
            if tf {
                assert!(
                    matches!(conv.attr("auto_pad"), Some(Attribute::String(pad)) if pad.as_slice() == b"SAME_UPPER")
                );
                assert!(conv.attr("pads").is_none());
            } else {
                assert!(conv.attr("auto_pad").is_none());
                assert!(conv.attr("pads").is_some());
            }
        }
        for (name, tensor) in &weights {
            let bound = imported.weights.named_initializer(&key(name)).unwrap();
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
        let feature = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(feature.layout, ImageFeatureLayout::Nchw { channels: TAIL });
        assert!(
            feature
                .weights
                .named_initializer("classifier.weight")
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
            for (h, w) in [(31, 33), (32, 34)] {
                let pixels: Vec<_> = (0..3 * h * w)
                    .map(|i| ((i * 13 + 5) % 29) as f32 * 0.08 - 0.95)
                    .collect();
                let in_tensor = Tensor::from_f32(&[1, 3, h, w], &pixels).unwrap();
                let expected = reference(
                    &weights,
                    Map {
                        channels: 3,
                        h,
                        w,
                        values: pixels,
                    },
                    &stem,
                    &blocks,
                    &tail,
                    tf,
                );
                let area = expected.h * expected.w;
                let pool: Vec<_> = expected
                    .values
                    .chunks_exact(area)
                    .map(|row| row.iter().sum::<f32>() / area as f32)
                    .collect();
                let logits = linear(&weights, "classifier", &pool);
                let output = session.run(&[("pixel_values", &in_tensor)]).unwrap();
                let feature = feature_session
                    .run(&[("pixel_values", &in_tensor)])
                    .unwrap();
                assert_eq!(output[0].shape, [1, LABELS]);
                assert_eq!(feature[0].shape, [1, TAIL, expected.h, expected.w]);
                for (got, want) in [
                    (output[0].to_vec_f32(), logits),
                    (feature[0].to_vec_f32(), expected.values),
                ] {
                    assert_eq!(got.len(), want.len());
                    for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (a - b).abs() < 5e-4,
                            "{opt}, tf_padding={tf}, {h}x{w}, value[{i}]: Native={a} scalar={b}"
                        );
                    }
                }
            }
        }
    }
}
