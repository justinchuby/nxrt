use super::{
    Admission, EPSILON, SourceTensor, Weights, gelu_exact, linear, norm, write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_dinov3_convnext_backbone_checkpoint,
    import_image_classification_checkpoint, import_image_feature_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const CHANNELS: usize = 3;
const WIDTHS: [usize; 2] = [2, 3];
const LABELS: usize = 3;
const STAGE_EPSILON: f32 = 1e-6;

#[derive(Clone, Copy)]
enum Variant {
    V1Plain,
    V1Scaled,
    V2,
}

impl Variant {
    fn prefix(self) -> &'static str {
        if matches!(self, Self::V2) {
            "convnextv2"
        } else {
            "convnext"
        }
    }

    fn key(self, role: &str) -> String {
        format!("{}.{role}", self.prefix())
    }
}

fn fixture(variant: Variant) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0xa9182dc7u32;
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
    put(
        variant.key("embeddings.patch_embeddings.weight"),
        &[WIDTHS[0], CHANNELS, 2, 2],
        0.,
        0.28,
    );
    put(
        variant.key("embeddings.patch_embeddings.bias"),
        &[WIDTHS[0]],
        0.,
        0.15,
    );
    put(
        variant.key("embeddings.layernorm.weight"),
        &[WIDTHS[0]],
        1.,
        0.17,
    );
    put(
        variant.key("embeddings.layernorm.bias"),
        &[WIDTHS[0]],
        0.,
        0.17,
    );
    for (stage, width) in WIDTHS.into_iter().enumerate() {
        let root = variant.key(&format!("encoder.stages.{stage}"));
        if stage != 0 {
            put(
                format!("{root}.downsampling_layer.0.weight"),
                &[WIDTHS[0]],
                1.,
                0.25,
            );
            put(
                format!("{root}.downsampling_layer.0.bias"),
                &[WIDTHS[0]],
                0.,
                0.25,
            );
            put(
                format!("{root}.downsampling_layer.1.weight"),
                &[width, WIDTHS[0], 2, 2],
                0.,
                0.25,
            );
            put(
                format!("{root}.downsampling_layer.1.bias"),
                &[width],
                0.,
                0.25,
            );
        }
        let layer = format!("{root}.layers.0");
        put(
            format!("{layer}.dwconv.weight"),
            &[width, 1, 7, 7],
            0.,
            0.21,
        );
        put(format!("{layer}.dwconv.bias"), &[width], 0., 0.17);
        put(format!("{layer}.layernorm.weight"), &[width], 1., 0.3);
        put(format!("{layer}.layernorm.bias"), &[width], 0., 0.28);
        put(
            format!("{layer}.pwconv1.weight"),
            &[4 * width, width],
            0.,
            0.3,
        );
        put(format!("{layer}.pwconv1.bias"), &[4 * width], 0., 0.28);
        put(
            format!("{layer}.pwconv2.weight"),
            &[width, 4 * width],
            0.,
            0.3,
        );
        put(format!("{layer}.pwconv2.bias"), &[width], 0., 0.28);
        match variant {
            Variant::V1Scaled => put(
                format!("{layer}.layer_scale_parameter"),
                &[width],
                0.6,
                0.42,
            ),
            Variant::V1Plain => {}
            Variant::V2 => {
                put(
                    format!("{layer}.grn.weight"),
                    &[1, 1, 1, 4 * width],
                    0.4,
                    0.45,
                );
                put(format!("{layer}.grn.bias"), &[1, 1, 1, 4 * width], 0., 0.3);
            }
        }
    }
    put(variant.key("layernorm.weight"), &[WIDTHS[1]], 1., 0.15);
    put(variant.key("layernorm.bias"), &[WIDTHS[1]], 0., 0.15);
    put("classifier.weight".into(), &[LABELS, WIDTHS[1]], 0., 0.4);
    put("classifier.bias".into(), &[LABELS], 0., 0.15);
    weights
}

struct Grid {
    h: usize,
    w: usize,
    rows: Vec<Vec<f32>>,
}

fn conv(weights: &Weights, role: &str, x: &Grid, stride: usize, pad: usize, groups: usize) -> Grid {
    let kernel = &weights[&format!("{role}.weight")];
    let [out, inp, k, _] = kernel.shape[..] else {
        panic!("rank-four kernel fixture")
    };
    let bias = &weights[&format!("{role}.bias")].values;
    let h = (x.h + 2 * pad - k) / stride + 1;
    let w = (x.w + 2 * pad - k) / stride + 1;
    let mut rows = vec![vec![0.; out]; h * w];
    for y in 0..h {
        for col in 0..w {
            for (d, &b) in bias.iter().enumerate() {
                let c0 = d / (out / groups) * inp;
                let mut value = b;
                for c in 0..inp {
                    for dy in 0..k {
                        for dx in 0..k {
                            let sy = (y * stride + dy) as isize - pad as isize;
                            let sx = (col * stride + dx) as isize - pad as isize;
                            if (0..x.h as isize).contains(&sy) && (0..x.w as isize).contains(&sx) {
                                value += x.rows[sy as usize * x.w + sx as usize][c0 + c]
                                    * kernel.values[((d * inp + c) * k + dy) * k + dx];
                            }
                        }
                    }
                }
                rows[y * w + col][d] = value;
            }
        }
    }
    Grid { h, w, rows }
}

fn norm_grid(weights: &Weights, role: &str, x: &mut Grid) {
    for row in &mut x.rows {
        *row = norm(weights, role, row, STAGE_EPSILON);
    }
}

fn reference(weights: &Weights, variant: Variant, pixels: &[f32], h: usize, w: usize) -> Grid {
    reference_with_stride(weights, variant, pixels, h, w, 2)
}

fn reference_with_stride(
    weights: &Weights,
    variant: Variant,
    pixels: &[f32],
    h: usize,
    w: usize,
    stride: usize,
) -> Grid {
    let input = Grid {
        h,
        w,
        rows: (0..h * w)
            .map(|i| (0..CHANNELS).map(|c| pixels[c * h * w + i]).collect())
            .collect(),
    };
    let mut x = conv(
        weights,
        &variant.key("embeddings.patch_embeddings"),
        &input,
        stride,
        0,
        1,
    );
    norm_grid(weights, &variant.key("embeddings.layernorm"), &mut x);
    for (stage, width) in WIDTHS.into_iter().enumerate() {
        let root = variant.key(&format!("encoder.stages.{stage}"));
        if stage != 0 {
            norm_grid(weights, &format!("{root}.downsampling_layer.0"), &mut x);
            x = conv(
                weights,
                &format!("{root}.downsampling_layer.1"),
                &x,
                2,
                0,
                1,
            );
        }
        let layer = format!("{root}.layers.0");
        let mut y = conv(weights, &format!("{layer}.dwconv"), &x, 1, 3, width);
        norm_grid(weights, &format!("{layer}.layernorm"), &mut y);
        for row in &mut y.rows {
            *row = linear(weights, &format!("{layer}.pwconv1"), row)
                .into_iter()
                .map(gelu_exact)
                .collect();
        }
        if matches!(variant, Variant::V2) {
            let l2: Vec<_> = (0..4 * width)
                .map(|i| y.rows.iter().map(|r| r[i] * r[i]).sum::<f32>().sqrt())
                .collect();
            let mean = l2.iter().sum::<f32>() / l2.len() as f32 + 1e-6;
            let gamma = &weights[&format!("{layer}.grn.weight")].values;
            let beta = &weights[&format!("{layer}.grn.bias")].values;
            for row in &mut y.rows {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = gamma[i] * (*v * (l2[i] / mean)) + beta[i] + *v;
                }
            }
        }
        for (residual, row) in x.rows.iter_mut().zip(y.rows) {
            let y = linear(weights, &format!("{layer}.pwconv2"), &row);
            for (i, (out, v)) in residual.iter_mut().zip(y).enumerate() {
                *out += weights
                    .get(&format!("{layer}.layer_scale_parameter"))
                    .map_or(v, |scale| v * scale.values[i]);
            }
        }
    }
    x
}

fn classify(weights: &Weights, variant: Variant, x: &Grid) -> Vec<f32> {
    let mean: Vec<_> = (0..WIDTHS[1])
        .map(|c| x.rows.iter().map(|row| row[c]).sum::<f32>() / x.rows.len() as f32)
        .collect();
    linear(
        weights,
        "classifier",
        &norm(weights, &variant.key("layernorm"), &mean, EPSILON),
    )
}

#[test]
fn dinov3_convnext_preserves_tokens_pooling_and_backbone_stage_selection() {
    let variant = Variant::V1Scaled;
    let mut weights = fixture(variant);
    let stem = weights
        .get_mut("convnext.embeddings.patch_embeddings.weight")
        .unwrap();
    stem.shape[2..].copy_from_slice(&[4, 4]);
    while stem.values.len() < stem.shape.iter().product() {
        stem.values.extend_from_within(..);
    }
    let (h, w) = (11, 17);
    let pixels: Vec<_> = (0..CHANNELS * h * w)
        .map(|i| (i as f32 * 0.37).sin() - 0.14)
        .collect();
    let reference = reference_with_stride(&weights, variant, &pixels, h, w, 4);
    let input = Tensor::from_f32(&[1, CHANNELS, h, w], &pixels).unwrap();
    let final_name = "convnext.layernorm";
    let width = WIDTHS[1];
    let mean: Vec<_> = (0..width)
        .map(|c| reference.rows.iter().map(|row| row[c]).sum::<f32>() / reference.rows.len() as f32)
        .collect();
    let pooled = norm(&weights, final_name, &mean, STAGE_EPSILON);
    let tokens: Vec<_> = pooled
        .iter()
        .copied()
        .chain(
            reference
                .rows
                .iter()
                .flat_map(|row| norm(&weights, final_name, row, STAGE_EPSILON)),
        )
        .collect();
    let final_grid: Vec<_> = (0..width)
        .flat_map(|c| reference.rows.iter().map(move |row| row[c]))
        .collect();
    let close = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        for (&a, &b) in a.iter().zip(b) {
            assert!((a - b).abs() < 5e-5, "{a} != {b}");
        }
    };
    for backbone in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let architecture = if backbone {
            "DINOv3ConvNextBackbone"
        } else {
            "DINOv3ConvNextModel"
        };
        let config = json!({
            "model_type":"dinov3_convnext", "architectures":[architecture], "dtype":"float32",
            "num_channels":CHANNELS, "hidden_sizes":WIDTHS, "depths":[1,1],
            "out_features":["stem","stage2"], "out_indices":[0,-1],
        });
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config,
            |key| {
                let key = key.strip_prefix("convnext.")?;
                if let Some(suffix) = key.strip_prefix("layernorm.") {
                    return (!backbone).then(|| format!("layer_norm.{suffix}"));
                }
                let key = if let Some(suffix) = key.strip_prefix("embeddings.patch_embeddings.") {
                    format!("stages.0.downsample_layers.0.{suffix}")
                } else if let Some(suffix) = key.strip_prefix("embeddings.layernorm.") {
                    format!("stages.0.downsample_layers.1.{suffix}")
                } else {
                    key.strip_prefix("encoder.")?
                        .replace(".downsampling_layer.", ".downsample_layers.")
                        .replace(".dwconv.", ".depthwise_conv.")
                        .replace(".layernorm.", ".layer_norm.")
                        .replace(".pwconv1.", ".pointwise_conv1.")
                        .replace(".pwconv2.", ".pointwise_conv2.")
                        .replace(".layer_scale_parameter", ".gamma")
                };
                Some(if backbone {
                    format!("model.{key}")
                } else {
                    key
                })
            },
            &[],
        );
        let admission = Arc::new(Admission);
        let (graph, weights) = if backbone {
            let model = import_dinov3_convnext_backbone_checkpoint(
                root.path(),
                admission,
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(model.stages, [0, 2]);
            (model.graph, model.weights)
        } else {
            let model =
                import_image_feature_checkpoint(root.path(), admission, ImportOptions::default())
                    .unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(
                model.layout,
                ImageFeatureLayout::DynamicTokens { hidden_size: width }
            );
            (model.graph, model.weights)
        };
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|node| node.is_default_domain()));
        let key = if backbone {
            "model.stages.0.layers.0.gamma"
        } else {
            "stages.0.layers.0.gamma"
        };
        let gamma = weights.named_initializer(key).unwrap();
        assert!(weights.external_mmap_provenance(gamma.weight()).is_some());
        let mut session = InferenceSession::builder()
            .model_graph(graph, weights)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let outputs = session.run(&[("pixel_values", &input)]).unwrap();
        let names: Vec<_> = session.outputs().iter().map(|o| o.name.as_str()).collect();
        if backbone {
            assert_eq!(names, ["feature_map_stem", "feature_map_stage2"]);
            assert_eq!(outputs[0].shape, [1, CHANNELS, h, w]);
            assert_eq!(outputs[1].shape, [1, width, reference.h, reference.w]);
            close(&outputs[0].to_vec_f32(), &pixels);
            close(&outputs[1].to_vec_f32(), &final_grid);
        } else {
            assert_eq!(names, ["hidden_states", "pooler_output"]);
            assert_eq!(outputs[0].shape, [1, 1 + reference.h * reference.w, width]);
            assert_eq!(outputs[1].shape, [1, width]);
            close(&outputs[0].to_vec_f32(), &tokens);
            close(&outputs[1].to_vec_f32(), &pooled);
        }
    }
}

#[test]
fn convnext_layer_scale_and_v2_response_normalization_match_native() {
    for variant in [Variant::V1Plain, Variant::V1Scaled, Variant::V2] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(variant);
        let v2 = matches!(variant, Variant::V2);
        let mut cfg = json!({
            "model_type":variant.prefix(),
            "architectures":[if v2 {"ConvNextV2ForImageClassification"} else {"ConvNextForImageClassification"}],
            "depths":[1,1], "hidden_sizes":WIDTHS, "num_channels":CHANNELS, "num_stages":2,
            "patch_size":2, "image_size":11, "hidden_act":"gelu", "layer_norm_eps":EPSILON,
            "dtype":"float32", "num_labels":LABELS,
        });
        if !v2 {
            cfg["layer_scale_init_value"] = json!(if matches!(variant, Variant::V1Scaled) {
                1e-6
            } else {
                0.
            });
        }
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
        let feature_path = if v2 {
            cfg["architectures"] = json!(["ConvNextV2Model"]);
            write_mapped_checkpoint(
                bare.path(),
                &w,
                &cfg,
                |name| name.strip_prefix("convnextv2.").map(str::to_owned),
                &[],
            );
            bare.path()
        } else {
            root.path()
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
                channels: WIDTHS[1]
            }
        );
        assert!(
            feature
                .weights
                .named_initializer("classifier.weight")
                .is_none()
        );
        let norm_key = if v2 {
            "layernorm.weight".into()
        } else {
            variant.key("layernorm.weight")
        };
        assert!(feature.weights.named_initializer(&norm_key).is_none());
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
            for (h, width) in [(9, 13), (12, 14)] {
                let pixels: Vec<_> = (0..CHANNELS * h * width)
                    .map(|i| ((i * 13 + 5) % 29) as f32 * 0.07 - 0.85)
                    .collect();
                let input = Tensor::from_f32(&[1, CHANNELS, h, width], &pixels).unwrap();
                let expected_map = reference(&w, variant, &pixels, h, width);
                let expected = classify(&w, variant, &expected_map);
                let output = session.run(&[("pixel_values", &input)]).unwrap();
                let [output] = output.as_slice() else {
                    panic!("expected one ConvNeXt classifier output")
                };
                assert_eq!(output.shape, [1, LABELS]);
                for (i, (&a, &b)) in output.to_vec_f32().iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{} {opt} classifier[{i}]: Native={a} scalar={b}",
                        variant.prefix()
                    );
                }
                let feature = feature_session.run(&[("pixel_values", &input)]).unwrap();
                let [feature] = feature.as_slice() else {
                    panic!("expected one ConvNeXt feature map")
                };
                assert_eq!(
                    feature.shape,
                    [1, WIDTHS[1], expected_map.h, expected_map.w]
                );
                let nchw =
                    (0..WIDTHS[1]).flat_map(|c| expected_map.rows.iter().map(move |row| row[c]));
                let values = feature.to_vec_f32();
                assert_eq!(values.len(), WIDTHS[1] * expected_map.h * expected_map.w);
                for (i, (&a, b)) in values.iter().zip(nchw).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{} {opt} feature[{i}]: Native={a} scalar={b}",
                        variant.prefix()
                    );
                }
            }
        }
    }
}
