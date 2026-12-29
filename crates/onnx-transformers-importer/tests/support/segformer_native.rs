use super::{Admission, SourceTensor, Weights, gelu_exact, linear, norm, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, sync::Arc};

pub(super) const LABELS: usize = 3;
pub(super) const WIDTHS: [usize; 2] = [4, 5];
const HEADS: [usize; 2] = [2, 2];
const DEPTHS: [usize; 2] = [1, 2];
const PATCH: [usize; 2] = [3, 2];
const REDUCTION: [usize; 2] = [2, 1];

pub(super) fn config(reshape_last_stage: bool) -> Value {
    json!({
        "model_type": "segformer",
        "architectures": ["SegformerForImageClassification"],
        "dtype": "float32",
        "num_channels": 2,
        "num_encoder_blocks": 2,
        "depths": DEPTHS,
        "hidden_sizes": WIDTHS,
        "patch_sizes": PATCH,
        "strides": [2, 2],
        "sr_ratios": REDUCTION,
        "num_attention_heads": HEADS,
        "mlp_ratios": [2, 2],
        "num_labels": LABELS,
        "reshape_last_stage": reshape_last_stage,
        "layer_norm_eps": 0.1,
        "hidden_dropout_prob": 0.2,
        "attention_probs_dropout_prob": 0.15,
        "drop_path_rate": 0.1
    })
}

pub(super) fn legacy_key(name: &str) -> String {
    let Some(rest) = name.strip_prefix("segformer.stages.") else {
        return name.to_owned();
    };
    let (stage, rest) = rest.split_once('.').unwrap();
    if let Some(rest) = rest.strip_prefix("patch_embeddings.") {
        format!("segformer.encoder.patch_embeddings.{stage}.{rest}")
    } else if let Some(param) = rest.strip_prefix("layer_norm.") {
        format!("segformer.encoder.layer_norm.{stage}.{param}")
    } else {
        let (block, rest) = rest
            .strip_prefix("blocks.")
            .unwrap()
            .split_once('.')
            .unwrap();
        let (stem, parameter) = rest.rsplit_once('.').unwrap();
        let old = match stem {
            "attention.q_proj" => "attention.self.query",
            "attention.k_proj" => "attention.self.key",
            "attention.v_proj" => "attention.self.value",
            "attention.o_proj" => "attention.output.dense",
            "attention.sequence_reduction.sequence_reduction" => "attention.self.sr",
            "attention.sequence_reduction.layer_norm" => "attention.self.layer_norm",
            "layernorm_before" => "layer_norm_1",
            "layernorm_after" => "layer_norm_2",
            "mlp.fc1" => "mlp.dense1",
            "mlp.fc2" => "mlp.dense2",
            other => other,
        };
        format!("segformer.encoder.block.{stage}.{block}.{old}.{parameter}")
    }
}

pub(super) fn fixture(widths: [usize; 2], adaptive: bool) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0x59d3_146au32;
    let mut affine = |name: &str, shape: &[usize]| {
        let center = if shape.len() == 1 { 1. } else { 0. };
        for (role, shape, center, radius) in [
            ("weight", shape, center, 0.35),
            ("bias", &shape[..1], 0., 0.22),
        ] {
            let values = (0..shape.iter().product())
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    center + (state >> 24) as f32 * (2. * radius / 255.) - radius
                })
                .collect();
            weights.insert(
                format!("{name}.{role}"),
                SourceTensor {
                    shape: shape.to_vec(),
                    values,
                },
            );
        }
    };
    let mut input = 2;
    for (i, &width) in widths.iter().enumerate() {
        let root = format!("segformer.stages.{i}");
        let patch = PATCH[i];
        let ratio = if adaptive { 1 } else { REDUCTION[i] };
        let projected = (width / HEADS[i]) * HEADS[i];
        affine(
            &format!("{root}.patch_embeddings.proj"),
            &[width, input, patch, patch],
        );
        affine(&format!("{root}.patch_embeddings.layer_norm"), &[width]);
        affine(&format!("{root}.layer_norm"), &[width]);
        for j in 0..DEPTHS[i] {
            let b = format!("{root}.blocks.{j}");
            affine(&format!("{b}.layernorm_before"), &[width]);
            affine(&format!("{b}.layernorm_after"), &[width]);
            for name in ["q_proj", "k_proj", "v_proj"] {
                affine(&format!("{b}.attention.{name}"), &[projected, width]);
            }
            affine(&format!("{b}.attention.o_proj"), &[width, projected]);
            if adaptive || ratio > 1 {
                let r = format!("{b}.attention.sequence_reduction");
                affine(
                    &format!("{r}.sequence_reduction"),
                    &[width, width, ratio, ratio],
                );
                affine(&format!("{r}.layer_norm"), &[width]);
            }
            affine(&format!("{b}.mlp.fc1"), &[2 * width, width]);
            affine(&format!("{b}.mlp.dwconv.dwconv"), &[2 * width, 1, 3, 3]);
            affine(&format!("{b}.mlp.fc2"), &[width, 2 * width]);
        }
        input = width;
    }
    affine("classifier", &[LABELS, input]);
    weights
}

#[derive(Clone)]
pub(super) struct Grid {
    pub(super) h: usize,
    pub(super) w: usize,
    pub(super) rows: Vec<Vec<f32>>,
}

impl Grid {
    fn map(&self, mut forward: impl FnMut(&[f32]) -> Vec<f32>) -> Self {
        Self {
            h: self.h,
            w: self.w,
            rows: self.rows.iter().map(|row| forward(row)).collect(),
        }
    }

    fn norm(&self, weights: &Weights, stem: &str, epsilon: f32) -> Self {
        self.map(|x| norm(weights, stem, x, epsilon))
    }

    fn residual(&self, rhs: &Self) -> Self {
        let rows = self
            .rows
            .iter()
            .zip(&rhs.rows)
            .map(|(x, y)| x.iter().zip(y).map(|(x, y)| x + y).collect())
            .collect();
        Self {
            h: self.h,
            w: self.w,
            rows,
        }
    }

    fn conv(
        &self,
        weights: &Weights,
        stem: &str,
        stride: usize,
        pad: usize,
        groups: usize,
    ) -> Self {
        let weight = &weights[&format!("{stem}.weight")];
        let [out, inp, k, _] = weight.shape[..] else {
            panic!("expected rank-four convolution fixture");
        };
        assert_eq!(self.rows[0].len(), inp * groups);
        let bias = &weights[&format!("{stem}.bias")].values;
        let h = (self.h + 2 * pad - k) / stride + 1;
        let w = (self.w + 2 * pad - k) / stride + 1;
        let mut rows = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let mut row = bias.clone();
                for (o, acc) in row.iter_mut().enumerate() {
                    let start = o / (out / groups) * inp;
                    for j in 0..inp {
                        for ky in 0..k {
                            for kx in 0..k {
                                let sy = (y * stride + ky).checked_sub(pad);
                                let sx = (x * stride + kx).checked_sub(pad);
                                if let Some((sy, sx)) =
                                    sy.zip(sx).filter(|&(sy, sx)| sy < self.h && sx < self.w)
                                {
                                    *acc += self.rows[sy * self.w + sx][start + j]
                                        * weight.values[((o * inp + j) * k + ky) * k + kx];
                                }
                            }
                        }
                    }
                }
                rows.push(row);
            }
        }
        Self { h, w, rows }
    }

    fn adaptive_average(&self, h: usize, w: usize) -> Self {
        let mut rows = Vec::new();
        for y in 0..h {
            let ys = y * self.h / h;
            let ye = ((y + 1) * self.h).div_ceil(h);
            for x in 0..w {
                let xs = x * self.w / w;
                let xe = ((x + 1) * self.w).div_ceil(w);
                let mut row = vec![0.; self.rows[0].len()];
                for iy in ys..ye {
                    for ix in xs..xe {
                        for (dst, src) in row.iter_mut().zip(&self.rows[iy * self.w + ix]) {
                            *dst += src;
                        }
                    }
                }
                row.iter_mut()
                    .for_each(|v| *v /= ((ye - ys) * (xe - xs)) as f32);
                rows.push(row);
            }
        }
        Self { h, w, rows }
    }
}

fn attention(
    w: &Weights,
    x: &Grid,
    stem: &str,
    heads: usize,
    ratio: usize,
    epsilon: f32,
    adaptive: bool,
) -> Grid {
    let r = format!("{stem}.sequence_reduction");
    let kv = if adaptive {
        x.adaptive_average(7, 7)
            .conv(w, &format!("{r}.sequence_reduction"), 1, 0, 1)
            .norm(w, &format!("{r}.layer_norm"), epsilon)
            .map(|row| row.iter().copied().map(gelu_exact).collect())
    } else if ratio > 1 {
        x.conv(w, &format!("{r}.sequence_reduction"), ratio, 0, 1)
            .norm(w, &format!("{r}.layer_norm"), epsilon)
    } else {
        x.clone()
    };
    let k = kv.map(|row| linear(w, &format!("{stem}.k_proj"), row));
    let v = kv.map(|row| linear(w, &format!("{stem}.v_proj"), row));
    x.map(|row| {
        let q = linear(w, &format!("{stem}.q_proj"), row);
        let d = q.len() / heads;
        let mut context = vec![0.; q.len()];
        for head in 0..heads {
            let range = head * d..(head + 1) * d;
            let scores: Vec<_> = k
                .rows
                .iter()
                .map(|key| {
                    q[range.clone()]
                        .iter()
                        .zip(&key[range.clone()])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        / (d as f32).sqrt()
                })
                .collect();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let factors: Vec<_> = scores.iter().map(|score| (score - peak).exp()).collect();
            let sum = factors.iter().sum::<f32>();
            for (p, value) in factors.iter().zip(&v.rows) {
                for c in range.clone() {
                    context[c] += (p / sum) * value[c];
                }
            }
        }
        linear(w, &format!("{stem}.o_proj"), &context)
    })
}

pub(super) fn stage_reference(
    weights: &Weights,
    pix: &[f32],
    h: usize,
    w: usize,
    widths: [usize; 2],
    epsilon: f32,
    adaptive: bool,
) -> Vec<Grid> {
    let rows = (0..h * w).map(|i| vec![pix[i], pix[h * w + i]]).collect();
    let mut x = Grid { h, w, rows };
    let mut stages = Vec::new();
    for (i, &depth) in DEPTHS.iter().enumerate() {
        let stage = format!("segformer.stages.{i}");
        let patch = format!("{stage}.patch_embeddings");
        x = x
            .conv(weights, &format!("{patch}.proj"), 2, PATCH[i] / 2, 1)
            .norm(weights, &format!("{patch}.layer_norm"), epsilon);
        for j in 0..depth {
            let block = format!("{stage}.blocks.{j}");
            let before = x.norm(weights, &format!("{block}.layernorm_before"), epsilon);
            let mix = attention(
                weights,
                &before,
                &format!("{block}.attention"),
                HEADS[i],
                REDUCTION[i],
                epsilon,
                adaptive,
            );
            x = x.residual(&mix);
            let inner = 2 * widths[i];
            let expanded = x
                .norm(weights, &format!("{block}.layernorm_after"), epsilon)
                .map(|row| {
                    let mut y = linear(weights, &format!("{block}.mlp.fc1"), row);
                    if adaptive {
                        y.iter_mut().for_each(|x| *x = x.max(0.));
                    }
                    y
                });
            let spatial =
                expanded.conv(weights, &format!("{block}.mlp.dwconv.dwconv"), 1, 1, inner);
            let out = spatial.map(|row| {
                let act: Vec<_> = row.iter().copied().map(gelu_exact).collect();
                linear(weights, &format!("{block}.mlp.fc2"), &act)
            });
            x = x.residual(&out);
        }
        x = x.norm(weights, &format!("{stage}.layer_norm"), epsilon);
        stages.push(x.clone());
    }
    stages
}

fn feature_reference(
    weights: &Weights,
    pix: &[f32],
    h: usize,
    w: usize,
    widths: [usize; 2],
    epsilon: f32,
    adaptive: bool,
) -> Grid {
    stage_reference(weights, pix, h, w, widths, epsilon, adaptive)
        .pop()
        .unwrap()
}

fn reference(
    weights: &Weights,
    pix: &[f32],
    h: usize,
    w: usize,
    widths: [usize; 2],
    epsilon: f32,
    adaptive: bool,
) -> Vec<f32> {
    let x = feature_reference(weights, pix, h, w, widths, epsilon, adaptive);
    let pooled: Vec<_> = (0..x.rows[0].len())
        .map(|c| x.rows.iter().map(|row| row[c]).sum::<f32>() / x.rows.len() as f32)
        .collect();
    linear(weights, "classifier", &pooled)
}

#[test]
fn segformer_classifier_matches_scalar_on_rectangular_grids() {
    let fixture = fixture(WIDTHS, false);
    for legacy in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let key = |k: &str| if legacy { legacy_key(k) } else { k.to_owned() };
        write_mapped_checkpoint(
            root.path(),
            &fixture,
            &config(legacy),
            |k| Some(key(k)),
            &[],
        );
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.num_labels, LABELS);
        assert!(imported.pixel_dimensions.is_none());
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );

        // The reduced key/value grid remains a single attention per block.
        assert_eq!(
            imported
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Attention")
                .count(),
            DEPTHS.iter().sum::<usize>()
        );

        let bytes = fs::read(root.path().join("model.safetensors")).unwrap();
        let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..data]).unwrap();
        for (name, tensor) in &fixture {
            let orig = key(name);
            let weights = &imported.weights;
            let entry = weights.named_initializer(&orig).unwrap();
            let weight = entry.weight();
            let start = header[&orig]["data_offsets"][0].as_u64().unwrap() as usize + data;
            let len = tensor.values.len() * 4;
            assert_eq!(weight.dtype(), DataType::Float32);
            assert_eq!(weight.dims(), tensor.shape);
            let (_, offset, count) = weights.external_mmap_provenance(weight).unwrap();
            assert_eq!((offset, count), (start, len), "{orig}");
            assert_eq!(weights.bytes(weight).unwrap(), &bytes[start..start + len]);
        }

        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(optimization))
                .build()
                .unwrap();
            for (h, w) in [(7, 11), (6, 9)] {
                let pixels: Vec<_> = (0..2 * h * w)
                    .map(|i| ((i * 13 + 7) % 31) as f32 * 0.063 - 0.97)
                    .collect();
                let expected = reference(&fixture, &pixels, h, w, WIDTHS, 1e-5, false);
                let input = Tensor::from_f32(&[1, 2, h, w], &pixels).unwrap();
                let output = session.run(&[("pixel_values", &input)]).unwrap();
                assert_eq!(output[0].shape, [1, LABELS]);
                for (i, (&a, &b)) in output[0].to_vec_f32().iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "{optimization}, legacy={legacy}, {h}x{w}, logit {i}: Native={a}, scalar={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn segformer_rejects_unsupported_source_profiles_and_mixed_keys() {
    let root = tempfile::tempdir().unwrap();
    let import = || {
        import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("unsupported SegFormer must fail")
    };
    for (field, value, message) in [
        (
            "architectures",
            json!(["SegformerForSemanticSegmentation"]),
            "image classifier",
        ),
        ("sr_ratios", json!([0, 1]), "sr_ratio=0"),
        ("dtype", json!("float16"), "dtype=float32"),
        ("output_attentions", json!(true), "logits only"),
        (
            "linear_attention",
            json!(true),
            "does not use adaptive pooling",
        ),
    ] {
        let mut cfg = config(true);
        cfg[field] = value;
        fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let error = import();
        assert!(format!("{error:#}").contains(message), "{error:#}");
    }
    write_mapped_checkpoint(
        root.path(),
        &fixture(WIDTHS, false),
        &config(true),
        |k| Some(k.to_owned()),
        &[(
            "segformer.encoder.patch_embeddings.0.proj.weight",
            &[1],
            &[0.],
        )],
    );
    let error = import();
    assert!(
        format!("{error:#}").contains("unmixed source namespace"),
        "{error:#}"
    );
}

const PVT_WIDTHS: [usize; 2] = [4, 6];
const PVT_EPSILON: f32 = 0.07;

fn pvt_config(qkv_bias: bool) -> Value {
    let mut cfg = config(true);
    cfg["model_type"] = json!("pvt_v2");
    cfg["architectures"] = json!(["PvtV2ForImageClassification"]);
    cfg["hidden_sizes"] = json!(PVT_WIDTHS);
    cfg["layer_norm_eps"] = json!(PVT_EPSILON);
    cfg["qkv_bias"] = json!(qkv_bias);
    cfg["linear_attention"] = json!(false);
    cfg["image_size"] = json!({"height": 7, "width": 11});
    cfg["stage_names"] = json!(["stage1", "stage2"]);
    cfg["out_features"] = json!(["stage2"]);
    cfg["out_indices"] = json!([1]);
    cfg
}

fn pvt_key(name: &str) -> String {
    let Some(rest) = name.strip_prefix("segformer.stages.") else {
        return name.to_owned();
    };
    let (stage, rest) = rest.split_once('.').unwrap();
    let prefix = format!("pvt_v2.encoder.layers.{stage}");
    if let Some(rest) = rest.strip_prefix("patch_embeddings.") {
        return format!("{prefix}.patch_embedding.{rest}");
    }
    let Some(rest) = rest.strip_prefix("blocks.") else {
        return format!("{prefix}.{rest}");
    };
    let (block, rest) = rest.split_once('.').unwrap();
    let (stem, parameter) = rest.rsplit_once('.').unwrap();
    let source = match stem {
        "attention.q_proj" => "attention.query",
        "attention.k_proj" => "attention.key",
        "attention.v_proj" => "attention.value",
        "attention.o_proj" => "attention.proj",
        "attention.sequence_reduction.sequence_reduction" => "attention.spatial_reduction",
        "attention.sequence_reduction.layer_norm" => "attention.layer_norm",
        "layernorm_before" => "layer_norm_1",
        "layernorm_after" => "layer_norm_2",
        "mlp.fc1" => "mlp.dense1",
        "mlp.fc2" => "mlp.dense2",
        other => other,
    };
    format!("{prefix}.blocks.{block}.{source}.{parameter}")
}

#[test]
fn pvt_v2_classifier_preserves_qkv_bias_and_configured_norm() {
    let is_qkv_bias = |key: &str| {
        ["q_proj", "k_proj", "v_proj"]
            .iter()
            .any(|stem| key.ends_with(&format!(".attention.{stem}.bias")))
    };
    for qkv_bias in [false, true] {
        let mut w = fixture(PVT_WIDTHS, false);
        if !qkv_bias {
            for (key, tensor) in &mut w {
                if is_qkv_bias(key) {
                    tensor.values.fill(0.);
                }
            }
        }
        let root = tempfile::tempdir().unwrap();
        write_mapped_checkpoint(
            root.path(),
            &w,
            &pvt_config(qkv_bias),
            |k| (qkv_bias || !is_qkv_bias(k)).then(|| pvt_key(k)),
            &[],
        );
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(imported.pixel_dimensions.is_none());
        assert_eq!(imported.num_labels, LABELS);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        for key in [
            "segformer.stages.0.blocks.0.attention.q_proj.weight",
            "segformer.stages.0.blocks.0.attention.q_proj.bias",
            "segformer.stages.0.blocks.0.attention.sequence_reduction.sequence_reduction.weight",
        ] {
            let initializer = imported.weights.named_initializer(&pvt_key(key));
            if !qkv_bias && is_qkv_bias(key) {
                assert!(initializer.is_none());
            } else {
                let initializer = initializer.unwrap();
                let weight = initializer.weight();
                let expected: Vec<_> = w[key].values.iter().flat_map(|x| x.to_le_bytes()).collect();
                assert_eq!(imported.weights.bytes(weight).unwrap(), expected.as_slice());
                assert!(imported.weights.external_mmap_provenance(weight).is_some());
            }
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(optimization))
                .build()
                .unwrap();
            for (h, width) in [(7, 11), (6, 9)] {
                let pixels: Vec<_> = (0..2 * h * width)
                    .map(|i| (i as f32 * 0.53).cos() - 0.17)
                    .collect();
                let expected = reference(&w, &pixels, h, width, PVT_WIDTHS, PVT_EPSILON, false);
                let input = Tensor::from_f32(&[1, 2, h, width], &pixels).unwrap();
                let output = session.run(&[("pixel_values", &input)]).unwrap();
                assert_eq!(output[0].shape, [1, LABELS]);
                for (a, b) in output[0].to_vec_f32().into_iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "PVT v2 {optimization} bias={qkv_bias} {h}x{width}: {a} != {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn pvt_v2_classifier_rejects_invalid_source_geometry() {
    let root = tempfile::tempdir().unwrap();
    for (field, value, message) in [
        (
            "hidden_sizes",
            json!([4, 5]),
            "must be divisible by num_attention_heads",
        ),
        ("layer_norm_eps", json!(0.), "finite and positive"),
        (
            "architectures",
            json!(["PvtV2Model"]),
            "PvtV2ForImageClassification",
        ),
    ] {
        let mut cfg = pvt_config(true);
        cfg[field] = value;
        fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let Err(err) = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("accepted unsupported PVT v2 configuration: {message}");
        };
        assert!(format!("{err:#}").contains(message), "{err:#}");
    }
}

#[test]
fn pvt_v2_linear_matches_overlapping_adaptive_windows_and_activation_order() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = pvt_config(true);
    cfg["linear_attention"] = json!(true);
    cfg["sr_ratios"] = json!([0, 19]);
    let w = fixture(PVT_WIDTHS, true);
    write_mapped_checkpoint(root.path(), &w, &cfg, |key| Some(pvt_key(key)), &[]);
    let model = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert!(model.graph.nodes().values().all(|n| n.is_default_domain()));
    assert!(model.pixel_dimensions.is_none());
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(model.graph.clone(), model.weights.clone())
            .execution_provider(crate::cpu_for_test(optimization))
            .build()
            .unwrap();
        // The first input is smaller than the 7x7 target after the patch stem.
        // The second has a 9x11 non-divisible stage-one grid.
        for (h, width) in [(7, 9), (17, 21)] {
            let pixels: Vec<_> = (0..2 * h * width)
                .map(|i| (i as f32 * 0.41).sin() - 0.16)
                .collect();
            let expected = reference(&w, &pixels, h, width, PVT_WIDTHS, PVT_EPSILON, true);
            let input = Tensor::from_f32(&[1, 2, h, width], &pixels).unwrap();
            let out = session.run(&[("pixel_values", &input)]).unwrap();
            assert_eq!(out[0].shape, [1, LABELS]);
            for (a, b) in out[0].to_vec_f32().into_iter().zip(expected) {
                assert!(
                    (a - b).abs() < 5e-5,
                    "PVT v2 linear {optimization} {h}x{width}: {a} != {b}"
                );
            }
        }
    }
}

#[test]
fn pvt_v2_linear_requires_pointwise_reduction_weights() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = pvt_config(true);
    cfg["linear_attention"] = json!(true);
    write_mapped_checkpoint(
        root.path(),
        &fixture(PVT_WIDTHS, false),
        &cfg,
        |key| Some(pvt_key(key)),
        &[],
    );
    let Err(err) = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    ) else {
        panic!("accepted strided convolution weights for adaptive pooling");
    };
    let text = format!("{err:#}");
    assert!(
        text.contains("attention.spatial_reduction.weight") && text.contains("[4, 4, 1, 1]"),
        "{text}"
    );
}

#[test]
fn spatial_reduction_features_keep_the_original_layout_without_classifier() {
    enum Checkpoint {
        Segformer {
            legacy: bool,
            wrapped: bool,
            tokens: bool,
        },
        PvtV2 {
            wrapped: bool,
            adaptive: bool,
        },
    }

    for checkpoint in [
        Checkpoint::Segformer {
            legacy: true,
            wrapped: false,
            tokens: true,
        },
        Checkpoint::Segformer {
            legacy: false,
            wrapped: true,
            tokens: false,
        },
        Checkpoint::PvtV2 {
            wrapped: false,
            adaptive: false,
        },
        Checkpoint::PvtV2 {
            wrapped: true,
            adaptive: true,
        },
    ] {
        let (cfg, prefix, wrapped, tokens, widths, epsilon, adaptive) = match checkpoint {
            Checkpoint::Segformer {
                wrapped, tokens, ..
            } => {
                let mut cfg = config(!tokens);
                if !wrapped {
                    cfg["architectures"] = json!(["SegformerModel"]);
                }
                (cfg, "segformer.", wrapped, tokens, WIDTHS, 1e-5, false)
            }
            Checkpoint::PvtV2 { wrapped, adaptive } => {
                let mut cfg = pvt_config(true);
                if !wrapped {
                    cfg["architectures"] = json!(["PvtV2Model"]);
                }
                cfg["reshape_last_stage"] = json!(false);
                cfg["linear_attention"] = json!(adaptive);
                (
                    cfg,
                    "pvt_v2.",
                    wrapped,
                    false,
                    PVT_WIDTHS,
                    PVT_EPSILON,
                    adaptive,
                )
            }
        };
        let root = tempfile::tempdir().unwrap();
        let weights = fixture(widths, adaptive);
        let key = |name: &str| {
            let name = match checkpoint {
                Checkpoint::Segformer { legacy: true, .. } => legacy_key(name),
                Checkpoint::Segformer { legacy: false, .. } => name.to_owned(),
                Checkpoint::PvtV2 { .. } => pvt_key(name),
            };
            if wrapped {
                name
            } else {
                name.strip_prefix(prefix).unwrap_or(&name).to_owned()
            }
        };
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &cfg,
            |name| (wrapped || !name.starts_with("classifier.")).then(|| key(name)),
            &[],
        );
        let imported = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{prefix} wrapped={wrapped}: {e:#}"));
        let hidden = widths[1];
        assert_eq!(
            imported.layout,
            if tokens {
                ImageFeatureLayout::DynamicTokens {
                    hidden_size: hidden,
                }
            } else {
                ImageFeatureLayout::Nchw { channels: hidden }
            }
        );
        assert!(imported.pixel_dimensions.is_none());
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert!(
            imported
                .weights
                .named_initializer("classifier.weight")
                .is_none()
        );
        assert!(
            imported
                .weights
                .named_initializer("classifier.bias")
                .is_none()
        );
        let name = key("segformer.stages.1.layer_norm.weight");
        let retained = imported.weights.named_initializer(&name).unwrap();
        assert!(
            imported
                .weights
                .external_mmap_provenance(retained.weight())
                .is_some()
        );
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(optimization))
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "hidden_states");
            for (h, w) in [(7, 11), (11, 6)] {
                let pixels: Vec<_> = (0..2 * h * w)
                    .map(|i| (i as f32 * 0.41).cos() - 0.16)
                    .collect();
                let expected =
                    feature_reference(&weights, &pixels, h, w, widths, epsilon, adaptive);
                let shape = if tokens {
                    vec![1, expected.h * expected.w, hidden]
                } else {
                    vec![1, hidden, expected.h, expected.w]
                };
                let input = Tensor::from_f32(&[1, 2, h, w], &pixels).unwrap();
                let got = session.run(&[("pixel_values", &input)]).unwrap();
                assert_eq!(got[0].shape, shape);
                let expected: Vec<_> = if tokens {
                    expected.rows.into_iter().flatten().collect()
                } else {
                    (0..hidden)
                        .flat_map(|c| expected.rows.iter().map(move |row| row[c]))
                        .collect()
                };
                for (a, b) in got[0].to_vec_f32().into_iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "{prefix} {optimization} wrapped={wrapped}, {h}x{w}: {a} != {b}"
                    );
                }
            }
        }
    }
}
