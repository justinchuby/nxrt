use super::{
    Admission, SourceTensor, Weights, linear,
    segformer::{Grid, LABELS, WIDTHS, config, fixture, legacy_key, stage_reference},
    write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_segformer_segmentation_checkpoint};
use serde_json::{Value, json};
use std::sync::Arc;

const DECODER: usize = 3;

fn segmentation_config() -> Value {
    let mut cfg = config(true);
    cfg["architectures"] = json!(["SegformerForSemanticSegmentation"]);
    cfg["decoder_hidden_size"] = json!(DECODER);
    cfg
}

fn segmentation_weights() -> Weights {
    let mut w = fixture(WIDTHS, false);
    w.remove("classifier.weight");
    w.remove("classifier.bias");
    let mut seed = 0x8652fc71u32;
    let mut tensor = |name, shape: Vec<usize>| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as f32 * (0.74 / 255.) - 0.37
            })
            .collect();
        w.insert(name, SourceTensor { shape, values });
    };
    for (i, width) in WIDTHS.into_iter().enumerate() {
        tensor(
            format!("decode_head.linear_projections.{i}.proj.weight"),
            vec![DECODER, width],
        );
        tensor(
            format!("decode_head.linear_projections.{i}.proj.bias"),
            vec![DECODER],
        );
    }
    tensor(
        "decode_head.linear_fuse.weight".into(),
        vec![DECODER, DECODER * WIDTHS.len(), 1, 1],
    );
    tensor(
        "decode_head.classifier.weight".into(),
        vec![LABELS, DECODER, 1, 1],
    );
    tensor("decode_head.classifier.bias".into(), vec![LABELS]);
    for (key, values) in [
        ("weight", vec![0.9, -1.3, 0.7]),
        ("bias", vec![0.09, -0.07, 0.14]),
        ("running_mean", vec![-0.3, 0.6, -0.09]),
        ("running_var", vec![0.7, 1.8, 0.4]),
    ] {
        w.insert(
            format!("decode_head.batch_norm.{key}"),
            SourceTensor {
                shape: vec![DECODER],
                values,
            },
        );
    }
    w
}

fn bilinear(src: &Grid, output: [usize; 2]) -> Vec<Vec<f32>> {
    let coords = |i: usize, n: usize, size: usize| {
        let center = ((i as f32 + 0.5) * size as f32 / n as f32 - 0.5).clamp(0., (size - 1) as f32);
        (
            center.floor() as usize,
            center.ceil() as usize,
            center.fract(),
        )
    };
    let mut rows = Vec::new();
    for y in 0..output[0] {
        let (y0, y1, dy) = coords(y, output[0], src.h);
        for x in 0..output[1] {
            let (x0, x1, dx) = coords(x, output[1], src.w);
            rows.push(
                (0..DECODER)
                    .map(|c| {
                        let top = src.rows[y0 * src.w + x0][c] * (1. - dx)
                            + src.rows[y0 * src.w + x1][c] * dx;
                        let bottom = src.rows[y1 * src.w + x0][c] * (1. - dx)
                            + src.rows[y1 * src.w + x1][c] * dx;
                        top * (1. - dy) + bottom * dy
                    })
                    .collect(),
            );
        }
    }
    rows
}

fn reference(w: &Weights, pixels: &[f32], h: usize, width: usize) -> ([usize; 2], Vec<f32>) {
    let stages = stage_reference(w, pixels, h, width, WIDTHS, 1e-5, false);
    let shape = [stages[0].h, stages[0].w];
    let resized: Vec<_> = stages
        .into_iter()
        .enumerate()
        .map(|(i, mut g)| {
            g.rows = g
                .rows
                .iter()
                .map(|x| linear(w, &format!("decode_head.linear_projections.{i}.proj"), x))
                .collect();
            bilinear(&g, shape)
        })
        .collect();
    let scale = &w["decode_head.batch_norm.weight"].values;
    let bias = &w["decode_head.batch_norm.bias"].values;
    let mean = &w["decode_head.batch_norm.running_mean"].values;
    let variance = &w["decode_head.batch_norm.running_var"].values;
    let fuse = &w["decode_head.linear_fuse.weight"].values;
    let rows: Vec<_> = (0..shape[0] * shape[1])
        .map(|t| {
            let x: Vec<_> = resized
                .iter()
                .rev()
                .flat_map(|stage| stage[t].iter().copied())
                .collect();
            let normalized: Vec<_> = fuse
                .chunks_exact(x.len())
                .enumerate()
                .map(|(c, taps)| {
                    let sum = taps.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
                    (((sum - mean[c]) / (variance[c] + 1e-5).sqrt()) * scale[c] + bias[c]).max(0.)
                })
                .collect();
            linear(w, "decode_head.classifier", &normalized)
        })
        .collect();
    let chw = (0..LABELS)
        .flat_map(|c| rows.iter().map(move |row| row[c]))
        .collect();
    (shape, chw)
}

#[test]
fn segformer_segmentation_matches_multiscale_head_on_rectangles() {
    let w = segmentation_weights();
    for legacy in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let source_key = |key: &str| {
            if legacy {
                legacy_key(key).replace("decode_head.linear_projections.", "decode_head.linear_c.")
            } else {
                key.into()
            }
        };
        write_mapped_checkpoint(
            dir.path(),
            &w,
            &segmentation_config(),
            |key| Some(source_key(key)),
            &[],
        );
        let model = import_segformer_segmentation_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("legacy={legacy}: {e:#}"));
        assert_eq!(model.num_labels, LABELS);
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(model.graph.nodes().values().all(|n| n.is_default_domain()));
        for key in [
            "decode_head.linear_projections.1.proj.weight",
            "decode_head.linear_fuse.weight",
            "decode_head.batch_norm.running_var",
        ] {
            let initializer = model.weights.named_initializer(&source_key(key)).unwrap();
            let weight = initializer.weight();
            assert!(model.weights.external_mmap_provenance(weight).is_some());
            let expected: Vec<_> = w[key].values.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(model.weights.bytes(weight).unwrap(), expected.as_slice());
        }
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "logits");
            for (h, width) in [(7, 11), (11, 6)] {
                let pixels: Vec<_> = (0..2 * h * width)
                    .map(|i| (i as f32 * 0.37).cos() - 0.19)
                    .collect();
                let (shape, expected) = reference(&w, &pixels, h, width);
                let input = Tensor::from_f32(&[1, 2, h, width], &pixels).unwrap();
                let output = session.run(&[("pixel_values", &input)]).unwrap();
                assert_eq!(output[0].shape, [1, LABELS, shape[0], shape[1]]);
                for (a, b) in output[0].to_vec_f32().into_iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "legacy={legacy} {opt} {h}x{width}: {a} != {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn segformer_segmentation_rejects_nonspatial_and_mixed_head_layouts() {
    let dir = tempfile::tempdir().unwrap();
    let w = segmentation_weights();
    let import = || {
        import_segformer_segmentation_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("invalid segmentation checkpoint was accepted")
    };
    let mut cfg = segmentation_config();
    cfg["reshape_last_stage"] = json!(false);
    write_mapped_checkpoint(dir.path(), &w, &cfg, |key| Some(key.into()), &[]);
    let error = import();
    assert!(
        format!("{error:#}").contains("requires reshape_last_stage=true"),
        "{error:#}"
    );

    write_mapped_checkpoint(
        dir.path(),
        &w,
        &segmentation_config(),
        |key| Some(key.into()),
        &[("decode_head.linear_c.0.proj.weight", &[1], &[0.])],
    );
    let error = import();
    assert!(
        format!("{error:#}").contains("one original projection namespace"),
        "{error:#}"
    );
    write_mapped_checkpoint(
        dir.path(),
        &w,
        &segmentation_config(),
        |key| Some(key.into()),
        &[("decode_head.batch_norm.num_batches_tracked", &[], &[0.])],
    );
    let error = import();
    assert!(
        format!("{error:#}").contains("scalar Int64 BatchNorm counter"),
        "{error:#}"
    );
}
