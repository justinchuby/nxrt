use super::{Admission, SourceTensor, Weights, linear, norm, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_decision_transformer_checkpoint};
use serde_json::json;
use std::{num::NonZeroUsize, sync::Arc};

const HIDDEN: usize = 3;
const EPS: f32 = 1e-5;

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let mut put = |name: &str, shape: &[usize], values: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        weights.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values: values.to_vec(),
            },
        );
    };
    put(
        "embed_timestep.weight",
        &[4, HIDDEN],
        &[0., 0., 0., 0.1, 0.4, -0.5, 0.3, -0.2, 0.6, -0.23, 0., 0.17],
    );
    let positions: Vec<_> = (0..12 * HIDDEN)
        .map(|i| (i as f32 * 0.43).cos() * 0.12)
        .collect();
    put("encoder.wpe.weight", &[12, HIDDEN], &positions);
    for (name, width, values, bias) in [
        (
            "embed_return",
            1,
            &[1., -0.2, 0.7][..],
            &[0.2, 0.4, -0.6][..],
        ),
        (
            "embed_state",
            2,
            &[0.2, -0.3, 0.3, -0.8, 0.7, 0.1],
            &[-0.1, 0.2, 0.3],
        ),
        ("embed_action", 1, &[-1., 0.4, 0.2], &[0.3, -0.14, 0.08]),
    ] {
        put(&format!("{name}.weight"), &[HIDDEN, width], values);
        put(&format!("{name}.bias"), &[HIDDEN], bias);
    }
    for name in [
        "embed_ln",
        "encoder.h.0.ln_1",
        "encoder.h.0.ln_2",
        "encoder.ln_f",
    ] {
        put(&format!("{name}.weight"), &[HIDDEN], &[1.; HIDDEN]);
        put(&format!("{name}.bias"), &[HIDDEN], &[0.; HIDDEN]);
    }
    let mut qkv = [0.; 27];
    qkv[7] = -0.7;
    qkv[15] = 0.9;
    qkv[26] = 0.5;
    put("encoder.h.0.attn.c_attn.weight", &[3, 9], &qkv);
    put("encoder.h.0.attn.c_attn.bias", &[9], &[0.; 9]);
    put(
        "encoder.h.0.attn.c_proj.weight",
        &[3, 3],
        &[1., 0., 0., 0., 1., 0., 0., 0., 1.],
    );
    put("encoder.h.0.attn.c_proj.bias", &[3], &[0.; 3]);
    for role in ["c_fc", "c_proj"] {
        put(&format!("encoder.h.0.mlp.{role}.weight"), &[3, 3], &[0.; 9]);
        put(&format!("encoder.h.0.mlp.{role}.bias"), &[3], &[0.; 3]);
    }
    for (name, out, weight, bias) in [
        (
            "predict_state",
            2,
            &[0.2, 0.3, -0.8, -0.4, 0.5, -0.3][..],
            &[0.16, -0.13][..],
        ),
        ("predict_action.0", 1, &[0.93, -0.86, 0.72], &[-0.27]),
        ("predict_return", 1, &[0.37, -0.23, 0.42], &[0.08]),
    ] {
        put(&format!("{name}.weight"), &[out, HIDDEN], weight);
        put(&format!("{name}.bias"), &[out], bias);
    }
    weights
}

#[test]
fn decision_transformer_preserves_causal_triplets_and_rejects_invalid_timeline() {
    let root = tempfile::tempdir().unwrap();
    let w = fixture();
    let config = json!({
        "model_type":"decision_transformer", "dtype":"float32", "architectures":["DecisionTransformerModel"],
        "state_dim":2, "act_dim":1, "hidden_size":3, "max_ep_len":4, "vocab_size":1,
        "n_positions":12, "n_layer":1, "n_head":1, "n_inner":3, "action_tanh":true,
    });
    write_mapped_checkpoint(root.path(), &w, &config, |k| Some(k.into()), &[]);
    let options = ImportOptions {
        context_limit: NonZeroUsize::new(3),
        ..Default::default()
    };
    let model = import_decision_transformer_checkpoint(root.path(), Arc::new(Admission), options)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.max_steps, 3);
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert!(
        model
            .graph
            .nodes()
            .values()
            .all(|node| node.is_default_domain())
    );
    let qkv = model
        .weights
        .named_initializer("encoder.h.0.attn.c_attn.weight")
        .unwrap();
    assert_eq!(qkv.weight().dims(), [3, 9]);
    assert!(
        model
            .weights
            .external_mmap_provenance(qkv.weight())
            .is_some()
    );

    let states = [0.2, -0.3, 0.4, 0.9, -0.5, 0.1];
    let actions = [0.8, -0.7, 0.4];
    let returns = [0.35, -0.14, 0.53];
    let time = [0, 3, 2];
    let keep = [1, 0, 1];
    let mut rows = Vec::new();
    for i in 0..3 {
        let time_row = &w["embed_timestep.weight"].values[time[i] * HIDDEN..(time[i] + 1) * HIDDEN];
        for (role, input) in [
            ("embed_return", &returns[i..i + 1]),
            ("embed_state", &states[2 * i..2 * i + 2]),
            ("embed_action", &actions[i..i + 1]),
        ] {
            let mut x = linear(&w, role, input);
            for (x, t) in x.iter_mut().zip(time_row) {
                *x += t;
            }
            let mut x = norm(&w, "embed_ln", &x, EPS);
            for (x, p) in x.iter_mut().zip(&w["encoder.wpe.weight"].values) {
                *x += p;
            }
            rows.push(x);
        }
    }
    let values: Vec<_> = rows
        .iter()
        .map(|x| {
            let n = norm(&w, "encoder.h.0.ln_1", x, EPS);
            [0.9 * n[1], -0.7 * n[0], 0.5 * n[2]]
        })
        .collect();
    let expected_rows: Vec<_> = rows
        .into_iter()
        .enumerate()
        .map(|(i, mut row)| {
            let keys: Vec<_> = (0..=i).filter(|k| keep[k / 3] != 0).collect();
            for (c, x) in row.iter_mut().enumerate() {
                *x += keys.iter().map(|&k| values[k][c]).sum::<f32>() / keys.len() as f32;
            }
            norm(&w, "encoder.ln_f", &row, EPS)
        })
        .collect();
    let mut expected = [expected_rows.concat(), Vec::new(), Vec::new(), Vec::new()];
    for chunk in expected_rows.chunks_exact(3) {
        expected[1].extend(linear(&w, "predict_state", &chunk[2]));
        expected[2].extend(
            linear(&w, "predict_action.0", &chunk[1])
                .into_iter()
                .map(f32::tanh),
        );
        expected[3].extend(linear(&w, "predict_return", &chunk[2]));
    }
    for opt in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(model.graph.clone(), model.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", opt)
            .build()
            .unwrap();
        let run = |session: &mut InferenceSession,
                   n: usize,
                   state: &[f32],
                   action: &[f32],
                   ret: &[f32],
                   time: &[i64],
                   mask: &[i64]| {
            let state = Tensor::from_f32(&[1, n, 2], state).unwrap();
            let action = Tensor::from_f32(&[1, n, 1], action).unwrap();
            let ret = Tensor::from_f32(&[1, n, 1], ret).unwrap();
            let time = Tensor::from_i64(&[1, n], time).unwrap();
            let mask = Tensor::from_i64(&[1, n], mask).unwrap();
            session
                .run(&[
                    ("states", &state),
                    ("actions", &action),
                    ("returns_to_go", &ret),
                    ("timesteps", &time),
                    ("attention_mask", &mask),
                ])
                .map_err(Box::new)
        };
        let outputs = run(
            &mut session,
            3,
            &states,
            &actions,
            &returns,
            &[0, 3, 2],
            &keep,
        )
        .unwrap();
        assert_eq!(
            outputs
                .iter()
                .map(|t| t.shape.as_slice())
                .collect::<Vec<_>>(),
            [&[1, 9, 3], &[1, 3, 2], &[1, 3, 1], &[1, 3, 1]]
        );
        for (result, expected) in outputs.iter().zip(&expected) {
            for (a, &b) in result.to_vec_f32().into_iter().zip(expected) {
                assert!((a - b).abs() < 5e-5, "{opt}: {a} != {b}");
            }
        }
        assert!(
            run(
                &mut session,
                3,
                &states,
                &actions,
                &returns,
                &[0, -1, 2],
                &keep
            )
            .is_err()
        );
        assert!(
            run(
                &mut session,
                4,
                &[0.; 8],
                &[0.; 4],
                &[0.; 4],
                &[0, 1, 2, 3],
                &[1; 4]
            )
            .is_err()
        );
    }
}
