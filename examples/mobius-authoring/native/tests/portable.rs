use std::{fs, path::PathBuf};

use nxrt_session::{DevicePreference, InferenceSession, Tensor};

#[test]
fn native_cpu_reopens_portable_onnx_without_author_or_importers() {
    let dir = PathBuf::from(std::env::var_os("MOBIUS_CONFORMANCE_ARTIFACTS").unwrap());
    let gate = Tensor::from_f32(&[2], &[-1., 2.]).unwrap();
    let up = Tensor::from_f32(&[2], &[3., 4.]).unwrap();
    for (name, residual) in [("blend.onnx", [-1., 2.]), ("gate.onnx", [0., 0.])] {
        let mut session = InferenceSession::builder()
            .model_bytes(fs::read(dir.join(name)).unwrap())
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let out = session.run(&[("gate", &gate), ("up", &up)]).unwrap();
        let [output] = out.as_slice() else {
            panic!("expected one output in {name}")
        };
        assert_eq!(output.shape, [2]);
        let expected = [
            -3. / (1. + 1_f32.exp()) + residual[0],
            8. / (1. + (-2_f32).exp()) + residual[1],
        ];
        for (actual, expected) in output.to_vec_f32().into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-6,
                "{name}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn native_cpu_reopens_checkpoint_with_only_packaged_external_weights() {
    let dir = PathBuf::from(std::env::var_os("MOBIUS_CONFORMANCE_ARTIFACTS").unwrap());
    let mut session = InferenceSession::builder()
        .model(dir.join("portable-checkpoint").join("model.onnx"))
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let tokens = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    let positions = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    let logits = session
        .outputs()
        .iter()
        .position(|port| port.name == "logits")
        .unwrap();
    let result = session
        .run(&[("input_ids", &tokens), ("position_ids", &positions)])
        .unwrap();
    assert_eq!(result[logits].shape, [1, 2, 3]);
    let value = 1.25_f32 / (1.25_f32.powi(2) / 2. + 1e-5).sqrt();
    for (actual, expected) in result[logits]
        .to_vec_f32()
        .into_iter()
        .zip([value, 0., value, 0., value, value])
    {
        assert!(
            (actual - expected).abs() < 1e-6,
            "checkpoint: {actual} != {expected}"
        );
    }
}

#[test]
fn reopen_audio_conditioned_decoder_and_replay_cache() {
    let root = PathBuf::from(std::env::var_os("MOBIUS_CONFORMANCE_ARTIFACTS").unwrap());
    let mut session = InferenceSession::builder()
        .model(root.join("audio-decoder/model.onnx"))
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    let mut run = |ids: &[i64], features: &[f32], offset: i64, key: &Tensor, value: &Tensor| {
        let tokens = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
        let audio = Tensor::from_f32(&[1, ids.len(), 2], features).unwrap();
        let pos = Tensor::from_i64(
            &[1, ids.len()],
            &(offset..offset + ids.len() as i64).collect::<Vec<_>>(),
        )
        .unwrap();
        let output = session
            .run(&[
                ("tokens", &tokens),
                ("audio_features", &audio),
                ("positions", &pos),
                ("past_key_values.0.key", key),
                ("past_key_values.0.value", value),
            ])
            .unwrap();
        names
            .iter()
            .cloned()
            .zip(output)
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let empty = Tensor::from_f32(&[1, 1, 0, 2], &[]).unwrap();
    let first = run(&[0], &[0., 0.5], 0, &empty, &empty);
    let key = "present.0.key";
    let value = "present.0.value";
    let next = run(&[1], &[0.25, 0.], 1, &first[key], &first[value]);
    let whole = run(&[0, 1], &[0., 0.5, 0.25, 0.], 0, &empty, &empty);
    for name in [key, value] {
        assert_eq!(next[name].shape, [1, 1, 2, 2]);
        assert_eq!(next[name].to_vec_f32(), [1., 0.5, 0.25, 1.]);
        assert_eq!(next[name].to_vec_f32(), whole[name].to_vec_f32());
    }
    let split = [first["logits"].to_vec_f32(), next["logits"].to_vec_f32()].concat();
    assert_eq!(split.len(), 6);
    assert_eq!(whole["logits"].shape, [1, 2, 3]);
    for (a, b) in split.into_iter().zip(whole["logits"].to_vec_f32()) {
        assert!((a - b).abs() < 1e-5, "split {a} versus full {b}");
    }
}

#[test]
fn hand_off_standard_feedback_to_a_guarded_session() {
    let dir = PathBuf::from(std::env::var_os("MOBIUS_CONFORMANCE_ARTIFACTS").unwrap());
    let cpu = || InferenceSession::builder().device(DevicePreference::Cpu);
    let mut prefill = cpu().model(dir.join("feedback.onnx")).build().unwrap();
    let (graph, weights) =
        nxrt_loader::load_model_ir_with_weights(dir.join("feedback.onnx"), &Default::default())
            .unwrap();
    let feedback = nxrt_session::state::KvBinding {
        past: graph.inputs()[..2].try_into().unwrap(),
        present: Some(graph.outputs()[1..].try_into().unwrap()),
        capacity: 2.try_into().unwrap(),
    };
    let mut decode = cpu().build_kv_graph(graph, weights, &[feedback]).unwrap();
    let data = |v: &[f32]| Tensor::from_f32(&[1, 1, v.len(), 1], v).unwrap();
    let q = data(&[0.]);
    let k = data(&[2.]);
    let v = data(&[7.]);
    let empty = data(&[]);
    let feeds = |key, value| {
        [
            ("past_key_values.0.key", key),
            ("past_key_values.0.value", value),
            ("key", &k),
            ("value", &v),
            ("query", &q),
        ]
    };
    let first = prefill.run(&feeds(&empty, &empty)).unwrap();
    drop(prefill);
    let second = decode.run(&feeds(&first[1], &first[2])).unwrap();
    assert_eq!(second[0].to_vec_f32(), [7.]);
    assert_eq!(second[1].to_vec_f32(), [2., 2.]);
    assert_eq!(second[2].to_vec_f32(), [7., 7.]);
    let err = decode.run(&feeds(&second[1], &second[2])).err().unwrap();
    assert!(err.to_string().contains("capacity"), "{err}");
}
