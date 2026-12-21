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
    }
}
