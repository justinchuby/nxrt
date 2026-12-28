use super::*;
pub(super) fn weights(t: &mut refiners::TensorWriter<'_>) {
    t("motion_encoder.motion_synthesis_weight", &[8, 3]);
    t("face_encoder.padding_tokens", &[1, 1, 1, 16]);
    for (n, shape, act) in [
        ("conv_in", &[4, 3, 1, 1], true),
        ("res_blocks.0.conv1", &[4, 4, 3, 3], true),
        ("res_blocks.0.conv2", &[5, 4, 3, 3], true),
        ("res_blocks.0.conv_skip", &[5, 4, 1, 1], false),
        ("conv_out", &[6, 5, 4, 4], false),
    ] {
        t(&format!("motion_encoder.{n}.weight"), shape);
        if act {
            t(&format!("motion_encoder.{n}.act_fn.bias"), &shape[..1]);
        }
    }
    for i in 0..2 {
        for k in ["q", "k"] {
            t(&format!("face_adapter.{i}.norm_{k}.weight"), &[8]);
        }
    }
    let mut pair = |n: &str, s: &[usize]| {
        t(&format!("{n}.weight"), s);
        t(&format!("{n}.bias"), &s[..1]);
    };
    pair("pose_patch_embedding", &[16, 2, 1, 2, 2]);
    for j in 0..5 {
        pair(
            &format!("motion_encoder.motion_network.{j}"),
            &[if j == 4 { 3 } else { 6 }, 6],
        );
    }
    pair("face_encoder.conv1_local", &[12, 8, 3]);
    for k in ["conv2", "conv3"] {
        pair(&format!("face_encoder.{k}"), &[6, 6, 3]);
    }
    pair("face_encoder.out_proj", &[16, 6]);
    for i in 0..2 {
        for k in ["q", "k", "v", "out"] {
            pair(&format!("face_adapter.{i}.to_{k}"), &[16, 16]);
        }
    }
}

// Diffusers 0fe91f03 CPU eval. Five RGB frames in chunks of three and two.
// Clear the face, then the pose to catch disconnected conditioning paths.
#[test]
fn pose_and_face_video() -> Result<()> {
    let references: [[f32; 48]; 3] = [
        [
            -0.524452, 1.523773, -0.396649, 1.421674, 0.06811, 0.027655, -0.150472, -0.111353,
            -0.576153, 1.583105, -0.487369, 1.623549, 0.083428, 0.000588, 0.018118, -0.095311,
            -0.742816, 1.37017, -0.866308, 1.435635, 0.383461, 0.407438, 0.489926, 0.364671,
            -0.867858, 1.379083, -0.996558, 1.535092, 0.456695, 0.245032, 0.624242, 0.373776,
            -0.821516, 1.26085, -0.84011, 1.395075, 0.450917, 0.335739, 0.583869, 0.406668,
            -0.754186, 1.291848, -0.856126, 1.399786, 0.303395, 0.311928, 0.448182, 0.273616,
        ],
        [
            -0.524599, 1.524205, -0.396807, 1.422153, 0.068347, 0.027718, -0.150224, -0.111282,
            -0.576301, 1.583543, -0.487528, 1.624028, 0.083675, 0.00064, 0.018377, -0.095249,
            -0.747137, 1.357746, -0.869426, 1.424928, 0.385978, 0.413621, 0.491499, 0.370881,
            -0.87196, 1.369868, -0.998961, 1.524582, 0.459279, 0.253399, 0.625052, 0.380101,
            -0.824748, 1.253698, -0.843235, 1.386124, 0.452437, 0.341138, 0.584366, 0.411743,
            -0.757471, 1.284192, -0.859644, 1.393271, 0.305558, 0.316939, 0.450125, 0.27984,
        ],
        [
            -0.518775, 1.523009, -0.390977, 1.421128, 0.063685, 0.023549, -0.154508, -0.115295,
            -0.570385, 1.582971, -0.481701, 1.623634, 0.078505, -0.002763, 0.013263, -0.098703,
            -0.709143, 1.337989, -0.82029, 1.410401, 0.353362, 0.376744, 0.451911, 0.303164,
            -0.885831, 1.41865, -1.011693, 1.537441, 0.482912, 0.274161, 0.659589, 0.407885,
            -0.87162, 1.301596, -0.831001, 1.358077, 0.442075, 0.368733, 0.542349, 0.410952,
            -0.756353, 1.326137, -0.870877, 1.452388, 0.332535, 0.278348, 0.464899, 0.294616,
        ],
    ];
    let model = |face_frames| VideoDenoiser::WanAnimate {
        extent: [3, 4, 4],
        face_frames,
    };
    for chunk in [3, 5] {
        let root = fixture(model(5), 2, true);
        let dir = root.path().join("transformer");
        let mut cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        cfg["motion_encoder_batch_size"] = json!(chunk);
        if chunk == 5 {
            cfg["in_channels"] = json!(null);
        }
        write(&dir, "config.json", cfg.clone());
        let build = |n| {
            model(n).import(
                &dir,
                1,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build(5)?;
        // Both frame batches share one synthesis basis and one temporal encoder.
        let count = |op: &str| {
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == op)
                .count()
        };
        assert_eq!(count("Conv"), 2 + 3 + 7 * 5usize.div_ceil(chunk));
        assert_eq!(count("Attention"), 8);
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let mut face = values(960);
        let mut pose = values(64);
        for (case, expected) in references.into_iter().enumerate() {
            let req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "sample",
                Tensor::from_slice_f32(&values(384), &[1, 8, 3, 4, 4])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[3.25], &[1])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(5120), &[1, 512, 10])?,
            )
            .with_input(
                "encoder_hidden_states_image",
                Tensor::from_slice_f32(&values(36), &[1, 3, 12])?,
            )
            .with_input(
                "pose_hidden_states",
                Tensor::from_slice_f32(&pose, &[1, 2, 2, 4, 4])?,
            )
            .with_input(
                "face_pixel_values",
                Tensor::from_slice_f32(&face, &[1, 3, 5, 8, 8])?,
            );
            let out = engine.run_pipeline_outputs(req)?;
            let y = out.aggregate("noise_pred").unwrap();
            assert_eq!(y.shape(), &[1, 1, 3, 4, 4]);
            for (i, (a, e)) in y.to_vec_f32()?.iter().zip(expected).enumerate() {
                assert!((a - e).abs() < 5e-5, "{case} {i}: {a} vs {e}");
            }
            if case == 0 {
                face.fill(0.);
            } else {
                pose.fill(0.);
            }
        }
        assert!(build(4).is_err());
        assert!(build(9).is_err());
        for (key, value) in [
            ("motion_encoder_batch_size", 0),
            ("inject_face_latents_blocks", 3),
            ("motion_dim", 9),
            ("motion_encoder_size", 7),
            ("face_encoder_hidden_dim", 8),
        ] {
            let mut bad = cfg.clone();
            bad[key] = json!(value);
            write(&dir, "config.json", bad);
            assert!(build(5).is_err(), "{key}");
        }
    }
    Ok(())
}
