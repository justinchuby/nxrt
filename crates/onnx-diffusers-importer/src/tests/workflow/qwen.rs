use super::*;
use PackedImageModel::{QwenImage, QwenImage21};
// CPU Diffusers 0fe91f0. The 2.1 reference has a three-token text prefix
// followed by two target slots, each expanding to four packed tokens.
#[test]
fn native_centered_image_streams() -> Result<()> {
    let mut comparisons = References::default();
    for (model, rows, expected) in [
        (
            QwenImage,
            2,
            &[
                -0.327524, -0.739884, 0.305484, -0.027782, -0.223471, -0.811804, 0.192661,
                -0.076257, -0.118294, -0.901344, 0.078924, -0.102977, -0.059175, -1.000677,
                0.031737, -0.006902, -0.173078, -1.202282, 0.131049, 0.208222, -0.303989, -0.75626,
                0.279183, -0.035826, -0.198434, -0.832016, 0.163712, -0.080836, -0.098968,
                -0.924846, 0.058056, -0.090647,
            ][..],
        ),
        (
            QwenImage,
            4,
            &[
                -0.327198, -0.740044, 0.305307, -0.02833, -0.223619, -0.81156, 0.192574, -0.07555,
                -0.117741, -0.901904, 0.078691, -0.103995, -0.058753, -1.001518, 0.03176,
                -0.007552, -0.172979, -1.203201, 0.131328, 0.20768, -0.303858, -0.756272, 0.278838,
                -0.035949, -0.198422, -0.832263, 0.163673, -0.080005, -0.098717, -0.92576,
                0.058251, -0.090172,
            ][..],
        ),
        (
            QwenImage21,
            2,
            &[
                -0.373347, 0.189012, -0.904288, 0.709324, -0.48317, 0.708423, -0.599087, 0.944766,
                -0.414141, 0.246302, -0.866403, 0.769912, -0.513085, 0.68947, 1.218825, -0.599388,
                -0.407378, 1.013821, 1.244886, -0.893334, -0.734451, 0.879056, 0.698997, 0.043202,
                -0.418323, 1.02064, 0.228736, -0.062302, 0.195601, -0.075924, -0.290311, 0.295795,
                -0.497412, 0.744003, 1.226061, -0.64966, -0.296796, 1.075321, 1.193073, -1.011346,
                -0.76765, 1.135781, 0.694635, 0.079661,
            ][..],
        ),
        (
            QwenImage21,
            4,
            &[
                -0.373347, 0.189012, -0.904288, 0.709324, -0.48317, 0.708423, -0.599087, 0.944766,
                -0.414141, 0.246302, -0.866403, 0.769912, -0.499646, 0.6726, 1.211101, -0.587167,
                -0.349768, 0.921439, 1.220718, -0.858748, -0.736044, 0.88282, 0.697839, 0.049515,
                -0.420309, 1.013568, 0.233184, -0.060128, 0.204898, -0.100916, -0.303541, 0.287001,
                -0.485196, 0.726933, 1.220774, -0.638138, -0.268991, 1.023303, 1.181108, -0.990988,
                -0.774383, 1.110198, 0.70313, 0.104115,
            ][..],
        ),
    ] {
        let prefix = model == QwenImage21;
        let root = super::super::flow::packed_checkpoint(false, model);
        let dir = root.path().join("transformer");
        let build = |columns| {
            model.import(
                &dir,
                FlowGeometry {
                    batch: 1,
                    text_tokens: 3,
                    rows,
                    columns,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let component = build(8 / rows)?;
        crate::tests::quality::assert_clean(&component.graph);
        if prefix {
            let mut causal = 0;
            for node in component
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Attention")
            {
                assert_eq!(node.inputs().len(), 3);
                if node.attr("is_causal").and_then(nxrt_ir::Attribute::as_int) == Some(1) {
                    causal += 1;
                }
            }
            assert_eq!(causal, 2);
        }
        let mut engine = package(root.path(), component.into_transformer()?)?;
        let mut run = |time: f32, x: &[f32], text: &[f32]| -> Result<Vec<f32>> {
            let req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input("sample", Tensor::from_slice_f32(x, &[1, 8, 4])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(text, &[1, 3, 10])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[time], &[1])?);
            Ok(engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?)
        };
        let x = values(32);
        let text = values(30);
        let y = run(0.43, &x, &text)?;
        assert_eq!(y.len(), expected.len());
        comparisons.compare(
            &y,
            expected,
            2e-5,
            format_args!("prefix {prefix} rows {rows}"),
        );
        if prefix {
            let changed = run(0.72, &x, &text)?;
            assert_eq!(&y[..12], &changed[..12]);
            assert_ne!(&y[12..], &changed[12..]);
            let mut later = text.clone();
            later[20..].fill(1.);
            let changed = run(0.43, &x, &later)?;
            assert_eq!(&y[..8], &changed[..8]);
            assert_ne!(&y[8..12], &changed[8..12]);
            let changed = run(0.43, &[1.; 32], &text)?;
            assert_eq!(&y[..12], &changed[..12]);
        }
        let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
        for (key, bad) in [
            ("axes_dims_rope", json!([1, 3, 4])),
            ("in_channels", json!(2)),
            ("use_layer3d_rope", json!(true)),
        ] {
            let mut changed = cfg.clone();
            changed[key] = bad;
            write(&dir, "config.json", changed);
            assert!(build(8 / rows).is_err(), "{key}");
        }
    }
    comparisons.finish()
}
