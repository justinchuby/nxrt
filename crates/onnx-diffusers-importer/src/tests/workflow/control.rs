use super::*;

fn adapter(path: &Path) -> Result<TempDir> {
    let dir = tempdir()?;
    let mut config: Value = read_json(&path.join("unet/config.json"), Limits::default())?;
    config["_class_name"] = json!("ControlNetModel");
    config["conditioning_embedding_out_channels"] = json!([2, 4]);
    config.as_object_mut().unwrap().remove("up_block_types");
    write(dir.path(), "config.json", config);
    let bytes = fs::read(path.join("unet/diffusion_pytorch_model.safetensors"))?;
    let end = 8 + u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    let header: BTreeMap<String, Value> = serde_json::from_slice(&bytes[8..end])?;
    named_weights(
        &dir.path().join("diffusion_pytorch_model.safetensors"),
        "F32",
        |_, n| unet::data(n),
        |tensor| {
            for (key, t) in &header {
                if ["conv_in.", "time_embedding.", "down_blocks.", "mid_block."]
                    .iter()
                    .any(|p| key.starts_with(p))
                {
                    let dims: Vec<usize> = serde_json::from_value(t["shape"].clone()).unwrap();
                    tensor(key, &dims);
                }
            }
            let mut conv = |name: &str, out, input, k| {
                tensor(&format!("{name}.weight"), &[out, input, k, k]);
                tensor(&format!("{name}.bias"), &[out]);
            };
            for (name, out, input) in [
                ("conv_in", 2, 3),
                ("blocks.0", 2, 2),
                ("blocks.1", 4, 2),
                ("conv_out", 4, 4),
            ] {
                conv(&format!("controlnet_cond_embedding.{name}"), out, input, 3);
            }
            for (i, c) in [4, 4, 4, 8].into_iter().enumerate() {
                conv(&format!("controlnet_down_blocks.{i}"), c, c, 1);
            }
            conv("controlnet_mid_block", 8, 8, 1);
        },
    );
    Ok(dir)
}

#[test]
fn controlnet_reuses_image_and_preserves_zero_scale() -> Result<()> {
    let root = snapshot(false);
    let path = root.path();
    write_clip_tokenizers(path)?;
    let control = adapter(path)?;
    let options = || {
        let mut o = media_options(NoiseInput::Supplied, 1, 3);
        o.guidance_scale = Some(7.5);
        o.max_output_pixels = 120;
        o
    };
    let model = import_controlnet(path, control.path(), Arc::new(Admission), options())?;
    let mut engine = package(control.path(), model)?;
    let mut base = package(
        path,
        import_diffusers(path, Arc::new(Admission), options())?,
    )?;
    for (b, h, w, guidance) in [(1, 3, 5, 7.5), (2, 5, 3, 1.)] {
        let request = || -> Result<_> {
            Ok(
                PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(
                    "ab".into(),
                )))
                .with_input(
                    "noise",
                    Tensor::from_slice_f32(&data((b * 4 * h * w) as usize), &[b, 4, h, w])?,
                )
                .with_input("guidance_scale", Tensor::from_slice_f32(&[guidance], &[])?),
            )
        };
        let controlled = |scale, pixel| -> Result<_> {
            Ok(request()?
                .with_input(
                    "control_image",
                    Tensor::from_slice_f32(
                        &vec![pixel; (b * 12 * h * w) as usize],
                        &[b, 3, h * 2, w * 2],
                    )?,
                )
                .with_input("control_scale", Tensor::from_slice_f32(&[scale], &[])?))
        };
        let image = |e: &mut Engine, req| -> Result<_> {
            Ok(e.run_pipeline_outputs(req)?
                .aggregate("image")
                .unwrap()
                .to_vec_f32()?)
        };
        assert!(image(&mut engine, request()?).is_err());
        let bad = request()?.with_input(
            "control_image",
            Tensor::from_slice_f32(&[0.; 12], &[1, 3, 2, 2])?,
        );
        assert!(image(&mut engine, bad).is_err());
        let original = image(&mut base, request()?)?;
        assert_eq!(image(&mut engine, controlled(0., 0.25)?)?, original);
        let altered = image(&mut engine, controlled(1., 0.25)?)?;
        assert_ne!(altered, original);
        assert_ne!(image(&mut engine, controlled(1., 0.75)?)?, altered);
        let counts = engine.component_invocations();
        assert_eq!(counts["control_image_encoder"], 1);
        assert_eq!(counts["control_rows"], 1);
        assert_eq!(counts["controlnet"], counts["unet"]);
        assert_eq!(counts["unet"], 3);
    }
    Ok(())
}

#[test]
fn controlnet_rejects_incompatible_geometry_before_mapping() -> Result<()> {
    let base = snapshot(false);
    write_clip_tokenizers(base.path())?;
    let dir = adapter(base.path())?;
    let config: Value = read_json(&dir.path().join("config.json"), Limits::default())?;
    for (key, value) in [
        ("block_out_channels", json!([4, 16])),
        ("conditioning_embedding_out_channels", json!([4])),
        ("controlnet_conditioning_channel_order", json!("bgr")),
    ] {
        let mut bad = config.clone();
        bad[key] = value;
        write(dir.path(), "config.json", bad);
        assert!(
            import_controlnet(
                base.path(),
                dir.path(),
                Arc::new(Admission),
                media_options(NoiseInput::Supplied, 1, 3)
            )
            .is_err(),
            "{key}"
        );
    }
    Ok(())
}
