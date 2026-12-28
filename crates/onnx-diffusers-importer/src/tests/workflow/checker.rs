use super::*;

pub(super) fn install(path: &Path, special: f32, ordinary: f32) -> Result<()> {
    let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
    index["safety_checker"] = json!(["stable_diffusion", "StableDiffusionSafetyChecker"]);
    index["feature_extractor"] = json!(["transformers", "CLIPImageProcessor"]);
    index["requires_safety_checker"] = json!(true);
    write(path, "model_index.json", index);
    write(
        path,
        "feature_extractor/preprocessor_config.json",
        json!({"feature_extractor_type":"CLIPFeatureExtractor","size":4,"crop_size":4,"resample":3,"do_resize":true,"do_convert_rgb":true,"do_center_crop":true,"do_normalize":true,"image_mean":[0.48,0.45,0.4],"image_std":[0.26,0.27,0.28]}),
    );
    write(
        path,
        "safety_checker/config.json",
        json!({"architectures":["StableDiffusionSafetyChecker"],"model_type":"clip","torch_dtype":"float32","projection_dim":4,"vision_config_dict":{"patch_size":2},"vision_config":{"model_type":"clip_vision_model","image_size":4,"patch_size":2,"num_channels":3,"hidden_size":8,"intermediate_size":16,"num_attention_heads":2,"num_hidden_layers":1,"hidden_act":"quick_gelu","layer_norm_eps":1e-5}}),
    );
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    let mut add = |name: &str, shape: &[usize], fill: Option<f32>| {
        let start = bytes.len();
        let n = shape.iter().product();
        let values = fill.map_or_else(|| data(n), |v| vec![v; n]);
        bytes.extend(values.into_iter().flat_map(f32::to_le_bytes));
        header.insert(
            name.to_string(),
            json!({"dtype":"F32","shape":shape,"data_offsets":[start,bytes.len()]}),
        );
    };
    for (key, n, t) in [
        ("special_care_embeds", 3, special),
        ("concept_embeds", 17, ordinary),
    ] {
        // Zero vectors give known cosine scores, isolating rounding and the special-care adjustment.
        add(key, &[n, 4], Some(0.));
        add(&format!("{key}_weights"), &[n], Some(t));
    }
    add("visual_projection.weight", &[4, 8], None);
    let mut tower =
        |name: &str, dims: &[usize]| add(&format!("vision_model.vision_model.{name}"), dims, None);
    tower("embeddings.class_embedding", &[8]);
    tower("embeddings.position_embedding.weight", &[5, 8]);
    tower("embeddings.patch_embedding.weight", &[8, 3, 2, 2]);
    for (stem, shape) in [
        ("pre_layrnorm", &[8][..]),
        ("post_layernorm", &[8]),
        ("encoder.layers.0.layer_norm1", &[8]),
        ("encoder.layers.0.layer_norm2", &[8]),
        ("encoder.layers.0.self_attn.q_proj", &[8, 8]),
        ("encoder.layers.0.self_attn.k_proj", &[8, 8]),
        ("encoder.layers.0.self_attn.v_proj", &[8, 8]),
        ("encoder.layers.0.self_attn.out_proj", &[8, 8]),
        ("encoder.layers.0.mlp.fc1", &[16, 8]),
        ("encoder.layers.0.mlp.fc2", &[8, 16]),
    ] {
        tower(&format!("{stem}.weight"), shape);
        tower(&format!("{stem}.bias"), &shape[..1]);
    }
    let header = serde_json::to_vec(&header)?;
    fs::write(
        path.join("safety_checker/model.safetensors"),
        [(header.len() as u64).to_le_bytes().to_vec(), header, bytes].concat(),
    )?;
    Ok(())
}

#[test]
fn declared_checker_filters_before_rgb_publication() -> Result<()> {
    for (special, threshold, flag) in [
        (-0.0004, 0.005, false),
        (-0.0006, 0.005, true),
        (1., -0.1, true),
    ] {
        let root = snapshot(false);
        let path = root.path();
        install(path, special, threshold)?;
        let options = || {
            let mut options = media_options(NoiseInput::Supplied, 1, 2);
            options.max_output_pixels = 180;
            options
        };
        let model = import_token_pipeline(path, Arc::new(Admission), options())?;
        let mut engine = package(path, model)?;
        let request = || -> Result<_> {
            Ok(PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(Vec::new()),
                options: Default::default(),
            })
            .with_input("input_ids", Tensor::from_slice_i64(&[1, 7, 2], &[1, 3])?)
            .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?))
        };
        let result = engine.run_pipeline_outputs(request()?)?;
        assert_eq!(result.aggregate("flagged").unwrap().to_vec_bool()?, [flag]);
        let image = result.aggregate("image").unwrap().to_vec_f32()?;
        assert_eq!(image.len(), 180);
        if flag {
            assert_eq!(image, [0.; 180]);
        } else {
            let baseline = snapshot(false);
            let model = import_token_pipeline(baseline.path(), Arc::new(Admission), options())?;
            let unfiltered = package(baseline.path(), model)?.run_pipeline_outputs(request()?)?;
            assert_eq!(image, unfiltered.aggregate("image").unwrap().to_vec_f32()?);
        }
        // The same checker must filter every member of an inferred batch,
        // preserve the full rectangular output, and recover after rejection.
        for (b, h, w) in [(2, 5, 3), (3, 2, 2)] {
            let request = media_request(1)?.with_input(
                "noise",
                Tensor::from_slice_f32(&data((b * 4 * h * w) as usize), &[b, 4, h, w])?,
            );
            let outputs = engine.run_pipeline_outputs(request)?;
            assert_eq!(
                outputs.aggregate("flagged").unwrap().to_vec_bool()?,
                vec![flag; b as usize]
            );
            let rgb = outputs.aggregate("image").unwrap();
            assert_eq!(rgb.shape(), [b, 3, 2 * h, 2 * w]);
            for row in rgb.to_vec_f32()?.chunks_exact((12 * h * w) as usize) {
                assert_eq!(row.iter().all(|&x| x == 0.), flag);
            }
        }
        // At 2x2 pixels the decoded batch fits but 12 checker crops do not.
        let over = media_request(1)?
            .with_input("noise", Tensor::from_slice_f32(&data(48), &[12, 4, 1, 1])?);
        assert!(engine.run_pipeline_outputs(over).is_err());
        assert_eq!(
            engine
                .run_pipeline_outputs(request()?)?
                .aggregate("image")
                .unwrap()
                .to_vec_f32()?,
            image
        );
        let mut cfg: Value = read_json(
            &path.join("feature_extractor/preprocessor_config.json"),
            Limits::default(),
        )?;
        cfg["resample"] = json!(2);
        write(path, "feature_extractor/preprocessor_config.json", cfg);
        assert!(import_token_pipeline(path, Arc::new(Admission), options()).is_err());
    }
    Ok(())
}
