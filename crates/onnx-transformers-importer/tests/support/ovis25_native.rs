use super::*;
use onnx_transformers_importer::{
    Ovis25VisualEmbeddingInput, import_ovis25_visual_embedding_checkpoint,
    import_ovis25_visual_prompt_checkpoint, import_ovis25_visual_tokenizer_checkpoint,
};
use onnx_transformers_importer::{
    import_ovis25_patch_stem_checkpoint, import_ovis25_positions_checkpoint,
    import_ovis25_vision_block_checkpoint, import_ovis25_vision_checkpoint,
    import_ovis25_vision_encoder_checkpoint,
};

fn verify_ovis25_mixed_media_generation(
    config: &mut serde_json::Value,
    tensors: &mut Vec<SourceTensor>,
    admission: Arc<Admission>,
    options: ImportOptions,
) {
    use nxrt_preprocess::image::{ImagePreprocessor, ImageTensorData};
    use nxrt_preprocess::video_input::{SampledVideo, VideoStreamInfo};
    use onnx_transformers_importer::{
        Ovis25StandaloneVisionInputs, import_ovis25_transformers_image_program,
        import_ovis25_transformers_text_checkpoint, import_ovis25_transformers_video_preprocessing,
        import_ovis25_transformers_vision_embeddings_checkpoint,
    };

    let root = tempfile::tempdir().unwrap();
    config["vision_config"]["num_channels"] = json!(3);
    let fixture = oracle::qwen(true, false);
    let width = fixture.hidden;
    let mut text = qwen_config(true, false);
    text["tie_word_embeddings"] = json!(true);
    text["dtype"] = json!("bfloat16");
    text.as_object_mut().unwrap().remove("torch_dtype");
    let vocab = text["vocab_size"].as_u64().unwrap() as usize;
    config["text_config"] = text;
    for (key, id) in [
        ("image_token_id", 1),
        ("video_token_id", 2),
        ("image_start_token_id", 3),
        ("image_end_token_id", 4),
        ("video_start_token_id", 5),
        ("video_end_token_id", 6),
    ] {
        config[key] = json!(id);
    }
    let stem = tensors
        .iter_mut()
        .find(|tensor| tensor.name.ends_with("embeddings.patch_embedding.weight"))
        .unwrap();
    stem.shape = vec![4, 3, 1, 1];
    stem.bytes = voxtral_bf16_bytes(&[1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 0., 0.]);
    let mut visual = vec![0.; 7 * width];
    visual[0] = 1.;
    visual[width + 1] = 1.;
    visual[3 * width..4 * width].fill(0.5);
    visual[4 * width..5 * width].fill(-0.5);
    visual[5 * width..6 * width].fill(0.25);
    visual[6 * width..7 * width].fill(-0.25);
    let vte = tensors
        .iter_mut()
        .find(|tensor| tensor.name == "vte.weight")
        .unwrap();
    vte.shape = vec![7, width];
    vte.bytes = voxtral_bf16_bytes(&visual);
    let mut language = hf_tensors(&fixture, false, "BF16");
    language.retain(|tensor| tensor.name != HEAD_KEY);
    let text_rows = language
        .iter()
        .find(|tensor| tensor.name == "model.embed_tokens.weight")
        .unwrap();
    let text_rows = bf16_rows(&text_rows.bytes);
    for tensor in &mut language {
        tensor.name = format!("llm.{}", tensor.name);
    }
    tensors.retain(|tensor| tensor.name != "llm.model.extra");
    tensors.extend(language);
    write_checkpoint(root.path(), config, tensors, false);
    let mut processor = json!({
            "processor_class": "Ovis2_5Processor",
            "image_processor": {
                "image_processor_type": "Ovis2_5ImageProcessor",
                "do_convert_rgb": true, "do_normalize": true,
                "do_rescale": true, "do_resize": true, "resample": 2,
                "size": {"shortest_edge": 4, "longest_edge": 4},
                "patch_size": 1, "temporal_patch_size": 1, "merge_size": 1,
                "rescale_factor": 1. / 255.,
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
            }
    });
    let mut video = processor["image_processor"].clone();
    video
        .as_object_mut()
        .unwrap()
        .remove("image_processor_type");
    video["video_processor_type"] = json!("Ovis2_5VideoProcessor");
    video["do_sample_frames"] = json!(true);
    video["num_frames"] = json!(2);
    processor["video_processor"] = video;
    std::fs::write(
        root.path().join("processor_config.json"),
        processor.to_string(),
    )
    .unwrap();
    let program = import_ovis25_transformers_image_program(root.path()).unwrap();
    let preprocess = ImagePreprocessor::from_input_and_program(&[-1, 3], &program).unwrap();
    // A 4x4 PNG with uniform RGB(0,128,255), so 2x2 downsampling preserves the codes.
    let png = [
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 4, 8, 2,
        0, 0, 0, 38, 147, 9, 41, 0, 0, 0, 15, 73, 68, 65, 84, 120, 156, 99, 96, 104, 248, 143, 64,
        196, 113, 0, 94, 194, 23, 241, 84, 117, 20, 132, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96,
        130,
    ];
    let prepared = preprocess.preprocess_encoded([png]).unwrap();
    let patches = prepared.tensor("pixel_values").unwrap();
    let ImageTensorData::Fp32(pixels) = &patches.data else {
        panic!("expected Float32 patch rows");
    };
    let grids = prepared.tensor("image_grid_thw").unwrap();
    let ImageTensorData::Int64(grids) = &grids.data else {
        panic!("expected Int64 image grids");
    };
    let grid: [i64; 3] = grids.as_slice().try_into().unwrap();
    assert_eq!(grid, [1, 2, 2]);
    assert_eq!(patches.shape, [4, 3]);
    let shape = [4, 3];
    let video = import_ovis25_transformers_video_preprocessing(root.path()).unwrap();
    let frames = SampledVideo {
        info: VideoStreamInfo {
            width: 4,
            height: 4,
            fps: 24.,
            frame_count: 4,
        },
        indices: vec![0, 2],
        frames: vec![[255, 0, 128].repeat(16), [128, 255, 0].repeat(16)],
    };
    let video_input = ImagePreprocessor::from_input_and_program(&[-1, 3], &video.frame_program)
        .unwrap()
        .preprocess_sampled_video_frames(frames)
        .unwrap();
    let frame_grid = video_input.tensor("frame_grid_thw").unwrap();
    let ImageTensorData::Int64(grid_data) = &frame_grid.data else {
        panic!("expected Int64 frame grids");
    };
    let (grids, tail) = grid_data.as_chunks::<3>();
    assert!(tail.is_empty());
    let clip_grid = video.clip_grid(grids).unwrap();
    assert_eq!(clip_grid, [2, 2, 2]);
    let video_pixels = video_input.tensor("pixel_values_videos").unwrap();
    let ImageTensorData::Fp32(video_pixels_data) = &video_pixels.data else {
        panic!("expected Float32 video patches");
    };
    assert_eq!(video_pixels.shape, [8, 3]);
    let video_shape = [8, 3];
    let model = import_ovis25_transformers_vision_embeddings_checkpoint(
        root.path(),
        admission.clone(),
        options,
    )
    .unwrap();
    let plan = model.prepare_inputs(shape, &[grid], 256, 16).unwrap();
    let video_plan = model
        .prepare_inputs(video_shape, &[clip_grid], 512, 64)
        .unwrap();
    assert_eq!(video_plan.encoder.frame_ids, [0, 0, 0, 0, 1, 1, 1, 1]);
    assert!(
        model
            .prepare_inputs(video_shape, &[clip_grid], 512, 16)
            .is_err()
    );
    let framewise = model
        .prepare_video_frames(&video, video_shape, grids, 256, 16)
        .unwrap();
    assert_eq!(framewise.clip_grid, clip_grid);
    assert_eq!(framewise.frame_patch_shape, [4, 3]);
    assert!(
        model
            .prepare_video_frames(&video, [7, 3], grids, 256, 16)
            .is_err()
    );
    assert!(
        model
            .prepare_video_frames(&video, video_shape, grids, 256, 15)
            .is_err()
    );
    let mut vision = session(model.graph, model.weights, "none");
    let mut run = |shape: [usize; 2], pixel: &[f32], plan: &Ovis25StandaloneVisionInputs| {
        let rows = shape[0];
        let pixel = Tensor::from_f32(&shape, pixel).unwrap();
        let indices = Tensor::from_i64(&[rows, 16], plan.taps.indices.as_flattened()).unwrap();
        let weights = Tensor::from_f32(&[rows, 16], plan.taps.weights.as_flattened()).unwrap();
        let pos = Tensor::from_i64(&[rows, 2], plan.encoder.position_yx.as_flattened()).unwrap();
        let frames = Tensor::from_i64(&[rows], &plan.encoder.frame_ids).unwrap();
        vision
            .run(&[
                ("pixel_values", &pixel),
                ("interp_indices", &indices),
                ("interp_weights", &weights),
                ("position_yx", &pos),
                ("frame_ids", &frames),
            ])
            .unwrap()
    };
    let actual = run(shape, pixels, &plan);
    let middle = 0.5 / 127.5;
    let expected_pixels = [-1., middle, 1.].repeat(4);
    assert_eq!(*pixels, expected_pixels);
    let expected = run(shape, &expected_pixels, &plan);
    assert_eq!(actual[2].shape, [4, width]);
    assert_eq!(actual[2].as_bytes(), expected[2].as_bytes());
    let video_features = run(video_shape, video_pixels_data, &video_plan);
    assert_eq!(video_features[2].shape, [8, width]);
    let video_rows = bf16_rows(video_features[2].as_bytes());
    let [frame_rows, patch_width] = framewise.frame_patch_shape;
    for (frame, pixels) in video_pixels_data
        .chunks_exact(frame_rows * patch_width)
        .enumerate()
    {
        let expected = [[1., -1., middle], [middle, 1., -1.]][frame];
        assert_eq!(pixels, expected.repeat(frame_rows));
        let isolated = run(framewise.frame_patch_shape, pixels, &framewise.frame);
        assert_eq!(
            &video_rows[frame * frame_rows * width..(frame + 1) * frame_rows * width],
            bf16_rows(isolated[2].as_bytes())
        );
    }
    assert_ne!(video_rows[..4 * width], video_rows[4 * width..]);

    let model =
        import_ovis25_transformers_text_checkpoint(root.path(), admission, options).unwrap();
    let mut prompt = session(model.embeddings, model.embedding_weights, "none");
    let mut decoder = session(model.decoder.model.graph, model.decoder.weights, "none");
    let output_names = decoder
        .outputs()
        .iter()
        .map(|port| port.name.clone())
        .collect::<Vec<_>>();
    let count = prepared.images[0].image_token_count().unwrap().unwrap();
    assert_eq!(count, 4);
    let video_count: usize = video_input
        .images
        .iter()
        .map(|frame| frame.image_token_count().unwrap().unwrap())
        .sum();
    assert_eq!(video_count, 8);
    let expected = [0, 3]
        .into_iter()
        .chain(std::iter::repeat_n(1, count))
        .chain([4, 5])
        .chain(std::iter::repeat_n(2, video_count))
        .chain([6])
        .collect::<Vec<_>>();
    let expand = |input: &[i64], images: &[[i64; 3]], videos: &[[i64; 3]], limit: usize| {
        onnx_transformers_importer::prepare_ovis25_transformers_prompt_ids(
            root.path(),
            input,
            images,
            videos,
            limit.try_into().unwrap(),
        )
    };
    let ids = expand(&[0, 1, 2], &[grid], &[clip_grid], expected.len()).unwrap();
    assert_eq!(ids, expected);
    assert!(
        expand(&[0, 1, 2], &[grid], &[clip_grid], expected.len() - 1)
            .unwrap_err()
            .to_string()
            .contains("exceeds")
    );
    assert!(
        expand(&[0, 2], &[grid], &[], expected.len())
            .unwrap_err()
            .to_string()
            .contains("no prepared grid")
    );
    assert!(
        expand(&[0], &[grid], &[], expected.len())
            .unwrap_err()
            .to_string()
            .contains("uses 0 image")
    );
    assert!(expand(&[1], &[[1, 0, 4]], &[], expected.len()).is_err());
    assert!(expand(&ids, &[grid], &[clip_grid], expected.len()).is_err());
    let sequence = ids.len();
    let ids = Tensor::from_i64(&[1, sequence], &ids).unwrap();
    let empty = Tensor::zeros(DataType::BFloat16, vec![0, width]).unwrap();
    let embeds = prompt
        .run(&[
            ("input_ids", &ids),
            ("image_features", &actual[2]),
            ("video_features", &video_features[2]),
        ])
        .unwrap();
    assert_eq!(embeds[0].shape, [1, sequence, width]);
    assert_eq!(embeds[0].dtype, DataType::Float32);
    assert_eq!(actual[2].dtype, DataType::BFloat16);
    let rows = embeds[0].to_vec_f32();
    assert_eq!(&rows[..width], &text_rows[..width]);
    assert_eq!(&rows[width..2 * width], &visual[3 * width..4 * width]);
    let image_end = 2 + count;
    let video_start = image_end + 1;
    let video_end = video_start + 1 + video_count;
    assert_eq!(
        &rows[2 * width..image_end * width],
        bf16_rows(actual[2].as_bytes())
    );
    assert_eq!(
        &rows[image_end * width..video_start * width],
        &visual[4 * width..5 * width]
    );
    assert_eq!(
        &rows[video_start * width..(video_start + 1) * width],
        &visual[5 * width..6 * width]
    );
    assert_eq!(
        &rows[(video_start + 1) * width..video_end * width],
        video_rows
    );
    assert_eq!(&rows[video_end * width..], &visual[6 * width..7 * width]);

    let empty_cache: BTreeMap<_, _> = fixture
        .head_dims
        .iter()
        .enumerate()
        .flat_map(|(layer, &dim)| {
            ["key", "value"].map(|role| {
                (
                    format!("past_key_values.{layer}.{role}"),
                    Tensor::zeros(DataType::Float32, vec![1, fixture.kv_heads, 0, dim]).unwrap(),
                )
            })
        })
        .collect();
    let mut run = |start, n: usize, input: &Tensor, cache: &BTreeMap<String, Tensor>| {
        let pos =
            Tensor::from_i64(&[1, n], &(start..start + n as i64).collect::<Vec<_>>()).unwrap();
        let feeds = [("inputs_embeds", input), ("position_ids", &pos)]
            .into_iter()
            .chain(cache.iter().map(|(name, tensor)| (name.as_str(), tensor)))
            .collect::<Vec<_>>();
        decoder.run(&feeds).unwrap()
    };
    let prefill = run(0, sequence, &embeds[0], &empty_cache);
    let prefill_logits = prefill[0].to_vec_f32();
    assert_eq!(prefill[0].shape, [1, sequence, vocab]);
    let logits = &prefill_logits[(sequence - 1) * vocab..];
    // Select the highest-scoring text ID, excluding the six fixture media markers.
    let token = (0..vocab)
        .filter(|id| !(1..=6).contains(id))
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap();
    assert!(logits.iter().all(|logit| logit.is_finite()));
    let continuation_id = Tensor::from_i64(&[1, 1], &[token as i64]).unwrap();
    let continuation = prompt
        .run(&[
            ("input_ids", &continuation_id),
            ("image_features", &empty),
            ("video_features", &empty),
        ])
        .unwrap();
    let mut cache = BTreeMap::new();
    for (name, state) in output_names.iter().zip(prefill) {
        let Some(suffix) = name.strip_prefix("present.") else {
            continue;
        };
        assert_eq!(state.shape[2], sequence);
        cache.insert(format!("past_key_values.{suffix}"), state);
    }
    assert_eq!(cache.len(), empty_cache.len());
    let cached = run(sequence as i64, 1, &continuation[0], &cache);
    let mut all = rows;
    all.extend_from_slice(&text_rows[token * width..(token + 1) * width]);
    let full_input = Tensor::from_f32(&[1, sequence + 1, width], &all).unwrap();
    let full = run(0, sequence + 1, &full_input, &empty_cache);
    assert_eq!(cached.len(), full.len());
    near(
        &cached[0].to_vec_f32(),
        &full[0].to_vec_f32()[sequence * vocab..],
        "cached image continuation",
    );
    for (name, (chunk, replay)) in output_names.iter().zip(cached.iter().zip(&full)) {
        if !name.starts_with("present.") {
            continue;
        }
        assert_eq!(chunk.shape, replay.shape);
        assert_eq!(chunk.shape[2], sequence + 1);
        near(&chunk.to_vec_f32(), &replay.to_vec_f32(), name);
    }
}

fn bf16_rows(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|bits| half::bf16::from_le_bytes([bits[0], bits[1]]).to_f32())
        .collect()
}

#[test]
fn ovis25_visual_prompt_places_atoms_and_indicators_in_batch_major_order() {
    let root = tempfile::tempdir().unwrap();
    let mut llm = qwen_config(true, false);
    llm["hidden_size"] = json!(2);
    llm["vocab_size"] = json!(4);
    let cfg = json!({
        "model_type": "ovis2_5", "torch_dtype": "bfloat16", "hidden_size": 2, "visual_vocab_size": 6,
        "llm_config": llm,
        "vit_config": {"model_type": "siglip2_navit", "hidden_size": 1, "num_channels": 3,
            "patch_size": 2, "num_patches": -1}
    });
    let text = [[10., 11.], [12., 13.], [14., 15.], [16., 17.]];
    let visual = [
        [1.5, -2.],
        [3., 5.5],
        [1., 2.],
        [7., -8.],
        [4., -0.5],
        [-3., 6.],
    ];
    let tensors = [
        SourceTensor {
            name: "llm.model.embed_tokens.weight".into(),
            shape: vec![4, 2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(text.as_flattened()),
        },
        SourceTensor {
            name: "vte.weight".into(),
            shape: vec![6, 2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(visual.as_flattened()),
        },
        SourceTensor {
            name: "llm.model.unrelated.weight".into(),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        },
    ];
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    let admission = Arc::new(Admission::default());
    let (graph, weights) = import_ovis25_visual_prompt_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 2);
    assert!(weights.named_initializer(&tensors[2].name).is_none());
    for t in &tensors[..2] {
        let initializer = weights.named_initializer(&t.name).unwrap();
        let w = initializer.weight();
        let WeightRef::External {
            path, offset, dims, ..
        } = w
        else {
            panic!("expected external embedding table {}", t.name);
        };
        assert_eq!((path, *offset), (&windows[&t.name].0, windows[&t.name].1));
        assert_eq!(dims, &t.shape);
        assert_eq!(weights.bytes(w).unwrap(), t.bytes);
    }
    let ids = Tensor::from_i64(
        &[2, 5],
        &[1, -304, -300, -301, -999, -300, -303, 3, -302, -304],
    )
    .unwrap();
    let p = [0.25, 0.75, 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.];
    let soft = Tensor::from_raw(DataType::BFloat16, vec![2, 6], &voxtral_bf16_bytes(&p)).unwrap();
    let mut prompt = session(graph, weights, "none");
    let out = prompt
        .run(&[("input_ids", &ids), ("visual_tokens", &soft)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 5, 2]);
    let want = [
        text[1],
        visual[5],
        [2.625, 3.625],
        visual[2],
        text[0],
        visual[0],
        visual[4],
        text[3],
        visual[3],
        visual[5],
    ];
    assert_eq!(out[0].to_vec_f32(), want.as_flattened());
    let short =
        Tensor::from_raw(DataType::BFloat16, vec![1, 6], &voxtral_bf16_bytes(&p[..6])).unwrap();
    assert!(
        prompt
            .run(&[("input_ids", &ids), ("visual_tokens", &short)])
            .is_err()
    );
}

#[test]
fn ovis25_visual_embeddings_share_original_table_for_soft_and_indicator_tokens() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "ovis2_5", "torch_dtype": "bfloat16", "hidden_size": 2, "visual_vocab_size": 6,
        "vit_config": {"model_type": "siglip2_navit", "hidden_size": 1, "num_channels": 3,
            "patch_size": 2, "num_patches": -1}
    });
    let table = [
        [1.5, -2.],
        [3., 5.5],
        [1., 2.],
        [7., -8.],
        [4., -0.5],
        [-3., 6.],
    ];
    let tensors = [
        SourceTensor {
            name: "vte.weight".into(),
            shape: vec![6, 2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(table.as_flattened()),
        },
        SourceTensor {
            name: "model.unrelated.weight".into(),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        },
    ];
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let probabilities = Tensor::from_raw(
        DataType::BFloat16,
        vec![2, 6],
        &voxtral_bf16_bytes(&[0.25, 0.75, 0., 0., 0., 0., 0., 0., 0., 1., 0., 0.]),
    )
    .unwrap();
    let ids = Tensor::from_i64(&[3], &[5, 3, 2]).unwrap();
    for (mode, port, input, expected) in [
        (
            Ovis25VisualEmbeddingInput::SoftTokens,
            "token_probabilities",
            &probabilities,
            vec![2.625, 3.625, 7., -8.],
        ),
        (
            Ovis25VisualEmbeddingInput::TokenIds,
            "token_ids",
            &ids,
            vec![-3., 6., 7., -8., 1., 2.],
        ),
    ] {
        let (graph, weights) = import_ovis25_visual_embedding_checkpoint(
            root.path(),
            mode,
            admission.clone(),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let initializer = weights.named_initializer("vte.weight").unwrap();
        let weight = initializer.weight();
        let WeightRef::External {
            path, offset, dims, ..
        } = weight
        else {
            panic!("expected external visual embedding table");
        };
        assert_eq!(
            (path, *offset),
            (&windows["vte.weight"].0, windows["vte.weight"].1)
        );
        assert_eq!(dims, &[6, 2]);
        assert_eq!(weights.bytes(weight).unwrap(), tensors[0].bytes);
        let out = session(graph, weights, "none")
            .run(&[(port, input)])
            .unwrap();
        assert_eq!(out[0].shape, [expected.len() / 2, 2]);
        assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&expected));
    }
    assert_eq!(admission.calls.load(Ordering::SeqCst), 2);
}

#[test]
fn ovis25_tokenizer_groups_rows_and_excludes_reserved_lanes_from_softmax() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type": "ovis2_5", "torch_dtype": "bfloat16", "visual_vocab_size": 7,
        "vit_config": {"model_type": "siglip2_navit", "hidden_size": 1, "num_channels": 3,
            "patch_size": 2, "num_patches": -1, "hidden_stride": 2}
    });
    let admission = Arc::new(Admission::default());
    cfg["visual_vocab_size"] = json!(4);
    write_config(root.path(), &cfg);
    let Err(error) = import_ovis25_visual_tokenizer_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    ) else {
        panic!("visual vocabulary needs at least one non-indicator lane");
    };
    assert!(error.to_string().contains("reserved indicator lanes"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 0);
    cfg["visual_vocab_size"] = json!(7);
    let weight = [[1., 0., 0., 0.5], [0., 2., 0., 0.], [0., 0., -1., 0.]];
    let scale = [0.5, 1., 2.];
    let bias = [0.25, -0.5, 1.];
    let mut tensors = Vec::new();
    for (role, shape, data) in [
        ("0.weight", vec![3, 4], weight.as_flattened()),
        ("1.weight", vec![3], scale.as_slice()),
        ("1.bias", vec![3], bias.as_slice()),
    ] {
        tensors.push(SourceTensor {
            name: format!("visual_tokenizer.head.{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(data),
        });
        tensors.push(SourceTensor {
            name: format!("unrelated.{role}"),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        });
    }
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let (graph, weights) = import_ovis25_visual_tokenizer_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    for tensor in tensors.iter().step_by(2) {
        let initializer = weights.named_initializer(&tensor.name).unwrap();
        let binding = initializer.weight();
        let WeightRef::External {
            path, offset, dims, ..
        } = binding
        else {
            panic!("expected external tokenizer parameter {}", tensor.name);
        };
        assert_eq!(
            (path, *offset),
            (&windows[&tensor.name].0, windows[&tensor.name].1)
        );
        assert_eq!(dims, &tensor.shape);
        assert_eq!(weights.bytes(binding).unwrap(), tensor.bytes);
    }
    let states = [[1., 0.25, -2., 4.], [0., -2., 0.5, 1.]];
    let input = Tensor::from_raw(
        DataType::BFloat16,
        vec![8, 1],
        &voxtral_bf16_bytes(states.as_flattened()),
    )
    .unwrap();
    let out = session(graph, weights, "none")
        .run(&[("pre_norm_hidden_states", &input)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 7]);
    let published = tempfile::tempdir().unwrap();
    let published_cfg = json!({
        "model_type": "ovis2_5", "architectures": ["Ovis2_5ForConditionalGeneration"],
        "vision_config": {"model_type": "ovis2_5_vision", "hidden_size": 1,
            "spatial_merge_size": 2, "vocab_size": 5, "num_visual_indicator_tokens": 2}
    });
    write_checkpoint(published.path(), &published_cfg, &tensors, true);
    fs::remove_file(published.path().join(SHARD_B)).unwrap();
    let (graph, weights) =
        onnx_transformers_importer::import_ovis25_transformers_visual_tokenizer_checkpoint(
            published.path(),
            admission.clone(),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
    let published_out = session(graph, weights, "none")
        .run(&[("pre_norm_hidden_states", &input)])
        .unwrap();
    assert_eq!(published_out[0].shape, [2, 5]);
    for (published, legacy) in published_out[0]
        .as_bytes()
        .chunks_exact(10)
        .zip(out[0].as_bytes().chunks_exact(14))
    {
        assert_eq!(&published[..6], &legacy[..6]);
        assert_eq!(&published[6..], &[0; 4]);
    }
    let bf = |x| half::bf16::from_f32(x).to_f32();
    let expected = states.map(|row| {
        let raw = weight.map(|w| bf(w.into_iter().zip(row).map(|(a, b)| a * b).sum::<f32>()));
        let mean = raw.iter().sum::<f32>() / 3.;
        let std = (raw.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / 3. + 1e-5).sqrt();
        let logits: [f32; 3] =
            std::array::from_fn(|i| bf((raw[i] - mean) / std * scale[i] + bias[i]));
        let exps = logits.map(f32::exp);
        let sum = exps.iter().sum::<f32>();
        [exps[0] / sum, exps[1] / sum, exps[2] / sum, 0., 0., 0., 0.]
    });
    assert_eq!(
        out[0].as_bytes(),
        voxtral_bf16_bytes(expected.as_flattened())
    );
}

#[test]
fn ovis25_patch_stem_preserves_original_affine_kernel_and_bias_rounding() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type": "ovis2_5", "architectures": ["Ovis2_5"], "torch_dtype": "bfloat16",
        "auto_map": {"AutoConfig": "configuration_ovis2_5.Ovis2_5_Config", "AutoModelForCausalLM": "modeling_ovis2_5.Ovis2_5"},
        "vit_config": {"model_type": "siglip2_navit", "hidden_size": 2, "num_channels": 2,
            "torch_dtype": "float32", "patch_size": 2, "num_patches": -1, "temporal_patch_size": 1}
    });
    let admission = Arc::new(Admission::default());
    let mut custom = cfg.clone();
    custom["auto_map"]["AutoModelForCausalLM"] = json!("mod.CustomVision");
    write_config(root.path(), &custom);
    let Err(err) = import_ovis25_patch_stem_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    ) else {
        panic!("custom auto_map must not enter the static Ovis patch importer");
    };
    assert!(err.to_string().contains("auto_map differs"));
    cfg["vit_config"]["num_patches"] = json!(4);
    write_config(root.path(), &cfg);
    let Err(err) = import_ovis25_patch_stem_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    ) else {
        panic!("rank-two checkpoint profile must not enter the spatial convolution importer");
    };
    assert!(err.to_string().contains("num_patches <= 0"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 0);
    cfg["vit_config"]["num_patches"] = json!(-1);

    let prefix = "visual_tokenizer.vit.vision_model.embeddings";
    let weight = [
        1., 0., 0., 2., 0., -1., 0., 0., 0., -2., 0.5, 0., 1., 0., 0., 0.25,
    ];
    let bias = [0.015625, -0.625];
    let tensors = [
        SourceTensor {
            name: format!("{prefix}.patch_embedding.weight"),
            shape: vec![2, 2, 2, 2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&weight),
        },
        SourceTensor {
            name: format!("{prefix}.position_embedding.weight"),
            shape: vec![4, 2],
            dtype: "BF16",
            bytes: vec![0; 16],
        },
        SourceTensor {
            name: format!("{prefix}.patch_embedding.bias"),
            shape: vec![2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&bias),
        },
    ];
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let stem = import_ovis25_patch_stem_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(stem.patch_shape, [2, 2, 2]);
    assert_eq!(stem.dtype, DataType::BFloat16);
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    for tensor in tensors.iter().step_by(2) {
        let initializer = stem.weights.named_initializer(&tensor.name).unwrap();
        let binding = initializer.weight();
        let WeightRef::External {
            path, offset, dims, ..
        } = binding
        else {
            panic!("expected external patch projection tensor {}", tensor.name);
        };
        assert_eq!(
            (path, *offset),
            (&windows[&tensor.name].0, windows[&tensor.name].1)
        );
        assert_eq!(dims, &tensor.shape);
        assert_eq!(stem.weights.bytes(binding).unwrap(), tensor.bytes);
    }
    let pixels = [
        0.991f32, 2., 3., 4., 5., 6., 7., 8., -3., 0.333, -1., 2., 0.55, 3., -2., 4.,
    ];
    let input = Tensor::from_f32(&[2, 8], &pixels).unwrap();
    let out = session(stem.graph, stem.weights, "none")
        .run(&[("pixel_values", &input)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2]);
    let reference = pixels
        .chunks_exact(8)
        .flat_map(|row| {
            weight.chunks_exact(8).zip(bias).map(move |(w, b)| {
                row.iter()
                    .zip(w)
                    .map(|(&x, w)| half::bf16::from_f32(x).to_f32() * w)
                    .sum::<f32>()
                    + b
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&reference));
}

#[test]
fn ovis25_vision_block_preserves_separate_qkv_and_float32_attention() {
    let root = tempfile::tempdir().unwrap();
    let mut config = json!({
        "model_type": "ovis2_5", "torch_dtype": "bfloat16",
        "vit_config": {"model_type": "siglip2_navit", "hidden_size": 4, "num_channels": 3,
            "patch_size": 2, "num_patches": -1, "num_hidden_layers": 2, "num_attention_heads": 1,
            "intermediate_size": 1, "layer_norm_eps": 0.25, "hidden_act": "gelu_pytorch_tanh", "use_rope": true}
    });
    let diag = |gain| {
        (0..16)
            .map(|i| if i % 5 == 0 { gain } else { 0. })
            .collect::<Vec<_>>()
    };
    let prefix = "visual_tokenizer.vit.vision_model.encoder.layers";
    let mut tensors = Vec::new();
    for (role, shape, value) in [
        ("layer_norm1.weight", vec![4], vec![1.; 4]),
        ("layer_norm1.bias", vec![4], vec![0.; 4]),
        ("layer_norm2.weight", vec![4], vec![1.; 4]),
        ("layer_norm2.bias", vec![4], vec![0.; 4]),
        ("self_attn.q_proj.weight", vec![4, 4], diag(1.)),
        ("self_attn.q_proj.bias", vec![4], vec![0.; 4]),
        ("self_attn.k_proj.weight", vec![4, 4], diag(-0.5)),
        ("self_attn.k_proj.bias", vec![4], vec![0.; 4]),
        ("self_attn.v_proj.weight", vec![4, 4], diag(2.)),
        ("self_attn.v_proj.bias", vec![4], vec![0.; 4]),
        ("self_attn.out_proj.weight", vec![4, 4], diag(1.)),
        ("self_attn.out_proj.bias", vec![4], vec![0.; 4]),
        ("mlp.fc1.weight", vec![1, 4], vec![0.5, 0., 0., 0.]),
        ("mlp.fc1.bias", vec![1], vec![0.25]),
        ("mlp.fc2.weight", vec![4, 1], vec![0.5, -1., 0., 0.25]),
        ("mlp.fc2.bias", vec![4], vec![0., 0.125, 0., 0.]),
    ] {
        tensors.push(SourceTensor {
            name: format!("{prefix}.1.{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&value),
        });
        tensors.push(SourceTensor {
            name: format!("{prefix}.0.{role}"),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        });
    }
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let (graph, weights) = import_ovis25_vision_block_checkpoint(
        root.path(),
        1,
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    for tensor in tensors.iter().step_by(2) {
        let initializer = weights.named_initializer(&tensor.name).unwrap();
        let weight = initializer.weight();
        let WeightRef::External {
            path, offset, dims, ..
        } = weight
        else {
            panic!("expected original external role {}", tensor.name);
        };
        assert_eq!(
            (path, *offset),
            (&windows[&tensor.name].0, windows[&tensor.name].1)
        );
        assert_eq!(dims, &tensor.shape);
        assert_eq!(weights.bytes(weight).unwrap(), tensor.bytes);
    }
    let states = Tensor::from_raw(
        DataType::BFloat16,
        vec![3, 4],
        &voxtral_bf16_bytes(&[3., 1., 0., -1., 0., 2., 3., 1., -2., 1., 0., 4.]),
    )
    .unwrap();
    let cos = Tensor::from_f32(&[3, 2], &[1., 0., 0., 1., 1., 1.]).unwrap();
    let sin = Tensor::from_f32(&[3, 2], &[0., 1., 1., 0., 0., 0.]).unwrap();
    let ids = Tensor::from_i64(&[3], &[10, 10, 22]).unwrap();
    let out = session(graph, weights, "none")
        .run(&[
            ("hidden_states", &states),
            ("rotary_cos", &cos),
            ("rotary_sin", &sin),
            ("frame_ids", &ids),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [3, 4]);
    // Scalar segmented SDPA and tanh GELU oracle. BF16 probabilities would change lanes 1, 2 and 7.
    let expected = [
        2.09375,
        1.3984375,
        1.59375,
        -2.0625,
        1.546875,
        2.4375,
        2.9375,
        -0.824_218_75,
        -4.53125,
        1.484375,
        -0.675_781_25,
        6.90625,
    ];
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&expected));

    let full = tempfile::tempdir().unwrap();
    config["vit_config"]["hidden_stride"] = json!(1);
    for pair in tensors.chunks_exact_mut(2) {
        pair[1].shape = pair[0].shape.clone();
        pair[1].bytes = pair[0].bytes.clone();
    }
    for (role, values) in [
        ("weight", [0.5, 1., 2., 0.25]),
        ("bias", [0., 0.25, -0.5, 0.]),
    ] {
        tensors.push(SourceTensor {
            name: format!("visual_tokenizer.vit.vision_model.post_layernorm.{role}"),
            shape: vec![4],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&values),
        });
    }
    write_checkpoint(full.path(), &config, &tensors, false);
    let encoder = import_ovis25_vision_encoder_checkpoint(
        full.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let grid = [[1, 1, 2], [1, 1, 1]];
    assert!(encoder.prepare_inputs([3, 4], &grid, 8).is_err());
    let plan = encoder.prepare_inputs([3, 4], &grid, 9).unwrap();
    assert_eq!(plan.position_yx, [[0, 0], [0, 1], [0, 0]]);
    assert_eq!(plan.frame_ids, [0, 0, 1]);
    let pos = Tensor::from_i64(&[3, 2], plan.position_yx.as_flattened()).unwrap();
    let ids = Tensor::from_i64(&[3], &plan.frame_ids).unwrap();
    let out = session(encoder.graph, encoder.weights, "none")
        .run(&[
            ("hidden_states", &states),
            ("position_yx", &pos),
            ("frame_ids", &ids),
        ])
        .unwrap();
    let standalone = tempfile::tempdir().unwrap();
    let bare_config = json!({
        "model_type": "ovis2_5_vision", "architectures": ["Ovis2_5VisionModel"],
        "dtype": "bfloat16", "hidden_size": 4, "num_hidden_layers": 2,
        "num_attention_heads": 1, "intermediate_size": 1, "layer_norm_eps": 0.25,
        "spatial_merge_size": 1, "rope_parameters": {"rope_type": "axial", "rope_theta": 1234.},
        "patch_size": 1, "image_size": 2, "num_channels": 4
    });
    let mut bare_tensors = tensors
        .iter()
        .map(|tensor| {
            let role = tensor
                .name
                .strip_prefix("visual_tokenizer.vit.vision_model.")
                .unwrap();
            SourceTensor {
                name: role.strip_prefix("encoder.").unwrap_or(role).into(),
                shape: tensor.shape.clone(),
                dtype: tensor.dtype,
                bytes: tensor.bytes.clone(),
            }
        })
        .collect::<Vec<_>>();
    for (name, shape, bytes) in [
        (
            "embeddings.patch_embedding.weight",
            vec![4, 4, 1, 1],
            voxtral_bf16_bytes(&diag(1.)),
        ),
        (
            "embeddings.patch_embedding.bias",
            vec![4],
            voxtral_bf16_bytes(&[0.25; 4]),
        ),
        (
            "embeddings.position_embedding.weight",
            vec![4, 4],
            voxtral_bf16_bytes(&[0.5; 16]),
        ),
    ] {
        bare_tensors.push(SourceTensor {
            name: name.into(),
            shape,
            dtype: "BF16",
            bytes,
        });
    }
    write_checkpoint(standalone.path(), &bare_config, &bare_tensors, false);
    let bare = import_ovis25_vision_encoder_checkpoint(
        standalone.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let key = bare
        .weights
        .named_initializer("layers.0.self_attn.q_proj.weight")
        .unwrap();
    assert!(
        bare.weights
            .external_mmap_provenance(key.weight())
            .is_some()
    );
    let mut native = session(bare.graph, bare.weights, "none");
    let packed = native
        .run(&[
            ("hidden_states", &states),
            ("position_yx", &pos),
            ("frame_ids", &ids),
        ])
        .unwrap();
    assert_eq!(packed[0].shape, [3, 4]);
    let tail = Tensor::from_raw(DataType::BFloat16, vec![1, 4], &states.as_bytes()[16..]).unwrap();
    let tail_pos = Tensor::from_i64(&[1, 2], &[0, 0]).unwrap();
    let tail_id = Tensor::from_i64(&[1], &[0]).unwrap();
    let separate = native
        .run(&[
            ("hidden_states", &tail),
            ("position_yx", &tail_pos),
            ("frame_ids", &tail_id),
        ])
        .unwrap();
    for (packed, separate) in packed.iter().zip(separate) {
        assert_eq!(&packed.as_bytes()[16..], separate.as_bytes());
    }
    let options = ImportOptions::default();
    let tower = onnx_transformers_importer::import_ovis25_standalone_vision_checkpoint(
        standalone.path(),
        admission.clone(),
        options,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let grids = [[1, 1, 2], [1, 2, 1]];
    assert!(tower.prepare_inputs([4, 4], &grids, 255, 16).is_err());
    assert!(tower.prepare_inputs([4, 4], &grids, 256, 15).is_err());
    assert!(
        tower
            .prepare_inputs([4, 4], &[[1, 1, 2], [1, 0, 1]], 256, 16)
            .is_err()
    );
    let meta = tower.prepare_inputs([4, 4], &grids, 256, 16).unwrap();
    assert_eq!(meta.encoder.position_yx, [[0, 0], [0, 1], [0, 0], [1, 0]]);
    assert_eq!(meta.encoder.frame_ids, [0, 0, 1, 1]);
    let pixels = Tensor::from_f32(
        &[4, 4],
        &[
            3., 1., 0., -1., 0., 2., 3., 1., -2., 1., 0., 4., 1., -2., 0., 3.,
        ],
    )
    .unwrap();
    let indices = Tensor::from_i64(&[4, 16], meta.taps.indices.as_flattened()).unwrap();
    let weights = Tensor::from_f32(&[4, 16], meta.taps.weights.as_flattened()).unwrap();
    let coordinates = Tensor::from_i64(&[4, 2], meta.encoder.position_yx.as_flattened()).unwrap();
    let frames = Tensor::from_i64(&[4], &meta.encoder.frame_ids).unwrap();
    let stem =
        import_ovis25_patch_stem_checkpoint(standalone.path(), admission.clone(), options).unwrap();
    let patches = session(stem.graph, stem.weights, "none")
        .run(&[("pixel_values", &pixels)])
        .unwrap();
    let taps = onnx_transformers_importer::import_ovis25_position_taps_checkpoint(
        standalone.path(),
        admission.clone(),
        options,
    )
    .unwrap();
    for (i, grid) in [[1, 1, 2], [1, 2, 1]].into_iter().enumerate() {
        let isolated = taps.prepare_inputs([2, 4], grid, 128).unwrap();
        assert_eq!(&meta.taps.indices[i * 2..i * 2 + 2], isolated.indices);
        assert_eq!(&meta.taps.weights[i * 2..i * 2 + 2], isolated.weights);
    }
    let positioned = session(taps.graph, taps.weights, "none")
        .run(&[
            ("patch_hidden_states", &patches[0]),
            ("interp_indices", &indices),
            ("interp_weights", &weights),
        ])
        .unwrap();
    let reference = native
        .run(&[
            ("hidden_states", &positioned[0]),
            ("position_yx", &coordinates),
            ("frame_ids", &frames),
        ])
        .unwrap();
    let actual = session(tower.graph, tower.weights, "none")
        .run(&[
            ("pixel_values", &pixels),
            ("interp_indices", &indices),
            ("interp_weights", &weights),
            ("position_yx", &coordinates),
            ("frame_ids", &frames),
        ])
        .unwrap();
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].shape, [4, 4]);
    assert_eq!(actual[0].as_bytes(), reference[0].as_bytes());
    let published = tempfile::tempdir().unwrap();
    let mut vision_config = bare_config.clone();
    vision_config["rope_parameters"]["rope_type"] = json!("default");
    vision_config["vocab_size"] = json!(7);
    let mut published_config = json!({
        "model_type": "ovis2_5", "architectures": ["Ovis2_5ForConditionalGeneration"],
        "vision_config": vision_config, "text_config": {"hidden_size": 2},
    });
    let mut published_tensors = bare_tensors
        .iter()
        .map(|tensor| {
            let name = if tensor.name.starts_with("layers.") {
                format!("visual_tokenizer.vit.vision_model.encoder.{}", tensor.name)
            } else {
                format!("visual_tokenizer.vit.vision_model.{}", tensor.name)
            };
            SourceTensor {
                name,
                shape: tensor.shape.clone(),
                bytes: tensor.bytes.clone(),
                dtype: tensor.dtype,
            }
        })
        .collect::<Vec<_>>();
    published_tensors.push(SourceTensor {
        name: "llm.model.extra".into(),
        shape: vec![1],
        bytes: vec![0; 2],
        dtype: "BF16",
    });
    let visual_table = [1., 0., 0., 1., 0., 0., 9., 9., 9., 9., 9., 9., 9., 9.];
    published_tensors.push(SourceTensor {
        name: "vte.weight".into(),
        shape: vec![7, 2],
        dtype: "BF16",
        bytes: voxtral_bf16_bytes(&visual_table),
    });
    for (role, shape, data) in [
        (
            "0.weight",
            vec![3, 4],
            vec![1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
        ),
        ("1.weight", vec![3], vec![1.; 3]),
        ("1.bias", vec![3], vec![0.; 3]),
    ] {
        published_tensors.push(SourceTensor {
            name: format!("visual_tokenizer.head.{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&data),
        });
    }
    write_checkpoint(
        published.path(),
        &published_config,
        &published_tensors,
        false,
    );
    let parent = onnx_transformers_importer::import_ovis25_transformers_vision_checkpoint(
        published.path(),
        admission.clone(),
        options,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(
        parent
            .weights
            .named_initializer("llm.model.extra")
            .is_none()
    );
    let bound = parent
        .weights
        .named_initializer(
            "visual_tokenizer.vit.vision_model.encoder.layers.0.self_attn.q_proj.weight",
        )
        .unwrap();
    assert!(
        parent
            .weights
            .external_mmap_provenance(bound.weight())
            .is_some()
    );
    let parent = session(parent.graph, parent.weights, "none")
        .run(&[
            ("pixel_values", &pixels),
            ("interp_indices", &indices),
            ("interp_weights", &weights),
            ("position_yx", &coordinates),
            ("frame_ids", &frames),
        ])
        .unwrap();
    assert_eq!(parent[0].as_bytes(), actual[0].as_bytes());
    let composed = onnx_transformers_importer::import_ovis25_transformers_vision_tokens_checkpoint(
        published.path(),
        admission.clone(),
        options,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let (graph, weights_store) =
        onnx_transformers_importer::import_ovis25_transformers_visual_tokenizer_checkpoint(
            published.path(),
            admission.clone(),
            options,
        )
        .unwrap();
    let mut tokenizer = session(graph, weights_store, "none");
    let staged = tokenizer
        .run(&[("pre_norm_hidden_states", &reference[1])])
        .unwrap();
    let wrong = tokenizer
        .run(&[("pre_norm_hidden_states", &reference[0])])
        .unwrap();
    assert_ne!(staged[0].as_bytes(), wrong[0].as_bytes());
    let result = session(composed.graph, composed.weights, "none")
        .run(&[
            ("pixel_values", &pixels),
            ("interp_indices", &indices),
            ("interp_weights", &weights),
            ("position_yx", &coordinates),
            ("frame_ids", &frames),
        ])
        .unwrap();
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].as_bytes(), parent[0].as_bytes());
    assert_eq!(result[1].shape, [4, 7]);
    assert_eq!(result[1].as_bytes(), staged[0].as_bytes());
    let projected =
        onnx_transformers_importer::import_ovis25_transformers_vision_embeddings_checkpoint(
            published.path(),
            admission.clone(),
            options,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
    let bound = projected.weights.named_initializer("vte.weight").unwrap();
    assert!(
        projected
            .weights
            .external_mmap_provenance(bound.weight())
            .is_some()
    );
    assert!(
        projected
            .weights
            .named_initializer("llm.model.extra")
            .is_none()
    );
    let projection = session(projected.graph, projected.weights, "none")
        .run(&[
            ("pixel_values", &pixels),
            ("interp_indices", &indices),
            ("interp_weights", &weights),
            ("position_yx", &coordinates),
            ("frame_ids", &frames),
        ])
        .unwrap();
    assert_eq!(projection.len(), 3);
    assert_eq!(projection[0].as_bytes(), result[0].as_bytes());
    assert_eq!(projection[1].as_bytes(), result[1].as_bytes());
    assert_eq!(projection[2].shape, [4, 2]);
    let expected = result[1]
        .as_bytes()
        .chunks_exact(14)
        .flat_map(|row| row[..4].iter().copied())
        .collect::<Vec<_>>();
    assert_eq!(projection[2].as_bytes(), expected);
    verify_ovis25_mixed_media_generation(
        &mut published_config,
        &mut published_tensors,
        admission.clone(),
        options,
    );
    let windowed = tempfile::tempdir().unwrap();
    let mut window_config = bare_config.clone();
    window_config["window_size"] = json!(1);
    window_config["layer_types"] = json!(["window_attention", "full_attention"]);
    write_checkpoint(windowed.path(), &window_config, &bare_tensors, false);
    let tower = onnx_transformers_importer::import_ovis25_standalone_vision_checkpoint(
        windowed.path(),
        admission.clone(),
        options,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let meta = tower.prepare_inputs([4, 4], &grids, 256, 16).unwrap();
    assert_eq!(meta.encoder.window_ids.as_deref(), Some(&[0, 1, 0, 1][..]));
    let window_ids = Tensor::from_i64(&[4], meta.encoder.window_ids.as_deref().unwrap()).unwrap();
    let enc = import_ovis25_vision_encoder_checkpoint(windowed.path(), admission.clone(), options)
        .unwrap();
    let staged = session(enc.graph, enc.weights, "none")
        .run(&[
            ("hidden_states", &positioned[0]),
            ("position_yx", &coordinates),
            ("frame_ids", &frames),
            ("window_ids", &window_ids),
        ])
        .unwrap();
    let result = session(tower.graph, tower.weights, "none")
        .run(&[
            ("pixel_values", &pixels),
            ("interp_indices", &indices),
            ("interp_weights", &weights),
            ("position_yx", &coordinates),
            ("frame_ids", &frames),
            ("window_ids", &window_ids),
        ])
        .unwrap();
    assert_eq!(result[0].as_bytes(), staged[0].as_bytes());
    assert_ne!(result[0].as_bytes(), actual[0].as_bytes());
    // Collapsing local windows must recover full attention without joining frames.
    let single_window = Tensor::from_i64(&[4], &[0; 4]).unwrap();
    let collapsed =
        import_ovis25_vision_encoder_checkpoint(windowed.path(), admission.clone(), options)
            .unwrap();
    let collapsed = session(collapsed.graph, collapsed.weights, "none")
        .run(&[
            ("hidden_states", &positioned[0]),
            ("position_yx", &coordinates),
            ("frame_ids", &frames),
            ("window_ids", &single_window),
        ])
        .unwrap();
    assert_eq!(collapsed[0].as_bytes(), reference[0].as_bytes());
    let factors = |f: fn(f32) -> f32| {
        Tensor::from_f32(
            &[3, 2],
            &plan
                .position_yx
                .as_flattened()
                .iter()
                .map(|&x| f(x as f32))
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let (graph, weights) =
        import_ovis25_vision_block_checkpoint(full.path(), 0, admission, ImportOptions::default())
            .unwrap();
    let mut block = session(graph, weights, "none");
    let cos = factors(f32::cos);
    let sin = factors(f32::sin);
    let mut x = states;
    for _ in 0..2 {
        let y = block
            .run(&[
                ("hidden_states", &x),
                ("rotary_cos", &cos),
                ("rotary_sin", &sin),
                ("frame_ids", &ids),
            ])
            .unwrap();
        assert_ne!(x.as_bytes(), y[0].as_bytes());
        x = Tensor::from_raw(DataType::BFloat16, vec![3, 4], y[0].as_bytes()).unwrap();
    }
    assert_eq!(out[1].shape, [3, 4]);
    assert_eq!(out[1].as_bytes(), x.as_bytes());
    let vals = x
        .as_bytes()
        .chunks_exact(2)
        .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        .collect::<Vec<_>>();
    let normalized = vals
        .chunks_exact(4)
        .flat_map(|r| {
            let avg = r.iter().sum::<f32>() / 4.;
            let den = (r.iter().map(|a| (a - avg).powi(2)).sum::<f32>() / 4. + 0.25).sqrt();
            [0.5, 1., 2., 0.25]
                .into_iter()
                .zip([0., 0.25, -0.5, 0.])
                .enumerate()
                .map(move |(i, (s, b))| (r[i] - avg) / den * s + b)
        })
        .collect::<Vec<_>>();
    assert_eq!(out[0].shape, [3, 4]);
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&normalized));
    check_composed_vision(config, tensors);
}

fn check_composed_vision(mut config: Value, mut tensors: Vec<SourceTensor>) {
    let root = tempfile::tempdir().unwrap();
    config["visual_vocab_size"] = json!(7);
    config["vit_config"]["hidden_stride"] = json!(2);
    config["vit_config"]["image_size"] = json!(4);
    config["vit_config"]["preserve_original_pe"] = json!(true);
    let values = |len, seed| {
        (0..len)
            .map(|i| ((i * 7 + seed) % 13 - 6) as f32 / 16.)
            .collect::<Vec<_>>()
    };
    for (name, shape, len, seed) in [
        (
            "vit.vision_model.embeddings.patch_embedding.weight",
            vec![4, 3, 2, 2],
            48,
            0,
        ),
        (
            "vit.vision_model.embeddings.patch_embedding.bias",
            vec![4],
            4,
            1,
        ),
        (
            "vit.vision_model.embeddings.position_embedding.weight",
            vec![4, 4],
            16,
            2,
        ),
        ("head.0.weight", vec![3, 16], 48, 3),
        ("head.1.weight", vec![3], 3, 4),
        ("head.1.bias", vec![3], 3, 5),
    ] {
        tensors.push(SourceTensor {
            name: format!("visual_tokenizer.{name}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&values(len, seed)),
        });
    }
    let checkpoint = tensors
        .into_iter()
        .enumerate()
        .flat_map(|(i, t)| {
            [
                t,
                SourceTensor {
                    name: format!("llm.unrelated.{i}"),
                    shape: vec![1],
                    dtype: "BF16",
                    bytes: vec![0; 2],
                },
            ]
        })
        .collect::<Vec<_>>();
    write_checkpoint(root.path(), &config, &checkpoint, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let options = ImportOptions::default();
    let composed = import_ovis25_vision_checkpoint(root.path(), admission.clone(), options)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    assert_eq!(composed.patch_shape, [3, 2, 2]);
    assert!(
        composed
            .prepare_inputs([16, 12], [2, 2, 4], 64, 255)
            .is_err()
    );
    assert!(
        composed
            .prepare_inputs([16, 12], [2, 2, 4], 63, 256)
            .is_err()
    );
    let plan = composed
        .prepare_inputs([16, 12], [2, 2, 4], 64, 256)
        .unwrap();
    let grid = Tensor::from_i64(&[2], &plan.positions.grid_hw).unwrap();
    let order = Tensor::from_i64(&[16], &plan.positions.position_order).unwrap();
    let coords = Tensor::from_i64(&[16, 2], plan.encoder.position_yx.as_flattened()).unwrap();
    let frames = Tensor::from_i64(&[16], &plan.encoder.frame_ids).unwrap();
    let pixels = Tensor::from_f32(&[16, 12], &values(192, 6)).unwrap();
    let actual = session(composed.graph, composed.weights, "none")
        .run(&[
            ("pixel_values", &pixels),
            ("grid_hw", &grid),
            ("position_order", &order),
            ("position_yx", &coords),
            ("frame_ids", &frames),
        ])
        .unwrap();
    let stem =
        import_ovis25_patch_stem_checkpoint(root.path(), admission.clone(), options).unwrap();
    let patches = session(stem.graph, stem.weights, "none")
        .run(&[("pixel_values", &pixels)])
        .unwrap();
    let positions =
        import_ovis25_positions_checkpoint(root.path(), admission.clone(), options).unwrap();
    let positioned = session(positions.graph, positions.weights, "none")
        .run(&[
            ("patch_hidden_states", &patches[0]),
            ("grid_hw", &grid),
            ("position_order", &order),
        ])
        .unwrap();
    let encoder =
        import_ovis25_vision_encoder_checkpoint(root.path(), admission.clone(), options).unwrap();
    let encoded = session(encoder.graph, encoder.weights, "none")
        .run(&[
            ("hidden_states", &positioned[0]),
            ("position_yx", &coords),
            ("frame_ids", &frames),
        ])
        .unwrap();
    let (graph, weights) =
        import_ovis25_visual_tokenizer_checkpoint(root.path(), admission, options).unwrap();
    let tokens = session(graph, weights, "none")
        .run(&[("pre_norm_hidden_states", &encoded[1])])
        .unwrap();
    assert_eq!(actual[0].shape, [4, 7]);
    assert_eq!(actual[0].as_bytes(), tokens[0].as_bytes());
    assert_eq!(actual[1].shape, [16, 4]);
    assert_eq!(actual[1].as_bytes(), encoded[0].as_bytes());
}

#[test]
fn ovis25_positions_match_bicubic_resize_in_repeated_merge_order() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "ovis2_5", "architectures": ["Ovis2_5"], "torch_dtype": "bfloat16",
        "vit_config": {"model_type": "siglip2_navit", "hidden_size": 2, "num_channels": 3,
            "patch_size": 2, "num_patches": -1, "image_size": 4, "hidden_stride": 2, "preserve_original_pe": true}
    });
    let name = "visual_tokenizer.vit.vision_model.embeddings.position_embedding.weight";
    let table = [[0.25, -3.], [4.5, 1.], [1.5, 5.], [-2., 0.5]];
    let tensors = [
        SourceTensor {
            name: name.into(),
            shape: vec![4, 2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(table.as_flattened()),
        },
        SourceTensor {
            name: "model.unrelated.weight".into(),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        },
    ];
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let imported = import_ovis25_positions_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    let initializer = imported.weights.named_initializer(name).unwrap();
    let weight = initializer.weight();
    let WeightRef::External {
        path, offset, dims, ..
    } = weight
    else {
        panic!("expected external original position table");
    };
    assert_eq!((path, *offset), (&windows[name].0, windows[name].1));
    assert_eq!(dims, &[4, 2]);
    assert_eq!(imported.weights.bytes(weight).unwrap(), tensors[0].bytes);

    let grid = [2, 2, 4];
    let err = imported.prepare_inputs([16, 2], grid, 31).err().unwrap();
    assert!(err.to_string().contains("31-element budget"));
    let plan = imported.prepare_inputs([16, 2], grid, 32).unwrap();
    assert_eq!(plan.grid_hw, [2, 4]);
    assert_eq!(
        plan.position_order,
        [0, 1, 4, 5, 2, 3, 6, 7, 0, 1, 4, 5, 2, 3, 6, 7]
    );
    let tall = imported.prepare_inputs([8, 2], [1, 4, 2], 16).unwrap();
    let mut native = session(imported.graph, imported.weights, "none");
    let cubic = |x: f32| {
        let x = x.abs();
        if x <= 1. {
            (1.25 * x - 2.25) * x * x + 1.
        } else if x < 2. {
            ((-0.75 * x + 3.75) * x - 6.) * x + 3.
        } else {
            0.
        }
    };
    for (plan, h, w) in [(plan, 2, 4), (tall, 4, 2)] {
        let n = plan.position_order.len();
        let states = (0..n * 2)
            .map(|i| (i as f32 - 8.) / 16.)
            .collect::<Vec<_>>();
        let hidden =
            Tensor::from_raw(DataType::BFloat16, vec![n, 2], &voxtral_bf16_bytes(&states)).unwrap();
        let grid = Tensor::from_i64(&[2], &plan.grid_hw).unwrap();
        let order = Tensor::from_i64(&[n], &plan.position_order).unwrap();
        let output = native
            .run(&[
                ("patch_hidden_states", &hidden),
                ("grid_hw", &grid),
                ("position_order", &order),
            ])
            .unwrap();
        assert_eq!(output[0].shape, [n, 2]);
        let mut expected = Vec::new();
        for (i, &raster) in plan.position_order.iter().enumerate() {
            let y = (raster / w) as f32;
            let x = (raster % w) as f32;
            let y = (y + 0.5) * 2. / h as f32 - 0.5;
            let x = (x + 0.5) * 2. / w as f32 - 0.5;
            for lane in 0..2 {
                let mut pos = 0.;
                for iy in (y.floor() as i32 - 1)..=(y.floor() as i32 + 2) {
                    for ix in (x.floor() as i32 - 1)..=(x.floor() as i32 + 2) {
                        let p = (iy.clamp(0, 1) * 2 + ix.clamp(0, 1)) as usize;
                        pos += cubic(y - iy as f32) * cubic(x - ix as f32) * table[p][lane];
                    }
                }
                expected.push(states[i * 2 + lane] + half::bf16::from_f32(pos).to_f32());
            }
        }
        assert_eq!(output[0].as_bytes(), voxtral_bf16_bytes(&expected));
    }
}

#[test]
fn ovis25_standalone_position_taps_round_before_reduction() {
    use onnx_transformers_importer::import_ovis25_position_taps_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "ovis2_5_vision", "architectures": ["Ovis2_5VisionModel"],
        "dtype": "bfloat16", "hidden_size": 1, "patch_size": 2, "image_size": 4,
        "spatial_merge_size": 2
    });
    let table = [0.25, 4.5, 1.5, -2.];
    let key = "embeddings.position_embedding.weight";
    write_checkpoint(
        root.path(),
        &config,
        &[SourceTensor {
            name: key.into(),
            shape: vec![4, 1],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&table),
        }],
        false,
    );
    let model = import_ovis25_position_taps_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    let binding = model.weights.named_initializer(key).unwrap();
    assert!(
        model
            .weights
            .external_mmap_provenance(binding.weight())
            .is_some()
    );
    assert!(model.prepare_inputs([16, 1], [2, 2, 4], 255).is_err());
    let taps = model.prepare_inputs([16, 1], [2, 2, 4], 256).unwrap();
    assert_eq!(taps.indices[..8], taps.indices[8..]);
    assert_eq!(taps.weights[..8], taps.weights[8..]);
    assert_eq!(
        taps.indices[0],
        [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 3, 2, 2, 2, 3]
    );
    assert_eq!(&taps.weights[0][..4], &[0.; 4]);
    assert_eq!(&taps.weights[0][8..], &[0.; 8]);
    assert_eq!(
        &taps.weights[0][4..8],
        &[-0.03515625, 0.26171875, 0.87890625, -0.10546875]
    );
    let input = Tensor::zeros(DataType::BFloat16, vec![16, 1]).unwrap();
    let indices = Tensor::from_i64(&[16, 16], taps.indices.as_flattened()).unwrap();
    let coefficients = Tensor::from_f32(&[16, 16], taps.weights.as_flattened()).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("patch_hidden_states", &input),
            ("interp_indices", &indices),
            ("interp_weights", &coefficients),
        ])
        .unwrap();
    let rounded = |x| half::bf16::from_f32(x).to_f32();
    let mut differs_from_wide = false;
    let expected = taps
        .indices
        .iter()
        .zip(taps.weights)
        .map(|(indices, weights)| {
            let narrow = rounded(
                indices
                    .iter()
                    .zip(weights)
                    .map(|(&i, w)| rounded(table[i as usize] * rounded(w)))
                    .sum(),
            );
            let wide = rounded(
                indices
                    .iter()
                    .zip(weights)
                    .map(|(&i, w)| table[i as usize] * w)
                    .sum(),
            );
            differs_from_wide |= narrow != wide;
            narrow
        })
        .collect::<Vec<_>>();
    assert!(differs_from_wide);
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&expected));
}

#[test]
fn ovis25_standalone_patch_stem_keeps_temporal_planes_in_source_order() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "ovis2_5_vision", "architectures": ["Ovis2_5VisionModel"],
        "dtype": "float32", "hidden_size": 2, "num_channels": 2,
        "temporal_patch_size": 2, "patch_size": 1
    });
    let key = "embeddings.patch_embedding.weight";
    let tensors = [
        SourceTensor {
            name: key.into(),
            shape: vec![2, 4, 1, 1],
            dtype: "F32",
            bytes: [1f32, 2., 4., 8., -1., 0., 1., 0.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
        SourceTensor {
            name: "embeddings.patch_embedding.bias".into(),
            shape: vec![2],
            dtype: "F32",
            bytes: [0.5f32, -0.5]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
    ];
    write_checkpoint(root.path(), &config, &tensors, false);
    let model = import_ovis25_patch_stem_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.patch_shape, [4, 1, 1]);
    let weight = model.weights.named_initializer(key).unwrap();
    assert!(
        model
            .weights
            .external_mmap_provenance(weight.weight())
            .is_some()
    );
    assert_eq!(
        model.weights.bytes(weight.weight()).unwrap(),
        tensors[0].bytes
    );
    let pixels = Tensor::from_f32(&[2, 4], &[1., 2., 3., 4., 4., 3., 2., 1.]).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &pixels)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2]);
    assert_eq!(out[0].to_vec_f32(), [49.5, 1.5, 26.5, -2.5]);
}

#[test]
fn ovis25_transformers_prompt_replaces_atoms_and_positive_boundaries() {
    use onnx_transformers_importer::import_ovis25_transformers_visual_prompt_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "ovis2_5", "architectures": ["Ovis2_5ForConditionalGeneration"],
        "dtype": "float32",
        "text_config": {"model_type": "qwen3", "hidden_size": 2, "vocab_size": 10},
        "vision_config": {"model_type": "ovis2_5_vision", "vocab_size": 8, "num_visual_indicator_tokens": 4},
        "image_token_id": 1, "video_token_id": 2,
        "image_start_token_id": 4, "image_end_token_id": 5,
        "video_start_token_id": 6, "video_end_token_id": 7
    });
    let tensors = [
        SourceTensor {
            name: "llm.model.embed_tokens.weight".into(),
            shape: vec![10, 2],
            dtype: "F32",
            bytes: (0..20).flat_map(|i| (i as f32).to_le_bytes()).collect(),
        },
        SourceTensor {
            name: "vte.weight".into(),
            shape: vec![8, 2],
            dtype: "F32",
            bytes: (0..16)
                .flat_map(|i| (100. + i as f32).to_le_bytes())
                .collect(),
        },
    ];
    write_checkpoint(root.path(), &config, &tensors, false);
    let (graph, weights) = import_ovis25_transformers_visual_prompt_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut native = session(graph, weights, "none");
    let ids = Tensor::from_i64(&[2, 4], &[4, 1, 2, 5, 6, 2, 1, 7]).unwrap();
    let images = Tensor::from_f32(&[2, 2], &[30., 31., 32., 33.]).unwrap();
    let videos = Tensor::from_f32(&[2, 2], &[40., 41., 42., 43.]).unwrap();
    let out = native
        .run(&[
            ("input_ids", &ids),
            ("image_features", &images),
            ("video_features", &videos),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [2, 4, 2]);
    assert_eq!(
        out[0].to_vec_f32(),
        [
            108., 109., 30., 31., 40., 41., 110., 111., 112., 113., 42., 43., 32., 33., 114., 115.
        ]
    );
    let ids = Tensor::from_i64(&[1, 3], &[4, 1, 3]).unwrap();
    let image = Tensor::from_f32(&[1, 2], &[30., 31.]).unwrap();
    let empty = Tensor::zeros(DataType::Float32, vec![0, 2]).unwrap();
    let out = native
        .run(&[
            ("input_ids", &ids),
            ("image_features", &image),
            ("video_features", &empty),
        ])
        .unwrap();
    assert_eq!(out[0].to_vec_f32(), [108., 109., 30., 31., 6., 7.]);
    assert!(
        native
            .run(&[
                ("input_ids", &ids),
                ("image_features", &empty),
                ("video_features", &empty)
            ])
            .is_err()
    );
}
