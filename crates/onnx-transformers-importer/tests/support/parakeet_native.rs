use super::*;

#[test]
fn parakeet_preprocessing_matches_pinned_feature_values_and_masks() {
    use nxrt_preprocess::audio::{
        AudioDecodeLimits, AudioProgram, AudioTensorData, encode_wav_f32,
    };
    use onnx_transformers_importer::import_parakeet_preprocessing;

    let root = tempfile::tempdir().unwrap();
    fs::write(
        root.path().join("config.json"),
        json!({
            "model_type": "parakeet_ctc", "architectures": ["ParakeetForCTC"],
            "encoder_config": {"model_type": "parakeet_encoder", "hidden_size": 2,
                "num_mel_bins": 80, "subsampling_factor": 8, "subsampling_conv_channels": 1,
                "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2}
        })
        .to_string(),
    )
    .unwrap();
    let mut config = json!({
        "feature_extractor_type": "ParakeetFeatureExtractor",
        "feature_size": 80, "sampling_rate": 16000, "n_fft": 512,
        "win_length": 400, "hop_length": 160, "preemphasis": 0.97,
        "padding_side": "right", "padding_value": 0.
    });
    let feature_path = root.path().join("preprocessor_config.json");
    fs::write(&feature_path, config.to_string()).unwrap();
    let recipe = import_parakeet_preprocessing(root.path()).unwrap();
    let processor_path = root.path().join("processor_config.json");
    let mut processor = json!({
        "processor_class": "ParakeetProcessor",
        "blank_token": "<blank>",
        "feature_extractor": config,
    });
    fs::write(&processor_path, processor.to_string()).unwrap();
    assert_eq!(import_parakeet_preprocessing(root.path()).unwrap(), recipe);
    processor["processor_class"] = json!("UnrelatedProcessor");
    fs::write(&processor_path, processor.to_string()).unwrap();
    assert!(
        import_parakeet_preprocessing(root.path())
            .unwrap_err()
            .to_string()
            .contains("expected ParakeetProcessor")
    );
    fs::remove_file(processor_path).unwrap();
    let program = AudioProgram::from_program(&recipe).unwrap();
    let wav = |n| {
        let waveform = (0..n)
            .map(|i| ((i * 37 % 127) as f32 - 63.) / 64.)
            .collect::<Vec<_>>();
        encode_wav_f32(&waveform, 16_000, 1).unwrap()
    };
    let [long, short] = [wav(641), wav(479)];
    let output = program
        .run(&[&long, &short], AudioDecodeLimits::APPLICATION_POLICY)
        .unwrap();
    assert_eq!(output[0].shape, [2, 80, 5]);
    assert_eq!(output[1].shape, [2, 5]);
    let AudioTensorData::Fp32(values) = &output[0].data else {
        panic!("expected float32 features");
    };
    let AudioTensorData::Int64(mask) = &output[1].data else {
        panic!("expected int64 validity mask");
    };
    assert_eq!(mask, &[1, 1, 1, 1, 0, 1, 1, 0, 0, 0]);
    // Transformers 5.27.1 ParakeetFeatureExtractor, bands 0, 23 and 79.
    let reference = [
        [
            [0.6541144, -1.4968296, -1.4994141],
            [-1.0473088, 0.41398892, 0.46291843],
            [-0.63940197, 0.5689273, 0.51398516],
            [1.032607, 0.5139185, 0.52251154],
        ],
        [
            [0.70709157, -0.70707756, -0.70708424],
            [-0.70708936, 0.70707947, 0.70708424],
            [0.; 3],
            [0.; 3],
        ],
    ];
    for (batch, rows) in reference.into_iter().enumerate() {
        for (frame, expected) in rows.into_iter().enumerate() {
            for (bin, expected) in [0, 23, 79].into_iter().zip(expected) {
                let actual = values[(batch * 80 + bin) * 5 + frame];
                assert!(
                    (actual - expected).abs() <= 5e-4,
                    "row {batch} frame {frame} band {bin}: {actual} vs {expected}"
                );
            }
        }
    }
    assert!(
        program
            .run(&[&wav(319)], AudioDecodeLimits::APPLICATION_POLICY)
            .unwrap_err()
            .to_string()
            .contains("statistics require more frames")
    );
    config["feature_size"] = json!(81);
    fs::write(feature_path, config.to_string()).unwrap();
    let error = import_parakeet_preprocessing(root.path()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("feature_size 81 disagrees with encoder num_mel_bins 80")
    );
}
use onnx_transformers_importer::import_parakeet_subsampler_checkpoint;

#[test]
fn parakeet_tdt_step_initializes_on_blank_and_replays_on_later_blanks() {
    use nxrt_session::{
        ExecutionProviderOrder,
        state::{BundleOwner, InvocationSession, InvocationType, StateRequirements},
    };
    use onnx_transformers_importer::{
        import_parakeet_rnnt_step_checkpoint, import_parakeet_tdt_step_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "parakeet_tdt", "architectures": ["ParakeetForTDT"], "dtype": "float32",
        "vocab_size": 2, "blank_token_id": 1, "durations": [0, 2],
        "decoder_hidden_size": 1, "num_decoder_layers": 1,
        "encoder_config": {"model_type": "parakeet_encoder", "hidden_size": 2,
            "num_mel_bins": 2, "subsampling_factor": 2, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2}
    });
    let tensors: Vec<_> = [
        ("decoder.embedding.weight", vec![2, 1], vec![2f32, 1.]),
        (
            "decoder.lstm.weight_ih_l0",
            vec![4, 1],
            vec![0.25, -0.5, 1., 0.75],
        ),
        (
            "decoder.lstm.weight_hh_l0",
            vec![4, 1],
            vec![0., 0.25, 0.5, 0.],
        ),
        ("decoder.lstm.bias_ih_l0", vec![4], vec![0.125; 4]),
        (
            "decoder.lstm.bias_hh_l0",
            vec![4],
            vec![-0.25, 0.25, 0., -0.125],
        ),
        ("decoder.decoder_projector.weight", vec![1, 1], vec![2.]),
        ("decoder.decoder_projector.bias", vec![1], vec![0.25]),
        ("encoder_projector.weight", vec![1, 2], vec![1., -1.]),
        ("encoder_projector.bias", vec![1], vec![0.5]),
        ("joint.head.weight", vec![4, 1], vec![1., -2., 3., 0.5]),
        ("joint.head.bias", vec![4], vec![0.125, 0.25, -0.5, 1.]),
    ]
    .into_iter()
    .map(|(name, shape, data)| SourceTensor {
        name: name.into(),
        shape,
        dtype: "F32",
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    })
    .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let imported = import_parakeet_tdt_step_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(imported.vocab_size.get(), 2);
    assert_eq!(imported.blank_token_id, 1);
    assert_eq!(imported.durations, [0, 2]);
    for t in &tensors {
        let w = imported.weights.named_initializer(&t.name).unwrap();
        assert_eq!(imported.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let (graph, groups) = imported.component.into_parts();
    assert!(groups.is_empty());
    let [_, _, prediction, lstm] = *graph.inputs() else {
        panic!("expected two opaque inputs")
    };
    let owner = BundleOwner::new();
    let mut opaque = InvocationSession::new(
        graph.clone(),
        imported.weights.clone(),
        ExecutionProviderOrder::new(crate::cpu_for_test("none")),
        &[("past_prediction", owner.clone()), ("past_lstm.0", owner)],
    )
    .unwrap();
    let flat = nxrt_ir::state::NativeStateGraph::new(graph, &[])
        .unwrap()
        .lower()
        .unwrap();
    let names = [prediction, lstm].map(|id| {
        let fields = &flat.plan.schema().bundle_spec(id).unwrap().fields;
        assert_eq!(fields.len(), 2);
        flat.bundle_ports[&id]
            .iter()
            .map(|&p| flat.graph.value(p).name.clone().unwrap())
            .collect::<Vec<_>>()
    });
    let mut native = session(flat.graph, imported.weights, "none");
    let frame = Tensor::from_f32(&[1, 1, 2], &[0.75, 0.25]).unwrap();
    let initial = [
        Tensor::zeros(DataType::Float32, vec![1, 1, 1]).unwrap(),
        Tensor::zeros(DataType::Bool, vec![1, 1]).unwrap(),
        Tensor::zeros(DataType::Float32, vec![1, 1, 1]).unwrap(),
        Tensor::zeros(DataType::Float32, vec![1, 1, 1]).unwrap(),
    ];
    let mut run = |token, s: &[Tensor]| {
        let ids = Tensor::from_i64(&[1, 1], &[token]).unwrap();
        native
            .run(&[
                ("encoder_frame", &frame),
                ("decoder_input_ids", &ids),
                (&names[0][0], &s[0]),
                (&names[0][1], &s[1]),
                (&names[1][0], &s[2]),
                (&names[1][1], &s[3]),
            ])
            .unwrap()
    };
    let oracle = |x: f32, h: f32, c: f32| {
        let sig = |x: f32| 1. / (1. + (-x).exp());
        let next_c = sig(-0.5 * x + 0.25 * h + 0.375) * c
            + sig(0.25 * x - 0.125) * (x + 0.5 * h + 0.125).tanh();
        let next_h = sig(0.75 * x) * next_c.tanh();
        [next_h, next_c]
    };
    let check = |out: &[Tensor], h: f32, c: f32| {
        let prediction = 2. * h + 0.25;
        let joint = prediction + 1.;
        assert_eq!(out[0].shape, [1, 1, 1, 4]);
        near(
            &out[0].to_vec_f32(),
            &[
                joint + 0.125,
                -2. * joint + 0.25,
                3. * joint - 0.5,
                0.5 * joint + 1.,
            ],
            "TDT token and duration logits",
        );
        near(&out[1].to_vec_f32(), &[prediction], "TDT predictor");
        assert_eq!(out[2].as_bytes(), [1]);
        near(&out[3].to_vec_f32(), &[h], "TDT hidden");
        near(&out[4].to_vec_f32(), &[c], "TDT cell");
    };
    let [h, c] = oracle(1., 0., 0.);
    let first = run(1, &initial);
    check(&first, h, c);
    let blank = run(1, &first[1..]);
    for (old, new) in first.iter().zip(&blank) {
        assert_eq!(old.as_bytes(), new.as_bytes());
    }
    let token = run(0, &blank[1..]);
    let seed = |name, tensors: &[Tensor]| {
        let port = opaque
            .inputs()
            .iter()
            .find(|port| port.name == name)
            .unwrap();
        let InvocationType::State {
            requirements: StateRequirements::Bundle(spec),
            ..
        } = &port.kind
        else {
            panic!("expected a bundle input for {name}");
        };
        assert_eq!(spec.fields.len(), tensors.len());
        opaque
            .initial_fields(
                name,
                spec.fields
                    .iter()
                    .zip(tensors)
                    .map(|(field, tensor)| (field.name.as_str(), tensor.clone()))
                    .collect(),
            )
            .unwrap()
    };
    let initial_prediction = seed("past_prediction", &initial[..2]);
    let initial_lstm = seed("past_lstm.0", &initial[2..]);
    let mut state = [initial_prediction.clone(), initial_lstm.clone()];
    for (id, expected) in [(1, &first), (1, &blank), (0, &token)] {
        let ids = Tensor::from_i64(&[1, 1], &[id]).unwrap();
        let result = opaque
            .invoke(
                &[("encoder_frame", &frame), ("decoder_input_ids", &ids)][..],
                &[("past_prediction", &state[0]), ("past_lstm.0", &state[1])],
            )
            .unwrap();
        assert_eq!(
            result.tensor("logits").unwrap().as_bytes(),
            expected[0].as_bytes()
        );
        state = ["present_prediction", "present_lstm.0"]
            .map(|name| result.state(name).unwrap().clone());
        let fields = state[0]
            .export_fields()
            .unwrap()
            .into_iter()
            .chain(state[1].export_fields().unwrap());
        for ((_, actual), expected) in fields.zip(&expected[1..]) {
            assert_eq!(actual.shape, expected.shape);
            assert_eq!(actual.as_bytes(), expected.as_bytes());
        }
    }
    let initial_fields = initial_prediction
        .export_fields()
        .unwrap()
        .into_iter()
        .chain(initial_lstm.export_fields().unwrap());
    for ((_, actual), expected) in initial_fields.zip(&initial) {
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let rnnt = tempfile::tempdir().unwrap();
    let mut cfg = cfg;
    cfg["model_type"] = json!("parakeet_rnnt");
    cfg["architectures"] = json!(["ParakeetForRNNT"]);
    cfg.as_object_mut().unwrap().remove("durations");
    cfg["max_symbols_per_step"] = json!(3);
    let mut tensors = tensors;
    for tensor in tensors
        .iter_mut()
        .filter(|t| t.name.starts_with("joint.head."))
    {
        tensor.shape[0] = 2;
        tensor.bytes.truncate(8);
    }
    write_checkpoint(rnnt.path(), &cfg, &tensors, true);
    let model = import_parakeet_rnnt_step_checkpoint(
        rnnt.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.max_symbols_per_step.get(), 3);
    assert_eq!(model.vocab_size.get(), 2);
    assert_eq!(model.blank_token_id, 1);
    let (graph, groups) = model.component.into_parts();
    assert!(groups.is_empty());
    let flat = nxrt_ir::state::NativeStateGraph::new(graph, &[])
        .unwrap()
        .lower()
        .unwrap();
    let mut model = session(flat.graph, model.weights, "none");
    let ids = Tensor::from_i64(&[1, 1], &[1]).unwrap();
    let out = model
        .run(&[
            ("encoder_frame", &frame),
            ("decoder_input_ids", &ids),
            (&names[0][0], &initial[0]),
            (&names[0][1], &initial[1]),
            (&names[1][0], &initial[2]),
            (&names[1][1], &initial[3]),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [1, 1, 1, 2]);
    assert_eq!(out[0].as_bytes(), &first[0].as_bytes()[..8]);
    for (actual, expected) in out[1..].iter().zip(&first[1..]) {
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let [h, c] = oracle(2., h, c);
    check(&token, h, c);
}

#[test]
fn parakeet_tdt_relative_attention_uses_signed_query_key_offsets() {
    use onnx_transformers_importer::import_parakeet_attention_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "parakeet_tdt", "architectures": ["ParakeetForTDT"], "dtype": "float32",
        "encoder_config": {"model_type": "parakeet_encoder", "hidden_size": 2,
            "num_mel_bins": 2, "subsampling_factor": 2, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_attention_heads": 1, "num_hidden_layers": 1, "attention_bias": false}
    });
    let identity = vec![1f32, 0., 0., 1.];
    let tensors: Vec<_> = [
        ("q_proj.weight", vec![2, 2], identity.clone()),
        ("k_proj.weight", vec![2, 2], identity.clone()),
        ("v_proj.weight", vec![2, 2], identity.clone()),
        ("o_proj.weight", vec![2, 2], identity.clone()),
        ("relative_k_proj.weight", vec![2, 2], identity),
        ("bias_u", vec![1, 2], vec![0.25, -0.5]),
        ("bias_v", vec![1, 2], vec![0.75, 0.25]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("encoder.layers.0.self_attn.{key}"),
        shape,
        dtype: "F32",
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    })
    .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, weights) = import_parakeet_attention_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        0,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let rows = [[1f32, 0.], [0., 2.], [-1., 1.]];
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 3], &[1, 0, 1]).unwrap();
    let run = |native: &mut InferenceSession, rows: &[[f32; 2]; 3]| {
        let x = Tensor::from_f32(&[1, 3, 2], rows.as_flattened()).unwrap();
        native
            .run(&[("hidden_states", &x), ("attention_mask", &mask)])
            .unwrap()
    };
    let out = run(&mut native, &rows);
    let expected = rows
        .iter()
        .enumerate()
        .flat_map(|(i, q)| {
            let scores = [0, 2].map(|j| {
                let k = rows[j];
                let (sin, cos) = (i as f32 - j as f32).sin_cos();
                let ac = (q[0] + 0.25) * k[0] + (q[1] - 0.5) * k[1];
                let bd = (q[0] + 0.75) * sin + (q[1] + 0.25) * cos;
                ((ac + bd) * 2f32.sqrt().recip()).exp()
            });
            let p = scores[1] / (scores[0] + scores[1]);
            [1. - 2. * p, p]
        })
        .collect::<Vec<_>>();
    assert_eq!(out[0].shape, [1, 3, 2]);
    near(&out[0].to_vec_f32(), &expected, "Parakeet relative scores");
    let mut different = rows;
    different[1] = [99., -45.];
    let changed = run(&mut native, &different);
    let a = out[0].to_vec_f32();
    let b = changed[0].to_vec_f32();
    assert_eq!((&a[..2], &a[4..]), (&b[..2], &b[4..]));
}

#[test]
fn parakeet_tdt_subsampler_masks_after_not_before_first_convolution() {
    use onnx_transformers_importer::{
        import_parakeet_ctc_checkpoint, import_parakeet_encoder_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "parakeet_tdt", "architectures": ["ParakeetForTDT"], "dtype": "float32",
        "encoder_config": {"model_type": "parakeet_encoder", "hidden_size": 2,
            "num_mel_bins": 2, "subsampling_factor": 2, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_attention_heads": 1, "num_hidden_layers": 1, "attention_bias": false,
            "intermediate_size": 2, "conv_kernel_size": 3, "convolution_bias": false,
            "scale_input": true}
    });
    let mut tensors: Vec<_> = [
        (
            "layers.0.weight",
            vec![1, 1, 3, 3],
            vec![0f32, 0., 0., 0., 1., 0., 0., 2., 0.],
        ),
        ("layers.0.bias", vec![1], vec![1.]),
        ("linear.weight", vec![2, 1], vec![1., -2.]),
        ("linear.bias", vec![2], vec![0.25, -0.5]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("encoder.subsampling.{key}"),
        shape,
        dtype: "F32",
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    })
    .collect();
    let stem_roles = tensors.len();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("encoder.layers.0.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
    };
    for norm in [
        "norm_feed_forward1",
        "norm_self_att",
        "norm_conv",
        "norm_feed_forward2",
        "norm_out",
    ] {
        add(&format!("{norm}.weight"), &[2], &[0.75, 1.5]);
        add(&format!("{norm}.bias"), &[2], &[0.125, -0.5]);
    }
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj"] {
        add(&format!("self_attn.{proj}.weight"), &[2, 2], &[0.; 4]);
    }
    for name in ["bias_u", "bias_v"] {
        add(&format!("self_attn.{name}"), &[1, 2], &[0.; 2]);
    }
    for i in [1, 2] {
        add(
            &format!("feed_forward{i}.linear1.weight"),
            &[2, 2],
            &[1., 0., 0., 1.],
        );
        add(
            &format!("feed_forward{i}.linear2.weight"),
            &[2, 2],
            &[0., 2., 1., 0.],
        );
    }
    add(
        "conv.pointwise_conv1.weight",
        &[4, 2, 1],
        &[1., 0., 0., 1., 0., 0., 0., 0.],
    );
    add(
        "conv.depthwise_conv.weight",
        &[2, 1, 3],
        &[0., 1., 2., 0., 1., 2.],
    );
    add("conv.pointwise_conv2.weight", &[2, 2, 1], &[1., 0., 0., 1.]);
    for role in ["weight", "bias", "running_mean", "running_var"] {
        add(
            &format!("conv.norm.{role}"),
            &[2],
            &[if matches!(role, "weight" | "running_var") {
                1.
            } else {
                0.
            }; 2],
        );
    }
    let counter = "encoder.layers.0.conv.norm.num_batches_tracked";
    tensors.push(SourceTensor {
        name: counter.into(),
        shape: vec![],
        dtype: "I64",
        bytes: 7i64.to_le_bytes().to_vec(),
    });
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, weights) = import_parakeet_subsampler_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in &tensors[..stem_roles] {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let mel = Tensor::from_f32(&[1, 4, 2], &[1., 2., 4., 8., 73., 91., 99., 37.]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 4], &[1, 0, 0, 0]).unwrap();
    let y = native
        .run(&[("input_features", &mel), ("attention_mask", &mask)])
        .unwrap();
    assert_eq!(y[0].shape, [1, 2, 2]);
    assert_eq!(y[0].to_vec_f32(), [10.25, -20.5, 0.25, -0.5]);
    assert_eq!(y[1].as_bytes(), [1, 0]);

    let (graph, weights) = import_parakeet_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(weights.named_initializer(counter).is_none());
    for t in &tensors[..tensors.len() - 1] {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let out = session(graph, weights, "none")
        .run(&[("input_features", &mel), ("attention_mask", &mask)])
        .unwrap();
    let standalone = tempfile::tempdir().unwrap();
    let mut encoder_cfg = cfg["encoder_config"].clone();
    encoder_cfg["architectures"] = json!(["ParakeetEncoder"]);
    encoder_cfg["dtype"] = json!("float32");
    let bare_tensors = tensors
        .iter()
        .map(|tensor| SourceTensor {
            name: tensor.name.strip_prefix("encoder.").unwrap().into(),
            shape: tensor.shape.clone(),
            dtype: tensor.dtype,
            bytes: tensor.bytes.clone(),
        })
        .collect::<Vec<_>>();
    write_checkpoint(standalone.path(), &encoder_cfg, &bare_tensors, true);
    let (graph, weights) = import_parakeet_encoder_checkpoint(
        standalone.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for tensor in &bare_tensors[..bare_tensors.len() - 1] {
        let weight = weights.named_initializer(&tensor.name).unwrap();
        assert_eq!(weights.bytes(weight.weight()).unwrap(), tensor.bytes);
    }
    let bare = session(graph, weights, "none")
        .run(&[("input_features", &mel), ("attention_mask", &mask)])
        .unwrap();
    assert_eq!(bare.len(), out.len());
    for (actual, expected) in bare.iter().zip(&out) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.dtype, expected.dtype);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let ctc_root = tempfile::tempdir().unwrap();
    let mut ctc_cfg = cfg.clone();
    ctc_cfg["model_type"] = json!("parakeet_ctc");
    ctc_cfg["architectures"] = json!(["ParakeetForCTC"]);
    ctc_cfg["dtype"] = json!("bfloat16");
    ctc_cfg["vocab_size"] = json!(3);
    ctc_cfg["pad_token_id"] = json!(2);
    for (role, shape, data) in [
        ("weight", vec![3, 2, 1], vec![1f32, 2., 0., 1., -1., 0.]),
        ("bias", vec![3], vec![0.125, 0.25, -0.5]),
    ] {
        tensors.push(SourceTensor {
            name: format!("ctc_head.{role}"),
            shape,
            dtype: "F32",
            bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
        });
    }
    write_checkpoint(ctc_root.path(), &ctc_cfg, &tensors, true);
    let ctc = import_parakeet_ctc_checkpoint(
        ctc_root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(ctc.blank_token_id, 2);
    for tensor in &tensors[tensors.len() - 2..] {
        let weight = ctc.weights.named_initializer(&tensor.name).unwrap();
        assert_eq!(ctc.weights.bytes(weight.weight()).unwrap(), tensor.bytes);
    }
    let ctc_output = session(ctc.graph, ctc.weights, "none")
        .run(&[("input_features", &mel), ("attention_mask", &mask)])
        .unwrap();
    let expected = out[0]
        .to_vec_f32()
        .chunks_exact(2)
        .flat_map(|r| [r[0] + 2. * r[1] + 0.125, r[1] + 0.25, -r[0] - 0.5])
        .collect::<Vec<_>>();
    assert_eq!(ctc_output[0].shape, [1, 2, 3]);
    assert_eq!(ctc_output[1].as_bytes(), out[1].as_bytes());
    near(
        &ctc_output[0].to_vec_f32(),
        &expected,
        "Parakeet CTC readout",
    );
    ctc_cfg["pad_token_id"] = json!(3);
    fs::write(ctc_root.path().join("config.json"), ctc_cfg.to_string()).unwrap();
    let Err(error) = import_parakeet_ctc_checkpoint(
        ctc_root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    ) else {
        panic!("CTC import accepted an out-of-vocabulary blank token");
    };
    assert!(
        error
            .to_string()
            .contains("blank ID 3 is outside vocabulary 3")
    );
    let norm = |[a, b]: [f32; 2]| {
        let mean = (a + b) * 0.5;
        let [a, b] = [a - mean, b - mean];
        let inv = ((a * a + b * b) * 0.5 + 1e-5).sqrt().recip();
        [a * inv * 0.75 + 0.125, b * inv * 1.5 - 0.5]
    };
    let silu = |x: f32| x / (1. + (-x).exp());
    let ffn = |x: [f32; 2]| {
        let [a, b] = norm(x);
        [x[0] + silu(b), x[1] + 0.5 * silu(a)]
    };
    let x = ffn([10.25 * 2f32.sqrt(), -20.5 * 2f32.sqrt()]);
    let [a, b] = norm(x).map(|v| silu(v * 0.5 / (1f32 + 1e-5).sqrt()));
    let expected = norm(ffn([x[0] + a, x[1] + b]));
    assert_eq!(out[0].shape, [1, 2, 2]);
    near(
        &out[0].to_vec_f32()[..2],
        &expected,
        "Parakeet encoded valid frame",
    );
    assert_eq!(out[1].dtype, DataType::Int32);
    assert_eq!(out[1].as_bytes(), [1, 0, 0, 0, 0, 0, 0, 0]);
}
