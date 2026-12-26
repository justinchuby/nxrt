use super::*;
use onnx_transformers_importer::{
    import_moonshine_streaming_decoder_checkpoint,
    import_moonshine_streaming_decoder_with_history_checkpoint,
    import_moonshine_streaming_projected_decoder_checkpoint,
    import_moonshine_streaming_self_attention_checkpoint,
    import_moonshine_streaming_waveform_logits_checkpoint,
};

const IDENTITY: [f32; 16] = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];

fn decoder_fixture(positions: usize) -> (Value, Vec<SourceTensor>) {
    let config = json!({"model_type":"moonshine_streaming",
        "hidden_size":4,"encoder_config":{"hidden_size":4},"max_position_embeddings":positions,
        "vocab_size":4,"num_hidden_layers":1,"num_attention_heads":1,"intermediate_size":2,
        "rope_parameters":{"partial_rotary_factor":0.5}});
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        tensors.push(SourceTensor {
            name: key.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let ns = "model.decoder.";
    add(&format!("{ns}embed_tokens.weight"), &[4, 4], &IDENTITY);
    add(
        &format!("{ns}pos_emb.weight"),
        &[positions, 4],
        &vec![0.25; positions * 4],
    );
    add("proj_out.weight", &[4, 4], &IDENTITY);
    add(&format!("{ns}norm.weight"), &[4], &[1.; 4]);
    let layer = format!("{ns}layers.0");
    for norm in [
        "input_layernorm",
        "post_attention_layernorm",
        "final_layernorm",
    ] {
        add(&format!("{layer}.{norm}.weight"), &[4], &[1.; 4]);
    }
    for kind in ["self_attn", "encoder_attn"] {
        for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            add(
                &format!("{layer}.{kind}.{projection}.weight"),
                &[4, 4],
                &IDENTITY,
            );
        }
    }
    add(&format!("{layer}.mlp.fc1.weight"), &[4, 4], &[0.; 16]);
    add(&format!("{layer}.mlp.fc1.bias"), &[4], &[2., -1., 0.5, 1.]);
    add(
        &format!("{layer}.mlp.fc2.weight"),
        &[4, 2],
        &[1., 0., 0., 1., 0., 0., 0., 0.],
    );
    add(&format!("{layer}.mlp.fc2.bias"), &[4], &[0.; 4]);
    (config, tensors)
}

#[test]
fn moonshine_decoder_replays_two_stateful_layers_against_the_whole_prefix() {
    use nxrt_ir::state::KvHistory;
    use nxrt_session::{
        ExecutionProviderOrder, cpu_allocator,
        state::{InvocationSession, KvOwner},
    };
    let dir = tempfile::tempdir().unwrap();
    let (mut config, mut tensors) = decoder_fixture(4);
    config["num_hidden_layers"] = json!(2);
    let successor = tensors
        .iter()
        .filter_map(|tensor| {
            let key = tensor.name.strip_prefix("model.decoder.layers.0.")?;
            Some(SourceTensor {
                name: format!("model.decoder.layers.1.{key}"),
                shape: tensor.shape.clone(),
                bytes: tensor.bytes.clone(),
                dtype: tensor.dtype,
            })
        })
        .collect::<Vec<_>>();
    tensors.extend(successor);
    write_checkpoint(dir.path(), &config, &tensors, true);
    let admission = Arc::new(Admission::default());
    let options = ImportOptions::default();
    let prefix =
        import_moonshine_streaming_decoder_checkpoint(dir.path(), admission.clone(), options)
            .unwrap();
    let stateful = import_moonshine_streaming_decoder_with_history_checkpoint(
        dir.path(),
        admission.clone(),
        options,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let projected =
        import_moonshine_streaming_projected_decoder_checkpoint(dir.path(), admission, options)
            .unwrap_or_else(|e| panic!("{e:#}"));
    let key_weight = "model.decoder.layers.0.encoder_attn.k_proj.weight";
    assert!(
        projected
            .memory_weights
            .named_initializer(key_weight)
            .is_some()
    );
    assert!(
        projected
            .decoder
            .weights
            .named_initializer(key_weight)
            .is_none()
    );
    let audio = Tensor::from_f32(&[1, 2, 4], &[0., 1., 0., 0., 0., 0., 3., 0.]).unwrap();
    let pairs = session(projected.memory_graph, projected.memory_weights, "none")
        .run(&[("encoder_hidden_states", &audio)])
        .unwrap();
    assert_eq!(pairs.len(), 4);
    for pair in &pairs {
        assert_eq!(pair.shape, [1, 2, 4]);
        near(
            &pair.to_vec_f32(),
            &[0.25, 1.25, 0.25, 0.25, 0.25, 0.25, 3.25, 0.25],
            "projected audio positions",
        );
    }
    let audio_mask = Tensor::from_raw(DataType::Bool, vec![1, 2], &[1, 0]).unwrap();
    let ids = Tensor::from_i64(&[1, 3], &[0, 1, 2]).unwrap();
    let text_mask = Tensor::from_i64(&[1, 3], &[1; 3]).unwrap();
    let expected = session(prefix.graph, prefix.weights, "none")
        .run(&[
            ("input_ids", &ids),
            ("attention_mask", &text_mask),
            ("encoder_hidden_states", &audio),
            ("encoder_attention_mask", &audio_mask),
        ])
        .unwrap()[0]
        .to_vec_f32();
    let cap = std::num::NonZeroUsize::new(4).unwrap();
    for (model, projected) in [(stateful, false), (projected.decoder, true)] {
        let mut native = InvocationSession::new(
            model.graph,
            model.weights,
            ExecutionProviderOrder::new(cpu_allocator()),
            &[
                ("past.0", KvOwner::dense(cap)),
                ("past.1", KvOwner::dense(cap)),
            ],
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let history = KvHistory {
            batch: 1,
            heads: 1,
            length: 0,
            key_width: 4,
            value_width: 4,
        };
        let mut a = native.empty_with("past.0", history).unwrap();
        let mut b = native.empty_with("past.1", history).unwrap();
        for (start, tokens, mask) in [
            (0, &[0i64, 1][..], &[1u8, 0, 1, 1][..]),
            (2, &[2][..], &[1, 1, 1][..]),
        ] {
            let end = start + tokens.len();
            let ids = Tensor::from_i64(&[1, tokens.len()], tokens).unwrap();
            let positions = Tensor::from_i64(
                &[1, tokens.len()],
                &(start as i64..end as i64).collect::<Vec<_>>(),
            )
            .unwrap();
            let mask =
                Tensor::from_raw(DataType::Bool, vec![1, 1, tokens.len(), end], mask).unwrap();
            let mut feeds = vec![
                ("input_ids", &ids),
                ("position_ids", &positions),
                ("attention_mask", &mask),
                ("encoder_attention_mask", &audio_mask),
            ];
            if projected {
                feeds.extend(
                    [
                        "cross.0.key",
                        "cross.0.value",
                        "cross.1.key",
                        "cross.1.value",
                    ]
                    .into_iter()
                    .zip(&pairs),
                );
            } else {
                feeds.push(("encoder_hidden_states", &audio));
            }
            let out = native
                .invoke(&feeds, &[("past.0", &a), ("past.1", &b)])
                .unwrap_or_else(|e| panic!("{e:#}"));
            near(
                &out.tensor("logits").unwrap().to_vec_f32(),
                &expected[4 * start..4 * end],
                "whole decoder 2+1 replay",
            );
            a = out.state("present.0").unwrap().clone();
            b = out.state("present.1").unwrap().clone();
            assert_eq!(
                [a.history().unwrap().length, b.history().unwrap().length],
                [end; 2]
            );
        }
    }
}

#[test]
fn moonshine_waveform_logits_match_the_staged_path_with_audio_padding() {
    let dir = tempfile::tempdir().unwrap();
    let (mut cfg, mut tensors) = decoder_fixture(5);
    cfg["encoder_config"] = json!({
        "model_type":"moonshine_streaming_encoder","hidden_size":4,
        "sample_rate":1000,"frame_ms":2.0,"num_hidden_layers":1,"num_attention_heads":1,
        "num_key_value_heads":1,"intermediate_size":4,"sliding_windows":[[2,1]],
    });
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("model.encoder.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    add(
        "embedder.linear.weight",
        &[4, 2],
        &[1., 0., 0., 1., 0., 0., 0., 0.],
    );
    add("embedder.comp.log_k", &[], &[0.]);
    add("embedder.conv1.weight", &[8, 4, 5], &[0.; 160]);
    add("embedder.conv1.bias", &[8], &[0.; 8]);
    add("embedder.conv2.weight", &[4, 8, 5], &[0.; 160]);
    add("embedder.conv2.bias", &[4], &[0.5, 1., -0.25, 0.]);
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        add(
            &format!("layers.0.self_attn.{name}.weight"),
            &[4, 4],
            &[0.; 16],
        );
    }
    for name in ["fc1", "fc2"] {
        add(&format!("layers.0.mlp.{name}.weight"), &[4, 4], &[0.; 16]);
        add(&format!("layers.0.mlp.{name}.bias"), &[4], &[0.; 4]);
    }
    for name in [
        "layers.0.input_layernorm",
        "layers.0.post_attention_layernorm",
        "final_norm",
    ] {
        add(&format!("{name}.gamma"), &[4], &[0.; 4]);
    }
    write_checkpoint(dir.path(), &cfg, &tensors, true);
    let admission = Arc::new(Admission::default());
    let options = ImportOptions::default();
    let encoder =
        import_moonshine_streaming_encoder_checkpoint(dir.path(), admission.clone(), options)
            .unwrap();
    let decoder =
        import_moonshine_streaming_decoder_checkpoint(dir.path(), admission.clone(), options)
            .unwrap();
    let composed =
        import_moonshine_streaming_waveform_logits_checkpoint(dir.path(), admission, options)
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        [
            composed.sample_rate,
            composed.frame_samples,
            composed.max_audio_frames
        ],
        [1000, 2, 5]
    );
    let waveform = Tensor::from_f32(&[2, 36], &[0.; 72]).unwrap();
    let audio_mask = Tensor::from_i64(
        &[2, 36],
        &(0..72).map(|i| i64::from(i < 39)).collect::<Vec<_>>(),
    )
    .unwrap();
    let text = Tensor::from_i64(&[2, 2], &[0, 1, 2, 3]).unwrap();
    let text_mask = Tensor::from_i64(&[2, 2], &[1; 4]).unwrap();
    let audio = session(encoder.graph, encoder.weights, "none")
        .run(&[("input_values", &waveform), ("attention_mask", &audio_mask)])
        .unwrap();
    assert_eq!(audio[1].as_bytes(), &[1, 1, 1, 1, 1, 1, 1, 1, 1, 0]);
    let mut decoder = session(decoder.graph, decoder.weights, "none");
    let decode = |runtime: &mut InferenceSession, mask: &Tensor| {
        runtime
            .run(&[
                ("input_ids", &text),
                ("attention_mask", &text_mask),
                ("encoder_hidden_states", &audio[0]),
                ("encoder_attention_mask", mask),
            ])
            .unwrap()
    };
    let staged = decode(&mut decoder, &audio[1]);
    let unmasked = Tensor::from_raw(DataType::Bool, vec![2, 5], &[1; 10]).unwrap();
    let unmasked = decode(&mut decoder, &unmasked);
    let out = session(composed.graph, composed.weights, "none")
        .run(&[
            ("input_values", &waveform),
            ("audio_sample_mask", &audio_mask),
            ("input_ids", &text),
            ("attention_mask", &text_mask),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2, 4]);
    let logits = out[0].to_vec_f32();
    near(
        &logits,
        &staged[0].to_vec_f32(),
        "composed Moonshine waveform logits",
    );
    assert!(
        logits
            .iter()
            .zip(unmasked[0].to_vec_f32())
            .any(|(a, b)| (a - b).abs() > 0.01)
    );
}

#[test]
fn moonshine_decoder_respects_causal_text_and_masked_audio_keys() {
    let dir = tempfile::tempdir().unwrap();
    let (config, tensors) = decoder_fixture(4);
    write_checkpoint(dir.path(), &config, &tensors, true);
    let model = import_moonshine_streaming_decoder_checkpoint(
        dir.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut run = session(model.graph, model.weights, "none");
    let decode = |run: &mut InferenceSession, ids: &[i64], audio: &[f32]| {
        let ids = Tensor::from_i64(&[1, 2], ids).unwrap();
        let text_mask = Tensor::from_i64(&[1, 2], &[1, 1]).unwrap();
        let audio = Tensor::from_f32(&[1, 2, 4], audio).unwrap();
        let audio_mask = Tensor::from_raw(DataType::Bool, vec![1, 2], &[1, 0]).unwrap();
        let out = run
            .run(&[
                ("input_ids", &ids),
                ("attention_mask", &text_mask),
                ("encoder_hidden_states", &audio),
                ("encoder_attention_mask", &audio_mask),
            ])
            .unwrap();
        assert_eq!(out[0].shape, [1, 2, 4]);
        out[0].to_vec_f32()
    };
    let baseline = decode(&mut run, &[0, 1], &[0., 1., 0., 0., 0., 0., 0., 0.]);
    let changed = decode(&mut run, &[0, 2], &[0., 1., 0., 0., 0., 0., 9., 0.]);
    near(
        &baseline[..4],
        &changed[..4],
        "causal prefix ignores later text and masked audio",
    );
    assert!((baseline[5] - changed[5]).abs() > 0.01);
    let gate = |x: f32| x / (1. + (-x).exp());
    let a = 0.75f32 / (0.1875f32 + 1e-5).sqrt();
    let x = [
        1. + a + 0.25 + 2. * gate(0.5),
        -a / 3. + 1.25 - gate(1.),
        -a / 3. + 0.25,
        -a / 3. + 0.25,
    ];
    let mean = x.iter().sum::<f32>() / 4.;
    let s = (x.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / 4. + 1e-5).sqrt();
    near(
        &baseline[..4],
        &x.map(|a| (a - mean) / s),
        "decoder value-before-gate projection order",
    );

    check_self_attention(dir.path(), &IDENTITY, a);
}

fn check_self_attention(directory: &Path, identity: &[f32; 16], a: f32) {
    use nxrt_ir::state::{KvHistory, NativeKvInput, NativeStateGraph};
    use nxrt_session::{
        ExecutionProviderOrder, cpu_allocator,
        state::{InvocationSession, KvOwner},
    };
    let model = import_moonshine_streaming_self_attention_checkpoint(
        directory,
        0,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(model.weights.named_initializer("proj_out.weight").is_none());
    assert_eq!(model.graph.inputs().len(), 4);
    assert_eq!(model.graph.outputs().len(), 2);
    let capacity = std::num::NonZeroUsize::new(4).unwrap();
    let past = model
        .graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| model.graph.value(id).name.as_deref() == Some("past"))
        .unwrap();
    let native = NativeStateGraph::new(
        model.graph.clone(),
        &[NativeKvInput {
            input: past,
            capacity,
        }],
    )
    .unwrap();
    let plan = native
        .partition_kv_rows()
        .expect("self-attention admits runtime partitioning");
    assert_eq!(plan.regions.len(), 1);
    assert!(plan.waves[0].projections.is_some());
    assert!(plan.consumers.is_some());

    let open = |graph| {
        InvocationSession::new(
            graph,
            model.weights.clone(),
            ExecutionProviderOrder::new(cpu_allocator()),
            &[("past", KvOwner::dense(capacity))],
        )
        .unwrap_or_else(|e| panic!("{e:#}"))
    };
    // Inspect Q only in the diagnostic copy. K and V are observable in present.
    let mut tapped = model.graph.clone();
    let query = tapped
        .nodes()
        .values()
        .find(|n| n.op_type == "KVAttention")
        .unwrap()
        .inputs()[0]
        .unwrap();
    tapped.value_mut(query).set_name(Some("probe_query".into()));
    tapped.add_output(query);
    let mut read = open(tapped);
    let empty = |session: &InvocationSession| {
        session
            .empty_with(
                "past",
                KvHistory {
                    batch: 1,
                    heads: 1,
                    length: 0,
                    key_width: 4,
                    value_width: 4,
                },
            )
            .unwrap()
    };
    let mut state = empty(&read);
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut updates = Vec::new();
    for step in 0..2 {
        let hidden = Tensor::from_f32(&[1, 1, 4], &IDENTITY[4 * step..4 * (step + 1)]).unwrap();
        let position = Tensor::from_i64(&[1, 1], &[step as i64]).unwrap();
        let v = std::array::from_fn::<_, 4, _>(|i| if i == step { a } else { -a / 3. });
        let (sin, cos) = (step as f32).sin_cos();
        let q = [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos, v[2], v[3]];
        keys.push(q);
        values.push(v);
        let scores = keys
            .iter()
            .map(|k| (q.iter().zip(k).map(|(x, y)| x * y).sum::<f32>() * 0.5).exp())
            .collect::<Vec<_>>();
        let total = scores.iter().sum::<f32>();
        let expected = std::array::from_fn::<_, 4, _>(|i| {
            values
                .iter()
                .zip(&scores)
                .map(|(v, s)| v[i] * s / total)
                .sum()
        });
        let mask =
            Tensor::from_raw(DataType::Bool, vec![1, 1, 1, step + 1], &[1, 1][..step + 1]).unwrap();
        let out = read
            .invoke(
                &[
                    ("hidden_states", &hidden),
                    ("position_ids", &position),
                    ("attention_mask", &mask),
                ],
                &[("past", &state)],
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
        near(
            &out.tensor("attention_update").unwrap().to_vec_f32(),
            &expected,
            "Moonshine typed attention replay",
        );
        near(
            &out.tensor("probe_query").unwrap().to_vec_f32(),
            &q,
            "Moonshine projected adjacent-pair rotary",
        );
        updates.extend(expected);
        state = out.state("present").unwrap().clone();
        assert_eq!(state.history().unwrap().length, step + 1);
        let [k, v] = state.export().unwrap();
        near(
            &k.to_vec_f32(),
            keys.as_flattened(),
            "Moonshine projected key rotary",
        );
        near(
            &v.to_vec_f32(),
            values.as_flattened(),
            "Moonshine unrotated values",
        );
    }

    let mut chunk = open(model.graph);
    let initial = empty(&chunk);
    let hidden = Tensor::from_f32(&[1, 2, 4], &identity[..8]).unwrap();
    let position = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 1, 2, 2], &[1, 0, 1, 1]).unwrap();
    let out = chunk
        .invoke(
            &[
                ("hidden_states", &hidden),
                ("position_ids", &position),
                ("attention_mask", &mask),
            ],
            &[("past", &initial)],
        )
        .unwrap();
    near(
        &out.tensor("attention_update").unwrap().to_vec_f32(),
        &updates,
        "Moonshine causal chunk",
    );
    let [k, v] = out.state("present").unwrap().export().unwrap();
    near(&k.to_vec_f32(), keys.as_flattened(), "Moonshine chunk keys");
    near(
        &v.to_vec_f32(),
        values.as_flattened(),
        "Moonshine chunk values",
    );
}
use onnx_transformers_importer::{
    import_moonshine_streaming_encoder_checkpoint, import_moonshine_streaming_frontend_checkpoint,
    import_moonshine_streaming_memory_checkpoint,
};

#[test]
fn moonshine_decoder_memory_preserves_absolute_audio_positions_and_projection_order() {
    let input = Tensor::from_f32(&[2, 2, 2], &[1., 2., 3., 4., -1., -2., -3., -4.]).unwrap();
    for (prefix, decoder_width) in [("decoder.", 2), ("model.decoder.", 1)] {
        let dir = tempfile::tempdir().unwrap();
        let config = json!({"model_type":"moonshine_streaming",
            "hidden_size":decoder_width,"max_position_embeddings":3,
            "encoder_config":{"model_type":"moonshine_streaming_encoder","hidden_size":2}});
        let tensor = |role, shape, vals: &[f32]| SourceTensor {
            name: format!("{prefix}{role}"),
            shape,
            dtype: "F32",
            bytes: vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let mut tensors = vec![
            tensor(
                "pos_emb.weight",
                vec![3, 2],
                &[0.5, 1., -1., 0.5, 90., -90.],
            ),
            tensor(
                "embed_tokens.weight",
                vec![1, decoder_width],
                &[0., 0.][..decoder_width],
            ),
        ];
        if decoder_width == 1 {
            tensors.push(tensor("proj.weight", vec![1, 2], &[2., -0.5]));
        }
        let windows = write_checkpoint(dir.path(), &config, &tensors, true);
        let model = import_moonshine_streaming_memory_checkpoint(
            dir.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(
            [
                model.max_audio_frames,
                model.input_width,
                model.output_width
            ],
            [3, 2, decoder_width]
        );
        assert!(
            model
                .weights
                .named_initializer(&format!("{prefix}embed_tokens.weight"))
                .is_none()
        );
        let key = format!("{prefix}pos_emb.weight");
        let param = model.weights.named_initializer(&key).unwrap();
        let WeightRef::External {
            path, offset, dims, ..
        } = param.weight()
        else {
            panic!("expected original audio position table");
        };
        assert_eq!((path, *offset), (&windows[&key].0, windows[&key].1));
        assert_eq!(dims, &[3, 2]);
        let out = session(model.graph, model.weights, "none")
            .run(&[("encoder_hidden_states", &input)])
            .unwrap();
        assert_eq!(out[0].shape, [2, 2, decoder_width]);
        let wanted: &[f32] = if decoder_width == 1 {
            &[1.5, 1.75, -0.5, -6.25]
        } else {
            &[1.5, 3., 2., 4.5, -0.5, -1., -4., -3.5]
        };
        near(&out[0].to_vec_f32(), wanted, "Moonshine decoder memory");
    }
}

#[test]
fn moonshine_encoder_uses_exclusive_windows_and_unit_offset_scale() {
    let dir = tempfile::tempdir().unwrap();
    let config = json!({"model_type":"moonshine_streaming_encoder","hidden_size":2,
        "sample_rate":1000,"frame_ms":2.0,"num_hidden_layers":1,"num_attention_heads":1,
        "num_key_value_heads":1,"intermediate_size":2,"sliding_windows":[[1,2]]});
    let mut first = [0f32; 40];
    first[4] = 1.;
    first[19] = 1.;
    let mut second = [0f32; 40];
    second[4] = 1.;
    second[29] = 1.;
    let id = [1f32, 0., 0., 1.];
    let zeros = [0f32; 4];
    let keys = [
        ("embedder.linear.weight", vec![2, 2], &id[..]),
        ("embedder.comp.log_k", vec![], &[0.]),
        ("embedder.conv1.weight", vec![4, 2, 5], &first),
        ("embedder.conv1.bias", vec![4], &[0.; 4]),
        ("embedder.conv2.weight", vec![2, 4, 5], &second),
        ("embedder.conv2.bias", vec![2], &[0.; 2]),
        ("layers.0.input_layernorm.gamma", vec![2], &[0.5, 1.]),
        ("layers.0.post_attention_layernorm.gamma", vec![2], &[0.; 2]),
        ("layers.0.self_attn.q_proj.weight", vec![2, 2], &zeros),
        ("layers.0.self_attn.k_proj.weight", vec![2, 2], &zeros),
        ("layers.0.self_attn.v_proj.weight", vec![2, 2], &id),
        ("layers.0.self_attn.o_proj.weight", vec![2, 2], &id),
        ("layers.0.mlp.fc1.weight", vec![2, 2], &zeros),
        ("layers.0.mlp.fc1.bias", vec![2], &[0.; 2]),
        ("layers.0.mlp.fc2.weight", vec![2, 2], &zeros),
        ("layers.0.mlp.fc2.bias", vec![2], &[0.25, -0.25]),
        ("final_norm.gamma", vec![2], &[0.25, -0.5]),
    ];
    let tensors = keys.map(|(key, shape, vals)| SourceTensor {
        name: key.into(),
        shape,
        dtype: "F32",
        bytes: vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
    });
    write_checkpoint(dir.path(), &config, &tensors, true);
    let admission = Arc::new(Admission::default());
    let frontend = import_moonshine_streaming_frontend_checkpoint(
        dir.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap();
    let model = import_moonshine_streaming_encoder_checkpoint(
        dir.path(),
        admission,
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut w = [0.; 24];
    w[0] = 1.;
    w[9] = 1.;
    w[16] = 1.;
    let wave = Tensor::from_f32(&[1, 24], &w).unwrap();
    let mask = Tensor::from_i64(&[1, 24], &[1; 24]).unwrap();
    let inputs = [("input_values", &wave), ("attention_mask", &mask)];
    let x = session(frontend.graph, frontend.weights, "none")
        .run(&inputs)
        .unwrap();
    let base = x[0].to_vec_f32();
    let norm = |a: f32, b: f32, scale: [f32; 2]| {
        let d = (a - b) * 0.5;
        let z = d / (d * d + 1e-5).sqrt();
        [z * scale[0], -z * scale[1]]
    };
    let projected = base
        .chunks_exact(2)
        .map(|z| norm(z[0], z[1], [1.5, 2.]))
        .collect::<Vec<_>>();
    let reference = (0..3)
        .flat_map(|i| {
            let next = (i + 1).min(2);
            let y = (projected[i][0] + projected[next][0]) * 0.5;
            let z = (projected[i][1] + projected[next][1]) * 0.5;
            norm(
                base[i * 2] + y + 0.25,
                base[i * 2 + 1] + z - 0.25,
                [1.25, 0.5],
            )
        })
        .collect::<Vec<_>>();
    let out = session(model.graph, model.weights, "none")
        .run(&inputs)
        .unwrap();
    assert_eq!(out[0].shape, [1, 3, 2]);
    near(
        &out[0].to_vec_f32(),
        &reference,
        "Moonshine local attention and final norm",
    );
    assert_eq!(out[1].as_bytes(), &[1, 1, 1]);
}

#[test]
fn moonshine_streaming_frontend_matches_causal_mask_and_waveform_reference() {
    let dir = tempfile::tempdir().unwrap();
    let config = json!({"model_type":"moonshine_streaming", "encoder_config":{
        "model_type":"moonshine_streaming_encoder","hidden_size":1,"sample_rate":1000,"frame_ms":2.5}});
    let mut first = [0f32; 10];
    first[0] = 0.5;
    first[4] = 1.;
    first[8] = -0.5;
    let mut second = [0f32; 10];
    second[0] = -0.5;
    second[4] = 1.5;
    second[8] = 0.75;
    let keys = [
        ("linear.weight", vec![1, 2], &[1f32, -0.5][..]),
        ("comp.log_k", vec![], &[0.75f32.ln()]),
        ("conv1.weight", vec![2, 1, 5], &first),
        ("conv1.bias", vec![2], &[0.2, -0.3]),
        ("conv2.weight", vec![1, 2, 5], &second),
        ("conv2.bias", vec![1], &[0.6]),
    ];
    let tensors = keys.map(|(key, shape, data)| SourceTensor {
        name: format!("model.encoder.embedder.{key}"),
        shape,
        dtype: "F32",
        bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
    });
    let windows = write_checkpoint(dir.path(), &config, &tensors, true);
    let model = import_moonshine_streaming_frontend_checkpoint(
        dir.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.frame_samples, 2);
    let key = "model.encoder.embedder.comp.log_k";
    let param = model.weights.named_initializer(key).unwrap();
    let WeightRef::External {
        path, offset, dims, ..
    } = param.weight()
    else {
        panic!("expected released scalar range");
    };
    assert_eq!((path, *offset), (&windows[key].0, windows[key].1));
    assert!(dims.is_empty());
    let values = (0..56)
        .map(|i| (i * 7 % 13) as f32 / 4.)
        .collect::<Vec<_>>();
    let sample_mask = (0..56).map(|i| i64::from(i < 31)).collect::<Vec<_>>();
    let wave = Tensor::from_f32(&[2, 28], &values).unwrap();
    let mask = Tensor::from_i64(&[2, 28], &sample_mask).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[("input_values", &wave), ("attention_mask", &mask)])
        .unwrap();
    let silu = |x: f32| x / (1. + (-x).exp());
    let conv =
        |rows: Vec<Vec<f32>>, valid: Vec<bool>, weights: &[f32], biases: &[f32], activate| {
            let channels = rows[0].len();
            let mut next = Vec::new();
            let mut keep = Vec::new();
            for end in (0..rows.len()).step_by(2) {
                let active = valid[end.saturating_sub(4)..=end].iter().any(|&v| v);
                keep.push(active);
                next.push(
                    biases
                        .iter()
                        .enumerate()
                        .map(|(out, &bias)| {
                            if !active {
                                return 0.;
                            }
                            let mut x = bias;
                            for k in 0..5 {
                                if let Some(i) = (end + k).checked_sub(4) {
                                    for c in 0..channels {
                                        x += rows[i][c] * weights[(out * channels + c) * 5 + k];
                                    }
                                }
                            }
                            if activate { silu(x) } else { x }
                        })
                        .collect::<Vec<_>>(),
                );
            }
            (next, keep)
        };
    let mut expected = Vec::new();
    let mut expected_mask = Vec::new();
    for (batch, samples) in values.chunks_exact(28).enumerate() {
        let valid = (0..14).map(|i| batch == 0 || i == 0).collect::<Vec<_>>();
        let rows = samples
            .chunks_exact(2)
            .zip(&valid)
            .map(|(x, &keep)| {
                let m = (x[0] + x[1]) * 0.5;
                let d = (((x[0] - m).powi(2) + (x[1] - m).powi(2)) * 0.5 + 1e-6).sqrt();
                let a = |i: usize| (0.75 * (x[i] - m) / d).asinh();
                vec![if keep { silu(a(0) - 0.5 * a(1)) } else { 0. }]
            })
            .collect::<Vec<_>>();
        let (rows, valid) = conv(rows, valid, &first, &[0.2, -0.3], true);
        let (rows, valid) = conv(rows, valid, &second, &[0.6], false);
        expected.extend(rows.into_iter().flatten());
        expected_mask.extend(valid.into_iter().map(u8::from));
    }
    assert_eq!(out[0].shape, [2, 4, 1]);
    assert_eq!(out[1].shape, [2, 4]);
    near(
        &out[0].to_vec_f32(),
        &expected,
        "Moonshine waveform frontend",
    );
    assert_eq!(out[1].dtype, DataType::Bool);
    assert_eq!(out[1].as_bytes(), expected_mask);
}
