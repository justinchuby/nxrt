use super::{
    Admission, CONTEXT, HEAD_KEY, LAYERS, assert_original, check_trace, hf_tensors, import, oracle,
    reject, write_checkpoint, write_config,
};
use nxrt_ir::{Attribute, DataType};
use onnx_transformers_importer::{
    CompassVisualRow, ImportOptions, import_cohere_compass_deepstack_decoder_checkpoint,
    import_cohere_compass_multimodal_decoder_checkpoint, import_cohere_compass_prompt_checkpoint,
    import_cohere_compass_text_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

#[test]
fn compass_prompt_assembles_mixed_media_and_continuation_positions() {
    use super::{Admission, Ordering, SHARD_B, SourceTensor, Tensor, fs, session};
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"cohere_compass","architectures":["CohereCompassForConditionalGeneration"],
        "image_token_id":4,"video_token_id":5,
        "vision_config":{"depth":3,"spatial_merge_size":2},
        "text_config":{"model_type":"cohere_compass_text","hidden_size":8,"intermediate_size":8,
            "num_attention_heads":1,"num_key_value_heads":1,"num_hidden_layers":1,
            "max_position_embeddings":32,"vocab_size":6,"dtype":"float32",
            "rope_parameters":{"full_attention":null}}
    });
    let table = (0..48).map(|i| i as f32).collect::<Vec<_>>();
    let tensors = [
        SourceTensor {
            name: "model.language_model.embed_tokens.weight".into(),
            shape: vec![6, 8],
            dtype: "F32",
            bytes: table.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        SourceTensor {
            name: "model.visual.unrelated.weight".into(),
            shape: vec![1],
            dtype: "F32",
            bytes: vec![0; 4],
        },
    ];
    write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let prompt = import_cohere_compass_prompt_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    let tokens = [1, 4, 4, 4, 4, 2, 5, 5, 3, 4, 1];
    let img = [[1, 4, 4], [1, 2, 2]];
    let vid = [[1, 2, 4]];
    let plan = prompt.prepare_inputs(&tokens, &img, &vid).unwrap();
    assert_eq!(
        plan.position_ids,
        [
            vec![0, 1, 1, 1, 1, 3, 4, 4, 6, 7, 8],
            vec![0, 1, 1, 2, 2, 3, 4, 4, 6, 7, 8],
            vec![0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8],
        ]
    );
    use CompassVisualRow::{Image, Video};
    assert_eq!(
        plan.visual_rows,
        [
            Image(0),
            Image(1),
            Image(2),
            Image(3),
            Video(0),
            Video(1),
            Image(4)
        ]
    );
    assert_eq!(
        plan.visual_pos_mask,
        [
            false, true, true, true, true, false, true, true, false, true, false
        ]
    );
    assert_eq!(plan.next_position, 9);
    assert!(prompt.prepare_inputs(&tokens, &img, &[]).is_err());
    assert!(prompt.prepare_inputs(&tokens, &img, &[[2, 2, 2]]).is_err());
    assert!(prompt.prepare_inputs(&tokens, &img, &[[1, 2, 2]]).is_err());
    assert!(
        prompt
            .prepare_inputs(&tokens, &img, &[[1, 2, 4], [1, 2, 2]])
            .is_err()
    );
    let ids = Tensor::from_i64(&[1, tokens.len()], &tokens).unwrap();
    let image = Tensor::from_f32(
        &[5, 8],
        &(0..40).map(|i| 100. + i as f32).collect::<Vec<_>>(),
    )
    .unwrap();
    let video = Tensor::from_f32(
        &[2, 8],
        &(0..16).map(|i| 200. + i as f32).collect::<Vec<_>>(),
    )
    .unwrap();
    let mut native = session(prompt.graph, prompt.weights, "none");
    let out = native
        .run(&[
            ("input_ids", &ids),
            ("image_features", &image),
            ("video_features", &video),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [1, 11, 8]);
    let expected = [8, 100, 108, 116, 124, 16, 200, 208, 24, 132, 8]
        .into_iter()
        .flat_map(|start| (start..start + 8).map(|x| x as f32))
        .collect::<Vec<_>>();
    assert_eq!(out[0].to_vec_f32(), expected);
}

#[test]
fn compass_text_keeps_window_and_rotary_schedules_independent() {
    let layers = 2;
    let base = 50_000.;
    let mut fixture = oracle::cohere(layers, false, 0.25, base);
    fixture.rotary_split_half = true;
    fixture.layer_windows = Some(vec![None, Some(2)]);
    fixture.layers_without_rotary = vec![1];
    let config = json!({
        "model_type": "cohere_compass_text", "hidden_size": fixture.hidden, "intermediate_size": 23,
        "num_attention_heads": fixture.hidden / fixture.head_dims[0], "num_key_value_heads": fixture.kv_heads,
        "num_hidden_layers": layers, "max_position_embeddings": CONTEXT, "vocab_size": fixture.vocab,
        "dtype": "float32", "logit_scale": 0.25, "layer_types": ["full_attention", "sliding_attention"],
        "sliding_window": 2, "rope_parameters": {
            "full_attention": {"rope_type": "default", "rope_theta": base, "mrope_interleaved": true,
                "mrope_section": [2,1,1]},
            "sliding_attention": null
        }
    });
    for parent in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut tensors = hf_tensors(&fixture, false, "F32");
        let config = if parent {
            for t in &mut tensors {
                t.name = format!(
                    "model.language_model.{}",
                    t.name.strip_prefix("model.").unwrap()
                );
            }
            json!({"model_type": "cohere_compass", "architectures":["CohereCompassForConditionalGeneration"],
                "text_config": config, "vision_config": {"depth":3, "deepstack_visual_indexes":[2]}})
        } else {
            config.clone()
        };
        let files = write_checkpoint(root.path(), &config, &tensors, parent);
        let admission = Arc::new(Admission::default());
        let imported = if parent {
            import_cohere_compass_text_checkpoint(
                root.path(),
                admission.clone(),
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{e:#}"))
        } else {
            import(root.path(), admission.clone())
        };
        assert_original(
            &imported,
            &tensors,
            &files,
            &admission,
            if parent { 2 } else { 1 },
            true,
        );
        let rotations: Vec<_> = imported
            .model
            .graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .map(|(_, n)| n.attr("interleaved").and_then(Attribute::as_int))
            .collect();
        assert_eq!(rotations.len(), 2);
        assert!(rotations.iter().all(|&interleaved| interleaved != Some(1)));
        assert_eq!(
            imported
                .model
                .decoder
                .state_groups
                .iter()
                .map(|g| g.ports.len())
                .sum::<usize>(),
            4
        );
        if parent {
            check_compass_axes(root.path(), &fixture, &tensors, base);
            check_compass_deepstack(root.path(), &fixture, &tensors);
        }
        check_trace(
            imported.model.graph,
            imported.weights,
            "none",
            &fixture,
            false,
        );
        if !parent {
            let mut invalid = config;
            invalid["rope_parameters"]["full_attention"]["rope_type"] = json!("linear");
            write_config(root.path(), &invalid);
            reject(root.path(), "scaled rotary is unsupported");
        }
    }
}

fn check_compass_deepstack(
    root: &std::path::Path,
    fixture: &oracle::Fixture,
    tensors: &[super::SourceTensor],
) {
    use super::{Tensor, session};
    let model = import_cohere_compass_deepstack_decoder_checkpoint(
        root,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut native = session(model.model.graph, model.weights, "none");
    let plain = import_cohere_compass_multimodal_decoder_checkpoint(
        root,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    let mut plain = session(plain.model.graph, plain.weights, "none");
    let table = tensors
        .iter()
        .find(|t| t.name == "model.language_model.embed_tokens.weight")
        .unwrap();
    let width = fixture.hidden;
    let stride = width * 4;
    let x = Tensor::from_raw(
        DataType::Float32,
        vec![1, 2, width],
        &table.bytes[stride..3 * stride],
    )
    .unwrap();
    let pos = Tensor::from_i64(&[3, 1, 2], &[0, 1, 0, 2, 0, 3]).unwrap();
    let head = fixture.head_dims[0];
    let empty = Tensor::zeros(DataType::Float32, vec![1, fixture.kv_heads, 0, head]).unwrap();
    let media = Tensor::from_f32(
        &[1, width],
        &(0..width).map(|i| (i as f32 - 9.) / 7.).collect::<Vec<_>>(),
    )
    .unwrap();
    let none = Tensor::zeros(DataType::Float32, vec![0, width]).unwrap();
    let mask = |bytes: [u8; 2]| Tensor::from_raw(DataType::Bool, vec![1, 2], &bytes).unwrap();
    let common = [
        ("inputs_embeds", &x),
        ("position_ids", &pos),
        ("past_key_values.0.key", &empty),
        ("past_key_values.0.value", &empty),
        ("past_key_values.1.key", &empty),
        ("past_key_values.1.value", &empty),
    ];
    let expected = plain.run(&common).unwrap();
    let mut run = |mask: &Tensor, features: &Tensor| {
        let args = common
            .into_iter()
            .chain([
                ("visual_pos_mask", mask),
                ("deepstack_features.0", features),
            ])
            .collect::<Vec<_>>();
        native.run(&args).map_err(Box::new)
    };
    let without = run(&mask([0, 0]), &none).unwrap();
    let with = run(&mask([1, 0]), &media).unwrap();
    assert!(
        run(&mask([1, 1]), &media).is_err(),
        "must not broadcast one feature row to two visual tokens"
    );
    assert!(
        run(&mask([0, 0]), &media).is_err(),
        "a text-only step must not discard extra visual rows"
    );
    for (i, port) in native.outputs().iter().enumerate() {
        assert_eq!(
            without[i].as_bytes(),
            expected[i].as_bytes(),
            "{}",
            port.name
        );
        if port.name.starts_with("present.0.") {
            assert_eq!(
                with[i].as_bytes(),
                without[i].as_bytes(),
                "injection must follow block 0 KV projection"
            );
        } else if port.name.starts_with("present.1.") {
            let a = with[i].to_vec_f32();
            let b = without[i].to_vec_f32();
            let mut changed = false;
            for (a, b) in a.chunks_exact(2 * head).zip(b.chunks_exact(2 * head)) {
                changed |= a[..head] != b[..head];
                assert_eq!(
                    &a[head..],
                    &b[head..],
                    "unmasked row must not receive the residual"
                );
            }
            assert!(
                changed,
                "block 1 must consume the injected block 0 residual"
            );
        } else if port.name == "logits" {
            assert_ne!(with[i].as_bytes(), without[i].as_bytes());
        }
    }
}

fn check_compass_axes(
    root: &std::path::Path,
    fixture: &oracle::Fixture,
    tensors: &[super::SourceTensor],
    base: f32,
) {
    use super::{Tensor, near, session};
    let model = import_cohere_compass_multimodal_decoder_checkpoint(
        root,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut native = session(model.model.graph, model.weights, "none");
    let table = tensors
        .iter()
        .find(|t| t.name == "model.language_model.embed_tokens.weight")
        .unwrap();
    let stride = fixture.hidden * 4;
    let inputs = Tensor::from_raw(
        DataType::Float32,
        vec![1, 1, fixture.hidden],
        &table.bytes[stride..2 * stride],
    )
    .unwrap();
    let head = fixture.head_dims[0];
    assert_eq!(head, 8);
    let empty = Tensor::zeros(DataType::Float32, vec![1, fixture.kv_heads, 0, head]).unwrap();
    let mut run = |positions: [i64; 3]| {
        let pos = Tensor::from_i64(&[3, 1, 1], &positions).unwrap();
        let out = native
            .run(&[
                ("inputs_embeds", &inputs),
                ("position_ids", &pos),
                ("past_key_values.0.key", &empty),
                ("past_key_values.0.value", &empty),
                ("past_key_values.1.key", &empty),
                ("past_key_values.1.value", &empty),
            ])
            .unwrap();
        native
            .outputs()
            .iter()
            .zip(out)
            .map(|(p, t)| (p.name.clone(), t.to_vec_f32()))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let oracle = |pos| fixture.reference_positions(&[1], &[pos], 1., DataType::Float32.to_onnx());
    let same = run([2; 3]);
    let expected = oracle(2);
    for (port, out) in same {
        near(&out, &expected[&port], &port);
    }
    let actual = run([2, 70, 130]);
    let zero = oracle(0);
    let mut wanted = zero["present.0.key"].clone();
    for q in wanted.chunks_exact_mut(head) {
        for (lane, position) in [2., 70., 130., 2.].into_iter().enumerate() {
            let angle = position * base.powf(-2. * lane as f32 / head as f32);
            let (s, c) = angle.sin_cos();
            let (a, b) = (q[lane], q[lane + 4]);
            q[lane] = a * c - b * s;
            q[lane + 4] = b * c + a * s;
        }
    }
    assert!(
        wanted
            .iter()
            .zip(&expected["present.0.key"])
            .any(|(a, b)| (a - b).abs() > 0.01)
    );
    near(&actual["present.0.key"], &wanted, "stride-three rotary key");
    near(
        &actual["present.1.key"],
        &zero["present.1.key"],
        "unrotated key",
    );
}

#[test]
fn cohere_preserves_adjacent_rotary_qk_norm_and_direct_logits_scale() {
    for (qk_norm, gain, base) in [(false, 0.0625, 500_000.), (true, 0.31, 19_000.)] {
        let root = tempfile::tempdir().unwrap();
        let fixture = oracle::cohere(LAYERS, qk_norm, gain, base);
        let head_width = fixture.head_dims[0];
        let mut config = json!({
            "model_type":"cohere", "architectures":["CohereForCausalLM"],
            "hidden_size":fixture.hidden, "intermediate_size":23,
            "num_attention_heads":fixture.hidden / head_width, "num_key_value_heads":fixture.kv_heads,
            "num_hidden_layers":LAYERS, "max_position_embeddings":CONTEXT, "vocab_size":fixture.vocab,
            "layer_norm_eps":1e-5, "attention_bias":qk_norm, "dtype":"float32",
        });
        if qk_norm {
            config["rope_theta"] = json!(base);
            config["use_qk_norm"] = json!(true);
            config["logit_scale"] = json!(gain);
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &config, &tensors, qk_norm);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if qk_norm { 2 } else { 1 },
            true,
        );
        assert!(imported.weights.named_initializer(HEAD_KEY).is_none());
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let rotary: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .map(|(_, n)| n.attr("interleaved").and_then(Attribute::as_int))
            .collect();
        assert_eq!(rotary, vec![Some(1); 2 * LAYERS]);
        let mut wrong = fixture.clone();
        wrong.logits_gain = gain.recip();
        let reference = |f: &oracle::Fixture| {
            f.reference_positions(&[1, 3, 2], &[0, 2, 5], 1., DataType::Float32.to_onnx())
        };
        let expected = reference(&fixture);
        let wrong_gain = reference(&wrong);
        assert!(
            expected["logits"]
                .iter()
                .zip(&wrong_gain["logits"])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        if qk_norm {
            wrong.qk_layer_norm = None;
            let missing_qk = reference(&wrong);
            assert!(
                expected["present.0.key"]
                    .iter()
                    .zip(&missing_qk["present.0.key"])
                    .any(|(a, b)| (a - b).abs() > 0.01)
            );
        }
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
        config["logit_scale"] = Value::Null;
        write_config(root.path(), &config);
        reject(root.path(), "logit_scale must be a finite number");
    }
}

#[test]
fn cohere2_only_rotates_effective_sliding_attention_layers() {
    for (windows, explicit, legacy, overrides) in [
        (
            vec![Some(4096), Some(4096), Some(4096), None],
            None,
            None,
            None,
        ),
        (vec![Some(2), None], None, Some(2), Some(json!(2))),
        (
            vec![None, Some(3)],
            Some(["full_attention", "sliding_attention"]),
            None,
            Some(json!(3)),
        ),
        (
            vec![None, None],
            Some(["full_attention", "full_attention"]),
            None,
            Some(Value::Null),
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let layers = windows.len();
        let mut fixture = oracle::cohere(layers, false, 0.0625, 10_000.);
        fixture.layer_windows = Some(windows.clone());
        fixture.layers_without_rotary = windows
            .iter()
            .enumerate()
            .filter_map(|(i, window)| window.is_none().then_some(i))
            .collect();
        let first_full = fixture.layers_without_rotary[0];
        let mut config = json!({
            "model_type":"cohere2", "architectures":["Cohere2ForCausalLM"],
            "hidden_size":fixture.hidden, "intermediate_size":23,
            "num_attention_heads":fixture.hidden / fixture.head_dims[0],
            "num_key_value_heads":fixture.kv_heads, "num_hidden_layers":layers,
            "max_position_embeddings":CONTEXT, "vocab_size":fixture.vocab, "dtype":"float32",
        });
        if let Some(window) = overrides {
            config["sliding_window"] = window;
        }
        if let Some(layers) = explicit {
            config["layer_types"] = json!(layers);
        }
        if let Some(period) = legacy {
            config["sliding_window_pattern"] = json!(period);
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let files = write_checkpoint(root.path(), &config, &tensors, false);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(&imported, &tensors, &files, &admission, 1, true);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let distances: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "Attention")
            .map(|(_, n)| n.attr("left_window_size").and_then(Attribute::as_int))
            .collect();
        assert_eq!(
            distances,
            windows
                .iter()
                .map(|w| w.map(|n| n as i64 - 1))
                .collect::<Vec<_>>(),
        );
        let rotations: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .map(|(_, n)| n.attr("interleaved").and_then(Attribute::as_int))
            .collect();
        assert_eq!(
            rotations,
            vec![Some(1); 2 * windows.iter().flatten().count()]
        );
        let oracle = |f: &oracle::Fixture| {
            f.reference_positions(
                &[1, 3, 2, 5, 4],
                &[0, 2, 5, 8, 11],
                1.,
                DataType::Float32.to_onnx(),
            )
        };
        let expected = oracle(&fixture);
        let mut wrong = fixture.clone();
        wrong.layers_without_rotary.clear();
        let key = format!("present.{first_full}.key");
        assert!(
            expected[&key]
                .iter()
                .zip(&oracle(&wrong)[&key])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        if windows.iter().flatten().any(|&width| width < 5) {
            let mut wrong = fixture.clone();
            wrong.layer_windows = None;
            assert!(
                expected["logits"]
                    .iter()
                    .zip(&oracle(&wrong)["logits"])
                    .any(|(a, b)| (a - b).abs() > 0.0001)
            );
        }
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
    }
}
