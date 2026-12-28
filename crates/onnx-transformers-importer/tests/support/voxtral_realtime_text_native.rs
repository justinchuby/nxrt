use super::*;
use onnx_transformers_importer::{VoxtralRealtimePadding, import_voxtral_realtime_text_checkpoint};

pub(super) fn text_fixture() -> (Value, Vec<SourceTensor>) {
    let cfg = json!({
        "model_type": "voxtral_realtime_text", "hidden_size": 4, "vocab_size": 5,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 2, "intermediate_size": 3, "tie_word_embeddings": true,
        "sliding_window": 3, "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}
    });
    let tensors = [
        ("embed_tokens.weight", vec![5, 4]),
        ("norm.weight", vec![4]),
        ("layers.0.input_layernorm.weight", vec![4]),
        ("layers.0.self_attn.q_proj.weight", vec![4, 4]),
        ("layers.0.self_attn.k_proj.weight", vec![2, 4]),
        ("layers.0.self_attn.v_proj.weight", vec![2, 4]),
        ("layers.0.self_attn.o_proj.weight", vec![4, 4]),
        ("layers.0.post_attention_layernorm.weight", vec![4]),
        ("layers.0.mlp.gate_proj.weight", vec![3, 4]),
        ("layers.0.mlp.up_proj.weight", vec![3, 4]),
        ("layers.0.mlp.down_proj.weight", vec![4, 3]),
        ("layers.0.ada_rms_norm.linear1.weight", vec![2, 4]),
        ("layers.0.ada_rms_norm.linear2.weight", vec![4, 2]),
    ]
    .into_iter()
    .enumerate()
    .map(|(p, (key, shape))| {
        let data = (0..shape.iter().product::<usize>())
            .map(|i| ((3 * p + 5 * i + i / 3) % 17) as f32 / 8. - 1.)
            .collect::<Vec<_>>();
        SourceTensor {
            name: format!("language_model.model.{key}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&data),
        }
    })
    .collect();
    (cfg, tensors)
}

fn ints(values: &[i64], shape: Vec<usize>) -> Tensor {
    let bytes = values
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_raw(DataType::Int64, shape, &bytes).unwrap()
}

#[test]
fn voxtral_realtime_text_conditions_tied_logits_and_replays_local_kv() {
    let root = tempfile::tempdir().unwrap();
    let (text, tensors) = text_fixture();
    let cfg = json!({
        "model_type": "voxtral_realtime", "dtype": "bfloat16",
        "audio_config": {"model_type": "voxtral_realtime_encoder", "hidden_size": 4},
        "text_config": text,
    });
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (artifact, weights) = import_voxtral_realtime_text_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let (graph, groups) = artifact.into_parts();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].update, Some(StateUpdate::Replace));
    let mut model = session(graph, weights, "none");
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap();
    let ids = [0, 3, 2, 4, 2, 1, 0];
    let audio = [
        0.25, 1., -0.5, 0.125, 1., -0.125, 0.5, -1., -0.75, 0.25, -0.5, 0.75, 0.25, 0.5, -0.5,
        -0.25, 1., -1., 0.125, 0.75, 0.25, -0.5, 0.25, -0.5, 1.5, -0.125, -0.25, 0.75,
    ];
    let mut run = |start, n: usize, delay, audio: &[f32], key: &Tensor, value: &Tensor| {
        let tokens = ints(&ids[start..start + n], vec![1, n]);
        let positions = ints(
            &(start as i64..(start + n) as i64).collect::<Vec<_>>(),
            vec![1, n],
        );
        let delay = ints(&[delay], vec![]);
        let audio = Tensor::from_raw(
            DataType::BFloat16,
            vec![1, n, 4],
            &voxtral_bf16_bytes(&audio[4 * start..4 * (start + n)]),
        )
        .unwrap();
        model
            .run(&[
                ("input_ids", &tokens),
                ("position_ids", &positions),
                ("num_delay_tokens", &delay),
                ("audio_embeds", &audio),
                ("past_state.0.key", key),
                ("past_state.0.value", value),
            ])
            .unwrap()
    };
    let all = run(0, 7, 6, &audio, &empty, &empty);
    assert_eq!(all[0].shape, [1, 7, 5]);
    assert_eq!(all[1].shape, [1, 1, 2, 2]);
    assert_eq!(all[2].shape, [1, 1, 2, 2]);
    // Independent eager reference with BF16 rounding at each source operation.
    let expected = [
        -1.82031, 0.39844, 0.13770, -0.16504, -1.82031, 1.44531, 0.48438, -0.30078, -0.45117,
        1.48438, -0.66016, -0.37109, 0.64844, -0.06226, -0.75781, -1.92188, 0.25781, 0.32617,
        -0.16699, -1.94531, 0.46875, 0.51953, 0.35352, -0.83203, 0.42188, 1., 0.13574, -0.82422,
        0.35742, 1.125, -1.09375, 1.24219, -0.13965, -0.83984, -1.04688,
    ];
    let actual = all[0]
        .as_bytes()
        .chunks_exact(2)
        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32());
    for (i, (actual, expected)) in actual.zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 0.02,
            "text logit {i}: {actual} vs {expected}"
        );
    }
    let changed_delay = run(0, 7, 2, &audio, &empty, &empty);
    assert_ne!(changed_delay[0].as_bytes(), all[0].as_bytes());
    let no_audio = run(0, 7, 6, &[0.; 28], &empty, &empty);
    assert_ne!(no_audio[0].as_bytes(), all[0].as_bytes());
    let mut logits = Vec::new();
    let mut state = [empty.clone(), empty];
    for (start, n) in [(0, 2), (2, 4), (6, 1)] {
        let chunk = run(start, n, 6, &audio, &state[0], &state[1]);
        logits.extend_from_slice(chunk[0].as_bytes());
        state = [chunk[1].clone(), chunk[2].clone()];
    }
    assert_eq!(logits, all[0].as_bytes());
    assert_eq!(state[0].as_bytes(), all[1].as_bytes());
    assert_eq!(state[1].as_bytes(), all[2].as_bytes());
}

pub(super) fn audio_rows(audio: &Tensor, start: usize, count: usize) -> Tensor {
    let [1, rows, width] = audio.shape.as_slice() else {
        panic!(
            "expected single-stream projected audio, got {:?}",
            audio.shape
        );
    };
    let stride = audio.as_bytes().len() / rows;
    Tensor::from_raw(
        DataType::BFloat16,
        vec![1, count, *width],
        &audio.as_bytes()[start * stride..(start + count) * stride],
    )
    .unwrap()
}

pub(super) fn assert_waveform_generation(
    checkpoint: &Path,
    padding: &VoxtralRealtimePadding,
    streaming_pad_tokens: usize,
    audio: &Tensor,
    mut next_audio: impl FnMut(usize, usize) -> Tensor,
) {
    let (artifact, weights) = import_voxtral_realtime_text_checkpoint(
        checkpoint,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    let mut model = session(artifact.into_parts().0, weights, "none");
    let rows = audio.shape[1];
    let delay = ints(&[padding.delay_tokens.try_into().unwrap()], vec![]);
    let mut run = |start: usize, tokens: &[i64], embeds: &Tensor, key: &Tensor, value: &Tensor| {
        let end = start + tokens.len();
        let positions = (start..end)
            .map(|position| i64::try_from(position).unwrap())
            .collect::<Vec<_>>();
        model
            .run(&[
                ("input_ids", &ints(tokens, vec![1, tokens.len()])),
                ("position_ids", &ints(&positions, vec![1, tokens.len()])),
                ("num_delay_tokens", &delay),
                ("audio_embeds", embeds),
                ("past_state.0.key", key),
                ("past_state.0.value", value),
            ])
            .unwrap()
    };
    let mut tokens = vec![padding.bos_id];
    tokens.resize(1 + streaming_pad_tokens, padding.streaming_pad_id);
    assert_eq!(tokens, [1, 2, 2, 2]);
    assert_eq!(padding.delay_tokens, 2);
    assert!(rows > tokens.len());
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap();
    let mut out = run(0, &tokens, &next_audio(0, tokens.len()), &empty, &empty);
    let mut logits = out[0].as_bytes().to_vec();
    for position in tokens.len()..rows {
        let vocab = out[0].shape[2];
        let last = out[0].as_bytes().rchunks_exact(vocab * 2).next().unwrap();
        let mut best = (0, f32::NEG_INFINITY);
        for (id, bytes) in last.chunks_exact(2).enumerate() {
            let score = half::bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
            assert!(score.is_finite());
            if score > best.1 {
                best = (id, score);
            }
        }
        tokens.push(best.0.try_into().unwrap());
        out = run(
            position,
            &tokens[position..],
            &next_audio(position, 1),
            &out[1],
            &out[2],
        );
        logits.extend_from_slice(out[0].as_bytes());
    }
    let replay = run(0, &tokens, audio, &empty, &empty);
    assert_eq!(replay[0].shape, [1, rows, 5]);
    assert_eq!(logits, replay[0].as_bytes());
    for (actual, expected) in out[1..].iter().zip(&replay[1..]) {
        assert_eq!(actual.shape, [1, 1, 2, 2]);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
}
