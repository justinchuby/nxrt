use super::{
    Admission, SourceTensor, assert_original, import,
    learned_decoder::{
        CONTEXT, HEADS, HIDDEN, IDS, INNER, LAYERS, POSITIONS, VOCAB, WIDTH, assert_trace, fixture,
        reference_with_activation,
    },
    near, reject, session, write_checkpoint, write_config,
};
use nxrt_ir::DataType;
use nxrt_session::Tensor;
use serde_json::json;
use std::{collections::BTreeMap, sync::Arc};

#[test]
fn opt_preserves_reserved_position_rows_and_logical_ids() {
    let root = tempfile::tempdir().unwrap();
    let (mut reference, source) = fixture("transformer.", true, HEADS);
    let position_rows = reference.get_mut("wpe.weight").unwrap();
    position_rows.extend((0..2 * HIDDEN).map(|i| (i as f32 * 0.17).sin() - 0.31));
    let mut tensors = vec![SourceTensor {
        name: "model.decoder.embed_positions.weight".into(),
        shape: vec![CONTEXT + 2, HIDDEN],
        bytes: position_rows.iter().flat_map(|x| x.to_le_bytes()).collect(),
        dtype: "F32",
    }];
    for mut tensor in source {
        let key = tensor.name.strip_prefix("transformer.").unwrap();
        if key == "wpe.weight" {
            continue;
        }
        if let Some((stem, suffix)) = key.split_once(".attn.c_attn.") {
            for (field, role) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
                let values = &reference[key];
                let (shape, source) = if suffix == "weight" {
                    let transposed: Vec<_> = (0..HIDDEN)
                        .flat_map(|out| {
                            (0..HIDDEN)
                                .map(move |in_| values[in_ * (3 * HIDDEN) + field * HIDDEN + out])
                        })
                        .collect();
                    (vec![HIDDEN, HIDDEN], transposed)
                } else {
                    (
                        vec![HIDDEN],
                        values[field * HIDDEN..(field + 1) * HIDDEN].to_vec(),
                    )
                };
                tensors.push(SourceTensor {
                    name: format!(
                        "model.decoder.{}.self_attn.{role}.{suffix}",
                        stem.replacen("h.", "layers.", 1)
                    ),
                    shape,
                    bytes: source.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    dtype: "F32",
                });
            }
            continue;
        }
        if [
            ".attn.c_proj.weight",
            ".mlp.c_fc.weight",
            ".mlp.c_proj.weight",
        ]
        .iter()
        .any(|suffix| key.ends_with(suffix))
        {
            let matrix = &reference[key];
            let (inputs, outputs) = (tensor.shape[0], tensor.shape[1]);
            tensor.shape.swap(0, 1);
            tensor.bytes = (0..outputs)
                .flat_map(|out| (0..inputs).map(move |in_| matrix[in_ * outputs + out]))
                .flat_map(|x| x.to_le_bytes())
                .collect();
        }
        let role = key
            .replacen("h.", "layers.", 1)
            .replace("wte.", "embed_tokens.")
            .replace("ln_f.", "final_layer_norm.")
            .replace("ln_1.", "self_attn_layer_norm.")
            .replace("ln_2.", "final_layer_norm.")
            .replace("attn.c_proj.", "self_attn.out_proj.")
            .replace("mlp.c_fc.", "fc1.")
            .replace("mlp.c_proj.", "fc2.");
        tensor.name = format!("model.decoder.{role}");
        tensors.push(tensor);
    }

    let mut config = json!({
        "model_type":"opt", "architectures":["OPTForCausalLM"],
        "hidden_size":HIDDEN, "ffn_dim":INNER, "word_embed_proj_dim":HIDDEN,
        "num_attention_heads":HEADS, "num_hidden_layers":LAYERS, "vocab_size":VOCAB,
        "max_position_embeddings":CONTEXT, "do_layer_norm_before":true, "dtype":"float32",
    });
    let windows = write_checkpoint(root.path(), &config, &tensors, false);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(&imported, &tensors, &windows, &admission, 1, true);
    let graph = &imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(
        graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain() && n.op_type != "RotaryEmbedding")
    );
    let predict = |ids: &[i64], physical: &[i64]| {
        reference_with_activation(
            &reference,
            ids,
            physical,
            true,
            1. / (WIDTH as f32).sqrt(),
            ([None; LAYERS], HEADS),
            |x| x.max(0.),
        )
    };
    let expected = predict(&IDS, &POSITIONS.map(|i| i + 2));
    let wrong = predict(&IDS, &POSITIONS);
    assert!(
        expected["logits"]
            .iter()
            .zip(&wrong["logits"])
            .any(|(a, b)| (a - b).abs() > 0.01)
    );

    // Both logical bounds must hold even though the underlying table has extra rows.
    let mut probe = session(graph.clone(), imported.weights.clone(), "none");
    let ids = Tensor::from_i64(&[1, 1], &IDS[..1]).unwrap();
    let mut past = BTreeMap::new();
    for i in 0..LAYERS {
        for role in ["key", "value"] {
            past.insert(
                format!("past_key_values.{i}.{role}"),
                Tensor::zeros(DataType::Float32, vec![1, HEADS, 0, WIDTH]).unwrap(),
            );
        }
    }
    for logical in [-1, CONTEXT as i64, i64::MAX, CONTEXT as i64 - 1] {
        let pos = Tensor::from_i64(&[1, 1], &[logical]).unwrap();
        let mut inputs = vec![("input_ids", &ids), ("position_ids", &pos)];
        inputs.extend(past.iter().map(|(key, value)| (key.as_str(), value)));
        let outputs = probe.run(&inputs);
        if logical == CONTEXT as i64 - 1 {
            near(
                &outputs.unwrap()[0].to_vec_f32(),
                &predict(&IDS[..1], &[logical + 2])["logits"],
                "last legal OPT row",
            );
        } else {
            let error = outputs
                .err()
                .unwrap_or_else(|| panic!("accepted invalid OPT position {logical}"));
            let rows = CONTEXT + 2;
            assert!(
                format!("{error:#}")
                    .contains(&format!("index {rows} out of range for axis dim {rows}")),
                "position {logical}: {error:#}"
            );
        }
    }
    assert_trace(imported, &expected, HEADS);
    config["word_embed_proj_dim"] = json!(HIDDEN - 1);
    write_config(root.path(), &config);
    reject(root.path(), "model.decoder.embed_tokens.weight");
}
