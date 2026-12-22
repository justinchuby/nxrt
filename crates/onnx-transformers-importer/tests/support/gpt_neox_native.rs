use super::{
    Admission, CONTEXT, LAYERS, SourceTensor, assert_original, check_trace, hf_tensors_with_keys,
    import, oracle, reject, write_checkpoint, write_config,
};
use nxrt_ir::{Attribute, DataType};
use serde_json::json;
use std::sync::Arc;

const ROTARY: usize = 4;

fn original_name(key: &str) -> String {
    match key {
        "token_embd.weight" => "gpt_neox.embed_in.weight".into(),
        "output.weight" => "embed_out.weight".into(),
        _ => super::hf_key(key)
            .replace("model.layers.", "gpt_neox.layers.")
            .replace("model.norm.", "gpt_neox.final_layer_norm.")
            .replace("self_attn.o_proj.", "attention.dense.")
            .replace("mlp.up_proj.", "mlp.dense_h_to_4h.")
            .replace("mlp.down_proj.", "mlp.dense_4h_to_h."),
    }
}

#[test]
fn gpt_neox_reads_original_head_grouped_rows_through_cached_decode() {
    for (parallel, attention_bias) in [(true, true), (false, false)] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::Fixture::gptneox(parallel, 2, Some(ROTARY), 23);
        let hidden = fixture.hidden;
        let width = fixture.head_dims[0];
        let mut wrong = fixture.clone();
        let mut tensors = Vec::new();
        for layer in 0..LAYERS {
            for suffix in ["weight", "bias"] {
                if suffix == "bias" && !attention_bias {
                    for role in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                        fixture.weights.remove(&format!("blk.{layer}.{role}.bias"));
                        wrong.weights.remove(&format!("blk.{layer}.{role}.bias"));
                    }
                    continue;
                }
                let columns = if suffix == "weight" { hidden } else { 1 };
                let key = |role: &str| format!("blk.{layer}.attn_{role}.{suffix}");
                let mut interleaved = Vec::new();
                for head in 0..2 {
                    for role in ["q", "k", "v"] {
                        let from = head * width * columns;
                        interleaved.extend_from_slice(
                            &fixture.weights[&key(role)][from..from + width * columns],
                        );
                    }
                }
                // A contiguous-QKV reader would take the first third as Q, not every third head field.
                for (i, role) in ["q", "k", "v"].iter().enumerate() {
                    wrong.weights.insert(
                        key(role),
                        interleaved[i * hidden * columns..(i + 1) * hidden * columns].to_vec(),
                    );
                }
                tensors.push(SourceTensor {
                    name: format!("gpt_neox.layers.{layer}.attention.query_key_value.{suffix}"),
                    shape: if suffix == "weight" {
                        vec![3 * hidden, hidden]
                    } else {
                        vec![3 * hidden]
                    },
                    bytes: interleaved.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    dtype: "F32",
                });
            }
        }
        fixture.wire.retain(|(key, ..)| {
            !["attn_q.", "attn_k.", "attn_v."]
                .iter()
                .any(|role| key.contains(role))
                && (attention_bias || !key.ends_with("attn_output.bias"))
        });
        tensors.extend(hf_tensors_with_keys(&fixture, false, "F32", original_name));
        let mut config = json!({
            "model_type":"gpt_neox", "architectures":["GPTNeoXForCausalLM"],
            "hidden_size":hidden, "intermediate_size":23, "num_attention_heads":2,
            "num_hidden_layers":LAYERS, "max_position_embeddings":CONTEXT, "vocab_size":fixture.vocab,
            "layer_norm_eps":1e-5, "hidden_act":"gelu_new", "dtype":"float32",
            "use_parallel_residual":parallel, "attention_bias":attention_bias
        });
        let fraction = ROTARY as f64 / width as f64;
        if parallel {
            config["rotary_pct"] = json!(fraction);
            config["rotary_emb_base"] = json!(10_000.);
        } else {
            config["rope_parameters"] = json!({"rope_type":"default", "rope_theta":10_000., "partial_rotary_factor":fraction});
        }
        let bound_count = tensors.len();
        if parallel {
            tensors.push(SourceTensor {
                name: "gpt_neox.layers.0.attention.rotary_emb.inv_freq".into(),
                shape: vec![ROTARY / 2],
                bytes: [1., 0.01]
                    .into_iter()
                    .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
                    .collect(),
                dtype: "F16",
            });
        }
        let windows = write_checkpoint(root.path(), &config, &tensors, parallel);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors[..bound_count],
            &windows,
            &admission,
            if parallel { 2 } else { 1 },
            false,
        );
        for buffer in &tensors[bound_count..] {
            assert!(imported.weights.named_initializer(&buffer.name).is_none());
        }
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        for i in 0..LAYERS {
            let key = format!("gpt_neox.layers.{i}.attention.query_key_value.weight");
            let nodes: Vec<_> = graph
                .nodes()
                .iter()
                .filter(|(_, n)| {
                    n.inputs()
                        .iter()
                        .flatten()
                        .any(|&value| graph.value(value).name.as_deref() == Some(key.as_str()))
                })
                .collect();
            assert_eq!(nodes.len(), 1);
            assert_eq!(nodes[0].1.op_type, "Gemm");
            assert_eq!(
                nodes[0].1.attr("transB").and_then(Attribute::as_int),
                Some(1)
            );
        }
        let expected =
            fixture.reference_positions(&[1, 3, 2], &[0, 2, 5], 1., DataType::Float32.to_onnx());
        let wrong =
            wrong.reference_positions(&[1, 3, 2], &[0, 2, 5], 1., DataType::Float32.to_onnx());
        assert!(
            expected["present.0.key"]
                .iter()
                .zip(&wrong["present.0.key"])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
        config["rope_parameters"] =
            json!({"rope_type":"default", "partial_rotary_factor":fraction});
        config["rotary_pct"] = json!(1.);
        write_config(root.path(), &config);
        reject(root.path(), "legacy and nested rotary fraction disagree");
    }
}
