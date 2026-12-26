use super::{
    Admission, CONTEXT, LAYERS, SourceTensor, assert_original, check_trace, hf_tensors_with_keys,
    import,
    oracle::{self, ResidualLayout},
    reject, write_checkpoint, write_config,
};
use nxrt_ir::{Attribute, DataType};
use serde_json::json;
use std::sync::Arc;

#[test]
fn falcon_preserves_layouts_and_uses_append_clock_for_alibi() {
    for (modern, heads, kv, residual, bias, tied, alibi) in [
        (
            false,
            4,
            1,
            ResidualLayout::ParallelSharedNorm,
            false,
            true,
            false,
        ),
        (false, 4, 4, ResidualLayout::Sequential, false, false, false),
        (
            true,
            4,
            2,
            ResidualLayout::ParallelDualNorm,
            true,
            false,
            false,
        ),
        (
            true,
            4,
            2,
            ResidualLayout::ParallelSharedNorm,
            false,
            true,
            false,
        ),
        (
            false,
            3,
            1,
            ResidualLayout::ParallelSharedNorm,
            true,
            true,
            true,
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::falcon(heads, kv, residual, bias, tied);
        let hidden = fixture.hidden;
        let head_width = fixture.head_dims[0];
        let base = if modern { 500_042. } else { 10_000. };
        fixture.rotary_layer_parameters = Some(vec![(base, 1.); LAYERS]);
        if alibi {
            fixture.layers_without_rotary = (0..LAYERS).collect();
            let scale = (head_width as f32).sqrt().recip();
            fixture.append_linear_bias = Some(vec![scale / 16., scale / 256., scale / 4.]);
        }
        let (attn_norm, ff_norm) = match residual {
            ResidualLayout::ParallelDualNorm => ("ln_attn", "ln_mlp"),
            _ => ("input_layernorm", "post_attention_layernorm"),
        };
        let mut tensors = Vec::new();
        for layer in 0..LAYERS {
            for suffix in if bias {
                &["weight", "bias"][..]
            } else {
                &["weight"][..]
            } {
                let columns = if *suffix == "weight" { hidden } else { 1 };
                let rows = hidden + 2 * kv * head_width;
                let mut fused = Vec::new();
                for group in 0..kv {
                    for (field, width) in [
                        ("attn_q", hidden / kv),
                        ("attn_k", head_width),
                        ("attn_v", head_width),
                    ] {
                        let source = &fixture.weights[&format!("blk.{layer}.{field}.{suffix}")];
                        fused.extend_from_slice(
                            &source[group * width * columns..(group + 1) * width * columns],
                        );
                    }
                }
                tensors.push(SourceTensor {
                    name: format!("transformer.h.{layer}.self_attention.query_key_value.{suffix}"),
                    shape: if *suffix == "weight" {
                        vec![rows, columns]
                    } else {
                        vec![rows]
                    },
                    dtype: "F32",
                    bytes: fused.iter().flat_map(|x| x.to_le_bytes()).collect(),
                });
            }
        }
        fixture.wire.retain(|(key, ..)| {
            !["attn_q.", "attn_k.", "attn_v."]
                .iter()
                .any(|stem| key.contains(stem))
        });
        tensors.extend(hf_tensors_with_keys(
            &fixture,
            false,
            "F32",
            |key| match key {
                "token_embd.weight" => "transformer.word_embeddings.weight".into(),
                _ => super::hf_key(key)
                    .replace("model.layers.", "transformer.h.")
                    .replace("input_layernorm.", &format!("{attn_norm}."))
                    .replace("post_attention_layernorm.", &format!("{ff_norm}."))
                    .replace("model.norm.", "transformer.ln_f.")
                    .replace("self_attn.o_proj.", "self_attention.dense.")
                    .replace("mlp.up_proj.", "mlp.dense_h_to_4h.")
                    .replace("mlp.down_proj.", "mlp.dense_4h_to_h."),
            },
        ));
        let mut config = json!({
            "model_type":"falcon", "architectures":["FalconForCausalLM"],
            "hidden_size":hidden, "num_attention_heads":heads, "num_hidden_layers":LAYERS,
            "ffn_hidden_size":2 * hidden, "layer_norm_epsilon":1e-5,
            "max_position_embeddings":CONTEXT, "vocab_size":fixture.vocab,
            "activation":"gelu_new", "dtype":"float32", "rope_theta":base,
            "new_decoder_architecture":modern, "multi_query":kv == 1,
            "num_kv_heads":kv, "num_key_value_heads":kv,
            "parallel_attn":residual != ResidualLayout::Sequential,
            "num_ln_in_parallel_attn":if residual == ResidualLayout::ParallelDualNorm { 2 } else { 1 },
            "bias":bias, "tie_word_embeddings":tied, "alibi":alibi,
        });
        let windows = write_checkpoint(root.path(), &config, &tensors, modern);
        let admission = Arc::new(Admission::default());
        if alibi {
            super::dense_history::check_key_bias(root.path(), Default::default(), &fixture)
                .unwrap();
        }
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if modern { 2 } else { 1 },
            tied,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let actual: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "Attention")
            .map(|(_, n)| n.attr("kv_num_heads").and_then(Attribute::as_int))
            .collect();
        assert_eq!(actual, vec![Some(kv as i64); LAYERS]);
        if alibi {
            assert!(
                graph
                    .nodes()
                    .iter()
                    .all(|(_, n)| n.op_type != "RotaryEmbedding")
            );
            assert_eq!(graph.inputs().len(), 2 + 2 * LAYERS);
            assert_eq!(graph.outputs().len(), 2 + 2 * LAYERS);
            let mut wrong = fixture.clone();
            wrong
                .append_linear_bias
                .as_mut()
                .unwrap()
                .sort_by(f32::total_cmp);
            let run = |f: &oracle::Fixture| {
                f.reference_positions(
                    &[1, 3, 2, 5, 4],
                    &[0, 2, 5, 8, 11],
                    1.,
                    DataType::Float32.to_onnx(),
                )
            };
            assert!(
                run(&fixture)["logits"]
                    .iter()
                    .zip(&run(&wrong)["logits"])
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
        config["apply_residual_connection_post_layernorm"] = json!(true);
        write_config(root.path(), &config);
        reject(root.path(), "apply_residual_connection_post_layernorm=true");
        config["apply_residual_connection_post_layernorm"] = json!(false);
        config["auto_map"] = json!({"AutoModelForCausalLM":"modeling_falcon.FalconForCausalLM"});
        write_config(root.path(), &config);
        reject(root.path(), "without custom code discovery");
    }
}
