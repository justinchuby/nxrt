use super::{
    Admission, CONTEXT, LAYERS, SourceTensor, assert_original, check_trace, hf_tensors_with_keys,
    import,
    oracle::{self, ResidualLayout},
    reject, write_checkpoint, write_config,
};
use nxrt_ir::Attribute;
use serde_json::json;
use std::sync::Arc;

#[test]
fn falcon_preserves_legacy_mqa_and_mha_and_modern_gqa_layouts() {
    for (modern, kv, residual, bias, tied) in [
        (false, 1, ResidualLayout::ParallelSharedNorm, false, true),
        (false, 4, ResidualLayout::Sequential, false, false),
        (true, 2, ResidualLayout::ParallelDualNorm, true, false),
        (true, 2, ResidualLayout::ParallelSharedNorm, false, true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::falcon(kv, residual, bias, tied);
        let hidden = fixture.hidden;
        let head_width = fixture.head_dims[0];
        let heads = hidden / head_width;
        let base = if modern { 500_042. } else { 10_000. };
        fixture.rotary_layer_parameters = Some(vec![(base, 1.); LAYERS]);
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
            "bias":bias, "tie_word_embeddings":tied,
        });
        let windows = write_checkpoint(root.path(), &config, &tensors, modern);
        let admission = Arc::new(Admission::default());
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
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
        config["alibi"] = json!(true);
        write_config(root.path(), &config);
        reject(root.path(), "alibi=true is not admitted");
        config["alibi"] = json!(false);
        config["auto_map"] = json!({"AutoModelForCausalLM":"modeling_falcon.FalconForCausalLM"});
        write_config(root.path(), &config);
        reject(root.path(), "without custom code discovery");
    }
}
