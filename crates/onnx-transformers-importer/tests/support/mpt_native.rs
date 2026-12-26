use super::{
    Admission, CONTEXT, LAYERS, SourceTensor, assert_original, check_trace, hf_tensors_with_keys,
    import, oracle, reject, write_checkpoint, write_config,
};
use nxrt_ir::DataType;
use serde_json::json;
use std::sync::Arc;

#[test]
fn mpt_exact_gelu_clipped_qkv_and_alibi_match_cached_scalar_outputs() {
    for (tied, clip, scale) in [(true, Some(0.21), Some(0.53)), (false, None, None)] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::mpt(tied, clip, scale);
        let hidden = fixture.hidden;
        let mut tensors = Vec::new();
        for i in 0..LAYERS {
            let bytes = ["q", "k", "v"]
                .into_iter()
                .flat_map(|role| fixture.weights[&format!("blk.{i}.attn_{role}.weight")].iter())
                .flat_map(|x| x.to_le_bytes())
                .collect();
            tensors.push(SourceTensor {
                name: format!("transformer.blocks.{i}.attn.Wqkv.weight"),
                shape: vec![3 * hidden, hidden],
                dtype: "F32",
                bytes,
            });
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
                "token_embd.weight" => "transformer.wte.weight".into(),
                _ => super::hf_key(key)
                    .replace("model.layers.", "transformer.blocks.")
                    .replace("input_layernorm.", "norm_1.")
                    .replace("post_attention_layernorm.", "norm_2.")
                    .replace("model.norm.", "transformer.norm_f.")
                    .replace("self_attn.o_proj.", "attn.out_proj.")
                    .replace("mlp.", "ffn."),
            },
        ));
        let mut config = json!({
            "model_type":"mpt", "architectures":["MptForCausalLM"],
            "d_model":hidden, "n_heads":3, "n_layers":LAYERS,
            "max_seq_len":CONTEXT, "vocab_size":fixture.vocab, "dtype":"float32",
            "tie_word_embeddings":tied, "norm_type":"low_precision_layernorm",
            "attn_config":{
                "attn_type":"multihead_attention", "alibi":true, "alibi_bias_max":8,
                "clip_qkv":clip, "softmax_scale":scale,
            },
        });
        let files = write_checkpoint(root.path(), &config, &tensors, tied);
        super::dense_history::check_key_bias(root.path(), Default::default(), &fixture).unwrap();
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &files,
            &admission,
            if tied { 2 } else { 1 },
            tied,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, n)| n.is_default_domain() && n.op_type != "RotaryEmbedding")
        );
        assert_eq!(graph.inputs().len(), 2 + 2 * LAYERS);
        assert_eq!(graph.outputs().len(), 2 + 2 * LAYERS);
        let run = |f: &oracle::Fixture| {
            f.reference_positions(
                &[1, 3, 2, 5, 4],
                &[0, 2, 5, 8, 11],
                1.,
                DataType::Float32.to_onnx(),
            )
        };
        let expected = run(&fixture);
        let mut wrong = fixture.clone();
        wrong.append_linear_bias = None;
        assert!(
            expected["logits"]
                .iter()
                .zip(&run(&wrong)["logits"])
                .any(|(a, b)| (a - b).abs() > 0.001)
        );
        if clip.is_some() {
            wrong = fixture.clone();
            wrong.qkv_clip = None;
            assert!(
                expected["present.0.value"]
                    .iter()
                    .zip(&run(&wrong)["present.0.value"])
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
        config["attn_config"]["prefix_lm"] = json!(true);
        write_config(root.path(), &config);
        reject(root.path(), "attn_config.prefix_lm=true");
    }
}
