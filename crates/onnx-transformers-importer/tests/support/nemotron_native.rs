use super::{
    Admission, CONTEXT, LAYERS, assert_original, check_trace, hf_tensors, import,
    oracle::{self, PlainActivation},
    reject, write_checkpoint, write_config,
};
use nxrt_ir::{Attribute, DataType};
use serde_json::json;
use std::sync::Arc;

#[test]
fn nemotron_preserves_centered_norm_offsets_storage_rounding_and_plain_relu_squared() {
    for (narrow, bias) in [(false, true), (true, false)] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::Fixture::gptneox(false, 1, Some(4), 23);
        fixture.plain_activation = Some(PlainActivation::ReluSquared);
        if !bias {
            for i in 0..LAYERS {
                for role in [
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_output",
                    "ffn_up",
                    "ffn_down",
                ] {
                    let name = format!("blk.{i}.{role}.bias");
                    fixture.weights.remove(&name);
                    fixture.wire.retain(|(key, ..)| key != &name);
                }
            }
        }
        for (name, values) in &mut fixture.weights {
            if name.ends_with("norm.weight") {
                for (i, value) in values.iter_mut().enumerate() {
                    *value = i as f32 * 0.027 - 0.1335;
                }
            }
        }
        let tensors = hf_tensors(&fixture, false, if narrow { "BF16" } else { "F32" });
        let mut config = json!({
            "model_type":"nemotron", "architectures":["NemotronForCausalLM"],
            "hidden_size":fixture.hidden, "intermediate_size":23, "num_attention_heads":2,
            "num_key_value_heads":fixture.kv_heads, "num_hidden_layers":LAYERS,
            "head_dim":fixture.head_dims[0], "max_position_embeddings":CONTEXT, "vocab_size":fixture.vocab,
            "norm_eps":1e-5, "partial_rotary_factor":0.5,
            "attention_bias":bias, "mlp_bias":bias,
            "dtype":if narrow { "bfloat16" } else { "float32" },
        });
        if !narrow {
            config["hidden_act"] = json!("relu2");
        }
        let windows = write_checkpoint(root.path(), &config, &tensors, narrow);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if narrow { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let norms: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "LayerNormalization")
            .collect();
        assert_eq!(norms.len(), 2 * LAYERS + 1);
        for (_, norm) in norms {
            let scale = norm.inputs()[1].unwrap();
            assert!(
                graph.initializer(scale).is_none(),
                "scale offset must be graph math"
            );
            let node = graph
                .nodes()
                .iter()
                .find(|(_, n)| n.outputs().contains(&Some(scale)))
                .unwrap()
                .1;
            assert_eq!(node.op_type, if narrow { "Cast" } else { "Add" });
        }
        let rotary: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .map(|(_, n)| n.attr("rotary_embedding_dim").and_then(Attribute::as_int))
            .collect();
        assert_eq!(rotary, vec![Some(4); 2 * LAYERS]);

        if narrow {
            for values in fixture.weights.values_mut() {
                values
                    .iter_mut()
                    .for_each(|x| *x = half::bf16::from_f32(*x).to_f32());
            }
        }
        let mut unrounded = fixture.clone();
        for (name, values) in &mut fixture.weights {
            if name.ends_with("norm.weight") {
                values.iter_mut().for_each(|x| {
                    let sum = *x + 1.;
                    *x = if narrow {
                        half::bf16::from_f32(sum).to_f32()
                    } else {
                        sum
                    };
                });
                unrounded
                    .weights
                    .get_mut(name)
                    .unwrap()
                    .iter_mut()
                    .for_each(|x| *x += 1.);
            }
        }
        if narrow {
            let run = |f: &oracle::Fixture| {
                f.reference_positions(&[1, 3, 2], &[0, 2, 5], 1., DataType::Float32.to_onnx())
            };
            let a = run(&fixture);
            let b = run(&unrounded);
            assert!(
                a["logits"]
                    .iter()
                    .zip(&b["logits"])
                    .any(|(a, b)| (a - b).abs() > 0.0002)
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
        config["hidden_act"] = json!("relu");
        write_config(root.path(), &config);
        reject(root.path(), "declaring \"relu2\"");
    }
}
