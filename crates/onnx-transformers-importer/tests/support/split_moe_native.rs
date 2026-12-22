use super::{
    Admission, HIDDEN, LAYERS, SourceTensor, assert_original, check_trace, hf_tensors, import,
    mixtral_config, oracle, qwen_config, write_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

pub(super) fn split_tensors(
    fixture: &oracle::Fixture,
    intermediate: usize,
    narrow: bool,
    mixtral: bool,
) -> Vec<SourceTensor> {
    let dtype = if narrow { "BF16" } else { "F32" };
    let mut tensors = hf_tensors(fixture, false, dtype);
    tensors
        .retain(|t| !t.name.ends_with("gate_up_proj") && !t.name.ends_with(".experts.down_proj"));
    let (namespace, expert_names) = if mixtral {
        ("block_sparse_moe", ["w1", "w3", "w2"])
    } else {
        ("mlp", ["gate_proj", "up_proj", "down_proj"])
    };
    if mixtral {
        for tensor in &mut tensors {
            if tensor.name.ends_with(".mlp.gate.weight") {
                tensor.name = tensor
                    .name
                    .replace(".mlp.gate.weight", ".block_sparse_moe.gate.weight");
            }
        }
    }
    let hidden = fixture.hidden;
    let elements = hidden * intermediate;
    let (count, _) = fixture.routed_experts.unwrap();
    for &layer in fixture.routed_layers.as_deref().unwrap() {
        for expert in 0..count {
            for ((role, rows, columns), name) in [
                ("gate", intermediate, hidden),
                ("up", intermediate, hidden),
                ("down", hidden, intermediate),
            ]
            .into_iter()
            .zip(expert_names)
            {
                let values = &fixture.weights[&format!("blk.{layer}.ffn_{role}_exps.weight")]
                    [expert * elements..(expert + 1) * elements];
                let bytes = if narrow {
                    values
                        .iter()
                        .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                        .collect()
                } else {
                    values.iter().flat_map(|x| x.to_le_bytes()).collect()
                };
                tensors.push(SourceTensor {
                    name: format!(
                        "model.layers.{layer}.{namespace}.experts.{expert}.{name}.weight"
                    ),
                    shape: vec![rows, columns],
                    bytes,
                    dtype,
                });
            }
        }
    }
    tensors
}

#[test]
fn published_split_mixtral_and_qwen3_moe_match_cached_scalar_outputs() {
    let cases = [
        (oracle::mixtral(), mixtral_config(), 2 * HIDDEN, true),
        (
            oracle::grouped_experts(oracle::qwen(true, false), &[1], HIDDEN, true),
            {
                let mut config = qwen_config(true, false);
                config["model_type"] = json!("qwen3_moe");
                config["architectures"] = json!(["Qwen3MoeForCausalLM"]);
                config.as_object_mut().unwrap().remove("layer_types");
                config["num_experts"] = json!(3);
                config["num_experts_per_tok"] = json!(2);
                config["moe_intermediate_size"] = json!(HIDDEN);
                config["norm_topk_prob"] = json!(true);
                config["decoder_sparse_step"] = json!(2);
                config
            },
            HIDDEN,
            false,
        ),
    ];
    for (mut fixture, mut cfg, intermediate, mixtral) in cases {
        let root = tempfile::tempdir().unwrap();
        let tensors = split_tensors(&fixture, intermediate, mixtral, mixtral);
        if mixtral {
            cfg["torch_dtype"] = json!("bfloat16");
            for values in fixture.weights.values_mut() {
                values
                    .iter_mut()
                    .for_each(|v| *v = half::bf16::from_f32(*v).to_f32());
            }
        }
        let windows = write_checkpoint(root.path(), &cfg, &tensors, mixtral);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if mixtral { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, n)| n.is_default_domain() && n.op_type != "GroupedMatMul")
        );
        let routed_layers = if mixtral { LAYERS } else { 1 };
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "TopK")
                .count(),
            routed_layers
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "ScatterND")
                .count(),
            routed_layers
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
    }
}
