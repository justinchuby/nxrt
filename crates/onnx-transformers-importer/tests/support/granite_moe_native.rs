use super::{
    ATOL, Admission, CONTEXT, LAYERS, RTOL, assert_original, check_trace, config,
    hf_tensors_with_keys, import, oracle, reject, write_checkpoint,
};
use nxrt_ir::DataType;
use serde_json::json;
use std::sync::Arc;

#[test]
fn granite_moe_preserves_published_banks_and_softmax_over_selected_logits() {
    for published in [true, false] {
        check_granite_moe(published, None);
    }
}

#[test]
fn granite_moe_shared_adds_the_fused_shared_branch_before_residual_scaling() {
    check_granite_moe(true, Some(5));
    check_granite_moe(false, Some(5));
    check_granite_moe(false, Some(0));
}

fn check_granite_moe(published: bool, shared_width: Option<usize>) {
    let root = tempfile::tempdir().unwrap();
    let mut fixture = oracle::mixtral();
    fixture.embedding_gain = 2.5;
    fixture.residual_gain = 0.37;
    fixture.attention_scale = Some(0.23);
    fixture.logits_gain = 1. / 3.5;
    if let Some(width) = shared_width.filter(|&width| width != 0) {
        oracle::granite_moe_shared(&mut fixture, width);
    }
    if published {
        fixture.wire.retain(|(n, ..)| n != "output.weight");
        fixture.weights.insert(
            "output.weight".into(),
            fixture.weights["token_embd.weight"].clone(),
        );
    }
    let dtype = if published { "BF16" } else { "F32" };
    let tensors = hf_tensors_with_keys(&fixture, false, dtype, |key| {
        if let Some(key) = key.strip_prefix("blk.")
            && let Some((layer, role)) = key.split_once('.')
        {
            match role {
                "ffn_gate_up_shexp.weight" => {
                    return format!("model.layers.{layer}.shared_mlp.input_linear.weight");
                }
                "ffn_down_shexp.weight" => {
                    return format!("model.layers.{layer}.shared_mlp.output_linear.weight");
                }
                _ => {}
            }
        }
        let key = super::hf_key(key);
        if published {
            key.replace(".mlp.gate.weight", ".block_sparse_moe.router.layer.weight")
                .replace(
                    ".mlp.experts.gate_up_proj",
                    ".block_sparse_moe.input_linear.weight",
                )
                .replace(
                    ".mlp.experts.down_proj",
                    ".block_sparse_moe.output_linear.weight",
                )
        } else {
            key.replace(".mlp.gate.weight", ".block_sparse_moe.router.weight")
                .replace(".mlp.experts.", ".block_sparse_moe.experts.")
        }
    });
    if published {
        for values in fixture.weights.values_mut() {
            values
                .iter_mut()
                .for_each(|v| *v = half::bf16::from_f32(*v).to_f32());
        }
    }
    let mut cfg = config();
    if let Some(width) = shared_width {
        cfg["model_type"] = json!("granitemoeshared");
        cfg["architectures"] = json!(["GraniteMoeSharedForCausalLM"]);
        cfg["shared_intermediate_size"] = json!(width);
    } else {
        cfg["model_type"] = json!("granitemoe");
        cfg["architectures"] = json!(["GraniteMoeForCausalLM"]);
    }
    cfg["num_local_experts"] = json!(3);
    cfg["num_experts_per_tok"] = json!(2);
    cfg["embedding_multiplier"] = json!(fixture.embedding_gain);
    cfg["residual_multiplier"] = json!(fixture.residual_gain);
    cfg["attention_multiplier"] = json!(fixture.attention_scale);
    cfg["logits_scaling"] = json!(3.5);
    cfg["tie_word_embeddings"] = json!(published);
    cfg["max_position_embeddings"] = json!(CONTEXT);
    cfg["torch_dtype"] = json!(if published { "bfloat16" } else { "float32" });
    let windows = write_checkpoint(root.path(), &cfg, &tensors, published);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(
        &imported,
        &tensors,
        &windows,
        &admission,
        if published { 2 } else { 1 },
        published,
    );
    let graph = imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
    let topk: Vec<_> = graph
        .nodes()
        .iter()
        .filter(|(_, n)| n.op_type == "TopK")
        .collect();
    assert_eq!(topk.len(), LAYERS);
    let producer = |id| graph.node(graph.value(id).producer().unwrap());
    for (_, node) in topk {
        let flat = producer(node.inputs()[0].unwrap());
        assert_eq!(flat.op_type, "Flatten");
        let router = producer(flat.inputs()[0].unwrap());
        assert_eq!(router.op_type, "Gemm");
        let selected_logits = node.outputs()[0];
        assert!(
            graph
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "Softmax" && n.inputs()[0] == selected_logits)
        );
    }
    for opt in ["none", "all"] {
        let trace = check_trace(
            graph.clone(),
            imported.weights.clone(),
            opt,
            &fixture,
            false,
        );
        if fixture.routed_shared_width.is_some() {
            let mut routed_only = fixture.clone();
            routed_only.routed_shared_width = None;
            let without_shared = routed_only.reference_positions(
                &[1, 3, 2],
                &[0, 2, 5],
                1.,
                DataType::Float32.to_onnx(),
            );
            assert!(
                trace[0]["logits"]
                    .iter()
                    .zip(&without_shared["logits"])
                    .any(|(&actual, &control)| (actual - control).abs()
                        > ATOL + RTOL * control.abs())
            );
        }
    }
    if fixture.routed_shared_width.is_some() {
        let invalid = tempfile::tempdir().unwrap();
        if published {
            cfg["shared_intermediate_size"] = json!(0);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(invalid.path(), "unexpected checkpoint tensor");
        } else {
            let missing = "model.layers.0.shared_mlp.output_linear.weight";
            let mut tensors = tensors;
            tensors.retain(|t| t.name != missing);
            write_checkpoint(invalid.path(), &cfg, &tensors, false);
            reject(
                invalid.path(),
                &format!("missing checkpoint tensor {missing:?}"),
            );
        }
    } else if published {
        let mixed = tempfile::tempdir().unwrap();
        let mut stray = tensors
            .iter()
            .find(|t| t.name == "model.layers.0.block_sparse_moe.router.layer.weight")
            .unwrap()
            .clone();
        stray.name = "model.layers.0.block_sparse_moe.router.weight".into();
        let mut tensors = tensors;
        tensors.push(stray);
        write_checkpoint(mixed.path(), &cfg, &tensors, false);
        reject(mixed.path(), "mixes legacy and current bank names");
    } else if shared_width.is_none() {
        let incomplete = tempfile::tempdir().unwrap();
        let missing = "model.layers.0.block_sparse_moe.experts.down_proj";
        let mut tensors = tensors;
        tensors.retain(|t| t.name != missing);
        write_checkpoint(incomplete.path(), &cfg, &tensors, false);
        reject(
            incomplete.path(),
            &format!("missing checkpoint tensor {missing:?}"),
        );
    }
}
