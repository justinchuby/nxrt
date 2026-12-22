use super::{
    Admission, CONTEXT, LAYERS, SourceTensor, assert_original, check_trace, config, hf_tensors,
    import, oracle, reject, write_checkpoint,
};
use nxrt_ir::DataType;
use serde_json::json;
use std::sync::Arc;

#[test]
fn olmoe_clips_normalized_qk_and_retains_original_grouped_bank() {
    for renormalize in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let fixture = oracle::olmoe(renormalize);
        let mut cfg = config();
        cfg["model_type"] = json!("olmoe");
        cfg["architectures"] = json!(["OlmoeForCausalLM"]);
        cfg["intermediate_size"] = json!(13);
        cfg["num_experts_per_tok"] = json!(2);
        cfg["norm_topk_prob"] = json!(renormalize);
        cfg["clip_qkv"] = json!(0.35);
        cfg["max_position_embeddings"] = json!(CONTEXT);
        if renormalize {
            cfg["num_local_experts"] = json!(3);
        } else {
            cfg["num_experts"] = json!(3);
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &cfg, &tensors, renormalize);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if renormalize { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "TopK")
                .count(),
            LAYERS
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "GroupedMatMul")
                .count(),
            2 * LAYERS
        );
        let evaluate = |f: &oracle::Fixture| {
            f.reference_positions(
                &[1, 3, 2, 5, 4],
                &[0, 2, 5, 8, 11],
                1.,
                DataType::Float32.to_onnx(),
            )
        };
        let expected = evaluate(&fixture);
        let mut wrong = fixture.clone();
        wrong.qkv_clip_after_qk_norm = false;
        let early_clip = evaluate(&wrong);
        assert!(
            expected["present.0.key"]
                .iter()
                .zip(&early_clip["present.0.key"])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        wrong = fixture.clone();
        wrong.renormalize_routed_weights = !renormalize;
        assert!(
            expected["logits"]
                .iter()
                .zip(&evaluate(&wrong)["logits"])
                .any(|(a, b)| (a - b).abs() > 0.001)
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
        let legacy = tempfile::tempdir().unwrap();
        let mut split = tensors.clone();
        let bank = split
            .iter_mut()
            .find(|t| t.name == "model.layers.0.mlp.experts.gate_up_proj")
            .unwrap();
        let first = fixture.weights["blk.0.ffn_gate_exps.weight"][..13 * fixture.hidden].to_vec();
        bank.name = "model.layers.0.mlp.experts.0.gate_proj.weight".into();
        bank.shape = vec![13, fixture.hidden];
        bank.bytes = first.iter().flat_map(|x| x.to_le_bytes()).collect();
        write_checkpoint(legacy.path(), &cfg, &split, false);
        reject(legacy.path(), "mlp.experts.0.up_proj.weight");
    }
}

#[test]
fn olmoe_split_experts_keep_original_matrices_and_only_dispatch_selected_rows() {
    for (narrow, renormalize) in [(false, false), (true, true)] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::olmoe(renormalize);
        let dtype = if narrow { "BF16" } else { "F32" };
        let mut tensors = hf_tensors(&fixture, false, dtype);
        tensors.retain(|t| {
            !t.name.ends_with("gate_up_proj") && !t.name.ends_with(".experts.down_proj")
        });
        let hidden = fixture.hidden;
        let intermediate = 13;
        let elements = hidden * intermediate;
        for layer in 0..LAYERS {
            for expert in 0..3 {
                for (role, rows, columns) in [
                    ("gate", intermediate, hidden),
                    ("up", intermediate, hidden),
                    ("down", hidden, intermediate),
                ] {
                    let values = &fixture.weights[&format!("blk.{layer}.ffn_{role}_exps.weight")]
                        [expert * elements..(expert + 1) * elements];
                    tensors.push(SourceTensor {
                        name: format!(
                            "model.layers.{layer}.mlp.experts.{expert}.{role}_proj.weight"
                        ),
                        shape: vec![rows, columns],
                        bytes: if narrow {
                            values
                                .iter()
                                .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                                .collect()
                        } else {
                            values.iter().flat_map(|x| x.to_le_bytes()).collect()
                        },
                        dtype,
                    });
                }
            }
        }
        if narrow {
            for values in fixture.weights.values_mut() {
                values
                    .iter_mut()
                    .for_each(|v| *v = half::bf16::from_f32(*v).to_f32());
            }
        }
        let mut cfg = config();
        cfg["model_type"] = json!("olmoe");
        cfg["architectures"] = json!(["OlmoeForCausalLM"]);
        cfg["intermediate_size"] = json!(intermediate);
        cfg["num_experts_per_tok"] = json!(2);
        cfg["num_experts"] = json!(3);
        cfg["norm_topk_prob"] = json!(renormalize);
        cfg["clip_qkv"] = json!(0.35);
        cfg.as_object_mut().unwrap().remove("torch_dtype");
        cfg["dtype"] = json!(if narrow { "bfloat16" } else { "float32" });
        let windows = write_checkpoint(root.path(), &cfg, &tensors, narrow);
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
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, n)| n.is_default_domain() && n.op_type != "GroupedMatMul")
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "ScatterND")
                .count(),
            LAYERS
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "NonZero")
                .count(),
            3 * LAYERS
        );
        if narrow {
            let casts: Vec<_> = graph
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "Cast" && n.name.contains("/experts/"))
                .collect();
            assert_eq!(casts.len(), 4 * 3 * LAYERS);
            for (_, node) in casts {
                let input = node.inputs()[0].unwrap();
                let producer = graph
                    .nodes()
                    .iter()
                    .find(|(_, n)| n.outputs().contains(&Some(input)))
                    .unwrap()
                    .1;
                assert!(matches!(producer.op_type.as_str(), "Slice" | "Greater"));
            }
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
