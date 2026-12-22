use super::{
    Admission, CONTEXT, LAYERS, assert_original, check_trace, config, hf_tensors, import, oracle,
    reject, write_checkpoint, write_config,
};
use nxrt_ir::{Attribute, DataType};
use onnx_transformers_importer::{ImportOptions, import_checkpoint};
use serde_json::json;
use std::{num::NonZeroUsize, sync::Arc};

#[test]
fn arcee_preserves_flat_yarn_relu_squared_and_original_projection_rows() {
    for (yarn, tied) in [(false, true), (true, false)] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::arcee(yarn, tied);
        let width = fixture.head_dims[0];
        let mut cfg = config();
        cfg["model_type"] = json!("arcee");
        cfg["architectures"] = json!(["ArceeForCausalLM"]);
        cfg["hidden_size"] = json!(fixture.hidden);
        cfg["head_dim"] = json!(width);
        cfg["num_attention_heads"] = json!(4);
        cfg["num_key_value_heads"] = json!(fixture.kv_heads);
        cfg["intermediate_size"] = json!(41);
        cfg["attention_bias"] = json!(yarn);
        cfg["mlp_bias"] = json!(yarn);
        cfg["tie_word_embeddings"] = json!(tied);
        cfg.as_object_mut().unwrap().remove("hidden_act");
        if yarn {
            const BASE: f32 = 16.;
            const ORIGINAL: usize = 128;
            const FACTOR: f32 = 20.;
            cfg["rope_theta"] = json!(BASE);
            cfg["max_position_embeddings"] = json!(1024);
            cfg["rope_scaling"] = json!({
                "rope_type":"yarn", "type":"yarn", "factor":FACTOR, "original_max_position_embeddings":ORIGINAL,
                "beta_fast":32., "beta_slow":1., "mscale":1.,
            });
            fixture.rotary_layer_parameters = Some(vec![(BASE, 1.); LAYERS]);
            fixture.rotary_cos_sin_scale = 1. + 0.1 * FACTOR.ln();
            fixture.rotary_frequency_factors = Some(oracle::yarn_divisors(
                width,
                width - 1,
                BASE,
                ORIGINAL,
                FACTOR,
            ));
            let mut wrong = fixture.clone();
            wrong.rotary_cos_sin_scale = 1.;
            let evaluate = |f: &oracle::Fixture| {
                f.reference_positions(&[1, 3, 2], &[0, 2, 5], 1., DataType::Float32.to_onnx())
            };
            assert!(
                evaluate(&fixture)["present.0.key"]
                    .iter()
                    .zip(&evaluate(&wrong)["present.0.key"])
                    .any(|(a, b)| (a - b).abs() > 0.01)
            );
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &cfg, &tensors, yarn);
        let admission = Arc::new(Admission::default());
        let imported = if yarn {
            import_checkpoint(
                root.path(),
                admission.clone(),
                ImportOptions {
                    context_limit: NonZeroUsize::new(CONTEXT),
                    ..Default::default()
                },
            )
            .unwrap_or_else(|error| panic!("{error:#}"))
        } else {
            import(root.path(), admission.clone())
        };
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if yarn { 2 } else { 1 },
            tied,
        );
        assert_eq!(imported.model.max_sequence_length, CONTEXT);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let rotation: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "RotaryEmbedding")
            .map(|(_, n)| n.attr("interleaved").and_then(Attribute::as_int))
            .collect();
        assert_eq!(rotation, vec![Some(0); 2 * LAYERS]);
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
        if yarn {
            cfg["rope_scaling"]["type"] = json!("linear");
            write_config(root.path(), &cfg);
            reject(root.path(), "rope_type and legacy type disagree");
        }
    }
}
