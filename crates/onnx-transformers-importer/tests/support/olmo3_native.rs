use super::{
    Admission, LAYERS, assert_original, check_trace, config, hf_tensors, oracle, reject,
    write_checkpoint, write_config,
};
use nxrt_ir::{Attribute, DataType};
use onnx_transformers_importer::{ImportOptions, import_checkpoint};
use serde_json::json;
use std::{num::NonZeroUsize, sync::Arc};

const BASE: f32 = 16.;
const ORIGINAL: usize = 128;
const FACTOR: f32 = 4.;

fn yarn_divisors(width: usize, upper: usize) -> Vec<f32> {
    let rotations = |turns: f64| {
        width as f64 * (ORIGINAL as f64 / (turns * std::f64::consts::TAU)).ln()
            / (2. * f64::from(BASE).ln())
    };
    let low = rotations(32.).floor().max(0.);
    let high = rotations(1.).ceil().min(upper as f64);
    let span = if low == high { 0.001 } else { high - low };
    (0..width / 2)
        .map(|band| {
            let blend = ((band as f64 - low) / span).clamp(0., 1.);
            (1. - blend + blend / f64::from(FACTOR)).recip() as f32
        })
        .collect()
}

#[test]
fn olmo3_independent_sliding_and_full_yarn_match_scalar_cache() {
    for nested in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::olmo2();
        let width = fixture.head_dims[0];
        let local_base = if nested { 32. } else { 500_000. };
        let amplitude = if nested { 1.3 } else { 1. + 0.1 * FACTOR.ln() };
        let windows = [Some(2), None];
        fixture.layer_windows = Some(windows.to_vec());
        fixture.rotary_layer_parameters = Some(vec![(local_base, 1.), (BASE, 1.)]);
        fixture.rotary_layer_factors = Some(vec![
            (vec![1.; width / 2], 1.),
            (yarn_divisors(width, width - 1), amplitude),
        ]);
        let mut wrong = fixture.clone();
        wrong.rotary_layer_factors.as_mut().unwrap()[1].0 = yarn_divisors(width, width / 2 - 1);
        let evaluate = |fixture: &oracle::Fixture| {
            fixture.reference_positions(
                &[1, 3, 2, 5, 4],
                &[0, 2, 5, 8, 11],
                1.,
                DataType::Float32.to_onnx(),
            )
        };
        let expected = evaluate(&fixture);
        let incorrect = evaluate(&wrong);
        assert!(
            expected["present.1.key"]
                .iter()
                .zip(&incorrect["present.1.key"])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        assert_eq!(
            expected["present.0.key"], incorrect["present.0.key"],
            "the full-attention ramp must not change earlier sliding-layer keys",
        );

        let mut cfg = config();
        cfg["model_type"] = json!("olmo3");
        cfg["architectures"] = json!(["Olmo3ForCausalLM"]);
        cfg["num_attention_heads"] = json!(4);
        cfg["num_key_value_heads"] = json!(fixture.kv_heads);
        cfg["head_dim"] = json!(width);
        cfg["max_position_embeddings"] = json!(ORIGINAL * 4);
        cfg["num_hidden_layers"] = json!(LAYERS);
        cfg["sliding_window"] = json!(2);
        cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
        let mut yarn = json!({
            "rope_type":"yarn", "factor":FACTOR, "original_max_position_embeddings":ORIGINAL,
            "beta_fast":32., "beta_slow":1.,
        });
        if nested {
            yarn["rope_theta"] = json!(BASE);
            yarn["attention_factor"] = json!(amplitude);
            cfg.as_object_mut().unwrap().remove("rope_theta");
            cfg["rope_parameters"] = json!({
                "full_attention": yarn, "sliding_attention":{"rope_type":"default", "rope_theta":local_base}
            });
        } else {
            cfg["rope_theta"] = json!(BASE);
            cfg["rope_scaling"] = yarn;
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &cfg, &tensors, nested);
        let admission = Arc::new(Admission::default());
        let imported = import_checkpoint(
            root.path(),
            admission.clone(),
            ImportOptions {
                context_limit: NonZeroUsize::new(16),
                ..Default::default()
            },
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if nested { 2 } else { 1 },
            false,
        );
        assert_eq!(imported.model.max_sequence_length, 16);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let windows: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "Attention")
            .map(|(_, n)| n.attr("left_window_size").and_then(Attribute::as_int))
            .collect();
        assert_eq!(windows, [Some(1), None]);
        for opt in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
        if nested {
            cfg["rope_parameters"]["full_attention"]["beta_slow"] = json!(64.);
        } else {
            cfg["rope_scaling"]["beta_slow"] = json!(64.);
        }
        write_config(root.path(), &cfg);
        reject(root.path(), "beta_fast >= beta_slow");
    }
}
