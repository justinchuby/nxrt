use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_encoder_checkpoint};
use serde_json::json;
use std::sync::Arc;

#[test]
fn embedding_gemma2_binds_parent_text_weights_and_executes_ple_projection() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |key: &str, shape: &[usize], values: &[f32]| {
        weights.insert(
            key.to_owned(),
            SourceTensor {
                shape: shape.to_vec(),
                values: values.to_vec(),
            },
        );
    };
    let vocab = [1., 2., -2., 0.5];
    add("embed_tokens.weight", &[2, 2], &vocab);
    add(
        "ple.per_layer_model_projection.weight",
        &[2, 2],
        &[1., 0., 0., 1.],
    );
    add("ple.per_layer_projection_norm.weight", &[2], &[1., 1.]);
    for role in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "ple_block.post_per_layer_input_norm",
    ] {
        add(&format!("layers.0.{role}.weight"), &[2], &[1., 1.]);
    }
    for role in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        add(&format!("layers.0.{role}.weight"), &[2, 2], &[0.; 4]);
    }
    add(
        "layers.0.ple_block.per_layer_input_gate.weight",
        &[2, 2],
        &[1., 0., 0., 1.],
    );
    add(
        "layers.0.ple_block.per_layer_projection.weight",
        &[2, 2],
        &[0., 1., 1., 0.],
    );
    add("layers.0.layer_scalar", &[1], &[0.625]);
    add("norm.weight", &[2], &[1., 1.]);
    add("embedding_projection.weight", &[1, 2], &[1., -0.5]);
    let cfg = json!({
        "model_type": "embedding_gemma2", "architectures": ["EmbeddingGemma2Model"], "dtype": "float32",
        "text_config": {
            "model_type": "embedding_gemma2_text", "hidden_size": 2, "intermediate_size": 2,
            "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
            "head_dim": 4, "vocab_size": 2, "max_position_embeddings": 8,
            "hidden_size_per_layer_input": 2, "embedding_dim": 1, "rms_norm_eps": 0.001,
            "sliding_window": 2, "layer_types": ["full_attention"], "per_layer_config": {"00": {"head_dim": 2}},
            "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.}}
        }
    });
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &cfg,
        |key| Some(format!("language_model.{key}")),
        &[("vision_tower.foreign", &[1], &[1.])],
    );
    let m = import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(m.model.graph.opset_import(""), Some(29));
    assert!(
        m.weights
            .named_initializer("vision_tower.foreign")
            .is_none()
    );
    let bound = m
        .weights
        .named_initializer("language_model.ple.per_layer_model_projection.weight")
        .unwrap();
    assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
    let mut session = InferenceSession::builder()
        .model_graph(m.model.graph, m.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let ids = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    let mask = Tensor::from_i64(&[1, 2], &[1, 1]).unwrap();
    let out = session
        .run(&[("input_ids", &ids), ("attention_mask", &mask)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 2, 1]);
    let rms = |[a, b]: [f32; 2]| {
        let d = ((a * a + b * b) * 0.5 + 0.001).sqrt();
        [a / d, b / d]
    };
    let gelu = |x: f32| 0.5 * x * (1. + (0.7978846 * (x + 0.044715 * x.powi(3))).tanh());
    for (got, row) in out[0].to_vec_f32().iter().zip(vocab.chunks_exact(2)) {
        let x = [row[0] * 2f32.sqrt(), row[1] * 2f32.sqrt()];
        let [a, b] = rms([row[0], row[1]]);
        let [u, v] = rms([gelu(x[1]) * b, gelu(x[0]) * a]);
        let [a, b] = rms([(x[0] + u) * 0.625, (x[1] + v) * 0.625]);
        let want = a - 0.5 * b;
        assert!((got - want).abs() < 5e-5, "{got} vs {want}");
    }
}
