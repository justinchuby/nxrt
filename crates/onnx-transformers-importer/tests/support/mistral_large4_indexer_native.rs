use super::*;
use onnx_transformers_importer::import_mistral_large4_indexer_checkpoint;

#[test]
fn mistral_large4_indexer_binds_fp8_and_selects_visible_physical_indices() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "mistral_large4", "dtype": "bfloat16",
        "transformers_weights": "consolidated.safetensors.index.json",
        "quantization_config": {"activation_scheme":"dynamic","quant_method":"fp8","weight_block_size":[2,2]},
        "text_config": {
            "model_type":"mistral_large4_text","hidden_size":4,"num_hidden_layers":2,
            "index_n_heads":1,"index_head_dim":4,"index_topk":4,"qk_rope_head_dim":4,
            "indexer_types":["full","shared"],"no_rope_layers":[1,0]
        }
    });
    let identity = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    let entry = |name: &str, dtype, shape: &[usize], bytes| SourceTensor {
        name: format!("layers.0.attention.indexer.{name}"),
        shape: shape.to_vec(),
        dtype,
        bytes,
    };
    let bf = |n, s: &[usize], v: &[f32]| entry(n, "BF16", s, voxtral_bf16_bytes(v));
    let tensors = [
        entry(
            "wq_b.weight",
            "F8_E4M3",
            &[4, 4],
            identity.map(|v| if v == 1. { 0x38 } else { 0 }).to_vec(),
        ),
        entry(
            "wq_b.qscale_weight",
            "F32",
            &[2, 2],
            [1f32, 2., 3., 1.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
        bf("q_input_norm.weight", &[4], &[1.; 4]),
        bf("q_input_norm.bias", &[4], &[0.; 4]),
        bf("wk.weight", &[4, 4], &identity),
        bf("k_norm.weight", &[4], &[1.; 4]),
        bf("k_norm.bias", &[4], &[0.; 4]),
        bf("weights_proj.weight", &[1, 4], &[1., 0., 0., 0.]),
        bf("ssmax_scaling.s", &[1], &[0.25]),
        bf("ssmax_scaling.b", &[1], &[1.]),
    ];
    write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::rename(
        root.path().join(INDEX),
        root.path().join("consolidated.safetensors.index.json"),
    )
    .unwrap();
    let admission = Arc::new(Admission::default());
    let opts = ImportOptions::default();
    let err = import_mistral_large4_indexer_checkpoint(root.path(), admission.clone(), opts, 1)
        .err()
        .unwrap();
    assert!(err.to_string().contains("shares an earlier indexer"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 0);
    let imported = import_mistral_large4_indexer_checkpoint(root.path(), admission, opts, 0)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(imported.rotary_prefix.unwrap().get(), 4);
    for t in tensors {
        let w = imported.weights.named_initializer(&t.name).unwrap();
        assert_eq!(imported.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(imported.graph, imported.weights, "none");
    let bf_tensor = |shape, x: &[f32]| {
        Tensor::from_raw(DataType::BFloat16, shape, &voxtral_bf16_bytes(x)).unwrap()
    };
    let hidden = bf_tensor(
        vec![1, 3, 4],
        &[1., -1., 1., -1., 1., 1., -1., -1., -1., 1., -1., 1.],
    );
    let cos = bf_tensor(vec![1, 3, 2], &[1., 1., 0., 0., 1., 1.]);
    let sin = bf_tensor(vec![1, 3, 2], &[0., 0., 1., 1., 0., 0.]);
    let positions = Tensor::from_raw(
        DataType::Int64,
        vec![1, 3],
        &(0i64..3).flat_map(i64::to_le_bytes).collect::<Vec<_>>(),
    )
    .unwrap();
    let visibility =
        Tensor::from_raw(DataType::Bool, vec![1, 3, 3], &[1, 0, 0, 1, 1, 0, 0, 0, 0]).unwrap();
    let out = native
        .run(&[
            ("hidden_states", &hidden),
            ("position_ids", &positions),
            ("visibility", &visibility),
            ("rotary_cos", &cos),
            ("rotary_sin", &sin),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [1, 3, 4]);
    assert_eq!(out[0].dtype, DataType::Int32);
    let indices = out[0]
        .as_bytes()
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(indices, [0, -1, -1, -1, 1, 0, -1, -1, -1, -1, -1, -1]);
}
