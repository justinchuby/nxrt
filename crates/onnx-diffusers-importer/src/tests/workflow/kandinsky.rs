use super::{
    refiners::{TensorWriter, linear},
    *,
};
fn attention(t: &mut TensorWriter<'_>, n: &str, d: usize, kv: usize) {
    for (key, input) in [
        ("to_query", d),
        ("to_key", kv),
        ("to_value", kv),
        ("out_layer", d),
    ] {
        linear(t, &format!("{n}.{key}"), input, d);
    }
    for key in ["query", "key"] {
        t(&format!("{n}.{key}_norm.weight"), &[8]);
    }
}
fn block(t: &mut TensorWriter<'_>, n: &str, d: usize, time: usize, text: bool, count: usize) {
    let (kind, key) = if text {
        ("text", "attn")
    } else {
        ("visual", "self_attention")
    };
    linear(
        t,
        &format!("{n}.{kind}_modulation.out_layer"),
        time,
        count * d,
    );
    attention(t, &format!("{n}.{key}"), d, d);
    t(
        &format!("{n}.feed_forward.net.0.proj.weight"),
        &[d * 3 / 2, d],
    );
    t(&format!("{n}.feed_forward.net.2.weight"), &[d, d * 3 / 2]);
}
fn embedding(t: &mut TensorWriter<'_>, n: &str, input: usize, d: usize) {
    linear(t, &format!("{n}.in_layer"), input, d);
    t(&format!("{n}.norm.weight"), &[d]);
    t(&format!("{n}.norm.bias"), &[d]);
}
fn head(t: &mut TensorWriter<'_>, n: &str, d: usize, time: usize, out: usize) {
    linear(t, &format!("{n}.modulation.out_layer"), time, 2 * d);
    linear(t, &format!("{n}.out_layer"), d, out);
}
fn weights(t: &mut TensorWriter<'_>, fixed: bool) {
    let at = if fixed { 10 } else { 12 };
    linear(
        t,
        "visual_embeddings.in_layer",
        if fixed { 12 } else { 4 },
        16,
    );
    if fixed {
        t("visual_token_type_embeddings.weight", &[3, 16]);
    }
    head(t, "out_layer", 16, 12, 4);
    embedding(t, "audio_embeddings", 3, 8);
    head(t, "audio_out_layer", 8, at, 2);
    for (name, d, time, kv, exchange) in [("video", 16, 12, 8, "va"), ("audio", 8, at, 16, "av")] {
        let key = format!("{name}_time_embeddings.timestep_embedder");
        linear(t, &format!("{key}.linear_1"), d, time);
        linear(t, &format!("{key}.linear_2"), time, time);
        embedding(t, &format!("{name}_text_embeddings"), 6, d);
        embedding(t, &format!("{name}_pooled_text_embeddings"), 5, time);
        block(
            t,
            &format!("{name}_text_transformer_blocks.0"),
            d,
            time,
            true,
            6,
        );
        for i in 0..2 {
            let n = format!("visual_transformer_blocks.{i}");
            let key = format!("{n}.{name}_dec_block");
            block(t, &key, d, time, false, 9);
            attention(t, &format!("{key}.cross_attention"), d, d);
            attention(t, &format!("{n}.{exchange}_cross_attention"), d, kv);
            linear(
                t,
                &format!("{n}.{exchange}_modulation.out_layer"),
                time,
                2 * d + if fixed { kv } else { d },
            );
        }
    }
}
fn data_for(key: &str, n: usize) -> Vec<f32> {
    let mut v = distinct_weights(key, n);
    if key.contains("norm.weight") {
        for x in &mut v {
            *x += 1.;
        }
    }
    v
}
#[test]
fn kandinsky_bidirectional_predictions_match_diffusers() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0fe91f03, two decoder blocks. Perturb only video then only audio.
    let predictions: [&[f32]; 9] = [
        &[
            1.2882339, -0.9224647, 1.2715769, -0.8937154, -1.2336376, -1.085628, -1.2586151,
            -1.0172889, 1.1662524, -0.7673755, 1.1007493, -0.689953, -1.2869589, -0.7234764,
            -1.2585592, -0.5889037,
        ],
        &[
            -0.2872621, -0.9050018, -0.1484495, -1.1503835, -0.2812816, 0.0665054,
        ],
        &[
            -0.3278402, 0.2311195, -0.1541996, 0.7814969, 0.0982045, -0.1528953, 0.3122827,
            -0.397897, -0.2043955, -0.7223337, 0.08687, -1.0066935, 0.7576649, 1.1700419,
            0.7097316, 1.013274,
        ],
        &[
            -0.2831787, -0.7845996, -0.0953448, -1.2039593, -0.0220008, -0.438156,
        ],
        &[
            -0.5050465, 0.4014095, -0.4826987, 0.9838063, 0.2938321, -0.2122662, 0.5711849,
            -0.4776307, -0.4717619, -0.4339459, -0.2161256, -0.6345885, 0.9422135, 0.9653077,
            0.8848267, 0.7860861,
        ],
        &[
            -0.2866814, -0.7913182, -0.1021168, -1.201552, -0.0293995, -0.4499592,
        ],
        &[
            -0.3483666, 0.3044471, -0.1960472, 0.8611588, 0.1006702, -0.1767962, 0.3075657,
            -0.4162393, -0.0769218, -0.7917808, 0.2513926, -1.1202166, 0.8133211, 1.1988411,
            0.7922003, 1.0624102,
        ],
        &[
            -0.0720577, -0.2202415, -0.0936174, -0.1194756, -0.1018702, -0.0767805,
        ],
        &[
            -0.1022032, -0.0908433, 0.1742896, 0.3015269, -0.0187877, -0.2204939, 0.1484847,
            -0.4697707, 0.2543401, -1.2962534, 0.5132855, -1.5661407, 0.4835175, 0.9899018,
            0.4354099, 0.8347757,
        ],
    ];
    for case in 0..3 {
        let fixed = case != 0;
        let audio = case != 2;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({"_class_name":"Kandinsky6Transformer3DModel","in_visual_dim":1,"out_visual_dim":1,"in_text_dim":6,"in_text_dim2":5,"time_dim":12,"patch_size":[1,2,2],"model_dim":16,"ff_dim":24,"num_text_blocks":1,"num_visual_blocks":2,"axes_dims":[2,2,4],"visual_cond":fixed,"in_audio_dim":3,"out_audio_dim":2,"model_dim_a":8,"time_dim_a":if fixed{10}else{12},"ff_dim_a":12,"axes_dims_a":[2,2,4],"audio_freqs_scaling":1.75,"scale_factor":[1.,2.,2.],"text_token_padding":false,"ca_rope":fixed,"cross_gates":fixed,"fix_modulation":fixed,"visual_token_type_num_embeddings":if fixed{3}else{0}});
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            if case == 2 { "BF16" } else { "F32" },
            data_for,
            |t| weights(t, fixed),
        );
        let build = || {
            Kandinsky6 {
                batch: 1,
                extent: [2, 2, 4],
                text_tokens: 3,
                audio_tokens: audio.then_some(3),
                masked: fixed,
                token_types: fixed,
                tail_reference: fixed,
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build()?;
        assert_eq!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Attention")
                .count(),
            if audio { 14 } else { 5 }
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        for change in 0..if case == 1 { 3 } else { 1 } {
            let c = if fixed { 3 } else { 1 };
            let mut x = values(16 * c);
            let mut sound = values(9);
            if change == 1 {
                for v in &mut x {
                    *v += 0.25;
                }
            }
            if change == 2 {
                for v in &mut sound {
                    *v += 0.25;
                }
            }
            let mut req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "sample",
                Tensor::from_slice_f32(&x, &[1, 2, 2, 4, c as i64])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[3.51], &[1])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(18), &[1, 3, 6])?,
            )
            .with_input(
                "pooled_projections",
                Tensor::from_slice_f32(&values(5), &[1, 5])?,
            );
            if fixed {
                req = req
                    .with_input(
                        "visual_token_type_ids",
                        Tensor::from_slice_i64(&[1, 2], &[1, 2])?,
                    )
                    .with_input(
                        "encoder_attention_mask",
                        Tensor::from_raw_bytes(vec![1, 0, 1], &[1, 3], nxrt_ir::DataType::Bool)?,
                    );
            }
            if audio {
                req = req.with_input(
                    "audio_hidden_states",
                    Tensor::from_slice_f32(&sound, &[1, 3, 3])?,
                );
            }
            let result = engine.run_pipeline_outputs(req)?;
            let start = [0, 2, 8][case] + 2 * change;
            for (j, key) in ["noise_pred", "audio_noise_pred"].into_iter().enumerate() {
                if j == 1 && !audio {
                    assert!(result.aggregate(key).is_none());
                    continue;
                }
                let y = result.aggregate(key).unwrap().to_vec_f32()?;
                let reference = predictions[start + j];
                assert_eq!(y.len(), reference.len());
                comparisons.compare(
                    &y,
                    reference,
                    5e-5,
                    format_args!("case {case} change {change} {key}"),
                );
            }
        }
        for (key, val) in [
            ("axes_dims", json!([1, 3, 4])),
            ("scale_factor", json!([1, 0, 2])),
            ("patch_size", json!([1, 3, 2])),
        ] {
            let mut bad = cfg.clone();
            bad[key] = val;
            write(&dir, "config.json", bad);
            assert!(build().is_err(), "{key}");
        }
    }
    comparisons.finish()
}

mod sr;
mod video;
