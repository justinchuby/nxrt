use super::*;

fn values(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 19) as f32 - 9.) / 32.).collect()
}

fn snapshot() -> TempDir {
    let root = tempdir().unwrap();
    write(
        root.path(),
        "transformer/config.json",
        json!({"_class_name":"StableAudioDiTModel","sample_size":8,"in_channels":4,"out_channels":4,"num_layers":2,"attention_head_dim":8,"num_attention_heads":2,"num_key_value_attention_heads":1,"cross_attention_dim":12,"time_proj_dim":8,"global_states_input_dim":6,"cross_attention_input_dim":10}),
    );
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        |name, n| {
            let mut v = values(n);
            if name.starts_with("transformer_blocks.1.") {
                for f in &mut v {
                    *f *= -0.75;
                }
            }
            v
        },
        |tensor| {
            let mut pair = |n: &str, s: &[usize], bias: bool| {
                tensor(&format!("{n}.weight"), s);
                if bias {
                    tensor(&format!("{n}.bias"), &s[..1]);
                }
            };
            pair("time_proj", &[4], false);
            for (name, input, d, bias) in [
                ("timestep_proj", 8, 16, true),
                ("global_proj", 6, 16, false),
                ("cross_attention_proj", 10, 12, false),
            ] {
                pair(&format!("{name}.0"), &[d, input], bias);
                pair(&format!("{name}.2"), &[d, d], bias);
            }
            for n in ["preprocess_conv", "postprocess_conv"] {
                pair(n, &[4, 4, 1], false);
            }
            pair("proj_in", &[16, 4], false);
            pair("proj_out", &[4, 16], false);
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                for j in 1..=3 {
                    pair(&format!("{n}.norm{j}"), &[16], true);
                }
                for (j, kv, src) in [(1, 16, 16), (2, 8, 12)] {
                    for axis in ["to_q", "to_out.0"] {
                        pair(&format!("{n}.attn{j}.{axis}"), &[16, 16], false);
                    }
                    for axis in ["to_k", "to_v"] {
                        pair(&format!("{n}.attn{j}.{axis}"), &[kv, src], false);
                    }
                }
                pair(&format!("{n}.ff.net.0.proj"), &[128, 16], true);
                pair(&format!("{n}.ff.net.2"), &[16, 64], true);
            }
        },
    );
    root
}

// Diffusers 0fe91f0 StableAudioDiTModel. Each tensor starts its own
// values sequence, scaled by -0.75 in the second block. Split-half
// rotation covers four of eight channels and includes the duration row.
#[test]
fn stable_audio_reuses_one_package_for_two_lengths() -> Result<()> {
    let root = snapshot();
    let dir = root.path().join("transformer");
    let build = || {
        import_stable_audio(
            &dir,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    let mut engine = package(root.path(), build()?.into_transformer()?)?;
    let short: [f32; 40] = [
        0.079376, 0.084062, 0.088663, 0.093016, 0.081172, 0.040423, 0.030921, 0.021656, 0.012796,
        0.005269, -0.029092, -0.034568, -0.040235, -0.045838, 0.021747, -0.074304, -0.064876,
        -0.054989, -0.044496, -0.12653, 0.081418, 0.086206, 0.090938, 0.079409, 0.083339, 0.03606,
        0.026697, 0.017663, 0.009783, 0.000956, -0.050543, -0.056054, -0.061881, 0.004525,
        -0.001445, -0.064658, -0.055021, -0.044786, -0.126973, -0.116013,
    ];
    let full: [f32; 64] = [
        0.063631, 0.068664, 0.0736, 0.10693, 0.11075, 0.114871, 0.11926, 0.123652, 0.013962,
        0.003675, -0.005719, 0.049989, 0.041663, 0.032347, 0.022456, 0.01284, 0.020859, 0.014276,
        0.008234, -0.040194, -0.04581, -0.05189, -0.058117, -0.064075, -0.066752, -0.057218,
        -0.047559, -0.181969, -0.171467, -0.16135, -0.151606, -0.141832, 0.126538, 0.11791,
        0.121739, 0.125359, 0.129016, 0.132895, 0.059643, 0.064319, 0.039111, 0.029899, 0.021191,
        0.012394, 0.003391, -0.005911, 0.023167, 0.013794, -0.09346, -0.027815, -0.03362,
        -0.039453, -0.045261, -0.050865, -0.005272, -0.010779, -0.098162, -0.181445, -0.171376,
        -0.161092, -0.15059, -0.14008, -0.077542, -0.06779,
    ];
    for (frames, expected) in [(5, &short[..]), (8, &full[..]), (5, &short[..])] {
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(8 * frames), &[2, 4, frames as i64])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[0.43, 0.72], &[2])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(60), &[2, 3, 10])?,
        )
        .with_input(
            "global_hidden_states",
            Tensor::from_slice_f32(&values(12), &[2, 1, 6])?,
        );
        let actual = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() < 2e-5,
                "length {frames} index {i}: {a} vs {b}"
            );
        }
    }
    let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
    for (key, bad) in [
        ("num_key_value_attention_heads", 3),
        ("time_proj_dim", 7),
        ("global_states_input_dim", 5),
    ] {
        let mut changed = cfg.clone();
        changed[key] = json!(bad);
        write(&dir, "config.json", changed);
        assert!(build().is_err(), "{key}");
    }
    Ok(())
}
