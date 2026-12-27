use super::*;

fn snapshot(sky: bool) -> TempDir {
    let root = tempdir().unwrap();
    let t = if sky { 1 } else { 2 };
    let name = if sky {
        "SkyReelsV2Transformer3DModel"
    } else {
        "WanTransformer3DModel"
    };
    let mut cfg = json!({"_class_name":name,"patch_size":[t,2,2],"num_attention_heads":2,"attention_head_dim":8,
 "in_channels":2,"out_channels":1,"text_dim":10,"freq_dim":8,"ffn_dim":24,"num_layers":2,
 "cross_attn_norm":!sky,"qk_norm":"rms_norm_across_heads","eps":1e-6,"image_dim":null,
 "added_kv_proj_dim":null,"rope_max_seq_len":16,"pos_embed_seq_len":null});
    if sky {
        cfg["num_frame_per_block"] = json!(2);
        cfg["inject_sample_info"] = json!(false);
    }
    write(root.path(), "transformer/config.json", cfg);
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        weight_values,
        |tensor| {
            tensor("scale_shift_table", &[1, 2, 16]);
            for i in 0..2 {
                let n = format!("blocks.{i}");
                tensor(&format!("{n}.scale_shift_table"), &[1, 6, 16]);
                for a in ["attn1", "attn2"] {
                    for axis in ["q", "k"] {
                        tensor(&format!("{n}.{a}.norm_{axis}.weight"), &[16]);
                    }
                }
            }
            let mut pair = |n: &str, s: &[usize]| {
                tensor(&format!("{n}.weight"), s);
                tensor(&format!("{n}.bias"), &s[..1]);
            };
            pair("patch_embedding", &[16, 2, t, 2, 2]);
            pair("proj_out", &[4 * t, 16]);
            pair("condition_embedder.time_proj", &[96, 16]);
            for (k, width) in [("time", 8), ("text", 10)] {
                pair(
                    &format!("condition_embedder.{k}_embedder.linear_1"),
                    &[16, width],
                );
                pair(
                    &format!("condition_embedder.{k}_embedder.linear_2"),
                    &[16, 16],
                );
            }
            for i in 0..2 {
                let n = format!("blocks.{i}");
                if !sky {
                    pair(&format!("{n}.norm2"), &[16]);
                }
                for a in ["attn1", "attn2"] {
                    for k in ["to_q", "to_k", "to_v", "to_out.0"] {
                        pair(&format!("{n}.{a}.{k}"), &[16, 16]);
                    }
                }
                pair(&format!("{n}.ffn.net.0.proj"), &[24, 16]);
                pair(&format!("{n}.ffn.net.2"), &[16, 24]);
            }
        },
    );
    root
}

// Diffusers 0fe91f0 CPU. Wan uses two-frame patches and full attention.
// SkyReels uses single-frame patches and causal groups of two frames.
#[test]
fn native_video_patch_order_and_frame_visibility() -> Result<()> {
    for (sky, expected) in [
        (
            false,
            [
                1.066066, -0.558387, 1.041487, -0.553579, -1.446209, -1.053136, -1.446439,
                -0.960579, 1.111154, -0.476353, 1.173405, -0.644729, -1.498613, -1.025066,
                -1.414694, -1.13287, -0.918402, 1.242897, -0.980428, 1.316056, 1.255235, 0.739442,
                1.230675, 0.830995, -1.072733, 1.322065, -0.792676, 1.389585, 1.294888, 0.912956,
                1.352098, 0.771533, 1.355628, -0.517365, 1.338432, -0.788062, -1.543606, -1.246957,
                -1.6975, -1.2908, 1.041172, -0.552942, 1.001057, -0.536527, -1.446518, -0.96165,
                -1.403205, -0.973771, -0.712387, 1.341393, -0.669945, 1.397212, 1.53536, 0.795609,
                1.511275, 0.785131, -0.980166, 1.316, -1.053975, 1.37758, 1.230384, 0.831044,
                1.191405, 0.908677,
            ],
        ),
        (
            true,
            [
                1.077761, -0.511066, 1.10923, -0.542245, -1.380273, -0.981147, -1.42159, -0.99278,
                1.194898, -0.72445, 1.231121, -0.757216, -1.484025, -1.131513, -1.525495,
                -1.147869, 1.186576, -0.483559, 1.14687, -0.527351, -1.471871, -1.048614,
                -1.477556, -0.977857, 1.154351, -0.587222, 1.199655, -0.668615, -1.479966,
                -1.009163, -1.518333, -1.137499, 1.202415, -0.625943, 1.163119, -0.46015,
                -1.589919, -1.1957, -1.445973, -1.050916, 1.105392, -0.537187, 1.1358, -0.567557,
                -1.42073, -1.00223, -1.460155, -1.013398, 1.225513, -0.751724, 1.18148, -0.607173,
                -1.524328, -1.160633, -1.564713, -1.185142, 1.142691, -0.52184, 1.08955, -0.521296,
                -1.477162, -0.988165, -1.400219, -0.996835,
            ],
        ),
    ] {
        let root = snapshot(sky);
        let dir = root.path().join("transformer");
        let build = |extent| {
            let model = if sky {
                VideoDenoiser::SkyReelsV2 { extent }
            } else {
                VideoDenoiser::Wan { extent }
            };
            model.import(
                &dir,
                1,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let component = build([4, 4, 4])?;
        let slices = component
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Slice")
            .flat_map(|n| n.outputs().iter().flatten().copied())
            .collect::<std::collections::HashSet<_>>();
        let mut sliced_inputs = [0; 3];
        let mut count = 0;
        for node in component
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
        {
            assert_eq!(node.inputs().len(), 3);
            for (total, id) in sliced_inputs.iter_mut().zip(node.inputs()) {
                if id.is_some_and(|id| slices.contains(&id)) {
                    *total += 1;
                }
            }
            count += 1;
        }
        assert_eq!(count, if sky { 6 } else { 4 });
        // Each SkyReels block has two Q slices and only the first K/V prefix needs slicing.
        assert_eq!(sliced_inputs, if sky { [4, 2, 2] } else { [0; 3] });
        let mut engine = package(root.path(), component.into_transformer()?)?;
        let mut predict = |x: &[f32]| -> Result<Vec<f32>> {
            let req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input("sample", Tensor::from_slice_f32(x, &[1, 2, 4, 4, 4])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[3.25], &[1])?);
            Ok(engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?)
        };
        let mut x = values(128);
        let y = predict(&x)?;
        assert_eq!(y.len(), expected.len());
        for (i, (a, b)) in y.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 2e-5, "sky {sky} index {i}: {a} vs {b}");
        }
        for c in x.chunks_exact_mut(64) {
            for v in &mut c[32..] {
                *v += 1.;
            }
        }
        let changed = predict(&x)?;
        let delta = y[..32]
            .iter()
            .zip(&changed)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        if sky {
            assert_eq!(delta, 0.);
        } else {
            assert!((delta - 0.1229).abs() < 1e-4);
        }
        assert_ne!(&y[32..], &changed[32..]);
        assert!(build([3, 4, 4]).is_err());
        assert!(build([4, 4, 3]).is_err());
        let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
        for (key, bad) in [
            ("text_dim", json!(12)),
            ("num_frame_per_block", json!(3)),
            ("rope_max_seq_len", json!(1)),
            ("image_dim", json!(10)),
        ] {
            let mut changed = cfg.clone();
            changed[key] = bad;
            write(&dir, "config.json", changed);
            assert!(build([4, 4, 4]).is_err(), "{key}");
        }
    }
    Ok(())
}
