use super::{
    refiners::{TensorWriter, linear},
    *,
};
fn norm(t: &mut TensorWriter<'_>, n: &str, d: usize) {
    t(&format!("{n}.weight"), &[d]);
    t(&format!("{n}.bias"), &[d]);
}

fn face_weights(t: &mut TensorWriter<'_>) {
    let root = "local_facial_extractor";
    t(&format!("{root}.latents"), &[1, 3, 8]);
    t(&format!("{root}.proj_out"), &[8, 21]);
    for (name, input, out) in [
        ("id_embedding_mapping", 6, 16),
        ("mapping_0", 8, 8),
        ("mapping_1", 8, 8),
    ] {
        let n = format!("{root}.{name}");
        linear(t, &format!("{n}.0"), input, 8);
        norm(t, &format!("{n}.1"), 8);
        linear(t, &format!("{n}.3"), 8, 8);
        norm(t, &format!("{n}.4"), 8);
        linear(t, &format!("{n}.6"), 8, out);
    }
    for i in 0..2 {
        let n = format!("{root}.layers.{i}");
        for (p, q, k) in [
            (format!("{n}.0"), 8, 8),
            (format!("perceiver_cross_attention.{i}"), 32, 21),
        ] {
            norm(t, &format!("{p}.norm1"), k);
            norm(t, &format!("{p}.norm2"), q);
            t(&format!("{p}.to_q.weight"), &[8, q]);
            t(&format!("{p}.to_kv.weight"), &[16, k]);
            t(&format!("{p}.to_out.weight"), &[q, 8]);
        }
        norm(t, &format!("{n}.1.0"), 8);
        t(&format!("{n}.1.1.weight"), &[16, 8]);
        t(&format!("{n}.1.3.weight"), &[8, 16]);
    }
}
pub(super) fn weights(
    t: &mut TensorWriter<'_>,
    easy: bool,
    temporal: bool,
    out: usize,
    text: usize,
) {
    let prefix = if easy { "" } else { "patch_embed." };
    if temporal {
        linear(t, "patch_embed.proj", 16, 32);
    } else {
        t(
            &format!("{prefix}proj.weight"),
            &[32, if easy { 1 } else { 2 }, 2, 2],
        );
        t(&format!("{prefix}proj.bias"), &[32]);
    }
    linear(t, &format!("{prefix}text_proj"), text, 32);
    linear(t, "time_embedding.linear_1", 32, 12);
    linear(t, "time_embedding.linear_2", 12, 12);
    if temporal {
        linear(t, "ofs_embedding.linear_1", 12, 12);
        linear(t, "ofs_embedding.linear_2", 12, 12);
    }
    for i in 0..2 {
        let n = format!("transformer_blocks.{i}");
        for j in [1, 2] {
            linear(t, &format!("{n}.norm{j}.linear"), 12, 192);
            norm(t, &format!("{n}.norm{j}.norm"), 32);
        }
        if easy {
            norm(t, &format!("{n}.norm3"), 32);
        }
        for text in [false, true] {
            if text && (!easy || i > 0) {
                continue;
            }
            let (keys, stem, ff) = if text {
                (
                    ["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"],
                    "norm_added",
                    "txt_ff",
                )
            } else {
                (["to_q", "to_k", "to_v", "to_out.0"], "norm", "ff")
            };
            for k in keys {
                linear(t, &format!("{n}.attn1.{k}"), 32, 32);
            }
            for k in ["q", "k"] {
                norm(t, &format!("{n}.attn1.{stem}_{k}"), 16);
            }
            linear(t, &format!("{n}.{ff}.net.0.proj"), 32, 128);
            linear(t, &format!("{n}.{ff}.net.2"), 128, 32);
        }
    }
    norm(t, "norm_final", 32);
    norm(t, "norm_out.norm", 32);
    linear(t, "norm_out.linear", 12, 64);
    linear(t, "proj_out", 32, out * if temporal { 8 } else { 4 });
}

#[test]
fn joint_clips_match_spatial_temporal_and_separate_text_projections() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0fe91f03 FP32 eval. CogVideoX 1.5 uses a sliced rotary grid.
    for (model, temporal, reference) in [
        (
            JointVideoModel::CogVideoX,
            false,
            [
                0.5645003, -0.7464265, 0.5050814, -0.6254364, 0.4215969, -0.4903777, -0.8871868,
                1.1247189, -0.9290086, 1.0881474, -1.062925, 1.0155218, 0.6836437, -0.7761504,
                0.6357459, -0.5791187, 0.5584239, -0.4422237, -0.9375331, 1.1936765, -0.9159942,
                1.1275089, -1.0588443, 1.0661998, 0.6651276, -0.8263587, 0.5790013, -0.677102,
                0.5085256, -0.4672694, -0.9946581, 1.1908958, -0.9741434, 1.166175, -1.0391302,
                1.0726327, 0.7907412, -0.8082507, 0.7348249, -0.6909444, 0.6336727, -0.5520875,
                -1.0453067, 1.3288932, -1.0951918, 1.2935077, -1.2470675, 1.1821952,
            ],
        ),
        (
            JointVideoModel::CogVideoX,
            true,
            [
                0.4682647, -1.1836294, 0.6126168, -1.0636181, 0.5522588, -1.0659275, -0.8542728,
                0.7362546, -0.7392714, 0.7423337, -0.6803858, 0.7779437, 0.4485338, -1.0884675,
                0.8028329, -0.9932172, 0.749964, -1.1730664, -0.5470589, 0.8861069, -0.4688678,
                0.980105, -0.5985127, 0.9244085, -1.0338933, -0.3468256, -1.0481409, -0.3896084,
                -1.3445948, -0.5460219, 0.6136997, -0.4395582, 0.4761063, -0.4109873, 0.3689157,
                -0.6942745, -0.9749856, -0.2196692, -1.0228051, -0.4604313, -1.1789385, -0.4945257,
                0.3034964, -0.8030732, 0.4051104, -0.6829605, 0.4107928, -0.7562312,
            ],
        ),
        (
            JointVideoModel::EasyAnimate,
            false,
            [
                -0.2519785, 0.1230283, -0.280303, 0.129905, -0.6007457, -0.5824715, -0.6224734,
                -0.6056187, -0.3763431, 0.1388382, -0.4012029, 0.1487797, -0.6633364, -0.6577981,
                -0.695199, -0.662693, -0.3369149, 0.201633, -0.3555383, 0.2326385, -0.7617269,
                -0.5765192, -0.7369066, -0.6230417, -0.3175738, 0.1402691, -0.3436584, 0.1496208,
                -0.6590687, -0.6299185, -0.6886004, -0.6422412, -0.4216115, 0.1593106, -0.3074861,
                0.2015017, -0.750037, -0.6486106, -0.7664475, -0.5516765, -0.2918993, 0.1902895,
                -0.3183654, 0.2057597, -0.7294807, -0.5894501, -0.7701678, -0.5999307,
            ],
        ),
        (
            JointVideoModel::ConsisId { vision_tokens: 4 },
            false,
            [
                0.3563123, -0.2688864, 0.3254917, -0.2411846, 0.2834153, -0.2048188, -1.4063011,
                0.8582616, -1.4077079, 0.8297917, -1.4448677, 0.7824247, 0.3782288, -0.2393549,
                0.3551242, -0.1154598, 0.3141328, -0.0742927, -1.4238682, 0.9200821, -1.4562467,
                0.9137549, -1.4955103, 0.8655734, 0.3543355, -0.2471243, 0.3158772, -0.1853248,
                0.2817967, -0.0715139, -1.4191746, 0.9022822, -1.3997148, 0.8863771, -1.4489183,
                0.8604169, 0.3874493, -0.2222928, 0.3537867, -0.1807505, 0.3098098, -0.1359943,
                -1.4258158, 0.9546716, -1.4157392, 0.9184389, -1.4616241, 0.8682523,
            ],
        ),
    ] {
        let face = matches!(model, JointVideoModel::ConsisId { .. });
        let easy = model == JointVideoModel::EasyAnimate;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({"in_channels":if easy{1}else{2},"out_channels":1,"num_attention_heads":2,"attention_head_dim":16,"time_embed_dim":12,"text_embed_dim":10,"num_layers":2,"sample_width":if easy{4}else{6},"sample_height":if easy{6}else{4},"patch_size":2,"flip_sin_to_cos":true,"freq_shift":0,"activation_fn":"gelu-approximate","timestep_activation_fn":"silu","norm_elementwise_affine":true,"norm_eps":1e-5});
        let extra = if easy {
            json!({"_class_name":"EasyAnimateTransformer3DModel","mmdit_layers":1,"after_norm":true,"time_position_encoding_type":"3d_rope","add_norm_text_encoder":false})
        } else {
            json!({"_class_name":"CogVideoXTransformer3DModel","attention_bias":true,"sample_frames":5,"temporal_compression_ratio":4,"max_text_seq_length":3,"spatial_interpolation_scale":1.875,"temporal_interpolation_scale":1.0,"use_rotary_positional_embeddings":temporal,"use_learned_positional_embeddings":false,"patch_size_t":temporal.then_some(2),"ofs_embed_dim":temporal.then_some(12)})
        };
        cfg.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        if face {
            cfg.as_object_mut().unwrap().extend(json!({"_class_name":"ConsisIDTransformer3DModel","is_train_face":true,"LFE_id_dim":6,"LFE_vit_dim":8,"LFE_depth":2,"LFE_dim_head":4,"LFE_num_heads":2,"LFE_num_id_token":2,"LFE_num_querie":3,"LFE_output_dim":21,"LFE_ff_mult":2,"LFE_num_scale":2,"cross_attn_dim_head":4,"cross_attn_num_heads":2,"cross_attn_interval":1,"local_face_scale":0.7}).as_object().unwrap().clone());
        }
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            "F32",
            |key, n| {
                let mut v = distinct_weights(key, n);
                if key.ends_with("weight") {
                    if key.contains("norm") && !key.contains("linear") {
                        v.iter_mut().for_each(|x| *x += 1.);
                    } else if !key.starts_with("local_") && !key.starts_with("perceiver_") {
                        v.iter_mut().for_each(|x| *x *= 0.5);
                    }
                }
                v
            },
            |t| {
                weights(t, easy, temporal, 1, 10);
                if face {
                    face_weights(t);
                }
            },
        );
        let at_size = |latent_size| {
            JointClip {
                latent_size,
                model,
                batch: 1,
                frames: 2,
                text_tokens: 3,
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let build = || at_size(None);
        assert!(at_size(Some([0, 4])).is_err());
        assert!(at_size(Some([3, 4])).is_err());
        if temporal {
            assert!(at_size(Some([6, 6])).is_err());
        }
        // Use a different training aspect ratio for the same reference
        // output. A centered rotary crop instead of a prefix changes it.
        let graph = if easy || face {
            build()?
        } else {
            let mut larger = cfg.clone();
            // The original 2B config predates the learned-position flag.
            larger
                .as_object_mut()
                .unwrap()
                .remove("use_learned_positional_embeddings");
            larger["sample_height"] = json!(8);
            write(&dir, "config.json", larger);
            let resized = at_size(Some([4, 6]))?;
            write(&dir, "config.json", cfg.clone());
            resized
        };
        crate::tests::quality::assert_clean(&graph.graph);
        let count = |op: &str| {
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == op)
                .count()
        };
        assert_eq!(count("Attention"), if face { 6 } else { 2 });
        assert_eq!(
            count("RotaryEmbedding"),
            if easy || temporal { 4 } else { 0 }
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        for change in 0..if face { 4 } else { 1 } {
            let mut req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "sample",
                if easy {
                    Tensor::from_slice_f32(&values(48), &[1, 1, 2, 6, 4])?
                } else {
                    Tensor::from_slice_f32(&values(96), &[1, 2, 2, 4, 6])?
                },
            )
            .with_input("timestep", Tensor::from_slice_f32(&[3.51], &[1])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
            );
            if temporal {
                req = req.with_input("ofs", Tensor::from_slice_f32(&[0.73], &[1])?);
            }
            if face {
                let mut id = values(6);
                id.rotate_right(usize::from(change == 1));
                req = req.with_input("id_cond", Tensor::from_slice_f32(&id, &[1, 6])?);
                for k in 0..2 {
                    let mut vision = values(32);
                    vision.rotate_right(k + usize::from(change == k + 2));
                    req = req.with_input(
                        format!("id_vit_hidden_{k}"),
                        Tensor::from_slice_f32(&vision, &[1, 4, 8])?,
                    );
                }
            }
            let y = engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?;
            assert_eq!(y.len(), reference.len());
            if change != 0 {
                assert!(
                    y.iter().zip(reference).any(|(a, b)| (a - b).abs() > 1e-4),
                    "inactive identity input {change}"
                );
                continue;
            }
            comparisons.compare(
                &y,
                &reference,
                4e-5,
                format_args!("easy {easy}, temporal {temporal},"),
            );
        }
        if face {
            for key in ["cross_attn_interval", "LFE_num_scale", "LFE_output_dim"] {
                let mut bad = cfg.clone();
                bad[key] = json!(3);
                write(&dir, "config.json", bad);
                assert!(build().is_err(), "{key}");
            }
        }
        for (key, v) in [
            ("patch_size", json!(0)),
            ("patch_size_t", json!(3)),
            ("use_learned_positional_embeddings", json!(true)),
            ("sample_height", json!(3)),
            ("add_norm_text_encoder", json!(true)),
        ] {
            let mut bad = cfg.clone();
            bad[key] = v;
            write(&dir, "config.json", bad);
            assert!(build().is_err(), "{key}");
        }
    }
    comparisons.finish()
}
