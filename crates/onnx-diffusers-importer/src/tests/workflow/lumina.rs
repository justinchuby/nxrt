use super::{
    refiners::{TensorWriter, linear},
    *,
};

fn snapshot(t: &mut TensorWriter<'_>, kv: usize) {
    linear(t, "x_embedder", 8, 24);
    linear(t, "time_caption_embed.timestep_embedder.linear_1", 256, 24);
    linear(t, "time_caption_embed.timestep_embedder.linear_2", 24, 24);
    t("time_caption_embed.caption_embedder.0.weight", &[10]);
    linear(t, "time_caption_embed.caption_embedder.1", 10, 24);
    for n in [
        "noise_refiner.0",
        "context_refiner.0",
        "layers.0",
        "layers.1",
    ] {
        for (k, w) in [
            ("to_q", 24),
            ("to_k", kv * 8),
            ("to_v", kv * 8),
            ("to_out.0", 24),
        ] {
            t(&format!("{n}.attn.{k}.weight"), &[w, 24]);
        }
        for k in ["norm_q", "norm_k"] {
            t(&format!("{n}.attn.{k}.weight"), &[8]);
        }
        residual_weights(t, n);
    }
    linear(t, "norm_out.linear_1", 24, 24);
    linear(t, "norm_out.linear_2", 24, 4);
}

// Diffusers 0fe91f0 CPU. The grouped case uses three query heads per
// KV head and caption lengths three and one in the same rectangular batch.
#[test]
fn native_lumina2_grouped_caption_offsets() -> Result<()> {
    let mut comparisons = References::default();
    for (batch, kv, dtype, reference) in [
        (
            1usize,
            3usize,
            "F32",
            &[
                -1.2238274, 0.1018091, -1.0804982, 0.1052356, -0.9143195, 0.1067613, 0.3899689,
                -0.8641602, 0.2624797, -0.829177, 0.118681, -0.7805567, -1.1665514, 0.0882725,
                -1.3792807, 0.8902879, -1.3716826, 0.7317713, 1.0194607, -0.6038973, 0.568679,
                -1.1636591, 0.7103972, -0.9861808,
            ][..],
        ),
        (
            2,
            1,
            "BF16",
            &[
                -1.2623918, 0.1264631, -1.1254036, 0.1270754, -0.968057, 0.1282206, 0.4604999,
                -0.8596779, 0.342644, -0.8238461, 0.2073227, -0.7779839, -1.2918246, 0.1842245,
                -1.5597554, 0.9470298, -1.5733976, 0.8351543, 1.2003238, -0.6578871, 0.7780322,
                -1.2682828, 0.9410094, -1.1030567, -1.0977638, 0.540867, -1.3070376, -0.0136887,
                -1.5418776, 0.8204507, 0.6849967, -0.9986961, 1.3847556, -0.6000264, 0.9155202,
                -1.1320171, -1.0153016, 0.0320004, -0.8710926, 0.0020562, -0.9341735, 0.6535911,
                0.395018, -0.6770371, 0.2739934, -0.6361228, -0.1247623, -0.8830081,
            ][..],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({
            "_class_name":"Lumina2Transformer2DModel","in_channels":2,"out_channels":1,"patch_size":2,
            "hidden_size":24,"num_layers":2,"num_refiner_layers":1,"num_attention_heads":3,
            "num_kv_heads":kv,"norm_eps":1e-6,"sample_size":8,"multiple_of":16,
            "ffn_dim_multiplier":0.65,"cap_feat_dim":10,"scaling_factor":1.0,
            "axes_dim_rope":[4,2,2],"axes_lens":[32,8,8]
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            dtype,
            distinct_weights,
            |t| snapshot(t, kv),
        );
        let build = || {
            import_lumina2(
                &dir,
                FlowGeometry {
                    batch,
                    text_tokens: 3,
                    rows: 2,
                    columns: 3,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let model = build()?;
        check(
            &mut comparisons,
            root.path(),
            model,
            batch,
            kv,
            &[(0.431, reference)],
            [1., 1., 1., 1., 0., 0.],
        )?;
        for (k, v) in [
            ("axes_lens", json!([3, 8, 8])),
            ("num_kv_heads", json!(2)),
            ("multiple_of", json!(0)),
            ("ffn_dim_multiplier", json!(2)),
            ("cap_feat_dim", json!(11)),
            ("num_attention_heads", json!(0)),
        ] {
            let mut changed = cfg.clone();
            changed[k] = v;
            write(&dir, "config.json", changed);
            assert!(build().is_err(), "{k}");
        }
    }
    comparisons.finish()
}
fn residual_weights(t: &mut TensorWriter<'_>, n: &str) {
    for (k, shape) in [(1, [64, 24]), (2, [24, 64]), (3, [64, 24])] {
        t(&format!("{n}.feed_forward.linear_{k}.weight"), &shape);
    }
    if n == "context_refiner.0" {
        t(&format!("{n}.norm1.weight"), &[24]);
    } else {
        linear(t, &format!("{n}.norm1.linear"), 24, 96);
        t(&format!("{n}.norm1.norm.weight"), &[24]);
    }
    for k in ["ffn_norm1", "norm2", "ffn_norm2"] {
        t(&format!("{n}.{k}.weight"), &[24]);
    }
}

fn check(
    comparisons: &mut References,
    root: &Path,
    model: ComponentGraph,
    batch: usize,
    kv: usize,
    checks: &[(f32, &[f32])],
    mask: [f32; 6],
) -> Result<()> {
    let count = |op: &str| {
        model
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == op)
            .count()
    };
    assert_eq!(count("Attention"), 4);
    assert_eq!(count("Tile"), 0);
    for node in model
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "Attention")
    {
        for (id, heads) in node.input_values().zip([3, kv, kv]) {
            assert_eq!(model.graph.value(id).shape()[1].as_static(), Some(heads));
        }
    }
    let mut engine = package(root, model.into_transformer()?)?;
    let b = batch as i64;
    for &(first, reference) in checks {
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(batch * 48), &[b, 2, 4, 6])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(batch * 30), &[b, 3, 10])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&mask[..batch * 3], &[b, 3])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[first, 0.731][..batch], &[b])?,
        );
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), reference.len());
        comparisons.compare(&y, reference, 4e-5, format_args!("batch {batch}"));
    }
    Ok(())
}

fn next_snapshot(t: &mut TensorWriter<'_>, kv: usize, normalized: bool) {
    t("pad_token", &[24]);
    linear(t, "patch_embedder.proj", 8, 24);
    linear(t, "time_caption_embed.timestep_embedder.linear_1", 256, 24);
    linear(t, "time_caption_embed.timestep_embedder.linear_2", 24, 24);
    for key in ["weight", "bias"] {
        t(
            &format!("time_caption_embed.caption_embedder.0.{key}"),
            &[10],
        );
    }
    linear(t, "time_caption_embed.caption_embedder.1", 10, 24);
    for n in ["layers.0", "layers.1"] {
        residual_weights(t, n);
        t(&format!("{n}.norm1_context.weight"), &[10]);
        t(&format!("{n}.gate"), &[3]);
        for (k, cap) in [(1, 24), (2, 10)] {
            let prefix = format!("{n}.attn{k}");
            t(&format!("{prefix}.to_q.weight"), &[24, 24]);
            for key in ["to_k", "to_v"] {
                t(&format!("{prefix}.{key}.weight"), &[kv * 8, cap]);
            }
            if normalized {
                for key in ["weight", "bias"] {
                    t(&format!("{prefix}.norm_q.{key}"), &[24]);
                    t(&format!("{prefix}.norm_k.{key}"), &[kv * 8]);
                }
            }
        }
        t(&format!("{n}.attn2.to_out.0.weight"), &[24, 24]);
    }
    linear(t, "norm_out.linear_1", 24, 24);
    linear(t, "norm_out.linear_2", 24, if normalized { 16 } else { 8 });
}

// Diffusers 0fe91f0, two mixed blocks on a 2x3 grid, base sequence 16.
// Use linear interpolation with sigma output and NTK scaling without sigma.
#[test]
fn native_lumina_next_mixed_heads_and_rotary_schedules() -> Result<()> {
    let mut comparisons = References::default();
    for (batch, kv, qk, dtype, reference) in [
        (
            1usize,
            3usize,
            true,
            "F32",
            &[
                -1.3104455, -1.141525, -1.4388365, -0.9448347, -1.4402268, -0.6863817, -0.512813,
                -0.7754402, -0.6392431, -0.8731611, -0.6788366, -0.8863894, -0.7309459, -0.423306,
                -0.6683881, -0.9670752, -1.0417162, -0.9886406, 0.0627066, 4.6e-06, -0.0885263,
                -0.2574471, -0.3873788, -0.4829127, -0.0450162, 1.2822231, -0.2348464, 1.4311218,
                -0.3008566, 1.499332, 1.2519563, 0.4597793, 0.9984232, 0.467434, 0.7752722,
                0.3969799, 1.0077348, 1.5910887, 0.821066, 0.2239926, 0.6327742, 0.4011885,
                1.1317616, 1.0822464, 1.2203811, 0.0837194, 1.2022978, 0.5307589, 0.3196665,
                1.0954832, 0.1509763, 1.0500449, -0.0849958, 0.9249396, 0.7937536, -0.383123,
                0.7046779, -0.104008, 0.5592649, 0.1169474, -0.9563739, -0.2096735, 0.9955502,
                0.2154133, 1.1431525, 0.3663019, -0.0807343, -0.4406829, 0.1825631, -0.9611142,
                0.2568651, -0.7630814, -0.8847107, -0.5424418, -0.6789839, -0.4060164, -0.4945339,
                -0.2890577, -0.970894, -0.935909, -0.9029999, -0.8373513, -0.7805111, -0.6941894,
                -0.3810284, -0.6839163, -0.7735027, -0.4915962, -0.7306619, -0.5401357, -0.5419798,
                -0.8531102, -0.5837606, -1.0571233, -0.6978244, -1.1773423,
            ][..],
        ),
        (
            2,
            1,
            false,
            "BF16",
            &[
                -1.5814528, 0.8772663, -1.6620903, 0.7178522, -1.6952503, 0.5205313, -1.5199926,
                1.0126477, -1.3369296, 0.9928343, -1.1189349, 0.931735, -1.4500875, 0.4246528,
                -0.7355802, 1.2974794, -0.9775378, 1.425122, -1.23335, 0.4753817, -1.2577673,
                0.0906528, -1.2399871, 0.239519, -0.6203908, -0.3768566, -0.7166586, -0.2454394,
                -0.7684133, -0.1295834, 0.8812964, -0.2561187, 0.9597998, -0.1866397, 0.9937739,
                -0.13726, 0.1977547, -0.0502007, 0.55075, -0.4890558, 0.4464819, -0.4728251,
                0.7680899, -0.6597577, -0.0711264, -0.4059617, 0.0516624, -0.4595194, -1.1294134,
                -0.1615561, -1.054752, -0.2918579, -0.6990143, 1.1219661, -1.0038364, -0.095811,
                -1.0001953, -0.0936561, -1.315346, -0.2165755, -1.6134819, 0.3162115, -1.6276102,
                0.0840976, -0.6088896, -1.1635008, -1.2875214, 0.8409531, -1.0315914, 0.749372,
                -0.5502598, -0.7437701, 0.3543501, -0.2811284, 0.6529883, -0.1494272, 0.8662331,
                -0.7859459, 1.2760998, -0.9249508, 1.1461477, -0.6711897, 0.1694652, -0.7002097,
                -0.4506038, -0.4078405, -0.4761598, -0.2935067, 0.7487714, -0.4740476, 1.3714304,
                -0.4272962, 1.4031365, -0.3718933, 1.7770052, -0.7237663,
            ][..],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({
            "_class_name":"LuminaNextDiT2DModel","in_channels":2,"patch_size":2,
            "hidden_size":24,"num_layers":2,"num_attention_heads":3,"num_kv_heads":kv,
            "sample_size":8,"norm_eps":1e-6,"multiple_of":16,"ffn_dim_multiplier":0.9,
            "cross_attention_dim":10,"scaling_factor":1.0,"learn_sigma":qk,"qk_norm":qk
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            dtype,
            distinct_weights,
            |t| next_snapshot(t, kv, qk),
        );
        let build = || {
            import_lumina_next(
                &dir,
                FlowGeometry {
                    batch,
                    text_tokens: 3,
                    rows: 2,
                    columns: 3,
                },
                LuminaNextOptions {
                    scaling_watershed: if qk { 1. } else { 0.4 },
                    ..Default::default()
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let mut checks = vec![(0.431, reference)];
        if batch == 2 {
            // Reuse the same package. Only row zero crosses the watershed,
            // selecting the linear schedule for the entire batch.
            checks.push((
                0.331,
                &[
                    -1.5846965, 0.8914761, -1.6656783, 0.7352733, -1.6995927, 0.5404894,
                    -1.5160292, 1.0222939, -1.3322076, 1.0052588, -1.1140227, 0.9464084,
                    -1.4574277, 0.4546213, -0.7298266, 1.3061668, -0.9717566, 1.4358835,
                    -1.2350057, 0.4953996, -1.256113, 0.0933031, -1.2376394, 0.2464604, -0.6328483,
                    -0.3760156, -0.7295224, -0.2456729, -0.7816451, -0.1310958, 0.8777484,
                    -0.2554442, 0.9517441, -0.1866079, 0.9824691, -0.1380167, 0.1713258,
                    -0.0408081, 0.5535121, -0.4865637, 0.4491872, -0.4712735, 0.7475255,
                    -0.6496065, -0.072685, -0.4022441, 0.0485989, -0.4565357, -1.1289161,
                    -0.162088, -1.053943, -0.2928895, -0.6997432, 1.1223813, -1.003856, -0.0960476,
                    -0.9997407, -0.0945857, -1.3156989, -0.2154605, -1.6132756, 0.3158044,
                    -1.6275632, 0.0836342, -0.6090297, -1.1633526, -1.2877735, 0.840609,
                    -1.0317081, 0.7492069, -0.5505121, -0.743415, 0.3545047, -0.2813214, 0.653059,
                    -0.1493247, 0.8647513, -0.7849019, 1.2761393, -0.9249901, 1.1465216,
                    -0.6709344, 0.1699386, -0.6991369, -0.4498509, -0.4084525, -0.4759337,
                    -0.2936622, 0.7485362, -0.4738455, 1.3718847, -0.4281497, 1.4034107,
                    -0.3721968, 1.7768226, -0.7237061,
                ],
            ));
        }
        check(
            &mut comparisons,
            root.path(),
            build()?,
            batch,
            kv,
            &checks,
            [1., 0., 1., 1., 0., 0.],
        )?;
        for (k, v) in [
            ("num_kv_heads", json!(2)),
            ("multiple_of", json!(0)),
            ("learn_sigma", json!(!qk)),
            ("cross_attention_dim", json!(11)),
            ("num_attention_heads", json!(0)),
        ] {
            let mut changed = cfg.clone();
            changed[k] = v;
            write(&dir, "config.json", changed);
            assert!(build().is_err(), "{k}");
        }
    }
    comparisons.finish()
}
