use super::*;
use refiners::TensorWriter;
fn weights(t: &mut TensorWriter<'_>, per_frame: bool, padding: bool) {
    let pt = if per_frame { 1 } else { 2 };
    if per_frame {
        for (key, len) in [("t", 4), ("h", 3), ("w", 4)] {
            t(&format!("learnable_pos_embed.pos_emb_{key}"), &[len, 24]);
        }
        refiners::linear(t, "crossattn_proj.0", 8, 10);
    }
    t(
        "patch_embed.proj.weight",
        &[24, (2 + usize::from(padding)) * pt * 4],
    );
    t("time_embed.t_embedder.linear_1.weight", &[24, 24]);
    t("time_embed.t_embedder.linear_2.weight", &[72, 24]);
    t("time_embed.norm.weight", &[24]);
    for i in 0..2 {
        let n = format!("transformer_blocks.{i}");
        for j in 1..=3 {
            t(&format!("{n}.norm{j}.linear_1.weight"), &[8, 24]);
            t(&format!("{n}.norm{j}.linear_2.weight"), &[72, 8]);
        }
        for (j, kv) in [(1, 24), (2, 10)] {
            let a = format!("{n}.attn{j}");
            for (key, d) in [("to_q", 24), ("to_k", kv), ("to_v", kv), ("to_out.0", 24)] {
                t(&format!("{a}.{key}.weight"), &[24, d]);
            }
            for key in ["q", "k"] {
                t(&format!("{a}.norm_{key}.weight"), &[12]);
            }
        }
        t(&format!("{n}.ff.net.0.proj.weight"), &[48, 24]);
        t(&format!("{n}.ff.net.2.weight"), &[24, 48]);
    }
    t("norm_out.linear_1.weight", &[8, 24]);
    t("norm_out.linear_2.weight", &[48, 8]);
    t("proj_out.weight", &[pt * 8, 24]);
}
// Diffusers 0fe91f03 CPU. Last reference supplies the latent-resolution
// padding channel directly to the patch projection input.
#[test]
fn temporal_patch_order_frame_modulation_and_padding() -> Result<()> {
    let references: [[f32; 96]; 3] = [
        [
            -0.137405, 1.264149, -0.34885, 0.995231, -1.092087, 0.880462, 0.8215, 0.234166,
            0.526433, 0.044499, 0.55133, 0.305522, 1.395305, 1.375932, 1.241237, 2.396211,
            1.088563, 2.033154, 0.752016, 0.742914, 1.150703, 0.455567, 0.831285, 0.284657,
            0.852497, -1.242803, 0.893596, -1.168767, 0.636608, 0.313146, -0.81229, 0.170841,
            -0.479747, 0.313382, -0.758611, -1.455586, -1.342103, -0.534395, -1.414624, -1.389513,
            -1.244573, -1.70371, -0.819936, -0.405231, -0.058636, 0.394391, -0.266237, 0.229887,
            -1.171943, -1.759965, -1.042613, -1.770597, 1.455658, 0.879304, -0.563057, 0.525223,
            -0.814247, 0.329559, -0.153826, -0.392408, 0.004458, 0.339316, -0.571401, -0.55816,
            -0.387633, -0.514068, 0.626173, -1.697238, 0.450167, -0.344844, 0.713797, -0.288282,
            0.365552, 0.377263, 0.423183, 0.428237, -0.963867, 0.082096, 0.089679, -0.203201,
            0.242751, 0.208006, 0.450622, -0.53508, -0.750027, -0.151919, -0.761209, -0.045209,
            -0.928172, 0.340034, 0.779334, 1.217445, -0.231714, 0.353581, 0.104843, 0.536013,
        ],
        [
            0.257808, -1.281807, 1.970662, -1.911569, 0.848572, -2.029865, 0.477204, -0.923387,
            1.899764, -1.810827, 1.03085, -2.142082, 1.591115, -2.196462, 2.801563, -2.114685,
            1.979782, -2.05871, 2.002024, -1.885472, 3.098595, -2.158242, 2.606213, -2.460264,
            1.250045, -2.419396, 3.140427, -2.70939, 1.58083, -2.03171, 1.578829, -2.043429,
            3.324975, -2.786268, 2.037978, -2.388989, 2.200259, -2.543289, 2.878367, -2.152117,
            1.644372, -1.600676, 3.189734, -2.614187, 3.624948, -2.482823, 2.620095, -2.137644,
            -2.471529, 3.264883, -1.703148, 1.419211, 0.447814, 0.974419, -2.673303, 3.433291,
            -1.986569, 2.589288, -0.216913, 2.409966, -1.611106, 1.974691, -0.449676, -0.405119,
            1.753902, -1.429357, -1.995473, 2.231101, -0.82703, 0.711463, 1.080682, -0.33083,
            -1.491619, 2.786868, -0.119264, -0.08928, 2.379054, -1.259347, -1.953036, 2.900654,
            -0.63762, 1.237317, 1.67681, -0.193799, 0.643314, -0.128837, 1.011188, -1.680921,
            2.67459, -2.402617, 0.006136, -0.026388, 0.551283, -0.860001, 2.051985, -1.773666,
        ],
        [
            0.358711, -1.323524, 2.015796, -1.877965, 0.887408, -2.03939, 0.483366, -0.839095,
            1.900518, -1.724671, 1.051754, -2.161669, 1.480191, -2.144341, 2.800474, -2.099939,
            1.954816, -2.054523, 1.94454, -1.903809, 3.107482, -2.253094, 2.585053, -2.51194,
            1.271623, -2.441812, 3.141339, -2.740628, 1.512795, -2.0244, 1.641882, -2.044877,
            3.367879, -2.747449, 2.093311, -2.434373, 2.213938, -2.594858, 2.934266, -2.184239,
            1.689615, -1.599392, 3.204881, -2.685714, 3.559507, -2.397787, 2.57541, -2.064083,
            -2.479998, 3.235524, -1.679793, 1.320316, 0.395309, 0.977446, -2.727202, 3.470554,
            -1.969224, 2.491905, -0.248089, 2.382677, -1.571535, 2.026269, -0.405632, -0.370668,
            1.811001, -1.408774, -1.973283, 2.275641, -0.8086, 0.786856, 1.129674, -0.262758,
            -1.577024, 2.808784, -0.19591, -0.08713, 2.394811, -1.237813, -1.995499, 2.857762,
            -0.659525, 1.19339, 1.673566, -0.222419, 0.720601, -0.12951, 1.048623, -1.713342,
            2.674755, -2.438959, 0.087639, 0.027722, 0.56761, -0.830308, 2.058861, -1.787925,
        ],
    ];
    for (case, expected) in references.into_iter().enumerate() {
        let per_frame = case > 0;
        let padding = case == 2;
        let pt = if per_frame { 1 } else { 2 };
        let width = if per_frame { 8 } else { 10 };
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({"_class_name":"CosmosTransformer3DModel","in_channels":2,"out_channels":2,"patch_size":[pt,2,2],"num_attention_heads":2,"attention_head_dim":12,"num_layers":2,"mlp_ratio":2.0,"text_embed_dim":10,"adaln_lora_dim":8,"max_size":[4,6,8],"rope_scale":[2.,1.5,1.],"concat_padding_mask":padding,"extra_pos_embed_type":per_frame.then_some("learnable"),"use_crossattn_projection":per_frame,"crossattn_proj_in_channels":8,"encoder_hidden_states_channels":10});
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F32", "F16", "BF16"][case],
            distinct_weights,
            |t| weights(t, per_frame, padding),
        );
        let build = |fps| {
            Cosmos {
                video: VideoGeometry {
                    batch: 1,
                    extent: [2, 4, 6],
                    text_tokens: 3,
                },
                fps: Some(fps),
                per_frame,
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build(12)?;
        assert_eq!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Attention")
                .count(),
            4
        );
        // Only the optional spatial padding channel expands over time.
        assert_eq!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Expand")
                .count(),
            usize::from(padding)
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let time = if per_frame {
            Tensor::from_slice_f32(&[25., 50.], &[1, 1, 2, 1, 1])?
        } else {
            Tensor::from_slice_f32(&[25.], &[1])?
        };
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "hidden_states",
            Tensor::from_slice_f32(&values(96), &[1, 2, 2, 4, 6])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(3 * width), &[1, 3, width as i64])?,
        )
        .with_input(
            "attention_mask",
            Tensor::from_raw_bytes(vec![1, 0, 1], &[1, 3], nxrt_ir::DataType::Bool)?,
        )
        .with_input("timestep", time);
        if padding {
            req = req.with_input(
                "padding_mask",
                Tensor::from_slice_f32(&values(24), &[1, 1, 4, 6])?,
            );
        }
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[1, 2, 2, 4, 6]);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 5e-5, "{case} {i}: {a} vs {e}");
        }
        assert!(build(0).is_err());
        for (key, v) in [
            ("max_size", json!([1, 4, 6])),
            ("patch_size", json!([1, 3, 2])),
            ("rope_scale", json!([0, 1, 1])),
            ("adaln_lora_dim", json!(9)),
        ] {
            let mut bad = cfg.clone();
            bad[key] = v;
            write(&dir, "config.json", bad);
            assert!(build(12).is_err(), "{key}");
        }
    }
    Ok(())
}
