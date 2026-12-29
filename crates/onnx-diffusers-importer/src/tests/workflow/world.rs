use super::*;
#[test]
fn world_video_mixes_bidirectional_delta_and_softmax() -> Result<()> {
    check(
        3,
        &[0., 3.8, 5.],
        &[
            [
                0.149801, 0.1595363, 0.0759444, 0.0680296, 0.012291, 0.0206825, -0.0208563,
                0.1950157, 0.1138281, 0.1023306, 0.0689085, 0.055765, 0.8366506, 0.8242323,
                0.8582177, 0.8451426, 0.846812, 0.8314234, 0.8650342, 0.8366065, 0.8759307,
                0.875613, 0.8997109, 0.8915728,
            ],
            [
                0.1642986, 0.1733744, 0.0874175, 0.0810244, 0.017718, 0.0253378, -0.0165079,
                0.2030073, 0.1346183, 0.1229215, 0.0899525, 0.0771884, 0.8575661, 0.8464626,
                0.8826667, 0.869246, 0.8594379, 0.8443377, 0.8697978, 0.8527896, 0.8991884,
                0.8960147, 0.914952, 0.9024019,
            ],
        ],
    )
}
#[test]
fn world_video_single_frame_has_no_future_update() -> Result<()> {
    check(
        1,
        &[3.8],
        &[
            [
                0.2157275, 0.2149189, 0.17716, 0.1712866, 0.8506918, 0.8431485, 0.8783149,
                0.8666723,
            ],
            [
                0.2245708, 0.2235289, 0.1847534, 0.1790701, 0.8749102, 0.8665117, 0.8944423,
                0.8805466,
            ],
        ],
    )
}
fn check<const N: usize>(frames: usize, times: &[f32], expected: &[[f32; N]; 2]) -> Result<()> {
    let mut comparisons = References::default();
    let root = tempdir()?;
    let dir = root.path().join("transformer");
    let cfg = json!({"_class_name":"SanaWMTransformer3DModel","in_channels":2,"num_layers":2,"hidden_size":16,"num_attention_heads":4,"linear_head_dim":8,"softmax_every_n":2,"caption_channels":10,"mlp_ratio":2.0,"chunk_plucker_channels":4,"chunk_plucker_post_attn_blocks":1,"conv_kernel_size":3,"patch_size":[1,1,1],"ffn_type":"GLUMBConvTemp","t_kernel_size":3,"k_conv_only":true,"pos_embed_type":"wan_rope","qk_norm":true,"cross_norm":true,"y_norm":true,"cam_attn_compress":1,"use_chunk_plucker_post_attn":true,"mlp_acts":["silu","silu",null],"use_pe":true,"learn_sigma":false,"pred_sigma":false});
    write(&dir, "config.json", cfg.clone());
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        |name, n| {
            let mut v = distinct_weights(name, n);
            if name.contains("norm") {
                v.iter_mut().for_each(|x| *x += 1.);
            }
            if name.contains("t_embedder.linear_1") {
                v.iter_mut().for_each(|x| *x *= 0.25);
            }
            v
        },
        |t| {
            t("t_embedder.linear_1.weight", &[16, 256]);
            t("t_embedder.linear_1.bias", &[16]);
            t("t_embedder.linear_2.weight", &[16, 16]);
            t("t_embedder.linear_2.bias", &[16]);
            t("attention_y_norm.weight", &[16]);
            t("t_block.1.weight", &[96, 16]);
            t("t_block.1.bias", &[96]);
            t("x_embedder.proj.weight", &[16, 2, 1, 1, 1]);
            t("x_embedder.proj.bias", &[16]);
            t("y_embedder.y_proj.fc1.weight", &[16, 10]);
            t("y_embedder.y_proj.fc1.bias", &[16]);
            t("y_embedder.y_proj.fc2.weight", &[16, 16]);
            t("y_embedder.y_proj.fc2.bias", &[16]);
            t("plucker_embedder.proj.weight", &[16, 4, 1, 1, 1]);
            t("plucker_embedder.proj.bias", &[16]);
            t("raymap_embedder.proj.weight", &[16, 3, 1, 1, 1]);
            t("raymap_embedder.proj.bias", &[16]);
            t("blocks.0.plucker_proj.weight", &[16, 16]);
            t("blocks.0.plucker_proj.bias", &[16]);
            t("blocks.0.attn.conv_k.weight", &[16, 1, 3]);
            t("blocks.0.attn.conv_k_cam.weight", &[16, 1, 3]);
            t("final_layer.scale_shift_table", &[2, 16]);
            t("final_layer.linear.weight", &[2, 16]);
            t("final_layer.linear.bias", &[2]);
            for i in 0..2 {
                t(&format!("blocks.{i}.scale_shift_table"), &[6, 16]);
                t(&format!("blocks.{i}.attn.A_log"), &[2]);
                t(&format!("blocks.{i}.attn.dt_bias"), &[2]);
                t(&format!("blocks.{i}.attn.recall_gate"), &[1]);
                t(&format!("blocks.{i}.attn.qkv.weight"), &[48, 16]);
                t(&format!("blocks.{i}.attn.proj.weight"), &[16, 16]);
                t(&format!("blocks.{i}.attn.proj.bias"), &[16]);
                t(&format!("blocks.{i}.attn.q_norm.weight"), &[16]);
                t(&format!("blocks.{i}.attn.k_norm.weight"), &[16]);
                t(&format!("blocks.{i}.attn.beta_proj.weight"), &[2, 16]);
                t(&format!("blocks.{i}.attn.beta_proj.bias"), &[2]);
                t(&format!("blocks.{i}.attn.gate_proj.weight"), &[2, 16]);
                t(&format!("blocks.{i}.attn.gate_proj.bias"), &[2]);
                t(&format!("blocks.{i}.attn.output_gate.weight"), &[16, 16]);
                t(&format!("blocks.{i}.attn.output_gate.bias"), &[16]);
                t(&format!("blocks.{i}.attn.q_proj_cam.weight"), &[16, 16]);
                t(&format!("blocks.{i}.attn.q_proj_cam.bias"), &[16]);
                t(&format!("blocks.{i}.attn.k_proj_cam.weight"), &[16, 16]);
                t(&format!("blocks.{i}.attn.k_proj_cam.bias"), &[16]);
                t(&format!("blocks.{i}.attn.v_proj_cam.weight"), &[16, 16]);
                t(&format!("blocks.{i}.attn.v_proj_cam.bias"), &[16]);
                t(&format!("blocks.{i}.attn.out_proj_cam.weight"), &[16, 16]);
                t(&format!("blocks.{i}.attn.out_proj_cam.bias"), &[16]);
                t(&format!("blocks.{i}.attn.q_norm_cam.weight"), &[16]);
                t(&format!("blocks.{i}.attn.k_norm_cam.weight"), &[16]);
                t(&format!("blocks.{i}.cross_attn.q_linear.weight"), &[16, 16]);
                t(&format!("blocks.{i}.cross_attn.q_linear.bias"), &[16]);
                t(
                    &format!("blocks.{i}.cross_attn.kv_linear.weight"),
                    &[32, 16],
                );
                t(&format!("blocks.{i}.cross_attn.kv_linear.bias"), &[32]);
                t(&format!("blocks.{i}.cross_attn.proj.weight"), &[16, 16]);
                t(&format!("blocks.{i}.cross_attn.proj.bias"), &[16]);
                t(&format!("blocks.{i}.cross_attn.q_norm.weight"), &[16]);
                t(&format!("blocks.{i}.cross_attn.k_norm.weight"), &[16]);
                t(
                    &format!("blocks.{i}.mlp.inverted_conv.conv.weight"),
                    &[64, 16, 1, 1],
                );
                t(&format!("blocks.{i}.mlp.inverted_conv.conv.bias"), &[64]);
                t(
                    &format!("blocks.{i}.mlp.depth_conv.conv.weight"),
                    &[64, 1, 3, 3],
                );
                t(&format!("blocks.{i}.mlp.depth_conv.conv.bias"), &[64]);
                t(
                    &format!("blocks.{i}.mlp.point_conv.conv.weight"),
                    &[16, 32, 1, 1],
                );
                t(&format!("blocks.{i}.mlp.t_conv.weight"), &[16, 16, 3, 1]);
            }
        },
    );
    let build = || {
        SanaWorld {
            batch: 1,
            extent: [frames, 2, 2],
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
    let model = build()?;
    for key in ["gate_proj.weight", "gate_proj.bias", "dt_bias", "A_log"] {
        let name = format!("blocks.0.attn.{key}");
        assert_eq!(
            model
                .graph
                .initializers()
                .keys()
                .any(|&v| model.graph.value(v).name.as_deref() == Some(name.as_str())),
            frames > 1,
            "{name}"
        );
    }
    if frames > 1 {
        let name = |id| model.graph.value(id).name.as_deref();
        assert!(model.graph.nodes().values().any(|n| {
            n.op_type == "Gemm"
                && matches!(n.inputs(), [Some(_), Some(w), Some(b)]
                    if name(*w) == Some("blocks.0.attn.gate_proj.weight")
                        && name(*b) == Some("blocks.0.attn.gate_proj.bias"))
        }));
    }
    assert_eq!(
        model
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
            .count(),
        3
    );
    let mut engine = package(root.path(), model.into_transformer()?)?;
    // Diffusers 0fe91f03 FP32 eval, varying only the post-attention Plücker input.
    let f = frames as i64;
    for (offset, reference) in [0., 0.5].into_iter().zip(expected) {
        let camera = values(16 * frames)
            .into_iter()
            .map(|x| x + offset)
            .collect::<Vec<_>>();
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(8 * frames), &[1, 2, f, 2, 2])?,
        )
        .with_input(
            "chunk_plucker",
            Tensor::from_slice_f32(&camera, &[1, 4, f, 2, 2])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(times, &[1, f])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 1., 0.], &[1, 3])?,
        );
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), reference.len());
        comparisons.compare(&y, reference, 5e-5, format_args!("prediction"));
    }
    for (key, v) in [
        ("conv_kernel_size", json!(2)),
        ("chunk_plucker_channels", json!(3)),
        ("linear_head_dim", json!(0)),
        ("softmax_every_n", json!(1)),
        ("k_conv_only", json!(false)),
        ("patch_size", json!([0, 1, 1])),
    ] {
        let mut changed = cfg.clone();
        changed[key] = v;
        write(&dir, "config.json", changed);
        assert!(build().is_err(), "{key}");
    }
    comparisons.finish()
}
