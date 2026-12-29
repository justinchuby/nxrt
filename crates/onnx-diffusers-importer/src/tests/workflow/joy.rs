use super::{
    refiners::{TensorWriter, linear},
    *,
};

fn weights(t: &mut TensorWriter<'_>) {
    t("img_in.weight", &[16, 2, 1, 2, 2]);
    t("img_in.bias", &[16]);
    for (name, input) in [("time", 256), ("text", 10)] {
        let n = format!("condition_embedder.{name}_embedder");
        linear(t, &format!("{n}.linear_1"), input, 16);
        linear(t, &format!("{n}.linear_2"), 16, 16);
    }
    linear(t, "condition_embedder.time_proj", 16, 96);
    for i in 0..2 {
        for name in ["img", "txt"] {
            let n = format!("double_blocks.{i}");
            t(&format!("{n}.{name}_mod.modulate_table"), &[1, 6, 16]);
            linear(t, &format!("{n}.{name}_mlp.net.0.proj"), 16, 24);
            linear(t, &format!("{n}.{name}_mlp.net.2"), 24, 16);
            let a = format!("{n}.attn.{name}_attn");
            linear(t, &format!("{a}_qkv"), 16, 48);
            for k in ["q", "k"] {
                t(&format!("{a}_{k}_norm.weight"), &[8]);
            }
            linear(t, &format!("{a}_proj"), 16, 16);
        }
    }
    linear(t, "proj_out", 16, 4);
}

fn profile(case: usize) -> JoyImage {
    match case {
        0 => JoyImage::Edit {
            batch: 1,
            items: None,
            extent: [1, 4, 4],
            text_tokens: 3,
        },
        1 => JoyImage::Edit {
            batch: 1,
            items: Some(3),
            extent: [1, 2, 4],
            text_tokens: 3,
        },
        _ => JoyImage::Plus {
            capacity: 6,
            grids: vec![vec![[1, 2, 2], [1, 1, 2]], vec![[1, 1, 3], [1, 2, 1]]]
                .into_iter()
                .take(if case == 2 { 2 } else { 1 })
                .collect(),
            text_tokens: 3,
            masked: case == 2,
        },
    }
}
#[test]
fn joy_dense_target_order_and_batched_reference_grids_match_diffusers() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0fe91f03 FP32 eval, two layers, identical weights for both variants.
    for (case, reference) in [
        [
            -0.5658414, -0.1147811, -0.5911885, -0.1023746, 1.4454386, -0.3687101, 1.4823316,
            -0.2171363, -0.6047903, 0.0352538, -0.5958617, 0.0122916, 1.1424286, -0.2170444,
            1.0425873, -0.1811452,
        ]
        .as_slice(),
        [
            -0.5183522, -0.6722636, -0.5359195, -0.5630742, 1.4428337, -0.0998674, 1.3696313,
            -0.1544556, -0.5000921, -0.3629906, -0.4758455, -0.7094939, 1.4684594, -0.1425047,
            1.5622737, -0.0288931, -0.7522379, 0.0919025, -0.497129, -0.4261693, 1.1684322,
            0.1018957, 1.4596303, -0.1673793,
        ]
        .as_slice(),
        [
            -0.4822633, -0.2513127, 1.2002254, -0.2115754, -0.5286113, -0.1432104, 1.0484483,
            -0.2650623, -0.6813809, 0.3310028, 0.932878, -0.1338721, -0.5427398, -0.165357,
            1.2286309, -0.2707466, -0.660923, 0.2910563, 0.9254926, -0.2041681, -0.5250815,
            -0.214355, 1.3280911, -0.2049485, -0.7072433, -0.3442644, 1.047_337, 0.0269874,
            -0.6235203, -0.6747633, 1.4024963, 0.2432746, -0.7593739, -0.3697772, 1.3107502,
            0.1052071, -0.8265546, 0.1892804, 0.9058762, 0.331545, -0.773707, -0.3930303,
            1.4303033, 0.1532492, -0.6968091, -0.3075691, 0.9229482, -0.1428615,
        ]
        .as_slice(),
        [
            -0.4880492, -0.3334246, 1.2559221, -0.1974125, -0.5408974, -0.2255836, 1.1313567,
            -0.2524804, -0.6909701, 0.2780159, 0.9814942, -0.1298088, -0.552902, -0.2546501,
            1.3080385, -0.2611338, -0.6798919, 0.2312141, 1.009779, -0.1889179, -0.5302355,
            -0.307853, 1.3961066, -0.189734,
        ]
        .as_slice(),
    ]
    .into_iter()
    .enumerate()
    {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({"_class_name":if case<2{"JoyImageEditTransformer3DModel"}else{"JoyImageEditPlusTransformer3DModel"},"in_channels":2,"out_channels":1,"hidden_size":16,"num_attention_heads":2,"text_dim":10,"mlp_width_ratio":1.5,"num_layers":2,"patch_size":[1,2,2],"rope_dim_list":[2,2,4],"theta":256,"rope_type":if case==1{"mrope"}else{"rope"}});
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            if case == 3 { "BF16" } else { "F32" },
            |name, n| {
                let mut v = distinct_weights(name, n);
                if name.contains("_norm.") {
                    for x in &mut v {
                        *x += 1.;
                    }
                }
                v
            },
            weights,
        );
        let build = |model: JoyImage| {
            model.import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build(profile(case))?;
        crate::tests::quality::assert_clean(&graph.graph);
        assert_eq!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Attention")
                .count(),
            2
        );
        let bound = |name: &str| {
            graph
                .graph
                .initializers()
                .keys()
                .any(|&id| graph.graph.value(id).name.as_deref() == Some(name))
        };
        assert!(bound("double_blocks.0.txt_mlp.net.2.weight"));
        assert!(bound("double_blocks.1.attn.txt_attn_qkv.weight"));
        assert!(!bound("double_blocks.1.txt_mlp.net.2.weight"));
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let shape = match case {
            0 => vec![1, 2, 1, 4, 4],
            1 => vec![1, 3, 2, 1, 2, 4],
            2 => vec![2, 6, 2, 1, 2, 2],
            _ => vec![1, 6, 2, 1, 2, 2],
        };
        let b = shape[0];
        let mut output_shape = shape.clone();
        output_shape[shape.len() - 4] = 1;
        for change in 0..if case == 2 { 3 } else { 1 } {
            let mut x = values(2 * reference.len());
            let mut text = values(30 * b as usize);
            if change == 1 {
                x[88..].fill(4.);
            }
            if change == 2 {
                text[10..20].fill(-3.);
                text[50..60].fill(3.);
            }
            let mut req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input("sample", Tensor::from_slice_f32(&x, &shape)?)
            .with_input(
                "timestep",
                Tensor::from_slice_f32(&[3.51, 7.25][..b as usize], &[b])?,
            )
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&text, &[b, 3, 10])?,
            );
            if case == 2 {
                req = req.with_input(
                    "encoder_hidden_states_mask",
                    Tensor::from_raw_bytes(
                        vec![1, 0, 1, 1, 1, 0],
                        &[2, 3],
                        nxrt_ir::DataType::Bool,
                    )?,
                );
            }
            let result = engine.run_pipeline_outputs(req)?;
            let y = result.aggregate("noise_pred").unwrap();
            assert_eq!(y.shape(), output_shape);
            let y = y.to_vec_f32()?;
            assert_eq!(y.len(), reference.len());
            let end = if change == 1 { 44 } else { y.len() };
            comparisons.compare(
                &y[..end],
                &reference[..end],
                4e-5,
                format_args!("case {case}, change {change},"),
            );
        }
        drop(engine);
        if case == 0 {
            // The inactive terminal MLP is still part of the source contract.
            for extra in [false, true] {
                named_weights(
                    &dir.join("diffusion_pytorch_model.safetensors"),
                    "F32",
                    distinct_weights,
                    |t| {
                        weights(&mut |name, dims| {
                            if !extra && name == "double_blocks.1.txt_mlp.net.2.weight" {
                                t(name, &[16, 23]);
                            } else {
                                t(name, dims);
                            }
                        });
                        if extra {
                            t("double_blocks.1.txt_mlp.extra.weight", &[1]);
                        }
                    },
                );
                let err = build(profile(case))
                    .err()
                    .expect("reject incompatible source");
                let name = if extra {
                    "txt_mlp.extra.weight"
                } else {
                    "txt_mlp.net.2.weight"
                };
                assert!(format!("{err:#}").contains(name), "{err:#}");
            }
            // Restore valid weights before the independent configuration cases.
            named_weights(
                &dir.join("diffusion_pytorch_model.safetensors"),
                "F32",
                distinct_weights,
                weights,
            );
        }
        let mut bad = profile(case);
        match &mut bad {
            JoyImage::Edit { extent, .. } => extent[2] = 3,
            JoyImage::Plus { grids, .. } => grids[0][0] = [1, 2, 3],
        }
        assert!(build(bad).is_err());
        for (key, value) in [
            ("rope_dim_list", json!([1, 3, 4])),
            ("theta", json!(1)),
            ("num_attention_heads", json!(0)),
        ] {
            let mut bad = cfg.clone();
            bad[key] = value;
            write(&dir, "config.json", bad);
            assert!(build(profile(case)).is_err(), "{key}");
        }
    }
    comparisons.finish()
}
