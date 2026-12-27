use super::*;

fn snapshot(caption: bool) -> TempDir {
    let root = tempdir().unwrap();
    let p = root.path();
    let mut cfg = json!({"num_attention_heads":2,"attention_head_dim":8,"in_channels":2,"out_channels":4,"num_layers":2,"attention_bias":true,"sample_size":4,"patch_size":2,"activation_fn":"gelu-approximate","num_embeds_ada_norm":10,"upcast_attention":false,"norm_elementwise_affine":false,"dropout":0.0,"norm_num_groups":32});
    if caption {
        cfg["_class_name"] = json!("PixArtTransformer2DModel");
        cfg["cross_attention_dim"] = json!(16);
        cfg["caption_channels"] = json!(12);
        cfg["norm_type"] = json!("ada_norm_single");
        cfg["norm_eps"] = json!(1e-6);
        cfg["interpolation_scale"] = json!(2);
        cfg["use_additional_conditions"] = json!(false);
        cfg["attention_type"] = json!("default");
    } else {
        cfg["_class_name"] = json!("DiTTransformer2DModel");
        cfg["norm_type"] = json!("ada_norm_zero");
        cfg["norm_eps"] = json!(1e-5);
    }
    write(p, "transformer/config.json", cfg);
    named_weights(
        &p.join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        |name, n| {
            let mut values = flow::weights(n);
            if name.starts_with("transformer_blocks.1.") {
                for v in &mut values {
                    *v *= -0.75;
                }
            }
            values
        },
        |tensor| {
            let mut pair = |name: &str, dims: &[usize]| {
                tensor(&format!("{name}.weight"), dims);
                tensor(&format!("{name}.bias"), &dims[..1]);
            };
            pair("pos_embed.proj", &[16, 2, 2, 2]);
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                for j in 1..=if caption { 2 } else { 1 } {
                    for key in ["to_q", "to_k", "to_v", "to_out.0"] {
                        pair(&format!("{n}.attn{j}.{key}"), &[16, 16]);
                    }
                }
                pair(&format!("{n}.ff.net.0.proj"), &[64, 16]);
                pair(&format!("{n}.ff.net.2"), &[16, 64]);
            }
            for n in if caption {
                vec!["adaln_single"]
            } else {
                vec!["transformer_blocks.0.norm1", "transformer_blocks.1.norm1"]
            } {
                pair(&format!("{n}.emb.timestep_embedder.linear_1"), &[16, 256]);
                pair(&format!("{n}.emb.timestep_embedder.linear_2"), &[16, 16]);
                pair(&format!("{n}.linear"), &[96, 16]);
            }
            if caption {
                pair("caption_projection.linear_1", &[16, 12]);
                pair("caption_projection.linear_2", &[16, 16]);
                pair("proj_out", &[16, 16]);
                tensor("scale_shift_table", &[2, 16]);
                for i in 0..2 {
                    tensor(
                        &format!("transformer_blocks.{i}.scale_shift_table"),
                        &[6, 16],
                    );
                }
            } else {
                pair("proj_out_1", &[32, 16]);
                pair("proj_out_2", &[16, 16]);
                for i in 0..2 {
                    tensor(
                        &format!(
                            "transformer_blocks.{i}.norm1.emb.class_embedder.embedding_table.weight"
                        ),
                        &[11, 16],
                    );
                }
            }
        },
    );
    root
}

// Diffusers 0fe91f0, two blocks, 2x2 patches. Fill each parameter and each
// non-scalar input independently with flow::weights in source order. Multiply all second-block parameters by -0.75.
#[test]
fn native_patch_transformers_match_diffusers() -> Result<()> {
    let golden: [[f32; 64]; 2] = [
        [
            0.6427646, -0.8401552, 0.5072048, -0.9946828, -0.5371724, 0.7994052, -0.5170452,
            0.6704664, 0.6471015, -0.5819126, 0.5147062, -0.7286527, -0.7132823, 0.8023385,
            -0.7110041, 0.6759022, -0.5346756, 0.2822745, -0.2145595, 0.153563, 0.2026, 0.4954127,
            0.2079008, 0.8349637, -0.6526759, 0.2860308, -0.3412756, 0.1468487, 0.0284735,
            0.4308596, 0.023918, 0.7936921, -0.3985566, 0.7210849, -0.3857117, 0.5888356,
            -0.530798, -0.6429743, -0.6417462, -0.3623346, -0.5833532, 0.72472, -0.5905149,
            0.5953042, -0.2362017, -0.8028716, -0.35057, -0.5409157, -0.1170978, 0.0094568,
            -0.1560946, 0.3586812, 0.003511, 0.0353278, -0.1536436, 0.0377965, 0.1492903,
            -0.0948701, 0.1444965, 0.2815227, 0.0083, -0.135861, -0.1483549, -0.1338558,
        ],
        [
            0.556479, -0.8120889, 0.4832791, -0.8895856, -0.5904808, 0.7299367, -0.5594656,
            0.6576468, 0.5817552, -0.7428126, 0.508401, -0.8135056, -0.6782618, 0.747308,
            -0.6447365, 0.6760198, -0.5573168, 0.3474387, -0.4126655, 0.279555, 0.1872048,
            0.4520311, 0.2028482, 0.6067809, -0.6037643, 0.3607569, -0.4697519, 0.2906643,
            0.1176305, 0.4306236, 0.1342212, 0.5864345, -0.3552297, 0.6432079, -0.3306911,
            0.570463, -0.5498068, -0.6690899, -0.5942696, -0.5475765, -0.4497452, 0.6645316,
            -0.4286619, 0.5922104, -0.4463871, -0.7406747, -0.5027037, -0.6326806, -0.1381192,
            -0.0193685, -0.1437441, 0.1335732, 0.1941426, 0.1107033, 0.1105655, 0.1275125,
            -0.0323878, -0.0596041, -0.0272589, 0.1001405, 0.2091825, 0.0350303, 0.1359973,
            0.0628336,
        ],
    ];
    for (kind, expected) in [
        PatchImageModel::DiT,
        PatchImageModel::PixArt { text_tokens: 3 },
    ]
    .into_iter()
    .zip(golden)
    {
        let caption = matches!(kind, PatchImageModel::PixArt { .. });
        let root = snapshot(caption);
        let dir = root.path().join("transformer");
        let build = |batch| {
            kind.import(
                &dir,
                batch,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build(usize::MAX).is_err());
        let mut engine = package(root.path(), build(1)?.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&flow::weights(32), &[1, 2, 4, 4])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[731.], &[1])?);
        let req = if caption {
            req.with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&flow::weights(36), &[1, 3, 12])?,
            )
        } else {
            req.with_input("class_labels", Tensor::from_slice_i64(&[7], &[1])?)
        };
        let actual = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 2e-5, "caption={caption} {i}: {a} vs {b}");
        }
        let mut cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
        if caption {
            cfg["use_additional_conditions"] = json!(true);
        } else {
            cfg["patch_size"] = json!(3);
        }
        write(&dir, "config.json", cfg);
        assert!(build(1).is_err());
    }
    Ok(())
}
