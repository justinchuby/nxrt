//! Diffusers 0fe91f03 StableCascadeUNet.eval(), distinct_weights for every key.
use super::*;
fn weights(t: &mut TensorWriter<'_>, dec: bool) {
    pair(t, "clip_txt_pooled_mapper", &[16, 4]);
    pair(t, "embedding.1", &[4, if dec { 8 } else { 2 }, 1, 1]);
    pair(t, "clf.1", &[if dec { 8 } else { 2 }, 4, 1, 1]);
    if dec {
        for k in ["effnet_mapper", "pixels_mapper"] {
            pair(t, &format!("{k}.0"), &[16, 3, 1, 1]);
            pair(t, &format!("{k}.2"), &[4, 16, 1, 1]);
        }
        pair(t, "down_downscalers.1.1", &[8, 4, 2, 2]);
        t("up_upscalers.0.1.weight", &[8, 4, 2, 2]);
        t("up_upscalers.0.1.bias", &[4]);
    } else {
        pair(t, "clip_txt_mapper", &[8, 6]);
        pair(t, "clip_img_mapper", &[16, 5]);
        pair(t, "down_downscalers.1.1.blocks.0", &[8, 4, 1, 1]);
        pair(t, "up_upscalers.0.1.blocks.1", &[4, 8, 1, 1]);
    }
    for (path, c) in [("down", 8), ("up", 4)] {
        pair(t, &format!("{path}_repeat_mappers.1.0"), &[c, c, 1, 1]);
    }
    for (n, c) in [
        ("down_blocks.0", 4),
        ("down_blocks.1", 8),
        ("up_blocks.0", 8),
        ("up_blocks.1", 4),
    ] {
        for j in 0..if n == "up_blocks.1" { 2 } else { 1 } {
            let r = format!("{n}.{}", 3 * j);
            let time = format!("{n}.{}", 3 * j + 1);
            let a = format!("{n}.{}", 3 * j + 2);
            pair(t, &format!("{r}.depthwise"), &[c, 1, 3, 3]);
            pair(
                t,
                &format!("{r}.channelwise.0"),
                &[4 * c, if r == "up_blocks.1.0" { 2 * c } else { c }],
            );
            for k in ["gamma", "beta"] {
                t(&format!("{r}.channelwise.2.{k}"), &[1, 1, 1, 4 * c]);
            }
            pair(t, &format!("{r}.channelwise.4"), &[c, 4 * c]);
            for k in ["", "_sca", "_crp"]
                .into_iter()
                .take(if dec { 2 } else { 3 })
            {
                pair(t, &format!("{time}.mapper{k}"), &[2 * c, 8]);
            }
            for k in ["q", "k", "v", "out.0"] {
                pair(t, &format!("{a}.attention.to_{k}"), &[c, c]);
            }
            pair(t, &format!("{a}.kv_mapper.1"), &[c, 8]);
        }
    }
}
#[test]
fn prior_and_decoder_with_shared_repeats() -> Result<()> {
    let mut comparisons = References::default();
    let references: [[f32; 32]; 3] = [
        [
            -0.180984, -0.180058, -0.179873, -0.175361, -0.177087, -0.175566, -0.175755, -0.172963,
            -0.177398, -0.175846, -0.176269, -0.172948, -0.172522, -0.172488, -0.172437, -0.17222,
            -0.42276, -0.42892, -0.429673, -0.448956, -0.442808, -0.453436, -0.452556, -0.463094,
            -0.441303, -0.452295, -0.450483, -0.463258, -0.465353, -0.465562, -0.465599, -0.464839,
        ],
        [
            -0.22519, -0.280681, -0.223872, -0.317838, -0.16269, -0.13144, -0.161372, -0.130122,
            -0.218477, -0.394561, -0.219042, -0.384656, -0.155977, -0.124727, -0.156542, -0.125292,
            -0.10019, -0.06894, -0.098872, -0.067622, 0.370229, -0.25644, 0.389939, -0.255122,
            -0.093477, -0.062227, -0.094042, -0.062792, 0.39515, -0.249727, 0.394238, -0.250292,
        ],
        [
            -0.181031, -0.180146, -0.179882, -0.17506, -0.176654, -0.175414, -0.175924, -0.172988,
            -0.177843, -0.176346, -0.176628, -0.172966, -0.172604, -0.172541, -0.172478, -0.172257,
            -0.422634, -0.428479, -0.429438, -0.45056, -0.445114, -0.454553, -0.452306, -0.463284,
            -0.439181, -0.449931, -0.448643, -0.462977, -0.464792, -0.465205, -0.465372, -0.464672,
        ],
    ];
    for (case, expected) in references.into_iter().enumerate() {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let dec = case == 1;
        let mut config = json!({
          "_class_name": "StableCascadeUNet",
          "_diffusers_version": "0.44.0.dev0",
          "block_out_channels": [
            4,
            8
          ],
          "block_types_per_layer": [
            [
              "SDCascadeResBlock",
              "SDCascadeTimestepBlock",
              "SDCascadeAttnBlock"
            ],
            [
              "SDCascadeResBlock",
              "SDCascadeTimestepBlock",
              "SDCascadeAttnBlock"
            ]
          ],
          "clip_image_in_channels": 5,
          "clip_seq": 2,
          "clip_text_in_channels": 6,
          "clip_text_pooled_in_channels": 4,
          "conditioning_dim": 8,
          "down_blocks_repeat_mappers": [
            1,
            2
          ],
          "down_num_layers_per_block": [
            1,
            1
          ],
          "dropout": [
            0.1,
            0.1
          ],
          "effnet_in_channels": null,
          "in_channels": 2,
          "kernel_size": 3,
          "num_attention_heads": [
            2,
            2
          ],
          "out_channels": 2,
          "patch_size": 1,
          "pixel_mapper_in_channels": null,
          "self_attn": [
            false,
            true
          ],
          "switch_level": [
            true
          ],
          "timestep_conditioning_type": [
            "sca",
            "crp"
          ],
          "timestep_ratio_embedding_dim": 8,
          "up_blocks_repeat_mappers": [
            1,
            2
          ],
          "up_num_layers_per_block": [
            1,
            2
          ]
        });
        if dec {
            config["clip_image_in_channels"] = json!(null);
            config["clip_text_in_channels"] = json!(null);
            config["effnet_in_channels"] = json!(3);
            config["patch_size"] = json!(2);
            config["pixel_mapper_in_channels"] = json!(3);
            config["switch_level"] = json!(null);
            config["timestep_conditioning_type"] = json!(["sca"]);
        } else {
            config["switch_level"] = json!([case == 0]);
        }
        write(&dir, "config.json", config.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            if dec { "BF16" } else { "F16" },
            distinct_weights,
            |t| weights(t, dec),
        );
        let build = |width| {
            StableCascade {
                batch: 1,
                height: 4,
                width,
                text_tokens: (!dec).then_some(3),
                image_tokens: (!dec).then_some(1),
                effnet: dec.then_some([3, 2]),
                pixels: dec.then_some([2, 3]),
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build(4)?;
        crate::tests::quality::assert_clean(&graph.graph);
        // Eight spatial passes, five condition projections. Two cross-attention
        // repeats reuse K and V, while joint attention refreshes both.
        let count = |op: &str| {
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == op)
                .count()
        };
        assert_eq!(count("Attention"), 8);
        assert_eq!(
            count("Gemm"),
            8 * 6 - 4 + if dec { 5 * 3 + 1 } else { 5 * 4 + 3 }
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(32), &[1, 2, 4, 4])?,
        )
        .with_input("timestep_ratio", Tensor::from_slice_f32(&[0.325], &[1])?)
        .with_input(
            "clip_text_pooled",
            Tensor::from_slice_f32(&values(4), &[1, 1, 4])?,
        )
        .with_input("sca", Tensor::from_slice_f32(&[0.25], &[1])?);
        let req = if dec {
            req.with_input(
                "effnet",
                Tensor::from_slice_f32(&values(18), &[1, 3, 3, 2])?,
            )
            .with_input(
                "pixels",
                Tensor::from_slice_f32(&values(18), &[1, 3, 2, 3])?,
            )
        } else {
            req.with_input(
                "clip_text",
                Tensor::from_slice_f32(&values(18), &[1, 3, 6])?,
            )
            .with_input("clip_img", Tensor::from_slice_f32(&values(5), &[1, 1, 5])?)
            .with_input("crp", Tensor::from_slice_f32(&[0.15], &[1])?)
        };
        let output = engine.run_pipeline_outputs(req)?;
        let y = output.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[1, 2, 4, 4]);
        comparisons.compare(&y.to_vec_f32()?, &expected, 5e-5, format_args!("{case}"));
        assert!(build(if case == 2 { 0 } else { 3 }).is_err());
        for (k, v) in [
            ("num_attention_heads", json!([3, 2])),
            ("up_blocks_repeat_mappers", json!([1, 0])),
            ("switch_level", json!([])),
            ("clip_seq", json!(3)),
        ] {
            let mut bad = config.clone();
            bad[k] = v;
            write(&dir, "config.json", bad);
            assert!(build(4).is_err(), "{k}");
        }
    }
    comparisons.finish()
}
