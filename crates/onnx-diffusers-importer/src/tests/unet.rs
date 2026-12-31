//! Diffusers 0.35.2 UNet2DConditionModel, CPU, every parameter and input
//! filled by data(numel), except timestep and SDXL micro-conditioning.
use super::*;
use nxrt_mobius::builder::Limits as GraphLimits;
use nxrt_session::{InferenceSession, Tensor};
use std::sync::Arc;
pub(super) fn data(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 19) as f32 - 9.) / 32.).collect()
}

pub(super) fn checkpoint(xl: bool, dtype: &str) -> TempDir {
    checkpoint_channels(xl, dtype, 4)
}
pub(super) fn checkpoint_channels(xl: bool, dtype: &str, input: usize) -> TempDir {
    let (root, _) = fixture(if xl {
        Pipeline::StableDiffusionXLPipeline
    } else {
        Pipeline::StableDiffusionPipeline
    });
    let cross = if xl { 24 } else { 8 };
    let mut c = json!({"_class_name":"UNet2DConditionModel","in_channels":input,"out_channels":4,"norm_num_groups":1,"norm_eps":1e-5,"attention_head_dim":[2,2],"layers_per_block":1,"cross_attention_dim":cross,"block_out_channels":[4,8],"down_block_types":["CrossAttnDownBlock2D","DownBlock2D"],"up_block_types":["UpBlock2D","CrossAttnUpBlock2D"]});
    // Diffusers save_pretrained writes the default explicitly.
    c["dropout"] = json!(0.0);
    if xl {
        write(
            root.path(),
            "text_encoder_2/config.json",
            json!({"architectures":["CLIPTextModelWithProjection"],"hidden_size":16,"projection_dim":16}),
        );
        c["use_linear_projection"] = json!(true);
        c["addition_embed_type"] = json!("text_time");
        c["addition_time_embed_dim"] = json!(4);
        c["projection_class_embeddings_input_dim"] = json!(40);
        c["transformer_layers_per_block"] = json!([1, 2]);
    }
    write(root.path(), "unet/config.json", c);
    component_weights(
        &root.path().join("unet/diffusion_pytorch_model.safetensors"),
        dtype,
        data,
        |pair| {
            let mut add = |name: &str, dims: &[usize]| {
                let bias =
                    !(name.ends_with("to_q") || name.ends_with("to_k") || name.ends_with("to_v"));
                pair(name, dims, bias)
            };
            add("conv_in", &[4, input, 3, 3]);
            for name in ["conv_out", "down_blocks.0.downsamplers.0.conv"] {
                add(name, &[4, 4, 3, 3]);
            }
            residuals(&mut add);
            if xl {
                add("add_embedding.linear_1", &[16, 40]);
                add("add_embedding.linear_2", &[16, 16]);
            }
            for (n, d) in [
                ("down_blocks.0.attentions.0", 4),
                ("mid_block.attentions.0", 8),
                ("up_blocks.1.attentions.0", 4),
                ("up_blocks.1.attentions.1", 4),
            ] {
                add(&format!("{n}.norm"), &[d]);
                for p in ["proj_in", "proj_out"] {
                    add(&format!("{n}.{p}"), &[d, d, 1, 1][..if xl { 2 } else { 4 }]);
                }
                for j in 0..if xl && d == 8 { 2 } else { 1 } {
                    let name = format!("{n}.transformer_blocks.{j}");
                    for k in 1..=3 {
                        add(&format!("{name}.norm{k}"), &[d]);
                    }
                    for (a, w) in [(1, d), (2, cross)] {
                        let path = format!("{name}.attn{a}");
                        for (key, width) in [("to_q", d), ("to_k", w), ("to_v", w), ("to_out.0", d)]
                        {
                            add(&format!("{path}.{key}"), &[d, width]);
                        }
                    }
                    add(&format!("{name}.ff.net.0.proj"), &[8 * d, d]);
                    add(&format!("{name}.ff.net.2"), &[d, 4 * d]);
                }
            }
        },
    );
    root
}

fn import(i: &Inventory) -> Result<UnetGraph> {
    i.import_unet(
        None,
        WeightLimits::default(),
        GraphLimits {
            max_nodes: 2048,
            max_inline_bytes: 65536,
        },
        Arc::new(Admission),
    )
}

#[test]
fn conditional_unets_match_diffusers() {
    let references: [[f32; 60]; 2] = [
        [
            -0.219406, -0.155692, -0.159463, -0.15877, -0.173748, -0.058472, 0.054612, 0.059641,
            0.06755, -0.024955, -0.056971, 0.047738, 0.051719, 0.058962, -0.047852, -0.087293,
            0.028392, 0.0266, 0.024999, -0.041949, -0.119546, -0.058175, -0.043421, -0.027708,
            -0.15149, -0.170132, -0.163733, -0.165055, -0.156996, -0.257724, -0.00955, -0.025562,
            -0.020552, -0.014584, -0.124889, -0.123771, -0.179293, -0.171266, -0.161567, -0.222789,
            -0.229209, -0.356905, -0.359988, -0.362253, -0.375441, -0.19313, -0.201441, -0.194019,
            -0.187413, -0.180033, -0.281213, -0.312724, -0.299713, -0.291615, -0.236473, -0.428156,
            -0.516338, -0.523616, -0.530675, -0.394931,
        ],
        [
            -0.21447, -0.147486, -0.150516, -0.150468, -0.168431, -0.056136, 0.053916, 0.059638,
            0.067673, -0.026046, -0.058655, 0.044343, 0.050279, 0.057955, -0.048451, -0.082867,
            0.035373, 0.034013, 0.032242, -0.036977, -0.124264, -0.066116, -0.05202, -0.035283,
            -0.155804, -0.169665, -0.163362, -0.16449, -0.156895, -0.258187, -0.009512, -0.026971,
            -0.021697, -0.016404, -0.127987, -0.128785, -0.18473, -0.176205, -0.166233, -0.22551,
            -0.230144, -0.357611, -0.361567, -0.364076, -0.377253, -0.197229, -0.208155, -0.199169,
            -0.192175, -0.183082, -0.283095, -0.316719, -0.303922, -0.296556, -0.23958, -0.429124,
            -0.518104, -0.526205, -0.533538, -0.397113,
        ],
    ];
    for (xl, expected) in [false, true].into_iter().zip(references) {
        let root = checkpoint(xl, "F32");
        let i = inspect_diffusers(root.path(), Limits::default()).unwrap();
        let model = import(&i).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                super::quality::checked(model.graph),
                model.weights.keyed_files(),
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let x = Tensor::from_f32(&[1, 4, 3, 5], &data(60)).unwrap();
        let t = Tensor::from_f32(&[1], &[23.]).unwrap();
        let d = if xl { 24 } else { 8 };
        let text = Tensor::from_f32(&[1, 3, d], &data(3 * d)).unwrap();
        let pooled = Tensor::from_f32(&[1, 16], &data(16)).unwrap();
        let ids = Tensor::from_f32(&[1, 6], &[3., 5., 0., 0., 3., 5.]).unwrap();
        let mut inputs = vec![
            ("sample", &x),
            ("timestep", &t),
            ("encoder_hidden_states", &text),
        ];
        if xl {
            inputs.extend([("text_embeds", &pooled), ("time_ids", &ids)]);
        }
        let y = session.run(&inputs).unwrap();
        assert_eq!(y[0].shape, [1, 4, 3, 5]);
        for (j, (a, b)) in y[0].to_vec_f32().into_iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 2e-5, "xl={xl} element {j}: {a} vs {b}");
        }
    }
}

#[test]
fn original_half_storage_and_opset_are_preserved() {
    use nxrt_ir::{DataType, WeightRef};
    for (tag, expected) in [("F16", DataType::Float16), ("BF16", DataType::BFloat16)] {
        let root = checkpoint(true, tag);
        let i = inspect_diffusers(root.path(), Limits::default()).unwrap();
        let model = import(&i).unwrap();
        assert_eq!(model.graph.opset_import(""), Some(29));
        let mut count = 0;
        for value in model.graph.initializers().values() {
            if let WeightRef::Unresolved { dtype, .. } = value {
                assert_eq!(*dtype, expected);
                count += 1;
            }
        }
        assert!(count > 200);
    }
}

#[test]
fn incompatible_conditioning_and_unknown_features_fail_closed() {
    let root = checkpoint(true, "F32");
    for (key, value) in [
        ("addition_time_embed_dim", json!(8)),
        ("attention_head_dim", json!([3, 2])),
        ("new_feature", json!(true)),
        ("dropout", json!(0.1)),
        ("use_linear_projection", json!(false)),
        ("transformer_layers_per_block", json!([1, 1])),
    ] {
        let mut i = inspect_diffusers(root.path(), Limits::default()).unwrap();
        i.components.get_mut(&Role::Denoiser).unwrap().config[key] = value;
        assert!(import(&i).is_err(), "accepted {key}");
    }
}

#[test]
fn frame_attention_uses_separate_guidance_anchors() -> Result<()> {
    // Diffusers 0.35.2 with attn1.to_k and to_v outputs indexed by [0,0,2,2].
    // Independent text rows stay untouched. Compare every pixel of both sequences.
    let tmp = checkpoint(false, "F32");
    let inventory = inspect_diffusers(tmp.path(), Limits::default())?;
    let two = std::num::NonZeroUsize::new(2).unwrap();
    let model = inventory.unet_with_layout(
        None,
        WeightLimits::default(),
        GraphLimits {
            max_nodes: 2048,
            max_inline_bytes: 65536,
        },
        Arc::new(Admission),
        Some([two, two]),
        None,
    )?;
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            super::quality::checked(model.graph),
            model.weights.keyed_files(),
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
        .build()?;
    let x = Tensor::from_f32(&[4, 4, 3, 5], &data(240))?;
    let t = Tensor::from_f32(&[4], &[23.; 4])?;
    let text = Tensor::from_f32(&[4, 3, 8], &data(96))?;
    let out = session.run(&[
        ("sample", &x),
        ("timestep", &t),
        ("encoder_hidden_states", &text),
    ])?;
    assert_eq!(out[0].shape, [4, 4, 3, 5]);
    let reference: [f32; 240] = [
        -0.2194064, -0.1556921, -0.1594634, -0.1587696, -0.1737478, -0.0584722, 0.0546122,
        0.0596406, 0.0675503, -0.0249548, -0.0569713, 0.0477378, 0.0517192, 0.0589617, -0.0478522,
        -0.0872926, 0.0283918, 0.0265997, 0.0249987, -0.0419494, -0.119546, -0.058175, -0.0434209,
        -0.0277082, -0.1514895, -0.1701316, -0.1637325, -0.1650553, -0.1569959, -0.2577242,
        -0.0095496, -0.0255623, -0.0205517, -0.0145842, -0.1248894, -0.123771, -0.1792925,
        -0.1712659, -0.1615669, -0.2227894, -0.2292093, -0.356905, -0.3599881, -0.3622535,
        -0.3754408, -0.1931304, -0.2014412, -0.1940186, -0.1874126, -0.1800327, -0.2812131,
        -0.3127242, -0.2997126, -0.291615, -0.2364728, -0.4281558, -0.5163379, -0.5236156,
        -0.5306752, -0.3949308, -0.2239068, -0.1615152, -0.1608948, -0.1552045, -0.1686013,
        -0.0525771, 0.0701001, 0.0778287, 0.0784959, -0.0234534, -0.0439174, 0.0608638, 0.0660939,
        0.0662242, -0.0454663, -0.0930406, 0.0207987, 0.0237735, 0.0287621, -0.0360824, -0.0983528,
        -0.0308429, -0.0270605, -0.0279566, -0.1569284, -0.1596543, -0.1476473, -0.1467702,
        -0.1472468, -0.2535093, -0.0095821, -0.0181282, -0.013965, -0.0145566, -0.1317204,
        -0.1039618, -0.1533436, -0.1508882, -0.1570819, -0.2257637, -0.2272385, -0.3625686,
        -0.3656222, -0.3704231, -0.3779731, -0.1817524, -0.1934881, -0.1925183, -0.1926879,
        -0.1865591, -0.2602932, -0.2911637, -0.2893104, -0.2945869, -0.2456248, -0.4433606,
        -0.537176, -0.5407634, -0.5368626, -0.3953549, -0.2124463, -0.1420487, -0.1428487,
        -0.1439032, -0.1652951, -0.0455203, 0.0698312, 0.0702736, 0.0623651, -0.03255, -0.0431872,
        0.0559293, 0.052674, 0.0471061, -0.061008, -0.0812165, 0.0403379, 0.0409923, 0.0388484,
        -0.0337002, -0.1047421, -0.0452464, -0.0437763, -0.0478517, -0.1698272, -0.1654053,
        -0.1626267, -0.1710826, -0.1724571, -0.2687478, -0.0045357, -0.0133226, -0.010596,
        -0.0133019, -0.1303338, -0.1128627, -0.1765201, -0.1799611, -0.1919177, -0.2466621,
        -0.2326488, -0.3746851, -0.3762722, -0.3682194, -0.3669222, -0.1859443, -0.2010848,
        -0.1979263, -0.2005052, -0.1933011, -0.2745908, -0.3203345, -0.3245037, -0.320987,
        -0.2545318, -0.4446428, -0.5338465, -0.5309634, -0.5195127, -0.3823645, -0.2140431,
        -0.1464322, -0.1476483, -0.1474933, -0.1660938, -0.0590309, 0.0546882, 0.0628294, 0.063274,
        -0.0318388, -0.0596611, 0.0390408, 0.0463876, 0.0495548, -0.0562305, -0.0839381, 0.0352349,
        0.0374946, 0.0376087, -0.0325539, -0.1216631, -0.0686902, -0.0615026, -0.0552088,
        -0.1715148, -0.1741935, -0.1709282, -0.1703472, -0.1656216, -0.2621732, -0.007334,
        -0.0205162, -0.0183858, -0.0209022, -0.1362428, -0.1300564, -0.1952896, -0.1902485,
        -0.1920841, -0.2437349, -0.2306191, -0.3574285, -0.3557792, -0.3595324, -0.3674021,
        -0.1938196, -0.2106822, -0.20765, -0.2068161, -0.1963056, -0.2883246, -0.3258007,
        -0.3190042, -0.3141422, -0.2531263, -0.4268252, -0.5111315, -0.5154784, -0.5151838,
        -0.3825981,
    ];
    for (i, (x, y)) in out[0].to_vec_f32().into_iter().zip(reference).enumerate() {
        assert!((x - y).abs() < 4e-6, "sample {i}: {x} vs {y}");
    }
    Ok(())
}

fn residuals(add: &mut dyn FnMut(&str, &[usize])) {
    add("conv_norm_out", &[4]);
    add("up_blocks.0.upsamplers.0.conv", &[8, 8, 3, 3]);
    add("time_embedding.linear_1", &[16, 4]);
    add("time_embedding.linear_2", &[16, 16]);
    for (n, i, o) in [
        ("down_blocks.0.resnets.0", 4, 4),
        ("down_blocks.1.resnets.0", 4, 8),
        ("mid_block.resnets.0", 8, 8),
        ("mid_block.resnets.1", 8, 8),
        ("up_blocks.0.resnets.0", 16, 8),
        ("up_blocks.0.resnets.1", 12, 8),
        ("up_blocks.1.resnets.0", 12, 4),
        ("up_blocks.1.resnets.1", 8, 4),
    ] {
        add(&format!("{n}.norm1"), &[i]);
        add(&format!("{n}.norm2"), &[o]);
        add(&format!("{n}.conv1"), &[o, i, 3, 3]);
        add(&format!("{n}.conv2"), &[o, o, 3, 3]);
        add(&format!("{n}.time_emb_proj"), &[o, 16]);
        if i != o {
            add(&format!("{n}.conv_shortcut"), &[o, i, 1, 1]);
        }
    }
}
pub(super) fn pixel_checkpoint() -> TempDir {
    let tmp = tempdir().unwrap();
    let p = tmp.path();
    write(
        p,
        "model_index.json",
        json!({"_class_name":"DDIMPipeline","unet":["diffusers","UNet2DModel"],"scheduler":["diffusers","DDIMScheduler"]}),
    );
    write(
        p,
        "unet/config.json",
        json!({
          "_class_name": "UNet2DModel",
          "_diffusers_version": "0.35.2",
          "act_fn": "silu",
          "add_attention": true,
          "attention_head_dim": 2,
          "attn_norm_num_groups": null,
          "block_out_channels": [
            4,
            8
          ],
          "center_input_sample": false,
          "class_embed_type": null,
          "down_block_types": [
            "AttnDownBlock2D",
            "DownBlock2D"
          ],
          "downsample_padding": 1,
          "downsample_type": "conv",
          "dropout": 0.0,
          "flip_sin_to_cos": true,
          "freq_shift": 0,
          "in_channels": 3,
          "layers_per_block": 1,
          "mid_block_scale_factor": 1,
          "mid_block_type": "UNetMidBlock2D",
          "norm_eps": 1e-05,
          "norm_num_groups": 1,
          "num_class_embeds": null,
          "num_train_timesteps": null,
          "out_channels": 3,
          "resnet_time_scale_shift": "default",
          "sample_size": 4,
          "time_embedding_dim": null,
          "time_embedding_type": "positional",
          "up_block_types": [
            "UpBlock2D",
            "AttnUpBlock2D"
          ],
          "upsample_type": "conv"
        }
        ),
    );
    write(
        p,
        "scheduler/scheduler_config.json",
        json!({
          "_class_name": "DDIMScheduler",
          "_diffusers_version": "0.35.2",
          "beta_end": 0.02,
          "beta_schedule": "linear",
          "beta_start": 0.0001,
          "clip_sample": false,
          "clip_sample_range": 1.0,
          "dynamic_thresholding_ratio": 0.995,
          "num_train_timesteps": 100,
          "prediction_type": "epsilon",
          "rescale_betas_zero_snr": false,
          "sample_max_value": 1.0,
          "set_alpha_to_one": true,
          "steps_offset": 0,
          "thresholding": false,
          "timestep_spacing": "leading",
          "trained_betas": null
        }
        ),
    );
    component_weights(
        &p.join("unet/diffusion_pytorch_model.safetensors"),
        "F32",
        data,
        |pair| {
            let mut add = |n: &str, d: &[usize]| pair(n, d, true);
            add("conv_in", &[4, 3, 3, 3]);
            add("conv_out", &[3, 4, 3, 3]);
            add("down_blocks.0.downsamplers.0.conv", &[4, 4, 3, 3]);
            residuals(&mut add);
            for (n, d) in [
                ("down_blocks.0.attentions.0", 4),
                ("mid_block.attentions.0", 8),
                ("up_blocks.1.attentions.0", 4),
                ("up_blocks.1.attentions.1", 4),
            ] {
                add(&format!("{n}.group_norm"), &[d]);
                for suffix in ["to_q", "to_k", "to_v", "to_out.0"] {
                    add(&format!("{n}.{suffix}"), &[d, d]);
                }
            }
        },
    );
    tmp
}
