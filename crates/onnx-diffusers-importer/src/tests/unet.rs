//! Diffusers 0.35.2 UNet2DConditionModel, CPU, every parameter and input
//! filled by data(numel), except timestep and SDXL micro-conditioning.
use super::*;
use nxrt_mobius::builder::Limits as GraphLimits;
use nxrt_session::{InferenceSession, Tensor};
use std::sync::Arc;
fn data(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 19) as f32 - 9.) / 32.).collect()
}

fn checkpoint(xl: bool, dtype: &str) -> TempDir {
    let (root, _) = fixture(if xl {
        Pipeline::StableDiffusionXLPipeline
    } else {
        Pipeline::StableDiffusionPipeline
    });
    let cross = if xl { 24 } else { 8 };
    let mut c = json!({"_class_name":"UNet2DConditionModel","in_channels":4,"out_channels":4,"norm_num_groups":1,"norm_eps":1e-5,"attention_head_dim":[2,2],"layers_per_block":1,"cross_attention_dim":cross,"block_out_channels":[4,8],"down_block_types":["CrossAttnDownBlock2D","DownBlock2D"],"up_block_types":["UpBlock2D","CrossAttnUpBlock2D"]});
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
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    let mut add = |name: &str, dims: &[usize]| {
        let bias = !(name.ends_with("to_q") || name.ends_with("to_k") || name.ends_with("to_v"));
        for (suffix, shape) in [("weight", dims), ("bias", &dims[..1])]
            .into_iter()
            .take(if bias { 2 } else { 1 })
        {
            let start = bytes.len();
            if dtype == "F32" {
                bytes.extend(
                    data(shape.iter().product())
                        .into_iter()
                        .flat_map(f32::to_le_bytes),
                );
            } else {
                bytes.resize(start + 2 * shape.iter().product::<usize>(), 0);
            }
            header.insert(
                format!("{name}.{suffix}"),
                json!({"dtype":dtype,"shape":shape,"data_offsets":[start,bytes.len()]}),
            );
        }
    };
    for name in ["conv_in", "conv_out", "down_blocks.0.downsamplers.0.conv"] {
        add(name, &[4, 4, 3, 3]);
    }
    add("conv_norm_out", &[4]);
    add("up_blocks.0.upsamplers.0.conv", &[8, 8, 3, 3]);
    add("time_embedding.linear_1", &[16, 4]);
    add("time_embedding.linear_2", &[16, 16]);
    if xl {
        add("add_embedding.linear_1", &[16, 40]);
        add("add_embedding.linear_2", &[16, 16]);
    }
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
                for (key, width) in [("to_q", d), ("to_k", w), ("to_v", w), ("to_out.0", d)] {
                    add(&format!("{path}.{key}"), &[d, width]);
                }
            }
            add(&format!("{name}.ff.net.0.proj"), &[8 * d, d]);
            add(&format!("{name}.ff.net.2"), &[d, 4 * d]);
        }
    }
    let header = serde_json::to_vec(&header).unwrap();
    fs::write(
        root.path().join("unet/diffusion_pytorch_model.safetensors"),
        [(header.len() as u64).to_le_bytes().to_vec(), header, bytes].concat(),
    )
    .unwrap();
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
            .model_graph_with_keyed_weights(model.graph, model.weights.keyed_files())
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
        ("use_linear_projection", json!(false)),
        ("transformer_layers_per_block", json!([1, 1])),
    ] {
        let mut i = inspect_diffusers(root.path(), Limits::default()).unwrap();
        i.components.get_mut(&Role::Denoiser).unwrap().config[key] = value;
        assert!(import(&i).is_err(), "accepted {key}");
    }
}
