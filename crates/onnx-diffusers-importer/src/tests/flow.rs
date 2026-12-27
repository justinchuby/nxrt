//! Diffusers 0.35.2 FluxTransformer2DModel, one dual and one single block.
//! Parameters are filled independently using weights(numel) in original layout.
use super::*;
use nxrt_mobius::builder::Limits as GraphLimits;
use nxrt_session::{InferenceSession, Tensor};
use std::sync::Arc;
pub(super) fn weights(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 19) as f32 - 9.) / 64.).collect()
}
pub(super) fn checkpoint(guided: bool) -> TempDir {
    packed_checkpoint(guided, PackedImageModel::Flux)
}

pub(super) fn packed_checkpoint(guided: bool, kind: PackedImageModel) -> TempDir {
    let mut cfg = json!({"num_layers":1,"num_single_layers":1,"attention_head_dim":8,"num_attention_heads":2,"patch_size":1,"in_channels":16,"joint_attention_dim":32,"axes_dims_rope":[2,2,4],"guidance_embeds":guided});
    use PackedImageModel::*;
    cfg["_class_name"] = json!(kind.class());
    match kind {
        QwenImage | QwenImage21 => return qwen_checkpoint(kind == QwenImage21),
        Flux => cfg["pooled_projection_dim"] = json!(8),
        LongCat | Ovis => {
            cfg.as_object_mut().unwrap().remove("guidance_embeds");
            if kind == LongCat {
                cfg["pooled_projection_dim"] = json!(3584);
            } else {
                cfg["out_channels"] = json!(16);
            }
        }
        Bria | Fibo => {
            cfg["rope_theta"] = json!(400);
            cfg["time_theta"] = json!(800);
            if kind == Fibo {
                cfg["text_encoder_dim"] = json!(12);
            }
        }
    }
    let (root, _) = fixture(Pipeline::FluxPipeline);
    write(root.path(), "transformer/config.json", cfg);
    component_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        weights,
        |pair| {
            let expanded = if matches!(kind, PackedImageModel::Ovis) {
                128
            } else {
                64
            };
            let prefix = match kind {
                PackedImageModel::Ovis => {
                    pair("context_embedder_norm", &[32], false);
                    ""
                }
                PackedImageModel::Flux => "time_text_embed.",
                _ => "time_embed.",
            };
            pair(
                &format!("{prefix}timestep_embedder.linear_1"),
                &[16, 256],
                true,
            );
            pair(
                &format!("{prefix}timestep_embedder.linear_2"),
                &[16, 16],
                true,
            );
            if guided {
                pair(
                    "time_text_embed.guidance_embedder.linear_1",
                    &[16, 256],
                    true,
                );
                pair(
                    "time_text_embed.guidance_embedder.linear_2",
                    &[16, 16],
                    true,
                );
            }
            if matches!(kind, PackedImageModel::Flux) {
                pair("time_text_embed.text_embedder.linear_1", &[16, 8], true);
                pair("time_text_embed.text_embedder.linear_2", &[16, 16], true);
            }
            if matches!(kind, PackedImageModel::Fibo) {
                pair("caption_projection.0.linear", &[8, 12], false);
                pair("caption_projection.1.linear", &[8, 12], false);
            }
            pair("context_embedder", &[16, 32], true);
            pair("x_embedder", &[16, 16], true);
            pair("transformer_blocks.0.norm1.linear", &[96, 16], true);
            pair("transformer_blocks.0.norm1_context.linear", &[96, 16], true);
            pair("transformer_blocks.0.attn.norm_q", &[8], false);
            pair("transformer_blocks.0.attn.norm_k", &[8], false);
            pair("transformer_blocks.0.attn.to_q", &[16, 16], true);
            pair("transformer_blocks.0.attn.to_k", &[16, 16], true);
            pair("transformer_blocks.0.attn.to_v", &[16, 16], true);
            pair("transformer_blocks.0.attn.to_out.0", &[16, 16], true);
            pair("transformer_blocks.0.attn.norm_added_q", &[8], false);
            pair("transformer_blocks.0.attn.norm_added_k", &[8], false);
            pair("transformer_blocks.0.attn.add_q_proj", &[16, 16], true);
            pair("transformer_blocks.0.attn.add_k_proj", &[16, 16], true);
            pair("transformer_blocks.0.attn.add_v_proj", &[16, 16], true);
            pair("transformer_blocks.0.attn.to_add_out", &[16, 16], true);
            pair("transformer_blocks.0.ff.net.0.proj", &[expanded, 16], true);
            pair("transformer_blocks.0.ff.net.2", &[16, 64], true);
            pair(
                "transformer_blocks.0.ff_context.net.0.proj",
                &[expanded, 16],
                true,
            );
            pair("transformer_blocks.0.ff_context.net.2", &[16, 64], true);
            pair("single_transformer_blocks.0.norm.linear", &[48, 16], true);
            pair(
                "single_transformer_blocks.0.proj_mlp",
                &[expanded, 16],
                true,
            );
            pair("single_transformer_blocks.0.proj_out", &[16, 80], true);
            pair("single_transformer_blocks.0.attn.norm_q", &[8], false);
            pair("single_transformer_blocks.0.attn.norm_k", &[8], false);
            pair("single_transformer_blocks.0.attn.to_q", &[16, 16], true);
            pair("single_transformer_blocks.0.attn.to_k", &[16, 16], true);
            pair("single_transformer_blocks.0.attn.to_v", &[16, 16], true);
            pair("norm_out.linear", &[32, 16], true);
            pair("proj_out", &[16, 16], true);
        },
    );
    root
}

#[test]
fn joint_predictions_match_diffusers_with_and_without_embedding() {
    let references: [[f32; 64]; 2] = [
        [
            0.3883747, -0.2302482, -0.6749231, -0.3283235, -0.4848087, 0.5917861, 0.5031553,
            0.2328242, -0.8555421, -0.3568256, -0.5516934, 0.4945832, 0.617936, 0.5854666,
            -0.4311985, -0.2545358, 0.4841015, -0.0984409, -0.7439504, -0.3603036, -0.6025703,
            0.6288355, 0.5980976, 0.3253971, -0.800866, -0.4222174, -0.5538008, 0.4363461,
            0.7120937, 0.5802304, -0.3047665, -0.4795206, 0.4669711, -0.0064804, -0.7935687,
            -0.2209913, -0.5528317, 0.5208248, 0.5774496, 0.3505863, -0.7596259, -0.3643087,
            -0.4129884, 0.2415637, 0.6879281, 0.4722866, -0.2060751, -0.642053, 0.4657968,
            0.1810763, -0.6683643, -0.2249385, -0.6014624, 0.3930582, 0.5715243, 0.4437081,
            -0.5802151, -0.4714218, -0.3881313, -0.0400606, 0.6772518, 0.4016577, 0.011601,
            -0.6262169,
        ],
        [
            0.3894245, -0.1460546, -0.7131437, -0.3584864, -0.5119178, 0.5786182, 0.4996661,
            0.3147, -0.878194, -0.3401873, -0.5767825, 0.4759353, 0.6099077, 0.6351862, -0.3765285,
            -0.2692374, 0.4860682, -0.0212675, -0.7896577, -0.3762409, -0.6330025, 0.6250218,
            0.5956032, 0.3941952, -0.8300227, -0.4018186, -0.5726751, 0.4199772, 0.7051383,
            0.6138967, -0.2528763, -0.4920483, 0.468253, 0.0646565, -0.8370408, -0.2329836,
            -0.5833539, 0.5226768, 0.5746071, 0.4133744, -0.7786993, -0.3470587, -0.4281661,
            0.2193037, 0.6809611, 0.4928973, -0.1490264, -0.657272, 0.463044, 0.2417004, -0.711401,
            -0.2360886, -0.626909, 0.4011521, 0.5655434, 0.4974721, -0.5923685, -0.4581415,
            -0.3976058, -0.0586573, 0.6680428, 0.4086407, 0.0689275, -0.6411468,
        ],
    ];
    for (embedded, expected) in [true, false].into_iter().zip(references) {
        let root = checkpoint(embedded);
        let i = inspect_diffusers(root.path(), Limits::default()).unwrap();
        let model = i
            .import_flow_transformer(
                FlowGeometry {
                    batch: 1,
                    text_tokens: 3,
                    rows: 2,
                    columns: 2,
                },
                None,
                WeightLimits::default(),
                GraphLimits {
                    max_nodes: 1024,
                    max_inline_bytes: 65536,
                },
                Arc::new(Admission),
            )
            .unwrap();
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(model.graph, model.weights.keyed_files())
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let data = |shape: &[usize]| {
            Tensor::from_f32(
                shape,
                &(0..shape.iter().product::<usize>())
                    .map(|i| ((i % 17) as f32 - 8.) / 32.)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let x = data(&[1, 4, 16]);
        let text = data(&[1, 3, 32]);
        let pooled = data(&[1, 8]);
        let time = Tensor::from_f32(&[1], &[0.625]).unwrap();
        let guidance = Tensor::from_f32(&[1], &[3.5]).unwrap();
        let mut inputs = vec![
            ("sample", &x),
            ("encoder_hidden_states", &text),
            ("pooled_projections", &pooled),
            ("timestep", &time),
        ];
        if embedded {
            inputs.push(("guidance", &guidance));
        }
        let y = session.run(&inputs).unwrap();
        assert_eq!(y[0].shape, [1, 4, 16]);
        for (i, (a, b)) in y[0].to_vec_f32().into_iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() < 2e-5,
                "embedded={embedded} token element {i}, got {a}, expected {b}"
            );
        }
    }
}

#[test]
fn reject_mismatched_axes_and_embedding_declarations() {
    let root = checkpoint(false);
    let mut inventory = inspect_diffusers(root.path(), Limits::default()).unwrap();
    for (field, value, message) in [
        ("axes_dims_rope", json!([2, 2, 2]), "rotary axis"),
        ("guidance_embeds", json!(true), "guidance_embedder"),
    ] {
        let original = inventory.components[&Role::Denoiser].config.clone();
        inventory
            .components
            .get_mut(&Role::Denoiser)
            .unwrap()
            .config[field] = value;
        let error = inventory
            .import_flow_transformer(
                FlowGeometry {
                    batch: 1,
                    text_tokens: 3,
                    rows: 2,
                    columns: 2,
                },
                None,
                WeightLimits::default(),
                GraphLimits {
                    max_nodes: 1024,
                    max_inline_bytes: 65536,
                },
                Arc::new(Admission),
            )
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains(message));
        inventory
            .components
            .get_mut(&Role::Denoiser)
            .unwrap()
            .config = original;
    }
}

fn qwen_checkpoint(prefix: bool) -> TempDir {
    use super::workflow::weight_values;
    let root = tempdir().unwrap();
    let mut cfg = json!({"num_layers":2,"attention_head_dim":8,"num_attention_heads":2,"axes_dims_rope":[2,2,4],"patch_size":2,"out_channels":1});
    let extra = if prefix {
        json!({"_class_name":"QwenImage21Transformer2DModel","in_channels":1,"context_in_dim":10,"mlp_ratio":3,"eps":1e-6,"causal_condition":true})
    } else {
        json!({"_class_name":"QwenImageTransformer2DModel","in_channels":4,"joint_attention_dim":10,"guidance_embeds":false,"zero_cond_t":false,"use_additional_t_cond":false,"use_layer3d_rope":false})
    };
    cfg.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    write(root.path(), "transformer/config.json", cfg);
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        |key, n| {
            // Distinguish same-shaped projections, including SwiGLU gate and value.
            let mut data = weight_values(key, n);
            data.rotate_right((key.bytes().map(usize::from).sum::<usize>() % 13) % n);
            data
        },
        |tensor| {
            tensor(
                if prefix {
                    "txt_in.text_norm.weight"
                } else {
                    "txt_norm.weight"
                },
                &[10],
            );
            for i in 0..2 {
                for key in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] {
                    if prefix && key.contains("added") {
                        continue;
                    }
                    tensor(&format!("transformer_blocks.{i}.attn.{key}.weight"), &[8]);
                }
            }
            let mut linear = |key: &str, input, output| {
                tensor(&format!("{key}.weight"), &[output, input]);
                if !prefix {
                    tensor(&format!("{key}.bias"), &[output]);
                }
            };
            linear("time_text_embed.timestep_embedder.linear_1", 256, 16);
            linear("time_text_embed.timestep_embedder.linear_2", 16, 16);
            linear("img_in", 4, 16);
            linear("proj_out", 16, 4);
            linear("norm_out.linear", 16, if prefix { 16 } else { 32 });
            if prefix {
                linear("txt_in.in_layer", 10, 16);
                linear("txt_in.out_layer", 16, 16);
                linear("modulation.1", 16, 64);
            } else {
                linear("txt_in", 10, 16);
            }
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                for key in ["to_q", "to_k", "to_v", "to_out.0"] {
                    linear(&format!("{n}.attn.{key}"), 16, 16);
                }
                if prefix {
                    linear(&format!("{n}.img_mlp.proj"), 16, 48);
                    linear(&format!("{n}.img_mlp.gate_layer"), 16, 48);
                    linear(&format!("{n}.img_mlp.out"), 48, 16);
                } else {
                    for key in ["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"] {
                        linear(&format!("{n}.attn.{key}"), 16, 16);
                    }
                    for key in ["img", "txt"] {
                        linear(&format!("{n}.{key}_mod.1"), 16, 96);
                        linear(&format!("{n}.{key}_mlp.net.0.proj"), 16, 64);
                        linear(&format!("{n}.{key}_mlp.net.2"), 64, 16);
                    }
                }
            }
        },
    );
    root
}
