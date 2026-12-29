use super::*;
use nxrt_mobius::builder::Limits as GraphLimits;
use nxrt_session::{InferenceSession, Tensor};
use std::sync::Arc;

fn values(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 11) as f32 - 5.) / 16.).collect()
}

pub(super) fn decoder_fixture(pipeline: Pipeline, channels: usize) -> TempDir {
    decoder_with_storage(pipeline, channels, "F32")
}
pub(super) fn decoder_with_storage(pipeline: Pipeline, channels: usize, storage: &str) -> TempDir {
    let (root, _) = fixture(pipeline);
    let post = pipeline != Pipeline::FluxPipeline;
    let mut config = json!({
    "_class_name":"AutoencoderKL","in_channels":3,"out_channels":3,"latent_channels":channels,
    "act_fn":"silu","norm_num_groups":1,"block_out_channels":[2,4],"layers_per_block":1,
    "up_block_types":["UpDecoderBlock2D","UpDecoderBlock2D"],"down_block_types":["DownEncoderBlock2D","DownEncoderBlock2D"]
    });
    if post {
        let cross = if pipeline == Pipeline::StableDiffusionPipeline {
            8
        } else {
            config["scaling_factor"] = json!(0.13025);
            24
        };
        write(
            root.path(),
            "unet/config.json",
            json!({"_class_name":"UNet2DConditionModel","in_channels":channels,"cross_attention_dim":cross}),
        );
    } else {
        config["scaling_factor"] = json!(1.5035);
        config["shift_factor"] = json!(0.0609);
        config["use_post_quant_conv"] = json!(false);
        write(
            root.path(),
            "transformer/config.json",
            json!({"_class_name":"FluxTransformer2DModel","in_channels":8,"pooled_projection_dim":8,"joint_attention_dim":32}),
        );
    }
    config["force_upcast"] = json!(false);
    write(root.path(), "vae/config.json", config);
    component_weights(
        &root.path().join("vae/diffusion_pytorch_model.safetensors"),
        storage,
        values,
        |pair| {
            let mut add = |n: &str, dims: &[usize]| pair(n, dims, true);
            add("encoder.conv_in", &[2, 3, 3, 3]);
            add("encoder.down_blocks.0.downsamplers.0.conv", &[2, 2, 3, 3]);
            add("encoder.conv_norm_out", &[4]);
            add("encoder.conv_out", &[2 * channels, 4, 3, 3]);
            add("quant_conv", &[2 * channels, 2 * channels, 1, 1]);
            if post {
                add("post_quant_conv", &[channels, channels, 1, 1]);
            }
            add("decoder.conv_in", &[4, channels, 3, 3]);
            for (block, i, o, count) in [
                ("encoder.mid_block", 4, 4, 2),
                ("encoder.down_blocks.0", 2, 2, 1),
                ("encoder.down_blocks.1", 2, 4, 1),
                ("decoder.mid_block", 4, 4, 2),
                ("decoder.up_blocks.0", 4, 4, 2),
                ("decoder.up_blocks.1", 4, 2, 2),
            ] {
                for j in 0..count {
                    let n = format!("{block}.resnets.{j}");
                    let input = if j == 0 { i } else { o };
                    add(&format!("{n}.norm1"), &[input]);
                    add(&format!("{n}.norm2"), &[o]);
                    add(&format!("{n}.conv1"), &[o, input, 3, 3]);
                    add(&format!("{n}.conv2"), &[o, o, 3, 3]);
                    if input != o {
                        add(&format!("{n}.conv_shortcut"), &[o, input, 1, 1]);
                    }
                }
            }
            for side in ["encoder", "decoder"] {
                add(&format!("{side}.mid_block.attentions.0.group_norm"), &[4]);
                let keys = if pipeline == Pipeline::StableDiffusionPipeline {
                    ["query", "key", "value", "proj_attn"]
                } else {
                    ["to_q", "to_k", "to_v", "to_out.0"]
                };
                for n in keys {
                    add(&format!("{side}.mid_block.attentions.0.{n}"), &[4, 4]);
                }
            }
            add("decoder.up_blocks.0.upsamplers.0.conv", &[4, 4, 3, 3]);
            add("decoder.conv_norm_out", &[2]);
            add("decoder.conv_out", &[3, 2, 3, 3]);
        },
    );
    root
}

fn import(i: &Inventory) -> Result<DecoderGraph> {
    i.import_decoder(
        None,
        WeightLimits::default(),
        GraphLimits {
            max_nodes: 512,
            max_inline_bytes: 8192,
        },
        Arc::new(Admission),
    )
}

#[test]
fn decode_only_profiles_preserve_latent_contracts() {
    // Diffusers 0.35.2 AutoencoderKL.decode using values(numel).
    let expected: [[f32; 72]; 2] = [
        [
            -0.276948, -0.229109, -0.243535, -0.239919, -0.253051, -0.241923, -0.262983, -0.215176,
            -0.23651, -0.281049, -0.302836, -0.359909, -0.331058, -0.346747, -0.294886, -0.249483,
            -0.152843, -0.118588, -0.259225, -0.213494, -0.205858, -0.219859, -0.247997, -0.310726,
            -0.152914, -0.164754, -0.217471, -0.267555, -0.305067, -0.298477, -0.384158, -0.287754,
            -0.208971, -0.115339, -0.071667, -0.089033, -0.23934, -0.275918, -0.389066, -0.418958,
            -0.441401, -0.391075, -0.240134, -0.271858, -0.243912, -0.217383, -0.216027, -0.260512,
            -0.299432, -0.291071, -0.278467, -0.252848, -0.226958, -0.296065, -0.160078, -0.186397,
            -0.246032, -0.26645, -0.27898, -0.291602, -0.158445, -0.13732, -0.141181, -0.169604,
            -0.219892, -0.305559, -0.179281, -0.143379, -0.145957, -0.13784, -0.139254, -0.126317,
        ],
        [
            -0.273399, -0.218509, -0.236842, -0.238587, -0.252927, -0.241925, -0.263466, -0.217666,
            -0.245221, -0.295762, -0.319208, -0.363416, -0.339313, -0.369727, -0.329896, -0.2643,
            -0.149181, -0.122304, -0.253868, -0.20088, -0.176947, -0.197345, -0.244132, -0.315568,
            -0.152282, -0.167693, -0.228431, -0.280417, -0.308364, -0.296736, -0.391197, -0.323536,
            -0.221085, -0.11873, -0.076881, -0.09466, -0.219285, -0.22812, -0.34649, -0.400783,
            -0.44167, -0.395189, -0.228268, -0.275896, -0.263837, -0.228662, -0.208764, -0.253113,
            -0.31995, -0.300168, -0.261191, -0.240765, -0.227039, -0.295365, -0.148962, -0.163342,
            -0.230984, -0.257587, -0.271408, -0.290312, -0.157603, -0.154482, -0.166863, -0.177119,
            -0.212614, -0.297663, -0.19334, -0.159944, -0.159253, -0.148081, -0.142275, -0.128227,
        ],
    ];
    use Pipeline::*;
    for (pipeline, scale, shift, index) in [
        (StableDiffusionPipeline, 0.18215, 0., 0),
        (StableDiffusionXLPipeline, 0.13025, 0., 0),
        (FluxPipeline, 1.5035, 0.0609, 1),
    ] {
        let root = decoder_fixture(pipeline, 2);
        let mut i = inspect_diffusers(root.path(), Limits::default()).unwrap();
        let decoder = import(&i).unwrap();
        assert_eq!(
            (
                decoder.scaling_factor,
                decoder.shift_factor,
                decoder.spatial_factor
            ),
            (scale, shift, 2)
        );
        let model = decoder.component;
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                super::quality::checked(model.graph),
                model.weights.keyed_files(),
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let latent = Tensor::from_f32(&[1, 2, 2, 3], &values(12)).unwrap();
        let y = session.run(&[("latent", &latent)]).unwrap();
        assert_eq!(y[0].shape, [1, 3, 4, 6]);
        for (j, (a, b)) in y[0]
            .to_vec_f32()
            .into_iter()
            .zip(expected[index])
            .enumerate()
        {
            assert!((a - b).abs() < 2e-5, "{pipeline:?} element {j}: {a} vs {b}");
        }
        i.components.get_mut(&Role::Autoencoder).unwrap().config["use_post_quant_conv"] =
            json!(index == 1);
        assert!(import(&i).is_err());
    }
}

#[test]
fn partial_legacy_projection_set_is_rejected() {
    let root = decoder_fixture(Pipeline::StableDiffusionPipeline, 2);
    let path = root.path().join("vae/diffusion_pytorch_model.safetensors");
    let data = fs::read(&path).unwrap();
    let length = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let mut header: Value = serde_json::from_slice(&data[8..8 + length]).unwrap();
    for suffix in ["weight", "bias"] {
        let table = header.as_object_mut().unwrap();
        let tensor = table
            .remove(&format!("decoder.mid_block.attentions.0.key.{suffix}"))
            .unwrap();
        table.insert(
            format!("decoder.mid_block.attentions.0.to_k.{suffix}"),
            tensor,
        );
    }
    let h = serde_json::to_vec(&header).unwrap();
    fs::write(
        path,
        [
            (h.len() as u64).to_le_bytes().as_slice(),
            h.as_slice(),
            &data[8 + length..],
        ]
        .concat(),
    )
    .unwrap();
    let inventory = inspect_diffusers(root.path(), Limits::default()).unwrap();
    assert!(format!("{:#}", import(&inventory).err().unwrap()).contains("key.weight"));
}
