//! Diffusers 0.35.2, UNet1DModel in eval mode. Fill each named parameter
//! independently with signal(numel). Cubic filters are registered buffers.
use super::*;
use nxrt_session::{InferenceSession, Tensor};
use std::sync::Arc;

pub(super) fn signal(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 19) as f32 - 9.) / 64.).collect()
}
pub(super) fn limits() -> nxrt_mobius::builder::Limits {
    nxrt_mobius::builder::Limits {
        max_nodes: 2048,
        max_inline_bytes: 65536,
    }
}
pub(super) fn snapshot() -> TempDir {
    let tmp = tempdir().unwrap();
    let p = tmp.path();
    write(
        p,
        "model_index.json",
        json!({"_class_name":"DanceDiffusionPipeline","scheduler":["diffusers","IPNDMScheduler"],"unet":["diffusers","UNet1DModel"]}),
    );
    write(
        p,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"IPNDMScheduler","num_train_timesteps":100}),
    );
    write(
        p,
        "unet/config.json",
        json!({
          "_class_name": "UNet1DModel",
          "_diffusers_version": "0.35.2",
          "act_fn": null,
          "block_out_channels": [
            32,
            32
          ],
          "down_block_types": [
            "DownBlock1DNoSkip",
            "AttnDownBlock1D"
          ],
          "downsample_each_block": false,
          "extra_in_channels": 16,
          "flip_sin_to_cos": true,
          "freq_shift": 0.0,
          "in_channels": 2,
          "layers_per_block": 1,
          "mid_block_type": "UNetMidBlock1D",
          "norm_num_groups": 8,
          "out_block_type": null,
          "out_channels": 2,
          "sample_rate": 16000,
          "sample_size": 32,
          "time_embedding_type": "fourier",
          "up_block_types": [
            "AttnUpBlock1D",
            "UpBlock1DNoSkip"
          ],
          "use_timestep_embedding": false
        }
        ),
    );
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    let mut add = |name: String, shape: &[usize], values: Vec<f32>| {
        let start = bytes.len();
        bytes.extend(values.into_iter().flat_map(f32::to_le_bytes));
        header.insert(
            name,
            json!({"dtype":"F32","shape":shape,"data_offsets":[start,bytes.len()]}),
        );
    };
    let taps = [
        -0.01171875,
        -0.03515625,
        0.11328125,
        0.43359375,
        0.43359375,
        0.11328125,
        -0.03515625,
        -0.01171875,
    ];
    for n in [
        "down_blocks.1.down",
        "mid_block.down",
        "mid_block.up",
        "up_blocks.0.up",
    ] {
        let factor = if n.ends_with("up") { 2. } else { 1. };
        add(
            format!("{n}.kernel"),
            &[8],
            taps.map(|x| x * factor).to_vec(),
        );
    }
    add("time_proj.weight".into(), &[8], signal(8));
    let mut pair = |n: String, shape: &[usize], bias: bool| {
        add(format!("{n}.weight"), shape, signal(shape.iter().product()));
        if bias {
            add(format!("{n}.bias"), &shape[..1], signal(shape[0]));
        }
    };
    for (stage, count, input, attention) in [
        ("down_blocks.0", 3, 18, false),
        ("down_blocks.1", 3, 32, true),
        ("mid_block", 6, 32, true),
        ("up_blocks.0", 3, 64, true),
        ("up_blocks.1", 3, 64, false),
    ] {
        for i in 0..count {
            let n = format!("{stage}.resnets.{i}");
            let last = stage == "up_blocks.1" && i == 2;
            let cin = if i == 0 { input } else { 32 };
            let out = if last { 2 } else { 32 };
            if cin != out {
                pair(format!("{n}.conv_skip"), &[out, cin, 1], false);
            }
            pair(format!("{n}.conv_1"), &[32, cin, 5], true);
            pair(format!("{n}.group_norm_1"), &[32], true);
            pair(format!("{n}.conv_2"), &[out, 32, 5], true);
            if !last {
                pair(format!("{n}.group_norm_2"), &[32], true);
            }
            if attention {
                let a = format!("{stage}.attentions.{i}");
                pair(format!("{a}.group_norm"), &[32], true);
                for suffix in ["query", "key", "value", "proj_attn"] {
                    pair(format!("{a}.{suffix}"), &[32, 32], true);
                }
            }
        }
    }
    let header = serde_json::to_vec(&header).unwrap();
    fs::write(
        p.join("unet/diffusion_pytorch_model.safetensors"),
        [(header.len() as u64).to_le_bytes().to_vec(), header, bytes].concat(),
    )
    .unwrap();
    tmp
}

#[test]
fn stereo_prediction_matches_diffusers() -> Result<()> {
    let tmp = snapshot();
    let inventory = inspect_dance_diffusion(tmp.path(), Limits::default())?;
    assert_eq!(
        (
            inventory.sample_rate(),
            inventory.channels(),
            inventory.sample_size()
        ),
        (16000, 2, 32)
    );
    let model = inventory.import_unet(WeightLimits::default(), limits(), Arc::new(Admission))?;
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            super::quality::checked(model.graph),
            model.weights.keyed_files(),
        )
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
        .build()?;
    let x = Tensor::from_f32(&[1, 2, 32], &signal(64))?;
    let time = Tensor::from_f32(&[], &[1.])?;
    let out = session.run(&[("sample", &x), ("time", &time)])?;
    assert_eq!(out[0].shape, [1, 2, 32]);
    let expected: [f32; 64] = [
        0.1498399, 0.1323751, 0.1541758, 0.1575604, 0.1625321, 0.163972, 0.1659898, 0.1686238,
        0.1710333, 0.1733284, 0.1748553, 0.1754608, 0.1749806, 0.1748452, 0.1750535, 0.1756628,
        0.1764407, 0.1771466, 0.1763602, 0.1815873, 0.1803702, 0.1794396, 0.1798434, 0.1836119,
        0.1889711, 0.1923293, 0.1944716, 0.1957714, 0.1885345, 0.1903346, 0.1702143, 0.1815967,
        -0.3309619, -0.3196104, -0.3009987, -0.3000613, -0.3027848, -0.3068262, -0.33184,
        -0.3351446, -0.337174, -0.3380433, -0.3378615, -0.337334, -0.3363129, -0.335098,
        -0.3336757, -0.3307795, -0.3273537, -0.3236338, -0.3193614, -0.3321018, -0.327468,
        -0.3231169, -0.3204051, -0.3185737, -0.3171611, -0.3373616, -0.3362814, -0.3349839,
        -0.3291117, -0.309024, -0.2462018, -0.185107,
    ];
    for (i, (a, b)) in out[0].to_vec_f32().into_iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5, "sample {i}: {a} vs {b}");
    }
    Ok(())
}

#[test]
fn reject_uneven_audio_and_nonanalytic_scheduler() {
    let root = snapshot();
    let p = root.path();
    let mut cfg: Value = read_json(&p.join("unet/config.json"), Limits::default()).unwrap();
    cfg["sample_size"] = json!(31);
    write(p, "unet/config.json", cfg);
    assert!(
        inspect_dance_diffusion(p, Limits::default())
            .unwrap_err()
            .to_string()
            .contains("sample_size")
    );
    write(
        p,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"IPNDMScheduler","num_train_timesteps":100,"trained_betas":[0.2]}),
    );
    assert!(
        inspect_dance_diffusion(p, Limits::default())
            .unwrap_err()
            .to_string()
            .contains("analytic betas")
    );
}
