//! Bind the pose, motion synthesis and frame-local conditioning branches.
use super::*;
use animation::{Animation, MotionConv};
use nxrt_mobius::models::{diffusion::StreamAttention, spatial_prompt_encoder::PromptAttention};
use std::collections::BTreeMap;

#[derive(Deserialize)]
pub(super) struct Settings {
    latent_channels: usize,
    motion_encoder_channel_sizes: Option<BTreeMap<String, usize>>,
    motion_encoder_size: usize,
    motion_style_dim: usize,
    motion_dim: usize,
    motion_encoder_dim: usize,
    face_encoder_hidden_dim: usize,
    face_encoder_num_heads: usize,
    inject_face_latents_blocks: usize,
    motion_encoder_batch_size: usize,
}
impl Settings {
    pub(super) fn extract(cfg: &mut serde_json::Value) -> Result<Self> {
        let obj = cfg.as_object_mut().context("expected Wan Animate config")?;
        let mut fields = serde_json::Map::new();
        for key in [
            "latent_channels",
            "motion_encoder_channel_sizes",
            "motion_encoder_size",
            "motion_style_dim",
            "motion_dim",
            "motion_encoder_dim",
            "face_encoder_hidden_dim",
            "face_encoder_num_heads",
            "inject_face_latents_blocks",
            "motion_encoder_batch_size",
        ] {
            if let Some(v) = obj.remove(key) {
                fields.insert(key.into(), v);
            }
        }
        let input = obj.get("in_channels").and_then(|v| v.as_u64());
        if fields.get("latent_channels").is_none_or(|v| v.is_null()) {
            let n = input.context("expected input or latent channels")?;
            ensure!(n > 4 && n.is_multiple_of(2), "invalid pose channels");
            fields.insert("latent_channels".into(), ((n - 4) / 2).into());
        }
        let s: Self = serde_json::from_value(serde_json::Value::Object(fields))?;
        let latent = s.latent_channels;
        ensure!((1..=65536).contains(&latent), "invalid latent channels");
        if obj.get("in_channels").is_none_or(|v| v.is_null()) {
            obj.insert("in_channels".into(), (2 * latent + 4).into());
        }
        if obj.get("out_channels").is_none_or(|v| v.is_null()) {
            obj.insert("out_channels".into(), latent.into());
        }
        Ok(s)
    }
    fn channels(&self, size: usize) -> Result<usize> {
        let c = if let Some(map) = &self.motion_encoder_channel_sizes {
            *map.get(&size.to_string())
                .context("missing motion resolution")?
        } else {
            (16384 / size).min(512)
        };
        ensure!((1..=65536).contains(&c), "invalid motion channels");
        Ok(c)
    }
    pub(super) fn bind(
        &self,
        b: &Bindings<'_, Config>,
        d: usize,
        frames: usize,
    ) -> Result<Animation> {
        let c = b.config;
        let size = self.motion_encoder_size;
        let style = self.motion_style_dim;
        let hidden = self.face_encoder_hidden_dim;
        let heads = self.face_encoder_num_heads;
        let interval = self.inject_face_latents_blocks;
        let rows = self.motion_encoder_dim;
        let cols = self.motion_dim;
        ensure!(
            [style, hidden, heads, rows, cols]
                .into_iter()
                .all(|v| (1..=65536).contains(&v))
                && cols <= rows
                && cols <= 256
                && interval > 0
                && c.num_layers.is_multiple_of(interval)
                && self.motion_encoder_batch_size > 0
                && (4..=1024).contains(&size)
                && size.is_power_of_two()
                && c.in_channels == 2 * self.latent_channels + 4,
            "invalid Wan Animate dimensions or adapter interval"
        );
        let [t, h, w] = c.patch_size;
        let pose = [
            b.parameter(
                "pose_patch_embedding.weight".into(),
                &[d, self.latent_channels, t, h, w],
            )?,
            b.parameter("pose_patch_embedding.bias".into(), &[d])?,
        ];
        let conv = |n: &str, i, o, k, act: bool| -> Result<_> {
            let n = format!("motion_encoder.{n}");
            Ok(MotionConv {
                weight: b.parameter(format!("{n}.weight"), &[o, i, k, k])?,
                bias: act
                    .then(|| b.parameter(format!("{n}.act_fn.bias"), &[o]))
                    .transpose()?,
                channels: i,
                kernel: k,
            })
        };
        let input = conv("conv_in", 3, self.channels(size)?, 1, true)?;
        let mut residuals = Vec::new();
        let mut s = size;
        while s > 4 {
            let n = format!("res_blocks.{}", residuals.len());
            let i = self.channels(s)?;
            s /= 2;
            let o = self.channels(s)?;
            residuals.push([
                conv(&format!("{n}.conv1"), i, i, 3, true)?,
                conv(&format!("{n}.conv2"), i, o, 3, true)?,
                conv(&format!("{n}.conv_skip"), i, o, 1, false)?,
            ]);
        }
        let output = conv("conv_out", self.channels(4)?, style, 4, false)?;
        let network = (0..5)
            .map(|j| {
                b.linear(
                    &format!("motion_encoder.motion_network.{j}"),
                    style,
                    if j == 4 { cols } else { style },
                    true,
                )
            })
            .collect::<Result<_>>()?;
        let synthesis = b.parameter(
            "motion_encoder.motion_synthesis_weight".into(),
            &[rows, cols],
        )?;
        let temporal = |name: &str, i, o| -> Result<_> {
            Ok([
                b.parameter(format!("face_encoder.{name}.weight"), &[o, i, 3])?,
                b.parameter(format!("face_encoder.{name}.bias"), &[o])?,
            ])
        };
        let temporal = [
            temporal("conv1_local", rows, hidden * heads)?,
            temporal("conv2", hidden, hidden)?,
            temporal("conv3", hidden, hidden)?,
        ];
        let projection = b.linear("face_encoder.out_proj", hidden, d, true)?;
        let padding = b.parameter("face_encoder.padding_tokens".into(), &[1, 1, 1, d])?;
        let mut adapters = Vec::new();
        for j in 0..c.num_layers / interval {
            let linear = |k: &str| b.linear(&format!("face_adapter.{j}.to_{k}"), d, d, true);
            let norm = |k: &str| -> Result<_> {
                Ok(RmsNorm::new(
                    b.parameter(
                        format!("face_adapter.{j}.norm_{k}.weight"),
                        &[c.attention_head_dim],
                    )?,
                    c.eps,
                    b.dtype,
                )?)
            };
            adapters.push(StreamAttention {
                projection: PromptAttention {
                    query: linear("q")?,
                    key: linear("k")?,
                    value: linear("v")?,
                    output: linear("out")?,
                },
                norms: Some([norm("q")?, norm("k")?]),
            });
        }
        Ok(Animation {
            pose,
            pose_channels: self.latent_channels,
            frames,
            size,
            chunk: self.motion_encoder_batch_size,
            input,
            residuals,
            output,
            network,
            synthesis,
            dimensions: [rows, cols],
            temporal,
            heads,
            projection,
            padding,
            interval,
            adapters,
        })
    }
}
