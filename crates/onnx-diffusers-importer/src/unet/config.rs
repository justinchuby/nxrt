use super::*;
use serde_json::json;

pub(super) struct Config {
    pub frame_layout: Option<[std::num::NonZeroUsize; 2]>,
    pub widths: Vec<usize>,
    pub heads: Vec<usize>,
    pub depths: Vec<usize>,
    pub down: Vec<bool>,
    pub up: Vec<bool>,
    pub layers: usize,
    pub groups: usize,
    pub eps: f32,
    pub affine: bool,
    pub cross: Option<usize>,
    pub mid_attention: bool,
    pub channels: usize,
    pub extra: Option<(usize, usize)>,
    pub time: usize,
}

fn per_stage(v: &Value, n: usize) -> Result<Vec<usize>> {
    if v.is_array() {
        let a: Vec<usize> = serde_json::from_value(v.clone())?;
        ensure!(a.len() == n, "expected {n} entries");
        Ok(a)
    } else {
        Ok(vec![serde_json::from_value(v.clone())?; n])
    }
}

impl Config {
    pub fn parse(i: &Inventory) -> Result<Self> {
        let xl = i.pipeline == Pipeline::StableDiffusionXLPipeline;
        ensure!(
            xl || i.pipeline == Pipeline::StableDiffusionPipeline,
            "expected an SD or SDXL UNet"
        );
        let c = &i
            .components
            .get(&Role::Denoiser)
            .context("missing denoiser")?
            .config;
        Self::read(c, Some(i), xl)
    }
    pub(super) fn pixel(c: &Value) -> Result<Self> {
        Self::read(c, None, false)
    }
    fn read(c: &Value, inventory: Option<&Inventory>, xl: bool) -> Result<Self> {
        let pixel = inventory.is_none();
        let mut fields = c.as_object().context("expected config object")?.clone();
        for key in [
            "_diffusers_version",
            "_name_or_path",
            "sample_size",
            "addition_embed_type_num_heads",
        ] {
            fields.remove(key);
        }
        let mid_attention = if pixel {
            for (key, expected) in [
                ("downsample_type", json!("conv")),
                ("upsample_type", json!("conv")),
                ("dropout", json!(0.0)),
                ("attn_norm_num_groups", Value::Null),
                ("num_train_timesteps", Value::Null),
            ] {
                if let Some(v) = fields.remove(key) {
                    ensure!(v == expected, "unsupported UNet2DModel {key}={v}");
                }
            }
            for key in [
                "transformer_layers_per_block",
                "use_linear_projection",
                "cross_attention_dim",
            ] {
                ensure!(!fields.contains_key(key), "unexpected {key} on UNet2DModel");
            }
            serde_json::from_value(fields.remove("add_attention").unwrap_or(json!(true)))?
        } else {
            true
        };
        for (key, expected) in [
            (
                "_class_name",
                json!(if pixel {
                    "UNet2DModel"
                } else {
                    "UNet2DConditionModel"
                }),
            ),
            ("act_fn", json!("silu")),
            ("center_input_sample", json!(false)),
            ("flip_sin_to_cos", json!(true)),
            ("freq_shift", json!(0)),
            ("conv_in_kernel", json!(3)),
            ("conv_out_kernel", json!(3)),
            ("downsample_padding", json!(1)),
            ("mid_block_scale_factor", json!(1)),
            ("resnet_out_scale_factor", json!(1)),
            (
                "mid_block_type",
                json!(if pixel {
                    "UNetMidBlock2D"
                } else {
                    "UNetMidBlock2DCrossAttn"
                }),
            ),
            ("time_embedding_type", json!("positional")),
            ("resnet_time_scale_shift", json!("default")),
            ("attention_type", json!("default")),
        ] {
            if let Some(v) = fields.remove(key) {
                ensure!(
                    v == expected || (expected.is_number() && v.as_f64() == expected.as_f64()),
                    "unsupported {key}={v}, expected {expected}"
                );
            }
        }
        for key in [
            "class_embed_type",
            "class_embeddings_concat",
            "cross_attention_norm",
            "dual_cross_attention",
            "encoder_hid_dim",
            "encoder_hid_dim_type",
            "mid_block_only_cross_attention",
            "num_attention_heads",
            "num_class_embeds",
            "only_cross_attention",
            "resnet_skip_time_act",
            "time_cond_proj_dim",
            "time_embedding_act_fn",
            "time_embedding_dim",
            "timestep_post_act",
            "upcast_attention",
            "reverse_transformer_layers_per_block",
        ] {
            if let Some(v) = fields.remove(key) {
                ensure!(v.is_null() || v == false, "unsupported {key}={v}");
            }
        }
        let mut take = |k: &str| fields.remove(k).unwrap_or(Value::Null);
        let widths: Vec<usize> = serde_json::from_value(take("block_out_channels"))?;
        let n = widths.len();
        ensure!((1..=16).contains(&n), "expected 1 to 16 resolutions");
        let mut heads = per_stage(&take("attention_head_dim"), n).context("attention_head_dim")?;
        let depth = take("transformer_layers_per_block");
        let depths = if depth.is_null() {
            vec![1; n]
        } else {
            per_stage(&depth, n)?
        };
        let groups: usize = serde_json::from_value(take("norm_num_groups"))?;
        let eps: f32 = serde_json::from_value(take("norm_eps"))?;
        let layers: usize = serde_json::from_value(take("layers_per_block"))?;
        ensure!(
            groups > 0 && eps.is_finite() && eps > 0. && (1..=16).contains(&layers),
            "invalid normalization or layers_per_block"
        );
        for j in 0..n {
            ensure!(
                (1..=65536).contains(&widths[j])
                    && heads[j] > 0
                    && widths[j].is_multiple_of(heads[j])
                    && widths[j].is_multiple_of(groups)
                    && (1..=64).contains(&depths[j]),
                "invalid channel, group, head or depth at block {j}"
            );
        }
        // The unconditional model stores width per head. SD historically stores the head count.
        if pixel {
            for (head, width) in heads.iter_mut().zip(&widths) {
                *head = width / *head;
            }
        }
        let prefix = if pixel { "Attn" } else { "CrossAttn" };
        let blocks = |v: Value, kind: &str| -> Result<Vec<bool>> {
            let names: Vec<String> = serde_json::from_value(v)?;
            ensure!(names.len() == n, "expected {n} {kind} blocks");
            names
                .into_iter()
                .map(|s| {
                    if s == format!("{prefix}{kind}Block2D") {
                        Ok(true)
                    } else {
                        ensure!(s == format!("{kind}Block2D"), "unsupported block {s}");
                        Ok(false)
                    }
                })
                .collect()
        };
        let down = blocks(take("down_block_types"), "Down")?;
        let up = blocks(take("up_block_types"), "Up")?;
        let affine = match take("use_linear_projection") {
            Value::Null => false,
            v => serde_json::from_value(v)?,
        };
        let channels: usize = serde_json::from_value(take("in_channels"))?;
        ensure!(
            channels > 0 && take("out_channels") == channels,
            "check latent and text widths"
        );
        let cross = if let Some(i) = inventory {
            let cross = usize::try_from(i.conditioning_width)?;
            ensure!(
                channels == usize::try_from(i.latent_channels)?
                    && take("cross_attention_dim") == cross,
                "check latent and text widths"
            );
            Some(cross)
        } else {
            ensure!(channels == 3, "DDIM image generation requires RGB channels");
            None
        };
        let addition = take("addition_embed_type");
        let dim = take("addition_time_embed_dim");
        let projection = take("projection_class_embeddings_input_dim");
        let extra = if xl {
            let d: usize = serde_json::from_value(dim)?;
            let p: usize = serde_json::from_value(projection)?;
            ensure!(
                addition == "text_time"
                    && (2..=65536).contains(&d)
                    && d.is_multiple_of(2)
                    && p > 6 * d,
                "invalid SDXL text_time dimensions"
            );
            let pooled = p - 6 * d;
            ensure!(
                inventory
                    .context("missing SDXL inventory")?
                    .components
                    .get(&Role::SecondTextEncoder)
                    .context("missing projected text encoder")?
                    .config["projection_dim"]
                    == pooled,
                "check pooled projection_dim against SDXL text_time input"
            );
            Some((d, pooled))
        } else {
            ensure!(
                addition.is_null() && dim.is_null() && projection.is_null(),
                "unexpected additional SD conditioning"
            );
            None
        };
        ensure!(
            fields.is_empty(),
            "unsupported UNet fields {:?}",
            fields.keys().collect::<Vec<_>>()
        );
        let time = widths[0] * 4;
        Ok(Self {
            frame_layout: None,
            mid_attention,
            widths,
            heads,
            depths,
            down,
            up,
            layers,
            groups,
            eps,
            affine,
            cross,
            channels,
            extra,
            time,
        })
    }
}
