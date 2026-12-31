use super::*;
use serde_json::json;

pub(super) struct Motion {
    pub geometry: VideoUnet,
    pub heads: Vec<usize>,
    pub depths: Vec<usize>,
    pub capacity: usize,
    pub middle: Option<usize>,
}

pub(super) struct SpatioTemporal {
    pub geometry: VideoUnet,
    pub dim: usize,
    pub ids: usize,
}

enum Source<'a> {
    Image(&'a Inventory),
    Pixel,
    Video(VideoUnet, Option<&'a Inventory>),
    Audio,
    Lite,
}
pub(super) struct Config {
    pub lite: Option<lite::Settings>,
    pub audio: Option<audio::Routes>,
    pub temporal: Option<SpatioTemporal>,
    pub output_channels: usize,
    pub motion: Option<Motion>,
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

impl Motion {
    fn parse(
        geometry: VideoUnet,
        widths: &[usize],
        take: &mut impl FnMut(&str) -> Value,
    ) -> Result<Self> {
        let n = widths.len();
        let heads = per_stage(&take("motion_num_attention_heads"), n)?;
        let depths = per_stage(&take("temporal_transformer_layers_per_block"), n)?;
        let capacity: usize = serde_json::from_value(take("motion_max_seq_length"))?;
        ensure!(
            geometry.frames <= capacity && capacity <= 65536,
            "invalid motion position capacity"
        );
        for j in 0..n {
            ensure!(
                heads[j] > 0
                    && widths[j].is_multiple_of(heads[j])
                    && widths[j].is_multiple_of(2)
                    && (1..=64).contains(&depths[j]),
                "invalid motion head count or depth at level {j}"
            );
        }
        let middle_depth: usize =
            serde_json::from_value(take("temporal_transformer_layers_per_mid_block"))?;
        ensure!(
            (1..=64).contains(&middle_depth),
            "invalid temporal middle depth"
        );
        let middle =
            serde_json::from_value::<bool>(take("use_motion_mid_block"))?.then_some(middle_depth);
        Ok(Self {
            geometry,
            heads,
            depths,
            capacity,
            middle,
        })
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
        Self::read(c, Source::Image(i))
    }
    pub(super) fn with_adapter(
        i: &Inventory,
        adapter: &Value,
        geometry: VideoUnet,
    ) -> Result<Self> {
        let mut base = Self::parse(i)?;
        let mut fields = adapter
            .as_object()
            .context("expected MotionAdapter config")?
            .clone();
        for key in ["_class_name", "_diffusers_version", "_name_or_path"] {
            fields.remove(key);
        }
        let widths: Vec<usize> = serde_json::from_value(
            fields
                .remove("block_out_channels")
                .context("missing adapter block_out_channels")?,
        )?;
        ensure!(
            widths == base.widths,
            "MotionAdapter block_out_channels must match the base UNet"
        );
        let layers = fields
            .remove("motion_layers_per_block")
            .context("missing motion_layers_per_block")?;
        ensure!(
            per_stage(&layers, widths.len())?
                .iter()
                .all(|&n| n == base.layers),
            "MotionAdapter layers must match the base UNet"
        );
        ensure!(
            fields.remove("motion_norm_num_groups").unwrap_or(json!(32)) == base.groups,
            "MotionAdapter normalization groups must match the base UNet"
        );
        ensure!(
            fields
                .remove("conv_in_channels")
                .is_none_or(|v| v.is_null()),
            "MotionAdapter input convolution overrides are unsupported"
        );
        ensure!(
            fields
                .remove("motion_mid_block_layers_per_block")
                .is_none_or(|v| v == 1),
            "expected one motion middle block"
        );
        base.motion = Some(Motion::parse(geometry, &widths, &mut |name| {
            let key = match name {
                "temporal_transformer_layers_per_block" => "motion_transformer_layers_per_block",
                "temporal_transformer_layers_per_mid_block" => {
                    "motion_transformer_layers_per_mid_block"
                }
                other => other,
            };
            fields.remove(key).unwrap_or_else(|| {
                if key.starts_with("motion_transformer_layers_") {
                    json!(1)
                } else {
                    Value::Null
                }
            })
        })?);
        ensure!(
            fields.is_empty(),
            "unknown MotionAdapter fields {:?}",
            fields.keys().collect::<Vec<_>>()
        );
        Ok(base)
    }

    pub(super) fn pixel(c: &Value) -> Result<Self> {
        Self::read(c, Source::Pixel)
    }
    pub(super) fn video(c: &Value, geometry: VideoUnet) -> Result<Self> {
        Self::read(c, Source::Video(geometry, None))
    }
    pub(super) fn motion(c: &Value, geometry: VideoUnet, base: &Inventory) -> Result<Self> {
        Self::read(c, Source::Video(geometry, Some(base)))
    }
    pub(super) fn audio(c: &Value) -> Result<Self> {
        Self::read(c, Source::Audio)
    }
    pub(super) fn lite(c: &Value) -> Result<Self> {
        Self::read(c, Source::Lite)
    }
    fn read(c: &Value, source: Source<'_>) -> Result<Self> {
        let pixel = matches!(source, Source::Pixel);
        let dual = matches!(source, Source::Audio);
        let video = if let Source::Video(g, _) = source {
            Some(g)
        } else {
            None
        };
        let inventory = if let Source::Image(i) | Source::Video(_, Some(i)) = source {
            Some(i)
        } else {
            None
        };
        let xl = inventory.is_some_and(|i| i.pipeline == Pipeline::StableDiffusionXLPipeline);
        let mut fields = c.as_object().context("expected config object")?.clone();
        for key in [
            "_diffusers_version",
            "_name_or_path",
            "sample_size",
            "addition_embed_type_num_heads",
        ] {
            fields.remove(key);
        }
        ensure!(
            fields
                .remove("dropout")
                .is_none_or(|v| v.as_f64() == Some(0.)),
            "unsupported dropout"
        );
        let lite = if matches!(source, Source::Lite) {
            Some(lite::Settings::parse(&mut fields)?)
        } else {
            None
        };
        let temporal = if let Some(geometry) =
            video.filter(|_| c["_class_name"] == "UNetSpatioTemporalConditionModel")
        {
            let (dim, ids) = time_dimensions(&mut fields)?;
            if let Some(n) = fields.remove("num_frames") {
                ensure!(n.as_u64().is_some_and(|v| v > 0), "invalid num_frames");
            }
            Some(SpatioTemporal { geometry, dim, ids })
        } else {
            None
        };
        let svd = temporal.is_some();
        if video.is_some() && !svd {
            for key in [
                "reverse_motion_num_attention_heads",
                "reverse_temporal_transformer_layers_per_block",
            ] {
                ensure!(
                    fields.remove(key).is_none_or(|v| v.is_null()),
                    "unsupported {key}"
                );
            }
            ensure!(
                fields.remove("mid_block_layers").is_none_or(|v| v == 1),
                "expected one middle attention"
            );
        }
        let mid_attention = if pixel {
            for (key, expected) in [
                ("downsample_type", json!("conv")),
                ("upsample_type", json!("conv")),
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
                } else if lite.is_some() {
                    "DreamLiteUNetModel"
                } else if dual {
                    "AudioLDM2UNet2DConditionModel"
                } else if svd {
                    "UNetSpatioTemporalConditionModel"
                } else if video.is_some() {
                    "UNetMotionModel"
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
                } else if lite.is_some() {
                    "DreamLiteUNetMidBlock2DCrossAttn"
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
        let head_key = if video.is_some() {
            "num_attention_heads"
        } else {
            let h = take("num_attention_heads");
            ensure!(h.is_null() || h == false, "unsupported num_attention_heads");
            "attention_head_dim"
        };
        let mut heads = per_stage(&take(head_key), n).context(head_key)?;
        let depth = take("transformer_layers_per_block");
        let depths = if depth.is_null() {
            vec![1; n]
        } else {
            per_stage(&depth, n)?
        };
        let groups: usize = if svd {
            32
        } else {
            serde_json::from_value(take("norm_num_groups"))?
        };
        let eps: f32 = if svd {
            1e-5
        } else {
            serde_json::from_value(take("norm_eps"))?
        };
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
        let motion = if let Some(geometry) = video.filter(|_| !svd) {
            Some(Motion::parse(geometry, &widths, &mut take)?)
        } else {
            None
        };
        if motion.is_some() {
            let mid = take("transformer_layers_per_mid_block");
            ensure!(
                mid.is_null() || mid == depths[n - 1],
                "unsupported middle transformer depth"
            );
        }
        let suffix = if svd {
            "SpatioTemporal"
        } else if video.is_some() {
            "Motion"
        } else {
            "2D"
        };
        let prefix = if pixel { "Attn" } else { "CrossAttn" };
        let blocks = |v: Value, kind: &str| -> Result<Vec<bool>> {
            let names: Vec<String> = serde_json::from_value(v)?;
            ensure!(names.len() == n, "expected {n} {kind} blocks");
            names
                .into_iter()
                .map(|s| {
                    if s == format!("{prefix}{kind}Block{suffix}") {
                        Ok(true)
                    } else {
                        ensure!(s == format!("{kind}Block{suffix}"), "unsupported block {s}");
                        Ok(false)
                    }
                })
                .collect()
        };
        let down = blocks(take("down_block_types"), "Down")?;
        let up = blocks(take("up_block_types"), "Up")?;
        let affine = svd
            || match take("use_linear_projection") {
                Value::Null => false,
                v => serde_json::from_value(v)?,
            };
        let channels: usize = serde_json::from_value(take("in_channels"))?;
        let output_channels: usize = serde_json::from_value(take("out_channels"))?;
        ensure!(
            channels > 0
                && output_channels > 0
                && (svd || inventory.is_some_and(|i| i.inpaint) || output_channels == channels),
            "check latent and text widths"
        );
        let audio = if dual {
            Some(audio::Routes::parse(
                take("cross_attention_dim"),
                &down,
                &up,
            )?)
        } else {
            None
        };
        let cross = if dual {
            None
        } else if let Some(i) = inventory {
            let cross = usize::try_from(i.conditioning_width)?;
            ensure!(
                output_channels == usize::try_from(i.latent_channels)?
                    && take("cross_attention_dim") == cross,
                "check latent and text widths"
            );
            Some(cross)
        } else if video.is_some() || lite.is_some() {
            let d: usize = serde_json::from_value(take("cross_attention_dim"))?;
            ensure!((1..=65536).contains(&d), "invalid context width");
            Some(d)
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
            lite,
            audio,
            output_channels,
            temporal,
            motion,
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

pub(super) fn time_dimensions(
    fields: &mut serde_json::Map<String, Value>,
) -> Result<(usize, usize)> {
    let dim: usize = serde_json::from_value(
        fields
            .remove("addition_time_embed_dim")
            .context("missing time dimension")?,
    )?;
    let proj: usize = serde_json::from_value(
        fields
            .remove("projection_class_embeddings_input_dim")
            .context("missing additional projection width")?,
    )?;
    ensure!(
        (2..=65536).contains(&dim)
            && dim.is_multiple_of(2)
            && proj > 0
            && proj <= 65536
            && proj.is_multiple_of(dim),
        "invalid additional time dimensions"
    );
    Ok((dim, proj / dim))
}
