//! DreamLite uses compact KV projections and optional spatial self-attention.
use super::*;
use nxrt_mobius::{models::spatial_prompt_encoder::PromptAttention, nn::RmsNorm};
use serde_json::Map;

pub(super) struct Settings {
    pub down: Vec<bool>,
    pub up: Vec<bool>,
    pub ff: usize,
    pub middle: usize,
    pub separable: bool,
    kv: Option<usize>,
    normalize: bool,
    encoder: Option<usize>,
    time: Option<(usize, usize)>,
}
impl Settings {
    pub(super) fn parse(fields: &mut Map<String, Value>) -> Result<Self> {
        // Strip the family prefix for shared stage validation, retaining
        // the self-attention policy separately for each direction.
        let mut stages = |key: &str, kind: &str| -> Result<Vec<bool>> {
            let names = fields
                .get_mut(key)
                .and_then(Value::as_array_mut)
                .context("missing DreamLite blocks")?;
            names
                .iter_mut()
                .map(|v| {
                    let name = v
                        .as_str()
                        .and_then(|s| s.strip_prefix("DreamLite"))
                        .context("expected DreamLite block")?;
                    let spatial = name != format!("CrossAttnNoSelfAttn{kind}Block2D");
                    *v = Value::String(if spatial {
                        name.to_owned()
                    } else {
                        format!("CrossAttn{kind}Block2D")
                    });
                    Ok(spatial)
                })
                .collect()
        };
        let down = stages("down_block_types", "Down")?;
        let up = stages("up_block_types", "Up")?;
        let time = if fields
            .get("addition_embed_type")
            .is_some_and(|v| v == "time")
        {
            fields.remove("addition_embed_type");
            Some(config::time_dimensions(fields)?)
        } else {
            None
        };
        let encoder = if fields
            .get("encoder_hid_dim_type")
            .is_some_and(|v| v == "text_proj_rms")
        {
            fields.remove("encoder_hid_dim_type");
            let d: usize = serde_json::from_value(
                fields
                    .remove("encoder_hid_dim")
                    .context("missing encoder width")?,
            )?;
            ensure!((1..=65536).contains(&d), "invalid encoder width");
            Some(d)
        } else {
            None
        };
        ensure!(
            fields
                .remove("dropout")
                .is_none_or(|v| v.as_f64() == Some(0.)),
            "unsupported dropout"
        );
        let mut take = |k: &str| fields.remove(k).with_context(|| format!("missing {k}"));
        let kv: Option<usize> = serde_json::from_value(take("num_kv_heads")?)?;
        let middle: usize = serde_json::from_value(take("num_mid_layers")?)?;
        let ff: usize = serde_json::from_value(take("ff_mult")?)?;
        ensure!(
            (1..=64).contains(&middle) && (1..=64).contains(&ff),
            "invalid middle depth or feed-forward expansion"
        );
        let norm = take("qk_norm")?;
        ensure!(norm.is_null() || norm == "rms_norm", "unsupported qk_norm");
        Ok(Self {
            down,
            up,
            kv,
            middle,
            ff,
            normalize: !norm.is_null(),
            encoder,
            time,
            separable: serde_json::from_value(take("use_sep_conv")?)?,
        })
    }
    pub(super) fn attention(
        &self,
        b: &Bindings<'_, Config>,
        name: &str,
        c: usize,
        source: usize,
        heads: usize,
    ) -> Result<StreamAttention> {
        let kv = self.kv.unwrap_or(heads);
        ensure!(
            kv > 0 && heads.is_multiple_of(kv),
            "invalid num_kv_heads at {name}"
        );
        let d = c / heads;
        let norm = |key: &str| -> Result<_> {
            Ok(RmsNorm::new(
                b.parameter(format!("{name}.norm_{key}.weight"), &[d])?,
                1e-5,
                b.dtype,
            )?)
        };
        Ok(StreamAttention {
            projection: PromptAttention {
                query: b.linear(&format!("{name}.to_q"), c, c, false)?,
                key: b.linear(&format!("{name}.to_k"), source, kv * d, false)?,
                value: b.linear(&format!("{name}.to_v"), source, kv * d, false)?,
                output: b.linear(&format!("{name}.to_out.0"), c, c, true)?,
            },
            norms: if self.normalize {
                Some([norm("q")?, norm("k")?])
            } else {
                None
            },
        })
    }
}

impl Bindings<'_, Config> {
    pub(super) fn separable(&self, n: &str, input: usize, c: usize) -> Result<ResidualBlock> {
        let pair = |i, src, dst| -> Result<_> {
            let depth = format!("{n}.conv{i}.depthwise.weight");
            let point = format!("{n}.conv{i}.pointwise.weight");
            self.parameter(depth.clone(), &[src, 1, 3, 3])?;
            self.parameter(point.clone(), &[dst, src, 1, 1])?;
            Ok((depth, point))
        };
        Ok(ResidualBlock {
            norms: [1, 2].map(|i| self.norm(&format!("{n}.norm{i}"), self.config.eps)),
            convolutions: ResidualConvs::Separable([pair(1, input, 2 * c)?, pair(2, 2 * c, c)?]),
            time: Some(self.linear(
                &format!("{n}.time_emb_proj"),
                self.config.time,
                2 * c,
                true,
            )?),
            shortcut: (input != c)
                .then(|| self.conv(&format!("{n}.conv_shortcut"), input, c, 1, 1))
                .transpose()?,
        })
    }
}

pub struct DreamLite {
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    pub tokens: usize,
}
impl DreamLite {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<UnetGraph> {
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            "DreamLiteUNetModel".into(),
            config,
        )?;
        let c = Config::lite(&source.config)?;
        let l = c.lite.as_ref().context("missing DreamLite settings")?;
        let cross = c.cross.context("missing context width")?;
        let Self {
            batch,
            height,
            width,
            tokens,
        } = self;
        let input = l.encoder.unwrap_or(cross);
        check_geometry(&[batch, c.channels, height, width])?;
        check_geometry(&[batch, tokens, input])?;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let dtype = b.dtype;
        let mut g = GraphBuilder::new(budget);
        let sample = g.input(
            "sample",
            dtype,
            vec![batch.into(), c.channels.into(), height.into(), width.into()],
        )?;
        let step = g.input("timestep", dtype, vec![batch.into()])?;
        let (mut states, bias) = masked_context(&mut g, "", batch, tokens, input)?;
        if l.encoder.is_some() {
            let mut op = g.ops();
            states = b
                .linear("encoder_hid_proj.0", input, cross, true)?
                .forward(&mut op, states)?;
            states = RmsNorm::new(
                b.parameter("encoder_hid_proj.1.weight".into(), &[cross])?,
                1e-5,
                dtype,
            )?
            .forward(&mut op, states)?;
        }
        let extra = l
            .time
            .map(|(d, ids)| b.time_ids(&mut g, "time_ids", batch, d, ids))
            .transpose()?;
        let ctx = SpatialContext {
            tensors: &b.tensors,
            dtype,
        };
        let out = b.model()?.forward_with_contexts(
            &mut g.ops(),
            &ctx,
            &sample,
            step,
            &[EncoderContext {
                states: &states,
                bias: Some(&bias),
            }],
            extra.as_ref(),
        )?;
        g.output("noise_pred", &out)?;
        b.finish(g.finish()?, inspected, admission)
    }
}
