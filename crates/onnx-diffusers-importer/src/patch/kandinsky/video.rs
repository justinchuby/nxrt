//! Regular attention with contiguous text and video positions.
use super::*;

pub struct Kandinsky5 {
    pub batch: usize,
    /// Latent duration, height and width before patching.
    pub extent: [usize; 3],
    pub text_tokens: usize,
    /// Divisors for temporal, row and column rotary positions.
    pub scale_factor: [f64; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VideoConfig {
    #[serde(flatten)]
    common: Common,
    in_text_dim: usize,
    in_text_dim2: usize,
    num_text_blocks: usize,
    visual_cond: bool,
    attention_type: String,
    attention_causal: Option<bool>,
    attention_local: Option<bool>,
    attention_glob: Option<bool>,
    attention_window: Option<usize>,
    #[serde(rename = "attention_P")]
    attention_p: Option<f64>,
    #[serde(rename = "attention_wT")]
    attention_wt: Option<usize>,
    #[serde(rename = "attention_wW")]
    attention_ww: Option<usize>,
    #[serde(rename = "attention_wH")]
    attention_wh: Option<usize>,
    attention_add_sta: Option<bool>,
    attention_method: Option<String>,
}
impl SourceProfile for VideoConfig {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl Kandinsky5 {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            "Kandinsky5Transformer3DModel".into(),
            config,
        )?;
        let c: VideoConfig =
            serde_json::from_value(source.config.clone()).context("Kandinsky 5 config")?;
        ensure!(
            c.attention_type == "regular"
                && ![
                    c.attention_causal,
                    c.attention_local,
                    c.attention_glob,
                    c.attention_add_sta
                ]
                .into_iter()
                .flatten()
                .any(|flag| flag)
                && [
                    c.attention_window,
                    c.attention_wt,
                    c.attention_wh,
                    c.attention_ww
                ]
                .into_iter()
                .all(|x| x.is_none())
                && c.attention_p.is_none()
                && c.attention_method.is_none(),
            "expected regular dense Kandinsky 5 attention"
        );
        ensure!(
            c.num_text_blocks <= 256
                && (1..=1024).contains(&self.text_tokens)
                && [c.in_text_dim, c.in_text_dim2]
                    .iter()
                    .all(|d| (1..=1048576).contains(d)),
            "invalid Kandinsky 5 text geometry"
        );
        let base = &c.common;
        let v = base.width()?;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let graph = Fused {
            raster: base.raster(
                &b,
                self.batch,
                self.extent,
                c.visual_cond,
                self.scale_factor,
            )?,
            video: Branch {
                time: Mlp::new(
                    b.linear("time_embeddings.in_layer", v.d, v.time, true)?,
                    b.linear("time_embeddings.out_layer", v.time, v.time, true)?,
                    Activation::Silu,
                )?,
                pooled: embedding(&b, "pooled_text_embeddings", c.in_text_dim2, v.time)?,
                text: embedding(&b, "text_embeddings", c.in_text_dim, v.d)?,
                layers: (0..c.num_text_blocks)
                    .map(|i| {
                        v.block(
                            &b,
                            &format!("text_transformer_blocks.{i}"),
                            true,
                            6,
                            BlockProfile::V5,
                        )
                    })
                    .collect::<Result<_>>()?,
                head: v.head,
            },
            layers: (0..base.num_visual_blocks)
                .map(|i| {
                    v.decoder_at(
                        &b,
                        &format!("visual_transformer_blocks.{i}"),
                        BlockProfile::V5,
                    )
                })
                .collect::<Result<_>>()?,
            audio: None,
            text_tokens: self.text_tokens,
            masked: false,
            token_types: None,
            tail: false,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}
