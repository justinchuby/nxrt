use super::*;
use identity::*;

#[derive(Deserialize)]
pub(super) struct Config {
    #[serde(flatten)]
    pub video: serde_json::Map<String, serde_json::Value>,
    is_train_face: bool,
    #[serde(rename = "is_kps")]
    _keypoints: Option<bool>,
    cross_attn_interval: usize,
    cross_attn_dim_head: usize,
    cross_attn_num_heads: usize,
    #[serde(rename = "LFE_id_dim")]
    id: usize,
    #[serde(rename = "LFE_vit_dim")]
    vit: usize,
    #[serde(rename = "LFE_depth")]
    depth: usize,
    #[serde(rename = "LFE_dim_head")]
    head: usize,
    #[serde(rename = "LFE_num_heads")]
    heads: usize,
    #[serde(rename = "LFE_num_id_token")]
    tokens: usize,
    #[serde(rename = "LFE_num_querie")]
    queries: usize,
    #[serde(rename = "LFE_output_dim")]
    output: usize,
    #[serde(rename = "LFE_ff_mult")]
    mult: usize,
    #[serde(rename = "LFE_num_scale")]
    scales: usize,
    local_face_scale: f32,
}
impl Config {
    pub(super) fn bind(
        &self,
        b: &Bindings<'_, super::Config>,
        d: usize,
        vision_tokens: usize,
        norm: &impl Fn(&str, usize, f32) -> Result<LayerNorm>,
    ) -> Result<Identity> {
        let v = self.vit;
        let depth = b.config.num_layers;
        let interval = self.cross_attn_interval;
        ensure!(
            self.is_train_face
                && [
                    self.id,
                    v,
                    self.head,
                    self.heads,
                    self.tokens,
                    self.queries,
                    self.mult,
                    self.cross_attn_dim_head,
                    self.cross_attn_num_heads
                ]
                .into_iter()
                .all(|n| (1..=65536).contains(&n))
                && (1..=256).contains(&self.depth)
                && self.scales > 0
                && self.depth.is_multiple_of(self.scales)
                && self.output == d * 2 / 3
                && interval > 0
                && depth.is_multiple_of(interval)
                && vision_tokens > 0
                && self.local_face_scale.is_finite(),
            "unsupported ConsisID face configuration"
        );
        let root = "local_facial_extractor";
        let mapping = |name: &str, input, output| -> Result<_> {
            let p = format!("{root}.{name}");
            let stage = |i: usize, w| -> Result<_> {
                Ok((
                    b.linear(&format!("{p}.{i}"), w, v, true)?,
                    norm(&format!("{p}.{}", i + 1), v, 1e-5)?,
                ))
            };
            Ok(Mapping {
                stages: [stage(0, input)?, stage(3, v)?],
                output: b.linear(&format!("{p}.6"), v, output, true)?,
            })
        };
        let width = |a: usize, b| {
            a.checked_mul(b)
                .filter(|&w| w <= 1048576)
                .context("invalid identity projection width")
        };
        let attention = |p: String, q, k, h, heads| -> Result<_> {
            let w = width(h, heads)?;
            Ok(Perceiver {
                context: norm(&format!("{p}.norm1"), k, 1e-5)?,
                latent: norm(&format!("{p}.norm2"), q, 1e-5)?,
                query: b.linear(&format!("{p}.to_q"), q, w, false)?,
                kv: b.linear(&format!("{p}.to_kv"), k, w * 2, false)?,
                output: b.linear(&format!("{p}.to_out"), w, q, false)?,
                heads,
            })
        };
        let ff = width(v, self.mult)?;
        Ok(Identity {
            vision_tokens,
            queries: self.queries,
            id_tokens: self.tokens,
            id: mapping("id_embedding_mapping", self.id, width(v, self.tokens)?)?,
            vision: (0..self.scales)
                .map(|i| mapping(&format!("mapping_{i}"), v, v))
                .collect::<Result<_>>()?,
            latents: b.parameter(format!("{root}.latents"), &[1, self.queries, v])?,
            projection: b.parameter(format!("{root}.proj_out"), &[v, self.output])?,
            layers: (0..self.depth)
                .map(|i| -> Result<_> {
                    let p = format!("{root}.layers.{i}");
                    Ok((
                        attention(format!("{p}.0"), v, v, self.head, self.heads)?,
                        norm(&format!("{p}.1.0"), v, 1e-5)?,
                        Mlp::new(
                            b.linear(&format!("{p}.1.1"), v, ff, false)?,
                            b.linear(&format!("{p}.1.3"), ff, v, false)?,
                            Activation::GeluErf,
                        )?,
                    ))
                })
                .collect::<Result<_>>()?,
            cross: (0..depth / interval)
                .map(|i| {
                    attention(
                        format!("perceiver_cross_attention.{i}"),
                        d,
                        self.output,
                        self.cross_attn_dim_head,
                        self.cross_attn_num_heads,
                    )
                })
                .collect::<Result<_>>()?,
            interval,
            scale: self.local_face_scale,
        })
    }
}
