//! Krea 2 layered caption fusion and gated image flow.
use super::*;
use layered::{GatedBlock, LayeredCaption, LayeredFlow};
use nxrt_mobius::nn::{Activation, GatedMlp, Mlp, ProjectionPair};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    in_channels: usize,
    num_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    intermediate_size: usize,
    timestep_embed_dim: usize,
    text_hidden_dim: usize,
    num_text_layers: usize,
    text_num_attention_heads: usize,
    text_num_key_value_heads: usize,
    text_intermediate_size: usize,
    num_layerwise_text_blocks: usize,
    num_refiner_text_blocks: usize,
    axes_dims_rope: [usize; 3],
    rope_theta: f64,
    norm_eps: f32,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// Build a single packed prediction from layered text features and image tokens.
pub fn import_krea2(
    dir: &Path,
    g: FlowGeometry,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "Krea2Transformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = hidden_width(
        c.axes_dims_rope,
        c.attention_head_dim,
        c.num_attention_heads,
    )?;
    let text = c.text_hidden_dim;
    let time = c.timestep_embed_dim;
    ensure!(
        [
            g.batch,
            g.text_tokens,
            g.rows,
            g.columns,
            c.in_channels,
            c.intermediate_size,
            time,
            text,
            c.num_text_layers,
            c.text_num_attention_heads,
            c.text_num_key_value_heads,
            c.num_key_value_heads,
            c.text_intermediate_size
        ]
        .iter()
        .all(|n| (1..=262144).contains(n))
            && time.is_multiple_of(2)
            && (1..=256).contains(&c.num_layers)
            && c.num_layerwise_text_blocks <= 256
            && c.num_refiner_text_blocks <= 256,
        "invalid Krea 2 geometry or depth"
    );
    ensure!(
        text.is_multiple_of(c.text_num_attention_heads)
            && c.text_num_attention_heads
                .is_multiple_of(c.text_num_key_value_heads)
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads),
        "Krea 2 requires whole text and image query groups"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let norm = |n: &str, width| -> Result<_> {
        Ok(RmsNorm::new(
            b.parameter(format!("{n}.weight"), &[width])?,
            c.norm_eps,
            b.dtype,
        )?
        .with_scale_offset(1.)?)
    };
    let block = |n: &str, width: usize, heads: usize, kv_heads: usize, ff: usize| -> Result<_> {
        let head = width / heads;
        let kv = head * kv_heads;
        let proj = |name: &str, out| b.linear(&format!("{n}.attn.to_{name}"), width, out, false);
        let up = |name: &str| b.linear(&format!("{n}.ff.{name}"), width, ff, false);
        Ok(GatedBlock {
            norms: [
                norm(&format!("{n}.norm1"), width)?,
                norm(&format!("{n}.norm2"), width)?,
            ],
            attention: CaptionAttention {
                stream: AttentionStream {
                    query: proj("q", width)?,
                    key: proj("k", kv)?,
                    value: proj("v", kv)?,
                    norms: Some(HeadNorm::Rms([
                        norm(&format!("{n}.attn.norm_q"), head)?,
                        norm(&format!("{n}.attn.norm_k"), head)?,
                    ])),
                },
                output: proj("out.0", width)?,
            },
            gate: proj("gate", width)?,
            ff: GatedMlp::new(
                ProjectionPair::separate(up("gate")?, up("up")?)?,
                b.linear(&format!("{n}.ff.down"), ff, width, false)?,
                Activation::Silu,
            )?,
        })
    };
    let fusion = |kind: &str, count: usize| {
        (0..count)
            .map(|i| {
                block(
                    &format!("text_fusion.{kind}_blocks.{i}"),
                    text,
                    c.text_num_attention_heads,
                    c.text_num_key_value_heads,
                    c.text_intermediate_size,
                )
            })
            .collect::<Result<Vec<_>>>()
    };
    let blocks = (0..c.num_layers)
        .map(|i| {
            let n = format!("transformer_blocks.{i}");
            Ok((
                block(
                    &n,
                    d,
                    c.num_attention_heads,
                    c.num_key_value_heads,
                    c.intermediate_size,
                )?,
                b.parameter(format!("{n}.scale_shift_table"), &[6, d])?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let linear = |n: &str, i, o| b.linear(n, i, o, true);
    let mlp = |n: &str, i| -> Result<_> {
        Ok(Mlp::new(
            linear(&format!("{n}.linear_1"), i, d)?,
            linear(&format!("{n}.linear_2"), d, d)?,
            Activation::GeluTanh,
        )?)
    };
    let graph = LayeredFlow {
        grid: JointGrid {
            batch: g.batch,
            text: g.text_tokens,
            rows: g.rows,
            columns: g.columns,
            heads: c.num_attention_heads,
            axes: c.axes_dims_rope,
        },
        base: c.rope_theta,
        text: LayeredCaption {
            width: text,
            heads: c.text_num_attention_heads,
            layers: c.num_text_layers,
            layerwise: fusion("layerwise", c.num_layerwise_text_blocks)?,
            projector: b.parameter(
                "text_fusion.projector.weight".into(),
                &[1, c.num_text_layers],
            )?,
            refiners: fusion("refiner", c.num_refiner_text_blocks)?,
            norm: norm("txt_in.norm", text)?,
            projection: mlp("txt_in", text)?,
        },
        image: linear("img_in", c.in_channels, d)?,
        features: TimeFeatures {
            width: time,
            frequency_shift: 0.,
            max_period: 10000.,
            cosine_first: true,
        },
        time: mlp("time_embed", time)?,
        modulation: linear("time_mod_proj", d, 6 * d)?,
        blocks,
        final_table: b.parameter("final_layer.scale_shift_table".into(), &[2, d])?,
        norm: norm("final_layer.norm", d)?,
        output: linear("final_layer.linear", d, c.in_channels)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
