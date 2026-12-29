//! Single-image profiles sharing the joint projection and position contracts.
use super::*;
use nxrt_mobius::nn::{Activation, GatedMlp, Mlp, ProjectionPair};
use prefix::{PrefixBlock, PrefixFlow};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageConfig {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    patch_size: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    num_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    axes_dims_rope: [usize; 3],
    joint_attention_dim: Option<usize>,
    guidance_embeds: Option<bool>,
    zero_cond_t: Option<bool>,
    use_additional_t_cond: Option<bool>,
    use_layer3d_rope: Option<bool>,
    context_in_dim: Option<usize>,
    mlp_ratio: Option<usize>,
    eps: Option<f32>,
    causal_condition: Option<bool>,
}
impl SourceProfile for ImageConfig {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl Component {
    pub(super) fn qwen_flow(
        &self,
        kind: PackedImageModel,
        g: FlowGeometry,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let c: ImageConfig =
            serde_json::from_value(self.config.clone()).context("transformer/config.json")?;
        let prefix = kind == PackedImageModel::QwenImage21;
        let d = hidden_width(
            c.axes_dims_rope,
            c.attention_head_dim,
            c.num_attention_heads,
        )?;
        let eps = c.eps.unwrap_or(1e-6);
        ensure!(
            c._class_name == kind.class()
                && (1..=256).contains(&c.num_layers)
                && eps.is_finite()
                && eps > 0.,
            "invalid image transformer configuration"
        );
        let side = g.rows.max(g.columns);
        let context = if prefix {
            ensure!(
                c.joint_attention_dim.is_none()
                    && c.guidance_embeds.is_none()
                    && c.zero_cond_t.is_none()
                    && c.use_additional_t_cond.is_none()
                    && c.use_layer3d_rope.is_none(),
                "unexpected dual-stream options"
            );
            ensure!(
                g.text_tokens < 8192
                    && side <= 2048
                    && g.rows
                        .checked_mul(g.columns)
                        .is_some_and(|n| n.is_multiple_of(4)),
                "expected four image tokens per target slot and positions within the rotary table"
            );
            c.context_in_dim.context("missing context_in_dim")?
        } else {
            ensure!(
                c.context_in_dim.is_none()
                    && c.mlp_ratio.is_none()
                    && c.eps.is_none()
                    && c.causal_condition.is_none()
                    && ![
                        c.guidance_embeds,
                        c.zero_cond_t,
                        c.use_additional_t_cond,
                        c.use_layer3d_rope
                    ]
                    .contains(&Some(true)),
                "expected single-image dual-stream conditioning"
            );
            ensure!(
                side <= 8192 && g.text_tokens <= 4096 - side / 2,
                "image or text position exceeds rotary table"
            );
            c.joint_attention_dim
                .context("missing joint_attention_dim")?
        };
        let out = c.out_channels.unwrap_or(c.in_channels);
        ensure!(
            [out, c.in_channels, context]
                .into_iter()
                .all(|n| (1..=262144).contains(&n))
                && (1..=64).contains(&c.patch_size),
            "invalid packed channel geometry"
        );
        let area = c.patch_size * c.patch_size;
        let input = if prefix {
            area * c.in_channels
        } else {
            c.in_channels
        };
        let output = area * out;
        let grid = JointGrid {
            batch: g.batch,
            text: g.text_tokens,
            rows: g.rows,
            columns: g.columns,
            heads: c.num_attention_heads,
            axes: c.axes_dims_rope,
        };
        let inspected = self.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let linear = |key: &str, i, o| b.linear(key, i, o, !prefix);
        let stream = |name: &str, text| {
            b.flow_stream(
                &format!("{name}.attn"),
                text,
                d,
                c.attention_head_dim,
                Some(eps),
                !prefix,
            )
        };
        let image = linear("img_in", input, d)?;
        let time = b.flow_time("time_text_embed.timestep_embedder", d, 10000., !prefix)?;
        let key = if prefix {
            "txt_in.text_norm.weight"
        } else {
            "txt_norm.weight"
        };
        let text_norm = RmsNorm::new(b.parameter(key.into(), &[context])?, eps, b.dtype)?;
        let output = linear("proj_out", d, output)?;
        let graph = if prefix {
            let ff = c
                .mlp_ratio
                .unwrap_or(3)
                .checked_mul(d)
                .filter(|n| (1..=262144).contains(n))
                .context("invalid MLP ratio")?;
            let blocks = (0..c.num_layers)
                .map(|i| {
                    let n = format!("transformer_blocks.{i}");
                    Ok(PrefixBlock {
                        attention: stream(&n, false)?,
                        output: linear(&format!("{n}.attn.to_out.0"), d, d)?,
                        mlp: GatedMlp::new(
                            ProjectionPair::separate(
                                linear(&format!("{n}.img_mlp.gate_layer"), d, ff)?,
                                linear(&format!("{n}.img_mlp.proj"), d, ff)?,
                            )?,
                            linear(&format!("{n}.img_mlp.out"), ff, d)?,
                            Activation::Silu,
                        )?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            PrefixFlow {
                grid,
                image,
                time,
                text_width: context,
                text_norm,
                text: Mlp::new(
                    linear("txt_in.in_layer", context, d)?,
                    linear("txt_in.out_layer", d, d)?,
                    Activation::GeluTanh,
                )?,
                modulation: linear("modulation.1", d, 4 * d)?,
                blocks,
                final_scale: linear("norm_out.linear", d, d)?,
                output,
                epsilon: eps,
                zero_prefix_time: c.causal_condition.unwrap_or(true),
            }
            .build(budget)?
        } else {
            let dual = (0..c.num_layers)
                .map(|i| {
                    let n = format!("transformer_blocks.{i}");
                    let branch = |text: bool| -> Result<_> {
                        let (key, out) = if text {
                            ("txt", "to_add_out")
                        } else {
                            ("img", "to_out.0")
                        };
                        Ok(DualStream {
                            modulation: linear(&format!("{n}.{key}_mod.1"), d, 6 * d)?,
                            attention: stream(&n, text)?,
                            output: linear(&format!("{n}.attn.{out}"), d, d)?,
                            up: linear(&format!("{n}.{key}_mlp.net.0.proj"), d, 4 * d)?,
                            down: linear(&format!("{n}.{key}_mlp.net.2"), 4 * d, d)?,
                        })
                    };
                    Ok(DualBlock {
                        text: branch(true)?,
                        image: branch(false)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            FlowTransformer {
                grid,
                image,
                time,
                text: linear("txt_in", context, d)?,
                guidance: None,
                conditioning: FlowConditioning::Sigma {
                    text_norm: Some(text_norm),
                },
                activation: FlowActivation::GeluTanh,
                rotary_base: 10000.,
                positions: JointPositions::CenteredImage,
                dual,
                single: vec![],
                final_modulation: linear("norm_out.linear", d, 2 * d)?,
                output,
            }
            .build(budget)?
        };
        if prefix {
            return b.finish(graph, inspected, admission);
        }
        let last = format!("transformer_blocks.{}", c.num_layers - 1);
        b.finish_without_text_update(
            graph,
            inspected,
            admission,
            [
                format!("{last}.attn.to_add_out"),
                format!("{last}.txt_mlp.net.0.proj"),
                format!("{last}.txt_mlp.net.2"),
            ],
        )
    }
}
