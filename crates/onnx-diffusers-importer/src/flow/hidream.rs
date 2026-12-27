//! HiDream image denoiser with layer-specific Llama captions.
use super::*;
use layered_moe::{Branch, Layer, LayeredFlow};
use nxrt_mobius::nn::{
    Activation, GatedMlp, Mlp, ProjectionPair, Routing, SelectedNormalization, SplitExpert,
    SplitRoutedMlp,
};
use refined::Projection;

#[derive(Clone, Copy)]
pub struct HiDreamGeometry {
    /// Packed image rows and columns and the T5 token count.
    pub grid: FlowGeometry,
    pub llama_tokens: usize,
    /// Number of available hidden states before layer selection.
    pub llama_states: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _name_or_path: Option<String>,
    _diffusers_version: Option<String>,
    patch_size: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    num_layers: usize,
    num_single_layers: usize,
    attention_head_dim: usize,
    num_attention_heads: usize,
    caption_channels: [usize; 2],
    text_emb_dim: usize,
    num_routed_experts: usize,
    num_activated_experts: usize,
    axes_dims_rope: [usize; 3],
    max_resolution: [usize; 2],
    llama_layers: Vec<i64>,
    #[serde(rename = "force_inference_output")]
    _force_inference_output: Option<bool>,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

impl Bindings<'_, Snapshot> {
    fn hidream_branch(&self, n: &str, d: usize, text: bool, routed: bool) -> Result<Branch> {
        let suffix = if text { "_t" } else { "" };
        let linear = |k: &str| self.linear(&format!("{n}.attn1.to_{k}{suffix}"), d, d, true);
        let norm = |k: &str| -> Result<_> {
            Ok(RmsNorm::new(
                self.parameter(format!("{n}.attn1.{k}_rms_norm{suffix}.weight"), &[d])?,
                1e-5,
                self.dtype,
            )?)
        };
        let (stem, f) = if text {
            ("ff_t", expert_width(4 * d))
        } else if routed {
            ("ff_i.shared_experts", expert_width(2 * d))
        } else {
            ("ff_i", expert_width(4 * d))
        };
        let w = |k, i, o| self.linear(&format!("{n}.{stem}.w{k}"), i, o, false);
        Ok(Branch {
            attention: Projection {
                stream: AttentionStream {
                    query: linear("q")?,
                    key: linear("k")?,
                    value: linear("v")?,
                    norms: Some(HeadNorm::AcrossRms([norm("q")?, norm("k")?])),
                },
                output: linear("out")?,
            },
            dense: GatedMlp::new(
                ProjectionPair::separate(w(1, d, f)?, w(3, d, f)?)?,
                w(2, f, d)?,
                Activation::Silu,
            )?,
        })
    }
    fn hidream_experts(
        &self,
        n: &str,
        d: usize,
        count: usize,
        selected: usize,
    ) -> Result<SplitRoutedMlp> {
        let f = expert_width(4 * d);
        let experts = (0..count)
            .map(|i| {
                let weight = |k, shape: &[usize]| {
                    self.parameter(format!("{n}.ff_i.experts.{i}.w{k}.weight"), shape)
                };
                Ok(SplitExpert {
                    gate: weight(1, &[f, d])?,
                    up: weight(3, &[f, d])?,
                    down: weight(2, &[d, f])?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SplitRoutedMlp::new(
            self.linear(&format!("{n}.ff_i.gate"), d, count, false)?,
            experts,
            Routing {
                selected,
                normalization: SelectedNormalization::None,
                output_scale: 1.,
            },
            Activation::Silu,
        )?)
    }
}
fn expert_width(d: usize) -> usize {
    (2 * d / 3).div_ceil(256) * 256
}

/// Bind a fixed image grid and two caption encoders to a single prediction.
pub fn import_hidream(
    dir: &Path,
    geometry: HiDreamGeometry,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "HiDreamImageTransformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let HiDreamGeometry {
        grid: g,
        llama_states,
        llama_tokens,
    } = geometry;
    let p = c.patch_size;
    let out = c.out_channels.unwrap_or(c.in_channels);
    let [t5, llama] = c.caption_channels;
    let experts = c.num_routed_experts;
    let d = hidden_width(
        c.axes_dims_rope,
        c.attention_head_dim,
        c.num_attention_heads,
    )?;
    ensure!(
        (1..=64).contains(&p)
            && c.num_layers <= 256
            && c.num_single_layers <= 256
            && c.num_layers + c.num_single_layers == c.llama_layers.len()
            && !c.llama_layers.is_empty()
            && experts <= 1024
            && (experts == 0 || (1..=experts).contains(&c.num_activated_experts))
            && [
                c.in_channels,
                out,
                t5,
                llama,
                c.text_emb_dim,
                g.rows,
                g.columns,
                g.batch,
                g.text_tokens,
                llama_states,
                llama_tokens,
                c.max_resolution[0],
                c.max_resolution[1]
            ]
            .iter()
            .all(|v| (1..=65536).contains(v)),
        "invalid HiDream geometry, caption depth or routing"
    );
    let slots = if g.rows == g.columns {
        g.rows * g.columns
    } else {
        c.max_resolution[0] * c.max_resolution[1] / (p * p)
    };
    ensure!(
        slots >= g.rows * g.columns,
        "image exceeds HiDream padding capacity"
    );
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let layer = |n: &str, i: usize, parts| -> Result<Layer> {
        let index = c.llama_layers[i];
        let count = llama_states as i64;
        ensure!(
            (-count..count).contains(&index),
            "invalid Llama layer index"
        );
        Ok(Layer {
            modulation: b.linear(&format!("{n}.adaLN_modulation.1"), d, d * parts, true)?,
            image: b.hidream_branch(n, d, false, experts > 0)?,
            routed: (experts > 0)
                .then(|| b.hidream_experts(n, d, experts, c.num_activated_experts))
                .transpose()?,
            caption: b.linear(&format!("caption_projection.{i}.linear"), llama, d, false)?,
            index: index.rem_euclid(count) as usize,
        })
    };
    let double = (0..c.num_layers)
        .map(|i| {
            let n = format!("double_stream_blocks.{i}.block");
            Ok((layer(&n, i, 12)?, b.hidream_branch(&n, d, true, false)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let single = (0..c.num_single_layers)
        .map(|i| {
            layer(
                &format!("single_stream_blocks.{i}.block"),
                i + c.num_layers,
                6,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = LayeredFlow {
        grid: JointGrid {
            batch: g.batch,
            text: g.text_tokens,
            rows: g.rows,
            columns: g.columns,
            heads: c.num_attention_heads,
            axes: c.axes_dims_rope,
        },
        patch: p,
        slots,
        image: b.linear("x_embedder.proj", p * p * c.in_channels, d, true)?,
        pooled: Mlp::new(
            b.linear(
                "p_embedder.pooled_embedder.linear_1",
                c.text_emb_dim,
                d,
                true,
            )?,
            b.linear("p_embedder.pooled_embedder.linear_2", d, d, true)?,
            Activation::Silu,
        )?,
        time: b.flow_time_features("t_embedder.timestep_embedder", d, 10000., true, 256)?,
        text: b.linear(
            &format!("caption_projection.{}.linear", c.llama_layers.len()),
            t5,
            d,
            false,
        )?,
        layer_tokens: llama_tokens,
        layer_count: llama_states,
        double,
        single,
        final_modulation: b.linear("final_layer.adaLN_modulation.1", d, 2 * d, true)?,
        output: b.linear("final_layer.linear", d, p * p * out, true)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
