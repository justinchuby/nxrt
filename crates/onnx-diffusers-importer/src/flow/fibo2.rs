//! FIBO 2.0 image and editing profiles with masked Perceiver resampling.
use super::*;
use nxrt_mobius::nn::{Activation, GatedMlp, ProjectionPair};
use refined::{Injection, Projection, Refiner, ResampledFlow, ResamplerLayer};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    in_channels: usize,
    patch_size: usize,
    dim: usize,
    n_layers: usize,
    n_refiner_layers: usize,
    n_heads: usize,
    norm_eps: f32,
    cap_feat_dim: usize,
    injection_layer_ids: Vec<usize>,
    perceiver_num_layers: usize,
    min_num_gist_tokens: usize,
    max_num_gist_tokens: usize,
    gist_step: usize,
    gist_min_text_len: usize,
    gist_max_text_len: usize,
    rope_theta: f64,
    t_scale: f32,
    axes_dims: [usize; 3],
    axes_lens: [usize; 3],
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl Snapshot {
    fn counts(&self, len: usize) -> Vec<usize> {
        let lo = self.min_num_gist_tokens;
        let hi = self.max_num_gist_tokens;
        let step = self.gist_step as f64;
        let span = (self.gist_max_text_len - self.gist_min_text_len) as f64;
        (0..=len)
            .map(|n| {
                let ratio = (n.saturating_sub(self.gist_min_text_len) as f64 / span).min(1.);
                let raw = lo as f64 + ratio * (hi - lo) as f64;
                ((raw / step).ceil() as usize * self.gist_step).clamp(lo, hi)
            })
            .collect()
    }
}

/// Import a velocity predictor. Each optional context entry is [patch rows, patch columns].
pub fn import_fibo2(
    dir: &Path,
    g: FlowGeometry,
    contexts: &[[usize; 2]],
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "BriaFibo2Transformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let d = c.dim;
    let p = c.patch_size;
    let cap = c.cap_feat_dim;
    let max = c.max_num_gist_tokens;
    let head = d.checked_div(c.n_heads).context("zero FIBO heads")?;
    ensure!(
        d >= 24
            && hidden_width(c.axes_dims, head, c.n_heads)? == d
            && c.t_scale.is_finite()
            && c.t_scale > 0.
            && c.norm_eps.is_finite()
            && c.norm_eps > 0.,
        "invalid FIBO widths or scale"
    );
    ensure!(
        (1..=64).contains(&p)
            && [
                cap,
                c.in_channels,
                g.batch,
                g.text_tokens,
                max,
                c.gist_step,
                c.gist_max_text_len
            ]
            .iter()
            .all(|v| (1..=262144).contains(v))
            && (1..=max).contains(&c.min_num_gist_tokens)
            && c.gist_max_text_len > c.gist_min_text_len,
        "invalid FIBO geometry or gist bounds"
    );
    ensure!(
        [c.n_layers, c.n_refiner_layers, c.perceiver_num_layers]
            .iter()
            .all(|n| (1..=256).contains(n))
            && c.injection_layer_ids.len() <= c.n_layers,
        "invalid FIBO depth"
    );
    ensure!(
        contexts.len() <= 64
            && max + 1 + contexts.len() < c.axes_lens[0]
            && std::iter::once([g.rows, g.columns])
                .chain(contexts.iter().copied())
                .all(|[r, w]| (1..=c.axes_lens[1].min(65536)).contains(&r)
                    && (1..=c.axes_lens[2].min(65536)).contains(&w)),
        "image plane outside FIBO rotary grid"
    );
    let mut injection = vec![None; c.n_layers];
    for (index, &i) in c.injection_layer_ids.iter().enumerate() {
        ensure!(
            i < c.n_layers && injection[i].replace(index + 1).is_none(),
            "invalid or repeated text injection layer"
        );
    }
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |name: &str, i, o| b.linear(name, i, o, true);
    let norm = |key: &str, w| -> Result<_> {
        Ok(RmsNorm::new(
            b.parameter(format!("{key}.weight"), &[w])?,
            c.norm_eps,
            b.dtype,
        )?)
    };
    let proj = |n: &str, kv| -> Result<_> {
        let layer = |key: &str, i| b.linear(&format!("{n}.{key}"), i, d, false);
        Ok(Projection {
            stream: AttentionStream {
                query: layer("to_q", d)?,
                key: layer("to_k", kv)?,
                value: layer("to_v", kv)?,
                norms: Some(HeadNorm::Rms([
                    norm(&format!("{n}.norm_q"), head)?,
                    norm(&format!("{n}.norm_k"), head)?,
                ])),
            },
            output: layer("to_out.0", d)?,
        })
    };
    let mlp = |n: &str| -> Result<_> {
        let ff = d * 8 / 3 / 64 * 64;
        let up = |k| b.linear(&format!("{n}.w{k}"), d, ff, false);
        Ok(GatedMlp::new(
            ProjectionPair::separate(up(1)?, up(3)?)?,
            b.linear(&format!("{n}.w2"), ff, d, false)?,
            Activation::Silu,
        )?)
    };
    let block = |n: &str, bundle: Option<usize>| -> Result<_> {
        let norms = |stem: &str| -> Result<_> {
            Ok([
                norm(&format!("{n}.{stem}_norm1"), d)?,
                norm(&format!("{n}.{stem}_norm2"), d)?,
            ])
        };
        Ok(Refiner {
            modulation: linear(&format!("{n}.adaLN_modulation.0"), d.min(256), 4 * d)?,
            attention: proj(&format!("{n}.attention"), d)?,
            attn_norm: norms("attention")?,
            ff_norm: norms("ffn")?,
            mlp: mlp(&format!("{n}.feed_forward"))?,
            injection: bundle
                .map(|bundle| -> Result<_> {
                    Ok(Box::new(Injection {
                        bundle,
                        norm: norms("cross_attn")?,
                        attention: proj(&format!("{n}.cross_attention"), cap)?,
                        gate: b.parameter(format!("{n}.cross_attn_gate"), &[1])?,
                    }))
                })
                .transpose()?,
        })
    };
    let resampler = (0..c.perceiver_num_layers)
        .map(|i| {
            let n = format!("perceiver.layers.{i}");
            Ok(ResamplerLayer {
                cross: proj(&format!("{n}.cross_attention"), cap)?,
                local: proj(&format!("{n}.self_attention"), d)?,
                mlp: mlp(&format!("{n}.ffn"))?,
                norms: [
                    norm(&format!("{n}.cross_attn_norm"), d)?,
                    norm(&format!("{n}.self_attn_norm"), d)?,
                    norm(&format!("{n}.ffn_norm"), d)?,
                ],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let patch_width = c.in_channels * p * p;
    let graph = ResampledFlow {
        grid: JointGrid {
            batch: g.batch,
            text: g.text_tokens,
            rows: g.rows,
            columns: g.columns,
            heads: c.n_heads,
            axes: c.axes_dims,
        },
        patches: PatchGrid {
            batch: g.batch,
            channels: c.in_channels,
            extent: [g.rows * p, g.columns * p],
            patch: p,
            width: d,
            positions: PatchPositions::Rotary,
            kernel: b.parameter("x_embedder.weight".into(), &[d, patch_width])?,
            bias: b.parameter("x_embedder.bias".into(), &[d])?,
        },
        contexts: contexts.to_vec(),
        base: c.rope_theta,
        time: TimeEmbedding {
            features: TimeFeatures {
                width: 256,
                frequency_shift: 0.,
                max_period: 10000.,
                cosine_first: true,
            },
            input: linear("t_embedder.mlp.0", 256, 1024)?,
            output: linear("t_embedder.mlp.2", 1024, d.min(256))?,
            dtype: b.dtype,
        },
        time_scale: c.t_scale,
        caption_width: cap,
        queries: b.parameter("perceiver.latent_queries".into(), &[max, d])?,
        counts: c.counts(g.text_tokens),
        resampler,
        norm: norm("perceiver.norm_out", d)?,
        refiners: (0..c.n_refiner_layers)
            .map(|i| block(&format!("noise_refiner.{i}"), None))
            .collect::<Result<_>>()?,
        layers: injection
            .into_iter()
            .enumerate()
            .map(|(i, id)| block(&format!("layers.{i}"), id))
            .collect::<Result<_>>()?,
        final_scale: linear("final_layer.adaLN_modulation.1", d.min(256), d)?,
        output: linear("final_layer.linear", d, patch_width)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
