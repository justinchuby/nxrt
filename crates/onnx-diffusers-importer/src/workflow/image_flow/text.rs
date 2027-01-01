//! Image flow prompt encoding and conditioning shared across denoising steps.
use super::program::MetaResult;
use super::sampling::{Components, bind};
use super::*;
use crate::tokenizer::TokenizerMode;
use nxrt_metadata::program::{
    Names,
    builder::{Body, Value as Handle},
};
use nxrt_mobius::builder::Input;
use nxrt_mobius::models::diffusion::policy;
use std::num::NonZeroUsize;

pub(super) struct Text {
    pub tokens: usize,
    pub assets: Vec<tokenizer::PromptTokenizer>,
    paired: Vec<(&'static str, usize)>,
    clips: Vec<(&'static str, &'static str, &'static str, &'static str)>,
    t5: Option<(&'static str, usize, String)>,
    video: bool,
    attention: bool,
    pub max_batch: usize,
}

fn declared(component: &Option<Declaration>, folder: &str, accepted: &[&str]) -> Result<String> {
    recipe::declared_class(
        folder,
        component
            .clone()
            .with_context(|| format!("missing {folder} declaration"))?,
        "transformers",
        accepted,
    )
}

fn concat(g: &mut GraphBuilder, x: &GraphValue, y: &GraphValue, axis: i64) -> Result<GraphValue> {
    Ok(g.ops().onnx(
        "Concat",
        &[x.into(), y.into()],
        &[("axis", Attribute::Int(axis))],
    )?)
}

fn caption_tower(
    root: &Path,
    index: &Index,
    o: &TokenPipelineOptions,
    admission: Arc<dyn ExternalMappingAdmission>,
    joint: usize,
) -> Result<CaptionTower> {
    let profile = index.profile;
    let sd3 = profile == Profile::Sd3;

    let default = match profile {
        Profile::Latte | Profile::PixArtAlpha => 120,
        Profile::PixArtSigma => 300,
        _ => 256,
    };
    let (enc, folder, expected, tokenizer, token_dir, asset, input) = if sd3 {
        (
            &index.text_encoder_3,
            "text_encoder_3",
            "T5EncoderModel",
            &index.tokenizer_3,
            "tokenizer_3",
            "tokenizer_3.json",
            "input_ids_3",
        )
    } else {
        (
            &index.text_encoder,
            "text_encoder",
            if profile == Profile::Aura {
                "UMT5EncoderModel"
            } else {
                "T5EncoderModel"
            },
            &index.tokenizer,
            "tokenizer",
            "tokenizer.json",
            "input_ids",
        )
    };
    CaptionSource {
        encoder: (root.join(folder), declared(enc, folder, &[expected])?),
        tokenizer: (
            root.join(token_dir),
            declared(tokenizer, token_dir, &["T5Tokenizer", "T5TokenizerFast"])?,
        ),
        input,
        asset,
        length: CaptionLength::Dynamic { default },
        mode: if profile.discrete() {
            TokenizerMode::LowercaseT5
        } else {
            TokenizerMode::T5
        },
    }
    .load(o, admission, joint)
}

pub(super) fn encode(
    root: &Path,
    index: &Index,
    model: &Component,
    o: &TokenPipelineOptions,
    admission: Arc<dyn ExternalMappingAdmission>,
    stages: &mut Vec<Stage>,
) -> Result<Text> {
    let limits = o.graph_limits;
    let cfg = o.config_limits;
    let rows = 2;
    let mut assets = Vec::new();
    let mut g = GraphBuilder::new(limits);
    let f = DataType::Float32;

    let mut towers = Vec::new();
    let mut t5 = None;
    let mut paired = Vec::new();

    let groups = g.symbol("groups")?;

    let mut attention = None;
    let profile = index.profile;
    let sd3 = profile == Profile::Sd3;
    let joint = usize::try_from(model.dimension(if profile.discrete() {
        "caption_channels"
    } else {
        "joint_attention_dim"
    })?)?;
    let absent = sd3
        && matches!(
            (&index.text_encoder_3, &index.tokenizer_3),
            (Some((None, None)), Some((None, None)))
        );
    let clips = if sd3 {
        let mut clip = |second: bool| -> Result<_> {
            let (folder, tok, enc, tokenizer, name, ids, asset, hidden, pool) = if second {
                (
                    "text_encoder_2",
                    "tokenizer_2",
                    &index.text_encoder_2,
                    &index.tokenizer_2,
                    "clip2",
                    "input_ids_2",
                    "tokenizer_2.json",
                    "second_hidden",
                    "second_pool",
                )
            } else {
                (
                    "text_encoder",
                    "tokenizer",
                    &index.text_encoder,
                    &index.tokenizer,
                    "clip",
                    "input_ids",
                    "tokenizer.json",
                    "first_hidden",
                    "first_pool",
                )
            };
            let class = declared(enc, folder, &["CLIPTextModelWithProjection"])?;
            let text = Component::read(root.join(folder), Role::TextEncoder, class, cfg)?;
            let width = usize::try_from(text.dimension("hidden_size")?)?;
            let seq = usize::try_from(text.dimension("max_position_embeddings")?)?;
            ensure!(
                (2..=MAX_TEXT_TOKENS / rows).contains(&seq),
                "invalid SD3 CLIP length"
            );
            let class = declared(tokenizer, tok, &["CLIPTokenizer"])?;
            let t = Component::read(root.join(tok), Role::Tokenizer, class, cfg)?;
            let v = text.dimension("vocab_size")?;
            assets.push(tokenizer::PromptTokenizer {
                file: asset,
                input: ids,
                component: name,
                unigram: false,
                vocab: usize::try_from(v)?,
                bytes: tokenizer::tokenizer_bytes(
                    &root.join(tok),
                    &t.config,
                    cfg,
                    v,
                    seq,
                    TokenizerMode::Clip,
                )?,
            });
            let tower = import_clip_text_conditioning(
                &root.join(folder),
                admission.clone(),
                ImportOptions {
                    graph_limits: limits,
                    context_limit: None,
                },
                Some(NonZeroUsize::MIN),
            )?;
            let projection = tower
                .projected_width
                .context("SD3 requires projected CLIP text encoders")?;
            ensure!(tower.max_sequence_length == seq, "inconsistent CLIP length");
            stages.push(Stage {
                name,
                graph: tower.graph,
                weights: tower.weights,
            });

            Ok((
                seq,
                width,
                projection,
                g.input(hidden, f, vec![groups, seq.into(), width.into()])?,
                g.input(pool, f, vec![groups, projection.into()])?,
                (name, ids, hidden, pool),
            ))
        };
        let (seq, w1, p1, h1, a, first) = clip(false)?;
        let (second_seq, w2, p2, h2, b, second) = clip(true)?;

        let pooled = usize::try_from(model.dimension("pooled_projection_dim")?)?;
        ensure!(
            seq == second_seq && p1.checked_add(p2) == Some(pooled),
            "inconsistent SD3 CLIP lengths or projection widths"
        );
        let pad = w1
            .checked_add(w2)
            .and_then(|w| joint.checked_sub(w))
            .context("CLIP width exceeds SD3 joint attention width")?;
        paired.extend([("input_ids", seq), ("input_ids_2", seq), ("clip_mask", seq)]);
        towers.extend([first, second]);
        let clips = concat(&mut g, &h1, &h2, 2)?;
        let pool = concat(&mut g, &a, &b, 1)?;
        let tail = if absent { seq } else { 0 };
        let mut context = clips;
        if pad != 0 || tail != 0 {
            context = g.ops().onnx(
                "Pad",
                &[
                    (&context).into(),
                    Input::Ints(&[0, 0, 0, 0, tail as i64, i64::try_from(pad)?]),
                ],
                &[],
            )?;
        }
        Some((context, pool, seq))
    } else {
        None
    };
    let (context, pool, tokens) = if absent {
        ensure!(o.t5_tokens.is_none(), "--t5-tokens requires a T5 tower");
        let (context, pool, seq) = clips.context("missing CLIP states")?;
        (context, Some(pool), 2 * seq)
    } else {
        let CaptionTower {
            tokenizer,
            len,
            default,
            stage,
            output,
        } = caption_tower(root, index, o, admission, joint)?;
        let input = tokenizer.input;
        assets.push(tokenizer);
        paired.push((input, len));
        t5 = Some((input, default, output));
        let graph = if profile.discrete() {
            policy::compact_caption_text(limits, len, tokenizer::T5_EOS)?
        } else {
            policy::caption_text(limits, len, tokenizer::T5_EOS, !sd3)?
        };
        stages.push(Stage::policy("padding", graph));
        let length = g.symbol("t5_length")?;
        stages.push(stage);
        let caption = g.input("caption", f, vec![groups, length, joint.into()])?;

        if let Some((context, pool, seq)) = clips {
            (
                concat(&mut g, &context, &caption, 1)?,
                Some(pool),
                seq + len,
            )
        } else {
            let mask = g.input("mask", DataType::Int64, vec![groups, length])?;
            let mask = g.ops().cast(&mask, f)?;

            if profile.discrete() {
                // Latte truncates both captions to the positive prompt's
                // visible length. Mask those same keys on the requested grid.
                attention = Some(if profile == Profile::Latte {
                    let shape = g.ops().shape(&mask)?;
                    let last =
                        g.ops()
                            .onnx("Gather", &[(&mask).into(), Input::Ints(&[-1])], &[])?;
                    g.ops()
                        .onnx("Expand", &[(&last).into(), (&shape).into()], &[])?
                } else {
                    mask
                });
                (caption, None, len)
            } else {
                // AuraFlow clears padding before projecting the caption.
                let mask = g
                    .ops()
                    .onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[-1])], &[])?;
                (g.ops().mul(&mask, &caption)?, None, len)
            }
        }
    };
    let max_batch = MAX_TEXT_TOKENS / rows / tokens;
    ensure!(o.batch <= max_batch, "caption batch exceeds token budget");
    let graph = policy::caption_groups(limits, &paired)?;
    stages.push(Stage::policy("caption_groups", graph));
    let video = profile == Profile::Latte;
    let indices = if video {
        None
    } else {
        let batch = g.input("batch", DataType::Int64, vec![])?;

        Some(policy::conditioning_rows(
            &mut g.ops(),
            &context,
            (&batch).into(),
        )?)
    };
    let mut repeat = |v: GraphValue| -> Result<_> {
        let Some(idx) = indices.as_ref() else {
            return Ok(v);
        };
        Ok(g.ops().onnx("Gather", &[(&v).into(), idx.into()], &[])?)
    };
    let context = repeat(context)?;
    let attention = attention.map(&mut repeat).transpose()?;
    let pool = pool.map(repeat).transpose()?;
    g.output("context", &context)?;
    if let Some(mask) = attention {
        g.output("attention", &mask)?;
    }
    if let Some(pool) = pool {
        g.output("pool", &pool)?;
    }
    stages.push(Stage::policy("join_text", g.finish()?));

    Ok(Text {
        tokens,
        assets,
        paired,
        clips: towers,
        t5,
        video,
        attention: profile.discrete(),
        max_batch,
    })
}

impl Text {
    pub(super) fn inputs(&self, body: &mut Body) -> MetaResult<Names<Handle>> {
        use nxrt_metadata::program::{Constant, Dim, Dtype, Scalar, TensorType};
        let mut args = Names::new();
        for &(key, n) in &self.paired {
            let shape = vec![Dim::Fixed(2), Dim::Fixed(n as u64)];
            let value = if key == "clip_mask" {
                body.constant(
                    key,
                    Constant {
                        dtype: Dtype::Int64,
                        shape,
                        fill: Scalar::Number(1.into()),
                    },
                )?
            } else {
                body.input(
                    key,
                    TensorType {
                        dtype: Dtype::Int64,
                        shape,
                    },
                )?
            };
            args.insert(key.into(), value);
        }
        if let Some((_, n, _)) = &self.t5 {
            args.insert(
                "t5_tokens".into(),
                body.input_spec(
                    "t5_tokens",
                    nxrt_metadata::program::Input {
                        dtype: Dtype::Int64,
                        shape: vec![],
                        default: Some(Scalar::Number((*n as u64).into())),
                        present_as: None,
                    },
                )?,
            );
        }
        Ok(args)
    }

    pub(super) fn condition(
        &self,
        body: &mut Body,
        parts: &Components,
        mut args: Names<Handle>,
        scale: &Handle,
        batch: &Handle,
    ) -> MetaResult<(Handle, Names<Handle>)> {
        let length = args.remove("t5_tokens");
        args.insert("scale".into(), scale.clone());
        let active = |key: &str| format!("active_{key}");
        let outputs =
            std::iter::once("enabled".into()).chain(self.paired.iter().map(|(key, _)| active(key)));
        let group = body.invoke(&parts["caption_groups"], args, outputs)?;
        let mut join = Names::new();
        if !self.video {
            join.insert("batch".into(), batch.clone());
        }
        if let (Some((key, _, out)), Some(length)) = (&self.t5, length) {
            let pad = body.invoke(
                &parts["padding"],
                bind([("input_ids", &group[&active(key)]), ("length", &length)]),
                ["tokens".into(), "mask".into()],
            )?;
            let text = body.invoke(
                &parts["t5"],
                bind([
                    ("input_ids", &pad["tokens"]),
                    ("attention_mask", &pad["mask"]),
                ]),
                [out.clone()],
            )?;
            join.insert("caption".into(), text[out].clone());
            if self.clips.is_empty() {
                join.insert("mask".into(), pad["mask"].clone());
            }
        }
        for &(stage, key, hidden, pool) in &self.clips {
            let clip = body.invoke(
                &parts[stage],
                bind([
                    ("input_ids", &group[&active(key)]),
                    ("attention_mask", &group["active_clip_mask"]),
                ]),
                ["hidden_states".into(), "text_embeds".into()],
            )?;
            join.extend(bind([
                (hidden, &clip["hidden_states"]),
                (pool, &clip["text_embeds"]),
            ]));
        }
        let mut ports = vec![("context", "encoder_hidden_states")];
        if self.attention {
            ports.push(("attention", "encoder_attention_mask"));
        }
        if !self.clips.is_empty() {
            ports.push(("pool", "pooled_projections"));
        }
        let result = body.invoke(
            &parts["join_text"],
            join,
            ports.iter().map(|(key, _)| (*key).into()),
        )?;
        Ok((
            group["enabled"].clone(),
            ports
                .into_iter()
                .map(|(from, to)| (to.into(), result[from].clone()))
                .collect(),
        ))
    }
}
