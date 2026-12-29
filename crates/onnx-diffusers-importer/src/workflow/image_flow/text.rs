//! Image flow prompt encoding and conditioning shared across denoising steps.
use super::*;
use crate::tokenizer::TokenizerMode;
use nxrt_mobius::builder::Input;
use std::num::NonZeroUsize;

pub(super) struct Text {
    pub tokens: usize,
    pub assets: PromptAssets,
    pub workflow: WorkflowBuilder,
    pub steps: Vec<WorkflowStep>,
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

struct CaptionTower {
    input: &'static str,
    asset: &'static str,
    bytes: Vec<u8>,
    vocab: usize,
    len: usize,
    stage: Stage,
    output: String,
}

fn caption_tower(
    root: &Path,
    index: &Index,
    o: &TokenPipelineOptions,
    admission: Arc<dyn ExternalMappingAdmission>,
    rows: usize,
    joint: usize,
) -> Result<CaptionTower> {
    let profile = index.profile;
    let sd3 = profile == Profile::Sd3;
    let cfg = o.config_limits;
    let limits = o.graph_limits;
    let default = match profile {
        Profile::Latte | Profile::PixArtAlpha => 120,
        Profile::PixArtSigma => 300,
        _ => 256,
    };
    let len = o.t5_tokens.map_or(default, NonZeroUsize::get);
    ensure!(
        (2..=512).contains(&len),
        "T5 length must be between 2 and 512"
    );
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
    let dir = root.join(folder);
    let class = declared(enc, folder, &[expected])?;
    let encoder = Component::read(dir.clone(), Role::TextEncoder, class, cfg)?;
    ensure!(
        encoder.dimension("d_model")? == joint as u64,
        "T5 width mismatch"
    );
    let tok = root.join(token_dir);
    let class = declared(tokenizer, token_dir, &["T5Tokenizer", "T5TokenizerFast"])?;
    let tokenizer = Component::read(tok.clone(), Role::Tokenizer, class, cfg)?;
    let vocab = usize::try_from(encoder.dimension("vocab_size")?)?;
    let bytes = tokenizer::tokenizer_bytes(
        &tok,
        &tokenizer.config,
        cfg,
        encoder.dimension("vocab_size")?,
        len,
        if profile.discrete() {
            TokenizerMode::LowercaseT5
        } else {
            TokenizerMode::T5
        },
    )?;
    let t5 = onnx_transformers_importer::import_t5_encoder_batch(
        &dir,
        admission,
        ImportOptions {
            graph_limits: limits,
            context_limit: NonZeroUsize::new(len),
        },
        (rows == 1).then_some(NonZeroUsize::MIN),
    )?;
    ensure!(
        t5.encoder.max_sequence_length == len,
        "T5 context shorter than requested"
    );

    Ok(CaptionTower {
        input,
        asset,
        bytes,
        vocab,
        len,
        output: t5.encoder.output_name,
        stage: Stage {
            name: "t5",
            graph: t5.encoder.graph,
            weights: t5.encoder_weights,
        },
    })
}

pub(super) fn encode(
    root: &Path,
    index: &Index,
    model: &Component,
    o: &TokenPipelineOptions,
    admission: Arc<dyn ExternalMappingAdmission>,
    mut wf: WorkflowBuilder,
    stages: &mut Vec<Stage>,
) -> Result<Text> {
    let limits = o.graph_limits;
    let cfg = o.config_limits;
    let rows = if o.guidance_scale.is_some() { 2 } else { 1 };
    let mut assets = Vec::new();
    let mut g = GraphBuilder::new(limits);
    let f = DataType::Float32;
    let mut feeds = Vec::new();
    let mut towers = Vec::new();
    let mut paired = Vec::new();
    let active = |name: &str| {
        if rows == 2 {
            format!("active_{name}")
        } else {
            name.to_owned()
        }
    };
    let groups = if rows == 2 {
        g.symbol("groups")?
    } else {
        1usize.into()
    };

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
            feeds.extend([(hidden, hidden), (pool, pool)]);
            Ok((
                seq,
                width,
                projection,
                g.input(hidden, f, vec![groups, seq.into(), width.into()])?,
                g.input(pool, f, vec![groups, projection.into()])?,
                invoke(
                    name,
                    [
                        ("input_ids", active(ids).as_str()),
                        ("attention_mask", active("clip_mask").as_str()),
                    ],
                    [("hidden_states", hidden), ("text_embeds", pool)],
                ),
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
        let ids = contract("int64", &[rows, seq])?;
        wf = wf
            .application_input("input_ids", "input_ids", ids.clone())
            .application_input("input_ids_2", "input_ids_2", ids.clone())
            .literal_input(
                "clip_mask",
                ids,
                LiteralValue::Elements(vec![ScalarValue::Integer(1); seq * rows]),
            );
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
            input,
            asset,
            bytes,
            vocab,
            len,
            stage,
            output,
        } = caption_tower(root, index, o, admission, rows, joint)?;
        assets.push(tokenizer::PromptTokenizer {
            file: asset,
            input,
            component: "t5",
            unigram: true,
            vocab,
            bytes,
        });
        let ids = contract("int64", &[rows, len])?;
        wf = wf.application_input(input, input, ids.clone());
        paired.push((input, len));
        let selected = active(input);
        let mask_name = if sd3 {
            active("t5_mask")
        } else {
            "t5_mask".to_owned()
        };
        if sd3 {
            paired.push(("t5_mask", len));
            // SD3 attends to the complete padded sequence.
            wf = wf.literal_input(
                "t5_mask",
                ids,
                LiteralValue::Elements(vec![ScalarValue::Integer(1); len * rows]),
            );
        } else {
            let mut mask = GraphBuilder::new(limits);
            let groups = if rows == 2 {
                mask.symbol("groups")?
            } else {
                1usize.into()
            };
            let ids = mask.input("ids", DataType::Int64, vec![groups, len.into()])?;
            let visible = mask
                .ops()
                .onnx("Greater", &[(&ids).into(), Input::I64(0)], &[])?;
            let valid = mask.ops().cast(&visible, DataType::Int64)?;
            mask.output("mask", &valid)?;
            stages.push(Stage::policy("padding", mask.finish()?));
            towers.push(invoke(
                "padding",
                [("ids", selected.as_str())],
                [("mask", "t5_mask")],
            ));
        };
        towers.push(invoke(
            "t5",
            [
                ("input_ids", selected.as_str()),
                ("attention_mask", mask_name.as_str()),
            ],
            [(output.as_str(), "caption")],
        ));
        stages.push(stage);
        let caption = g.input("caption", f, vec![groups, len.into(), joint.into()])?;
        feeds.push(("caption", "caption"));
        if let Some((context, pool, seq)) = clips {
            (
                concat(&mut g, &context, &caption, 1)?,
                Some(pool),
                seq + len,
            )
        } else {
            let mask = g.input("mask", DataType::Int64, vec![groups, len.into()])?;
            let mask = g.ops().cast(&mask, f)?;
            feeds.push(("mask", "t5_mask"));
            if profile.discrete() {
                // Latte truncates both captions to the positive prompt's
                // visible length. Mask those same keys on the fixed grid.
                attention = Some(if profile == Profile::Latte && rows == 2 {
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
    let mut steps = Vec::new();
    if rows == 2 {
        let graph = nxrt_mobius::models::diffusion::policy::caption_groups(limits, &paired)?;
        stages.push(Stage::policy("caption_groups", graph));
        let mut inputs = vec![("scale", "guidance_scale")];
        inputs.extend(paired.iter().map(|&(name, _)| (name, name)));
        let names = paired
            .iter()
            .map(|&(name, _)| active(name))
            .collect::<Vec<_>>();
        let mut outputs = vec![("enabled", "cfg_enabled")];
        outputs.extend(names.iter().map(|name| (name.as_str(), name.as_str())));
        steps.push(invoke("caption_groups", inputs, outputs));
    }
    steps.extend(towers);
    let video = profile == Profile::Latte;
    let indices = if video {
        None
    } else {
        let batch = g.input("batch", DataType::Int64, vec![])?;
        feeds.push(("batch", "actual_batch"));
        Some(nxrt_mobius::models::diffusion::policy::conditioning_rows(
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
    let mut outputs = vec![("context", "encoder_hidden_states")];
    if let Some(mask) = attention {
        g.output("attention", &mask)?;
        outputs.push(("attention", "encoder_attention_mask"));
    }
    if let Some(pool) = pool {
        g.output("pool", &pool)?;
        outputs.push(("pool", "pooled_projections"));
    }
    stages.push(Stage::policy("join_text", g.finish()?));
    steps.push(invoke("join_text", feeds, outputs));
    Ok(Text {
        tokens,
        workflow: wf,
        steps,
        max_batch,
        assets: PromptAssets {
            files: assets,
            copies: 1,
            guided: rows == 2,
        },
    })
}
