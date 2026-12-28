//! SD3 concatenates penultimate CLIP states along channels, then T5 along tokens.
use super::*;
use nxrt_mobius::builder::Input;
use std::num::NonZeroUsize;

pub(super) struct Text {
    pub tokens: usize,
    pub assets: PromptAssets,
    pub workflow: WorkflowBuilder,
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
    let mut assets = BTreeMap::new();
    let mut g = GraphBuilder::new(limits);
    let f = DataType::Float32;
    let mut feeds = Vec::new();
    let mut vocab = 0;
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
        if vocab == 0 {
            vocab = usize::try_from(v)?;
        }
        assets.insert(
            asset,
            tokenizer::tokenizer_bytes(&root.join(tok), &t.config, cfg, v, seq, false)?,
        );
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
            g.input(hidden, f, vec![rows.into(), seq.into(), width.into()])?,
            g.input(pool, f, vec![rows.into(), projection.into()])?,
            invoke(
                name,
                [("input_ids", ids), ("attention_mask", "clip_mask")],
                [("hidden_states", hidden), ("text_embeds", pool)],
            ),
        ))
    };
    let (seq, w1, p1, h1, a, first) = clip(false)?;
    let (second_seq, w2, p2, h2, b, second) = clip(true)?;
    let joint = usize::try_from(model.dimension("joint_attention_dim")?)?;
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
        )
        .step(first)
        .step(second);
    let clips = concat(&mut g, &h1, &h2, 2)?;
    let pool = concat(&mut g, &a, &b, 1)?;
    let absent = matches!(
        (&index.text_encoder_3, &index.tokenizer_3),
        (Some((None, None)), Some((None, None)))
    );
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
    let length = if absent {
        ensure!(o.t5_tokens.is_none(), "--t5-tokens requires a T5 tower");
        seq
    } else {
        let len = o.t5_tokens.map_or(256, NonZeroUsize::get);
        ensure!(
            (2..=512).contains(&len),
            "SD3 T5 length must be between 2 and 512"
        );
        let dir = root.join("text_encoder_3");
        let class = declared(&index.text_encoder_3, "text_encoder_3", &["T5EncoderModel"])?;
        let encoder = Component::read(dir.clone(), Role::TextEncoder, class, cfg)?;
        ensure!(
            encoder.dimension("d_model")? == joint as u64,
            "SD3 T5 width mismatch"
        );
        let tok = root.join("tokenizer_3");
        let class = declared(
            &index.tokenizer_3,
            "tokenizer_3",
            &["T5Tokenizer", "T5TokenizerFast"],
        )?;
        let tokenizer = Component::read(tok.clone(), Role::Tokenizer, class, cfg)?;
        assets.insert(
            "tokenizer_3.json",
            tokenizer::tokenizer_bytes(
                &tok,
                &tokenizer.config,
                cfg,
                encoder.dimension("vocab_size")?,
                len,
                true,
            )?,
        );
        let t5 = onnx_transformers_importer::import_t5_encoder_batch(
            &dir,
            admission,
            ImportOptions {
                graph_limits: limits,
                context_limit: NonZeroUsize::new(len),
            },
            NonZeroUsize::new(rows).context("missing T5 batch")?,
        )?;
        ensure!(
            t5.encoder.max_sequence_length == len,
            "T5 context shorter than requested"
        );
        let ids = contract("int64", &[rows, len])?;
        // SD3 does not mask the padded T5 tokens.
        wf = wf
            .application_input("input_ids_3", "input_ids_3", ids.clone())
            .literal_input(
                "t5_mask",
                ids,
                LiteralValue::Elements(vec![ScalarValue::Integer(1); len * rows]),
            )
            .step(invoke(
                "t5",
                [("input_ids", "input_ids_3"), ("attention_mask", "t5_mask")],
                [(t5.encoder.output_name.as_str(), "caption")],
            ));
        stages.push(Stage {
            name: "t5",
            graph: t5.encoder.graph,
            weights: t5.encoder_weights,
        });
        let caption = g.input("caption", f, vec![rows.into(), len.into(), joint.into()])?;
        feeds.push(("caption", "caption"));
        context = concat(&mut g, &context, &caption, 1)?;
        len
    };
    let tokens = seq + length;
    ensure!(
        tokens <= MAX_TEXT_TOKENS / rows / o.batch,
        "caption batch exceeds token budget"
    );
    let mut repeat = |v: GraphValue| -> Result<_> {
        if o.batch == 1 {
            return Ok(v);
        }
        let indices: Vec<i64> = (0..rows)
            .flat_map(|i| std::iter::repeat_n(i as i64, o.batch))
            .collect();
        Ok(g.ops()
            .onnx("Gather", &[(&v).into(), Input::Ints(&indices)], &[])?)
    };
    let context = repeat(context)?;
    let pool = repeat(pool)?;
    g.output("context", &context)?;
    g.output("pool", &pool)?;
    let mut outputs = vec![
        ("context", "encoder_hidden_states"),
        ("pool", "pooled_projections"),
    ];
    if rows == 2 {
        // Diffusers uses the positive prediction alone at scales <= 1.
        let scale = g.input("scale", f, vec![])?;
        let effective = g
            .ops()
            .onnx("Max", &[(&scale).into(), Input::F32(1.)], &[])?;
        g.output("effective_scale", &effective)?;
        feeds.push(("scale", "guidance_scale"));
        outputs.push(("effective_scale", "effective_scale"));
    }
    stages.push(Stage::policy("join_text", g.finish()?));
    wf = wf.step(invoke("join_text", feeds, outputs));
    Ok(Text {
        tokens,
        workflow: wf,
        assets: PromptAssets {
            files: assets,
            vocab,
            copies: 1,
            guided: rows == 2,
            flow: false,
        },
    })
}
