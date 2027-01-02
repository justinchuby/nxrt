use super::*;
use crate::application::{ApplicationModel, GeneratedTokens, GenerationView, InspectedModel};
use nxrt_ir::Dim::{Static, Symbolic};
use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
use nxrt_model_io::{ModelFormat, WeightExport, program};

use serde_json::json;

const DECL: &str = r#"
schema_version: v3
default: step
components:
  decoder: {graph: decoder.onnx}
programs:
  step:
    inputs:
      ids: {dtype: int64, shape: [1, n]}
      pos: {dtype: int64, shape: [1, n]}
      mask: {dtype: int64, shape: [1, total]}
      cache: {dtype: int64, shape: [1, past]}
    outputs:
      logits: {dtype: float32, shape: [1, n, 4]}
      cache: {dtype: int64, shape: [1, total]}
    body:
      - invoke:
          component: decoder
          inputs: {x: ids, prior: cache, positions: pos, attention: mask}
          outputs: {scores: row, next: history}
      - emit: {output: logits, value: row}
      - emit: {output: cache, value: history}
interfaces:
  projected:
    program: step
    inputs: {prompt: ids, offset: pos, visible: mask, prior: cache}
    outputs: {scores: logits, next: cache}
  generate:
    program: step
    contract: pkg.nxrt.text.generate@1
    parameters:
      tokenizer: text.json
      add_special: false
      parse_special: false
      ids: ids
      positions: pos
      mask: mask
      logits: logits
      feedback: matching_zero
      vocab_size: 4
      max_rows: 8
      stop_ids: [3]
      sampling: {select: greedy}
"#;

fn product(requirement: Requirement) -> Result<program::Product> {
    make_product(requirement, false)
}

fn make_product(requirement: Requirement, image: bool) -> Result<program::Product> {
    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let n = Symbolic(g.intern_symbol("n"));
    let past = Symbolic(g.intern_symbol("past"));
    let total = Symbolic(g.intern_symbol("total"));
    let mut port =
        |name: &str, len| g.create_named_value(name, DataType::Int64, vec![Static(1), len]);
    let x = port("x", n);
    let prior = port("prior", past);
    let pos = port("positions", n);
    let mask = port("attention", total);
    let next = port("next", total);
    let masked = port("masked", total);
    let current = port("current", n);
    for v in [x, prior, pos, mask] {
        g.add_input(v);
    }
    let scores = g.create_named_value("scores", DataType::Float32, vec![Static(1), n, Static(4)]);
    g.add_output(scores);
    g.add_output(next);
    let table = g.create_named_value("table", DataType::Float32, static_shape([4, 4]));
    let weights = [
        0f32, 2., 1., 0., 0., 0., 2., 1., 0., 1., 0., 2., 0., 0., 0., 2.,
    ];
    g.set_initializer(
        table,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![4, 4],
            weights.into_iter().flat_map(f32::to_le_bytes).collect(),
        ))),
    );
    // A one-pixel visual prompt selects a minimum table row. The later
    // logits still depend on the generated IDs and growing history.
    let indices = if image {
        let pixels = g.create_named_value("pixels", DataType::Uint8, static_shape([1, 1, 1, 3]));
        g.add_input(pixels);
        let flat = g.create_named_value("flat", DataType::Uint8, static_shape([1, 3]));
        let floats = g.create_named_value("channels", DataType::Float32, static_shape([1, 3]));
        let channel = g.create_named_value("channel", DataType::Int64, static_shape([1, 1]));
        g.insert_node(Node::new(
            NodeId(0),
            "Flatten",
            vec![Some(pixels)],
            vec![flat],
        ));
        let mut cast = Node::new(NodeId(1), "Cast", vec![Some(flat)], vec![floats]);
        cast.attributes.insert("to".into(), Attribute::Int(1));
        g.insert_node(cast);
        let mut arg = Node::new(NodeId(2), "ArgMax", vec![Some(floats)], vec![channel]);
        arg.attributes.insert("axis".into(), Attribute::Int(1));
        g.insert_node(arg);
        Some(channel)
    } else {
        None
    };
    let rows = if image {
        g.create_named_value("rows", DataType::Int64, vec![Static(1), n])
    } else {
        current
    };
    let mut ops = vec![
        ("Concat", prior, x, next),
        ("Mul", next, mask, masked),
        ("GatherElements", masked, pos, current),
    ];
    if let Some(channel) = indices {
        let gain = g.create_named_value("gain", DataType::Int64, vec![Static(1), n]);
        g.add_input(gain);
        let scaled = g.create_named_value("scaled", DataType::Int64, vec![Static(1), n]);
        ops.push(("Mul", current, gain, scaled));
        ops.push(("Max", scaled, channel, rows));
    }
    ops.push(("Gather", table, rows, scores));
    for (index, (op, a, b, y)) in ops.into_iter().enumerate() {
        let mut node = Node::new(
            NodeId((index + if image { 3 } else { 0 }) as _),
            op,
            vec![Some(a), Some(b)],
            vec![y],
        );
        if matches!(op, "Concat" | "GatherElements") {
            node.attributes.insert("axis".into(), Attribute::Int(1));
        }
        g.insert_node(node);
    }
    let tokenizer = json!({"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2,"end":3},"unk_token":"a"}});
    let source = if image {
        DECL.replace(
            "      ids: {dtype:",
            "      gain: {dtype: int64, shape: [1, n], default: 1}\n      photo: {dtype: uint8, shape: [1, 1, 1, 3]}\n      ids: {dtype:",
        )
        .replace("inputs: {x: ids", "inputs: {gain: gain, pixels: photo, x: ids")
        .replace("inputs: {prompt: ids", "inputs: {gain: gain, photo: photo, prompt: ids")
    } else {
        DECL.into()
    };
    let mut doc = parse(&source, Limits::default())?.document().clone();
    doc.interfaces.get_mut("generate").unwrap().requirement = requirement;
    let mut sample = doc.interfaces["generate"].clone();
    sample.parameters.as_mut().unwrap().insert(
        "sampling".into(),
        json!({"select":"categorical","seed":42,"stages":[{"top_k":2},{"temperature":4}]}),
    );
    doc.interfaces.insert("sample".into(), sample);
    doc.interfaces.get_mut("generate").unwrap().parameters.as_mut().unwrap().insert(
        "chat".into(),
        json!({"template":"prompts/dialog.jinja","tool_template":"prompts/tool.jinja","bos_token":"b","add_special":false,"parse_special":false}),
    );
    let template = if image {
        doc.interfaces.remove("sample");
        doc.interfaces
            .get_mut("generate")
            .unwrap()
            .parameters
            .as_mut()
            .unwrap()
            .get_mut("chat")
            .unwrap()["rgb"] = json!("photo");
        "{% for m in messages %}{% if m.content is string %}{{ m.content }} {% else %}{% for p in m.content %}{% if p.type == 'image' %}b {% else %}{{ p.text }} {% endif %}{% endfor %}{% endif %}{% endfor %}"
    } else {
        "{{ bos_token }} {% if add_generation_prompt %}{{ messages[0].content }}{% endif %}"
    };
    ModelAssembly::new(
        "decoder",
        ComponentArtifact::from_graph(g),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .asset("prompts/tool.jinja", b"{{ tools[0].name }}".to_vec().into())?
    .asset("text.json", tokenizer.to_string().into_bytes().into())?
    .asset("prompts/dialog.jinja", template.as_bytes().to_vec().into())?
    .finish_program_in(doc.check(Limits::default())?, &NativeDrivers)
    .map_err(Into::into)
}

#[test]
fn chat_pixels_are_scoped_to_the_turn_and_match_one_user_slot() -> Result<()> {
    use nxrt_model_io::{ChatMessage, TemplateContentPart as Part};
    let product = make_product(Requirement::Required, true)?;
    let mut model = ApplicationModel::from_product(&product, Default::default(), None)?;
    let wrong = Tensor::from_raw(DataType::Uint8, vec![1, 1, 2, 3], &[0; 6])?;
    assert!(
        model
            .generator("generate")?
            .with_image(Arc::new(wrong))
            .is_err()
    );
    let question = ChatMessage::user("")
        .with_content_parts(vec![Part::Image, Part::Text { text: "a".into() }]);
    let mut messages = vec![question.clone()];
    let rgb =
        |bytes: &[u8]| Tensor::from_raw(DataType::Uint8, vec![1, 1, 1, 3], bytes).map(Arc::new);
    let red = rgb(&[255, 0, 0])?;
    let green = rgb(&[0, 255, 0])?;
    let mut ask = |pixels, history: &[ChatMessage]| -> Result<Vec<u32>> {
        let mut generator = model.generator("generate")?.with_image(pixels)?;
        let ids = generator.encode_chat(history, None, chat_limits())?;
        assert_eq!(ids.len(), history.len() + 1);
        Ok(generator
            .generate(&ids, 3, Default::default(), BUDGET, &|| false)?
            .selected)
    };
    assert_eq!(ask(red.clone(), &messages)?, [1, 2, 3]);
    assert_eq!(ask(green.clone(), &messages)?, [2, 3]);
    messages.push(ChatMessage::assistant("b"));
    messages.push(ChatMessage::user("a"));
    assert_eq!(ask(red.clone(), &messages)?, [1, 2, 3]);
    assert_eq!(ask(green.clone(), &messages)?, [2, 3]);
    messages.push(question);
    assert!(ask(red.clone(), &messages).is_err());
    assert!(ask(red.clone(), &[ChatMessage::user("a")]).is_err());
    assert_eq!(Arc::strong_count(&red), 1);
    let mut fresh = model.generator("generate")?;
    assert!(
        fresh
            .encode_chat(&messages[..1], None, chat_limits())
            .is_err()
    );
    assert!(
        fresh
            .generate(&[1], 1, Default::default(), BUDGET, &|| false)
            .is_err()
    );
    Ok(())
}

#[test]
fn image_only_generation_requires_an_explicit_media_stream() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("photo.nxrtpackage");
    let product = make_product(Requirement::Required, true)?;
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let error = InspectedModel::inspect(&path, Default::default())?
        .check_text_generation()
        .unwrap_err();
    assert!(format!("{error:#}").contains("image"), "{error:#}");
    let Err(error) = crate::application::decoder::DecoderRunner::open(&path, Default::default())
    else {
        bail!("text decoder accepted an image-only package")
    };
    assert!(format!("{error:#}").contains("image"), "{error:#}");
    Ok(())
}

#[test]
fn decoder_requires_an_unambiguous_view_and_validates_custom_selection() -> Result<()> {
    use crate::application::decoder::DecoderRunner;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("multiple.nxrtpackage");
    let product = product(Requirement::Optional)?;
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let Err(error) = DecoderRunner::open(&path, Default::default()) else {
        bail!("decoder silently chose between two generation views")
    };
    let message = format!("{error:#}");
    for expected in ["step", "named token stream", "sample", "generate"] {
        assert!(message.contains(expected), "{message}");
    }

    struct Fixed(u32);
    impl crate::Sampler for Fixed {
        fn name(&self) -> &str {
            "forced"
        }
        fn sample(
            &mut self,
            logits: &[f32],
            context: &crate::ProcessorContext,
            _: &crate::ProcessorAllocationScope,
        ) -> u32 {
            assert_eq!(logits.len(), 4);
            assert_eq!(context.step, context.generated_tokens.len());
            if context.step == 0 {
                assert!(context.generated_text.is_empty());
                self.0
            } else {
                assert_eq!(context.generated_text, "c");
                3
            }
        }
    }
    let mut model = ApplicationModel::from_product(&product, Default::default(), None)?;
    let mut generator = model.generator("generate")?;
    let invalid = generator
        .generate_text(&[0], 2, Some(Box::new(Fixed(4))), BUDGET)
        .unwrap_err();
    assert!(format!("{invalid:#}").contains("outside vocabulary"));
    assert_eq!(
        generator
            .generate_text(&[0], 2, Some(Box::new(Fixed(2))), BUDGET)?
            .as_str(),
        "c"
    );
    assert_eq!(
        generator.generate_text(&[0], 3, None, BUDGET)?.as_str(),
        "b c"
    );
    Ok(())
}

fn chat_limits() -> nxrt_model_io::TemplateLimits {
    nxrt_model_io::TemplateLimits {
        max_output_bytes: 128.try_into().unwrap(),
        max_operations: 4096.try_into().unwrap(),
    }
}

fn exercise(mut model: ApplicationModel) -> Result<Vec<GeneratedTokens>> {
    let mut answers = vec![];
    assert!(model.generator("unknown").is_err());
    for key in ["generate", "sample"] {
        let mut generator = model.generator(key)?;
        assert_eq!(generator.encode("a")?, [0]);
        let messages = [nxrt_model_io::ChatMessage::user("a")];
        let chat = generator.encode_chat(&messages, None, chat_limits());
        if key == "generate" {
            assert_eq!(chat?, [1, 0]);
            let media = nxrt_model_io::ChatMessage::user("")
                .with_content_parts(vec![nxrt_model_io::TemplateContentPart::Image]);
            assert!(
                generator
                    .encode_chat(&[media], None, chat_limits())
                    .is_err()
            );
            assert_eq!(
                generator.encode_chat(&messages, Some(r#"[{"name":"c"}]"#), chat_limits())?,
                [2]
            );
            let mut tiny = chat_limits();
            tiny.max_output_bytes = std::num::NonZeroUsize::MIN;
            assert!(generator.encode_chat(&messages, None, tiny).is_err());
            tiny = chat_limits();
            tiny.max_operations = std::num::NonZeroU64::MIN;
            assert!(generator.encode_chat(&messages, None, tiny).is_err());
        } else {
            assert!(chat.unwrap_err().to_string().contains("parameters.chat"));
        }
        let no_work = Budget {
            instructions: 0,
            events: 0,
            bytes: 0,
        };
        assert_eq!(
            generator.generate(&[1, 0], 0, Default::default(), no_work, &|| false)?,
            GeneratedTokens {
                selected: vec![],
                consumed: 0,
                stopped: false
            }
        );
        let mut run = |ids: &[u32], limit, request, cancel: &dyn Fn() -> bool| {
            generator.generate(ids, limit, request, BUDGET, cancel)
        };
        assert!(run(&[], 0, Default::default(), &|| false).is_err());
        assert!(run(&[0; 9], 0, Default::default(), &|| false).is_err());
        assert!(run(&[4], 0, Default::default(), &|| false).is_err());
        assert!(run(&[0], 0, Default::default(), &|| true).is_err());
        assert!(run(&[0, 1], usize::MAX, Default::default(), &|| false).is_err());
        assert!(run(&[0], 9, Default::default(), &|| false).is_err());
        assert!(run(&[4], 1, Default::default(), &|| false).is_err());
        let count = std::cell::Cell::new(0);
        assert!(
            run(&[1, 0], 6, Default::default(), &|| {
                count.set(count.get() + 1);
                count.get() > 3
            })
            .is_err()
        );
        let answer = run(&[1, 0], 6, Default::default(), &|| false)?;
        assert_eq!(answer, run(&[1, 0], 6, Default::default(), &|| false)?);
        assert_eq!(answer.consumed, 1 + answer.selected.len());
        let greedy = run(
            &[1, 0],
            6,
            SelectionRequest {
                sampling: Some(json!({"select":"greedy"})),
                ..Default::default()
            },
            &|| false,
        )?;
        assert_eq!(
            greedy,
            GeneratedTokens {
                selected: vec![1, 2, 3],
                stopped: true,
                consumed: 4
            }
        );
        if key == "generate" {
            assert_eq!(answer, greedy);
        } else {
            assert_ne!(answer, greedy);
        }
        answers.push(answer);
    }
    Ok(answers)
}
#[test]
fn generation_reopens_moved_archive_with_both_selection_policies() -> Result<()> {
    const REOPEN: &str = "NXRT_TEST_GENERATION_REOPEN";
    if let Some(path) = std::env::var_os(REOPEN) {
        let inspected = crate::application::InspectedModel::inspect(
            std::path::Path::new(&path),
            Default::default(),
        )?;
        let selection = inspected.resolve(None, None)?;
        assert_eq!(selection.descriptor().entry.as_deref(), Some("step"));
        let reopened = selection.prepare_application()?;
        println!("generated={:?}", exercise(reopened)?);
        return Ok(());
    }
    let product = product(Requirement::Optional)?;
    let expected = exercise(ApplicationModel::from_product(
        &product,
        Default::default(),
        None,
    )?)?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("original.nxrtpackage");
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    drop(product);
    let moved = tmp.path().join("moved.nxrtpackage");
    std::fs::rename(path, &moved)?;
    let child = std::process::Command::new(std::env::current_exe()?)
        .args([
            "generation_reopens_moved_archive_with_both_selection_policies",
            "--nocapture",
        ])
        .env(REOPEN, &moved)
        .current_dir(tmp.path())
        .output()?;
    ensure!(child.status.success(), "reader failed: {child:?}");
    let stdout = String::from_utf8(child.stdout)?;
    assert!(
        stdout.contains(&format!("generated={expected:?}")),
        "{stdout}"
    );
    Ok(())
}

#[test]
fn binding_chat_json_preserves_utf8_and_rejects_incomplete_turns() -> Result<()> {
    use crate::application::{ChatMessage, TokenPrompt};
    let parse = |messages: &str| {
        TokenPrompt::chat_json(messages, None, chat_limits(), std::num::NonZeroUsize::MIN)
    };
    for broken in ["{", "{}", r#"[{"role":"user"}]"#, r#"[{"content":"a"}]"#] {
        let error = parse(broken).err().expect("invalid turn");
        assert!(format!("{error:#}").contains("role and content"));
    }
    let TokenPrompt::Chat { messages, .. } =
        parse(r#"[{"role":"user","content":"你好🌞\n\"a\""},{"role":"assistant","content":"k"}]"#)?
    else {
        bail!("expected chat input")
    };
    assert_eq!(
        messages,
        [
            ChatMessage::user("你好🌞\n\"a\""),
            ChatMessage::assistant("k")
        ]
    );
    Ok(())
}

#[test]
fn chat_assets_are_confined_and_checked_before_publication() -> Result<()> {
    let doc = DECL.replace("tokenizer: text.json", "tokenizer: text.json\n      chat: {template: ../dialog.jinja, add_special: false, parse_special: false}");
    let error = parse(&doc, Limits::default()).err().unwrap();
    assert!(format!("{error:#}").contains("chat.template"));
    let binding = nxrt_metadata::program::generation::Chat {
        rgb: None,
        template: "dialog.jinja".into(),
        tool_template: None,
        tool_protocol: None,
        add_special: false,
        parse_special: false,
        bos_token: None,
        eos_token: None,
    };
    for source in [b"{{".as_slice(), b" ", &[0xff]] {
        let error = program::generation_template(
            &binding,
            &[(binding.template.clone(), source.to_vec().into())].into(),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("dialog.jinja"));
    }
    Ok(())
}

#[test]
fn reject_invalid_generation_bindings_before_execution() -> Result<()> {
    for (text, why) in [
        (
            DECL.replace("value: history", "value: cache"),
            "graph result",
        ),
        (DECL.replace("[1, past]", "[1, total]"), "ambiguous"),
        (
            DECL.replace("[1, past]", "[1, past], default: 0"),
            "feedback inputs",
        ),
        (
            DECL.replace(
                "pos: {dtype: int64, shape: [1, n]}",
                "pos: {dtype: int64, shape: [1, n], default: 0}",
            ),
            "required",
        ),
        (
            DECL.replace("positions: pos\n", "positions: ids\n"),
            "distinct",
        ),
        (
            DECL.replace("select: greedy", "select: greedy, stages: [{top_k: 1}]"),
            "stages[0]",
        ),
        (DECL.replace("stop_ids: [3]", "stop_ids: [4]"), "stop_ids"),
    ] {
        let doc = parse(&text, Limits::default())?;
        let doc = doc.document();
        let error = NativeDrivers
            .driver(
                generation::CONTRACT,
                &doc.interfaces["generate"],
                &doc.programs,
            )
            .unwrap_err();
        assert!(error.to_string().contains(why), "{error}");
    }
    Ok(())
}

#[test]
fn disabled_generation_keeps_direct_and_projected_calls_on_one_model() -> Result<()> {
    use crate::application::TensorEntry;
    let disabled = || crate::EngineConfig {
        disabled_workflow_drivers: [generation::CONTRACT.to_owned()].into(),
        ..Default::default()
    };
    let optional = product(Requirement::Optional)?;
    let mut model = ApplicationModel::from_product(&optional, disabled(), None)?;
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("disabled.nxrtpackage");
    program::write(
        &optional,
        &archive,
        ModelFormat::Binary,
        WeightExport::External,
    )?;
    let invalid = || crate::EngineConfig {
        disabled_workflow_drivers: ["pkg.nxrt.text.generate".into()].into(),
        ..Default::default()
    };
    for error in [
        InspectedModel::inspect(&archive, invalid()).err(),
        ApplicationModel::from_product(&optional, invalid(), None).err(),
        ApplicationModel::open_tensors(&archive, invalid(), TensorEntry::Program("step".into()))
            .err(),
    ] {
        let message = format!("{:#}", error.expect("reject an unversioned driver"));
        assert!(message.contains("pkg.nxrt.text.generate") && message.contains("@revision"));
    }
    InspectedModel::inspect(&archive, Default::default())?.check_text_generation()?;
    let error = InspectedModel::inspect(&archive, disabled())?
        .check_text_generation()
        .unwrap_err();
    assert!(
        format!("{error:#}").contains(generation::CONTRACT),
        "{error:#}"
    );
    let inspection = InspectedModel::inspect(&archive, disabled())?;
    let selected = inspection.resolve(None, None)?;
    assert!(
        matches!(&selected.descriptor().generation["generate"],GenerationView::Unavailable{reason} if reason.contains(generation::CONTRACT))
    );
    let mut opened = selected.prepare_application()?;
    let entry = TensorEntry::Program("step".into());
    let projection = TensorEntry::Projection("projected".into());
    let feeds = |keys: [&str; 4]| -> Result<Names<Tensor>> {
        Ok([
            (keys[0].into(), Tensor::from_i64(&[1, 1], &[0])?),
            (keys[1].into(), Tensor::from_i64(&[1, 1], &[0])?),
            (keys[2].into(), Tensor::from_i64(&[1, 1], &[1])?),
            (keys[3].into(), Tensor::from_i64(&[1, 0], &[])?),
        ]
        .into())
    };
    let mut restricted = ApplicationModel::from_product(
        &optional,
        Default::default(),
        Some(TensorEntry::Projection("projected".into())),
    )?;
    drop(optional);
    std::fs::remove_file(archive)?;
    for app in [&mut model, &mut opened] {
        let error = app.generator("generate").err().unwrap();
        assert!(
            format!("{error:#}").contains(generation::CONTRACT),
            "{error:#}"
        );
        let raw = app.call(
            &entry,
            feeds(["ids", "pos", "mask", "cache"])?,
            BUDGET,
            &|| false,
        )?;
        let projected = app.call(
            &projection,
            feeds(["prompt", "offset", "visible", "prior"])?,
            BUDGET,
            &|| false,
        )?;
        assert_eq!(raw.values["logits"].to_vec_f32(), [0., 2., 1., 0.]);
        assert_eq!(
            projected.values["scores"].to_vec_f32(),
            raw.values["logits"].to_vec_f32()
        );
    }
    assert!(restricted.generator("generate").is_err());
    assert!(
        restricted
            .call(
                &entry,
                feeds(["ids", "pos", "mask", "cache"])?,
                BUDGET,
                &|| false
            )
            .is_err()
    );
    let required = product(Requirement::Required)?;
    let required_path = dir.path().join("required.nxrtpackage");
    program::write(
        &required,
        &required_path,
        ModelFormat::Binary,
        WeightExport::External,
    )?;
    let rejected = InspectedModel::inspect(&required_path, disabled())?;
    assert!(rejected.descriptors().iter().all(|d|matches!(&d.availability,crate::application::Availability::Unavailable{reason,..} if reason.contains(generation::CONTRACT))));
    assert!(
        rejected
            .resolve(Some("projected"), Some(("nxrt.projection", 1)))
            .is_err()
    );
    let error = ApplicationModel::from_product(&required, disabled(), None)
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains(generation::CONTRACT),
        "{error:#}"
    );
    Ok(())
}

#[test]
fn token_stream_holds_credit_cancels_and_replays_on_one_prepared_model() -> Result<()> {
    use crate::application::{
        StreamOutcome, StreamRun, StreamRunner, TokenEvent, TokenStream,
        transport::{Delivery, Limits as QueueLimits},
    };
    fn next(run: &mut StreamRun<TokenStream>) -> Delivery<TokenEvent, StreamOutcome> {
        loop {
            let epoch = run.control.epoch();
            match run.output.try_next() {
                Delivery::Pending => run.control.wait(epoch),
                value => return value,
            }
        }
    }
    let product = product(Requirement::Optional)?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("generation.nxrtpackage");
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let expected = exercise(ApplicationModel::from_product(
        &product,
        Default::default(),
        None,
    )?)?;
    drop(product);
    let source = path.clone();
    let mut runner = StreamRunner::prepare(
        move || ApplicationModel::open(&source, Default::default()),
        None,
    )?;
    std::fs::remove_file(path)?;
    let request = |key: &str| TokenStream {
        rendering: Default::default(),
        interface: key.to_owned(),
        prompt: crate::application::TokenPrompt::Ids(vec![1, 0]),
        limit: 6,
        selection: Default::default(),
        step: Some(BUDGET),
        output: QueueLimits {
            bytes: std::mem::size_of::<TokenEvent>().try_into().unwrap(),
            items: std::num::NonZeroUsize::MIN,
        },
    };
    let mut invalid = request("generate");
    invalid.output.bytes = std::num::NonZeroUsize::MIN;
    assert!(runner.start(invalid).is_err());
    let mut invalid = request("generate");
    invalid.selection.sampling = Some(json!({"select":"unknown"}));
    assert!(runner.start(invalid).is_err());
    let chat = |max_tokens: usize| crate::application::TokenPrompt::Chat {
        image: None,
        messages: vec![nxrt_model_io::ChatMessage::user("a")],
        tools_json: None,
        limits: chat_limits(),
        max_tokens: max_tokens.try_into().unwrap(),
    };
    let mut invalid = request("generate");
    invalid.limit = 0;
    invalid.selection.sampling = Some(json!({"select":"unknown"}));
    assert!(runner.start(invalid).is_err());
    let mut empty = request("generate");
    empty.limit = 0;
    empty.prompt = chat(2);
    empty.rendering = crate::application::TokenRendering::WithPrompt;
    empty.output.bytes = std::num::NonZeroUsize::MIN;
    empty.step = Some(Budget {
        instructions: 0,
        events: 0,
        bytes: 0,
    });
    let mut run = runner.start(empty)?;
    assert!(matches!(next(&mut run), Delivery::Terminal(outcome)
        if matches!(*outcome, StreamOutcome::Completed)));
    assert_eq!(run.control.metrics().output.accepted, 0);
    assert!(matches!(run.output.try_next(), Delivery::End));
    let mut too_long = request("generate");
    too_long.prompt = chat(1);
    assert!(runner.start(too_long).is_err());
    let mut small = request("generate");
    small.rendering = crate::application::TokenRendering::Generated;
    let mut rejected = runner.start(small)?;
    assert!(matches!(next(&mut rejected), Delivery::Terminal(outcome)
        if matches!(&*outcome, StreamOutcome::Failed(e) if e.to_string().contains("token event"))));
    let mut rendered = request("generate");
    rendered.rendering = crate::application::TokenRendering::Generated;
    rendered.prompt = chat(2);
    let peak = std::mem::size_of::<TokenEvent>() + 3;
    rendered.output.bytes = peak.try_into()?;
    let mut run = runner.start(rendered)?;
    for (id, text) in [(1, "b"), (2, "b c"), (3, "b c")] {
        let Delivery::Publication(event) = next(&mut run) else {
            bail!("missing rendered token {id}")
        };
        assert_eq!(event.token, id);
        assert_eq!(event.text.as_deref(), Some(text));
        assert_eq!(event.stopped, id == 3);
    }
    assert!(matches!(next(&mut run), Delivery::Terminal(outcome)
        if matches!(*outcome, StreamOutcome::Completed)));
    assert_eq!(run.control.metrics().output.peak_bytes, peak);
    let mut story = request("generate");
    story.rendering = crate::application::TokenRendering::WithPrompt;
    story.output.bytes = (std::mem::size_of::<TokenEvent>() + 7).try_into()?;
    let mut run = runner.start(story)?;
    for (i, text) in ["b a b", "b a b c", "b a b c"].into_iter().enumerate() {
        let Delivery::Publication(event) = next(&mut run) else {
            bail!("missing story event {i}")
        };
        assert_eq!(event.text.as_deref(), Some(text));
        assert_eq!(event.feedback_bytes, (i + 2) * 8);
        assert_eq!(event.changed, i < 2);
        assert_eq!(event.stopped, i == 2);
    }
    assert!(matches!(next(&mut run), Delivery::Terminal(outcome)
        if matches!(*outcome, StreamOutcome::Completed)));
    let mut blocked = runner.start(request("generate"))?;
    let Delivery::Publication(held) = next(&mut blocked) else {
        bail!("expected the first token")
    };
    assert_eq!((held.token, held.consumed, held.stopped), (1, 2, false));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while blocked.control.metrics().output.blocked_attempts == 0 {
        ensure!(
            std::time::Instant::now() < deadline,
            "producer never blocked on the held lease"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(blocked.control.metrics().output.accepted, 1);
    assert!(runner.start(request("generate")).is_err());
    assert!(runner.call(|_| Ok(())).is_err());
    blocked.control.cancel();
    assert!(
        matches!(next(&mut blocked),Delivery::Terminal(outcome) if matches!(*outcome,StreamOutcome::Cancelled))
    );
    assert_eq!(held.token, 1);
    drop(held);
    assert_eq!(
        runner.call(|model| model.generator("generate")?.encode("a"))?,
        [0]
    );
    for (key, answer) in ["generate", "sample"].into_iter().zip(expected) {
        for _ in 0..2 {
            let mut run = runner.start(request(key))?;
            for (i, &id) in answer.selected.iter().enumerate() {
                let Delivery::Publication(event) = next(&mut run) else {
                    bail!("missing token {i}")
                };
                assert_eq!(
                    *event,
                    TokenEvent {
                        text: None,
                        elapsed: event.elapsed,
                        feedback_bytes: (i + 2) * 8,
                        changed: false,
                        token: id,
                        consumed: i + 2,
                        stopped: answer.stopped && i + 1 == answer.selected.len()
                    }
                );
            }
            assert!(
                matches!(next(&mut run),Delivery::Terminal(outcome) if matches!(*outcome,StreamOutcome::Completed))
            );
            let output = run.control.metrics().output;
            assert_eq!(output.accepted as usize, answer.selected.len());
            assert_eq!(output.peak_items, 1);
            assert_eq!(output.peak_bytes, std::mem::size_of::<TokenEvent>());
        }
    }
    Ok(())
}

#[test]
fn inspected_finite_owner_interleaves_views_and_token_streams() -> Result<()> {
    use crate::application::{
        StreamOutcome, StreamRunner, TokenStream,
        transport::{Delivery, Limits as QueueLimits},
    };
    let product = product(Requirement::Optional)?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("shared.nxrtpackage");
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let inspection = InspectedModel::inspect(&path, Default::default())?;
    let descriptors: serde_json::Value = serde_json::from_str(&inspection.describe_json()?)?;
    assert_eq!(
        descriptors[0]["generation"]["sample"]["sampling"]["seed"],
        42
    );
    assert_eq!(descriptors[0]["generation"]["generate"]["chat"], true);
    assert_eq!(descriptors[0]["generation"]["sample"]["chat"], false);
    assert!(descriptors[1].get("generation").is_none());
    let selected = inspection.resolve(None, None)?;
    assert!(matches!(
        &selected.descriptor().generation["generate"],
        GenerationView::NeedsPreparation {
            max_rows: 8,
            feedback_bytes_per_row: Some(8),
            vocab_size: 4,
            ..
        }
    ));
    let mut worker = StreamRunner::prepare(move || selected.prepare_finite(), None)?;
    std::fs::remove_file(path)?;
    let call = |model: &mut crate::application::FiniteModel| {
        let x = Tensor::from_i64(&[1, 1], &[0])?;
        let mask = Tensor::from_i64(&[1, 1], &[1])?;
        let empty = Tensor::from_i64(&[1, 0], &[])?;
        let outputs = model.run_projection(
            "projected",
            &[
                ("prompt", &x),
                ("offset", &x),
                ("visible", &mask),
                ("prior", &empty),
            ],
            &["scores"],
        )?;
        Ok(outputs[0].to_vec_f32())
    };
    let expected = worker.call(call)?;
    assert_eq!(expected, [0., 2., 1., 0.]);
    for key in ["generate", "sample"] {
        let mut run = worker.start_tokens(TokenStream {
            rendering: crate::application::TokenRendering::Generated,
            interface: key.into(),
            prompt: crate::application::TokenPrompt::Ids(vec![0]),
            limit: 3,
            selection: Default::default(),
            step: Some(BUDGET),
            output: QueueLimits {
                items: std::num::NonZeroUsize::MIN,
                bytes: 128.try_into()?,
            },
        })?;
        let mut tokens = vec![];
        loop {
            let epoch = run.control.epoch();
            match run.output.try_next() {
                Delivery::Pending => run.control.wait(epoch),
                Delivery::Publication(event) => tokens.push(event.token),
                Delivery::End => bail!("token stream ended without an outcome"),
                Delivery::Terminal(outcome) => {
                    assert!(matches!(*outcome, StreamOutcome::Completed));
                    break;
                }
            }
        }
        if key == "generate" {
            assert_eq!(tokens, [1, 2, 3]);
        }
        assert!(!tokens.is_empty());
        assert_eq!(worker.call(call)?, expected);
    }
    Ok(())
}

#[test]
#[ignore = "set NXRT_TINY_STORIES to the pinned model.onnx and text.json directory"]
fn tiny_stories_mobile_program() -> Result<()> {
    use crate::application::{
        StreamOutcome, StreamRunner, TokenPrompt, TokenRendering, TokenStream,
        transport::{Delivery, Limits as QueueLimits},
    };
    let assets = std::path::PathBuf::from(std::env::var("NXRT_TINY_STORIES")?);
    let tmp = tempfile::tempdir()?;
    for leaf in ["model.onnx", "text.json"] {
        std::fs::copy(assets.join(leaf), tmp.path().join(leaf))?;
    }
    std::fs::copy(
        "../../mobile/catalog/workflows/tiny/inference_metadata.json",
        tmp.path().join("inference_metadata.json"),
    )?;
    let selected = InspectedModel::inspect(tmp.path(), Default::default())?.resolve(None, None)?;
    let GenerationView::NeedsPreparation {
        feedback_bytes_per_row: Some(stride),
        ..
    } = selected.descriptor().generation["generate"]
    else {
        bail!("missing feedback estimate")
    };
    assert_eq!(stride, 4096);
    let mut worker = StreamRunner::prepare(move || selected.prepare_finite(), None)?;
    let mut run = worker.start_tokens(TokenStream {
        interface: "generate".into(),
        rendering: TokenRendering::WithPrompt,
        prompt: TokenPrompt::Text {
            prompt: "Once upon a time".into(),
            max_tokens: 64.try_into()?,
        },
        limit: 32,
        selection: Default::default(),
        step: None,
        output: QueueLimits {
            items: std::num::NonZeroUsize::MIN,
            bytes: 4096.try_into()?,
        },
    })?;
    let mut story = String::new();
    let mut count = 0;
    loop {
        let epoch = run.control.epoch();
        match run.output.try_next() {
            Delivery::Pending => run.control.wait(epoch),
            Delivery::Publication(event) => {
                assert_eq!(event.consumed, 4 + count);
                assert_eq!(event.feedback_bytes, event.consumed * stride);
                story = event
                    .text
                    .as_deref()
                    .context("missing snapshot")?
                    .to_owned();
                count += 1;
            }
            Delivery::Terminal(outcome) => {
                ensure!(matches!(*outcome, StreamOutcome::Completed), "{outcome:?}");
                break;
            }
            Delivery::End => bail!("missing outcome"),
        }
    }
    assert!(
        story.starts_with("Once upon a time, there was a little girl"),
        "{story}"
    );
    assert_eq!(count, 32);
    Ok(())
}

#[test]
fn greedy_reduction_routes_only_single_rows_to_the_decoder_owner() -> Result<()> {
    use crate::native_decode::{HostPlacement, HostPlacementRun};
    struct Reducer;
    impl HostPlacementRun for Reducer {
        fn greedy_token(&self, logits: &Tensor) -> Result<Option<u32>> {
            let row = logits.try_as_slice_f32().unwrap();
            ensure!(row.iter().all(|x| x.is_finite()), "invalid device scores");
            Ok(Some(crate::sampling::sample_greedy(row)))
        }
        fn commit(&self, _: &Graph, _: &crate::ProcessorAllocationScope) -> Result<()> {
            unreachable!()
        }
        fn has_prefill_work(&self, _: &Graph, _: std::num::NonZeroUsize) -> Result<bool> {
            unreachable!()
        }
        fn worker_policy(&self) -> Arc<dyn HostPlacement> {
            unreachable!()
        }
    }
    let resources = nxrt_session::ExecutionProviderOrder::new(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::new()?,
    ))
    .into();
    let mut rt = ProgramRuntime::from_product(
        &product(Requirement::Optional)?,
        &["step"],
        &resources,
        &Names::new(),
        Names::new(),
        HostTensorAllocator::standalone(),
    )?;
    let row = Tensor::from_f32(&[1, 1, 4], &[0., 2., 2., 0.])?;
    assert_eq!(rt.greedy_token("step", &row)?, None);
    rt.placements.insert("decoder".into(), Box::new(Reducer));
    assert_eq!(rt.greedy_token("step", &row)?, Some(1));
    assert_eq!(
        rt.greedy_token("step", &Tensor::from_f32(&[1, 2, 4], &[1.; 8])?)?,
        None
    );
    assert!(
        rt.greedy_token("step", &Tensor::from_f32(&[1, 1, 4], &[f32::NAN; 4])?)
            .is_err()
    );
    rt.set_strategy(Strategy::Reference);
    assert_eq!(rt.greedy_token("step", &row)?, None);
    Ok(())
}
#[test]
#[ignore = "requires a local trained RGB chat package"]
fn grounded_photo_chat() -> Result<()> {
    use nxrt_model_io::{ChatMessage, TemplateContentPart as Part};
    let path = std::env::var("NXRT_PHOTO_CHAT")?;
    let mut config = crate::EngineConfig::default();
    config.limits.host_ram_limit = crate::ResourceLimit::Bytes(1450 << 20);
    let mut model = ApplicationModel::open(std::path::Path::new(&path), config)?;
    let question = ChatMessage::user("").with_content_parts(vec![
        Part::Image,
        Part::Text {
            text: "What color is the image? Answer in one word.".into(),
        },
    ]);
    for (color, bytes) in [("red", [255u8, 0, 0]), ("blue", [0, 0, 255])] {
        let pixels = Arc::new(Tensor::from_raw(
            DataType::Uint8,
            vec![1, 32, 32, 3],
            &bytes.repeat(1024),
        )?);
        let mut messages = vec![question.clone()];
        for turn in 0..2 {
            let mut generator = model.generator("reply")?.with_image(pixels.clone())?;
            let ids = generator.encode_chat(
                &messages,
                None,
                nxrt_model_io::TemplateLimits {
                    max_output_bytes: 8192.try_into()?,
                    max_operations: 16384.try_into()?,
                },
            )?;
            eprintln!("turn {turn} {color} rows {}", ids.len());
            let answer = generator.generate_text(
                &ids,
                6,
                None,
                Budget {
                    instructions: 1024,
                    events: 128,
                    bytes: 256 << 20,
                },
            )?;
            let text = answer.as_str().to_owned();
            eprintln!("{text:?}");
            assert!(text.to_lowercase().contains(color));
            messages.push(ChatMessage::assistant(text));
            messages.push(ChatMessage::user("What was the color again? One word."));
        }
    }
    Ok(())
}
