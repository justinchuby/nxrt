//! A zero query reads the mean of all preceding rows. Two prompts ending
//! with "assistant" therefore have different continuations.
use super::*;
use nxrt_engine::{
    managed::{ChatLimits, ManagedChat},
    pipeline::StreamingGenerationControl,
};
use nxrt_model_io::{ChatMessage, TemplateLimits};

const ROWS: [f32; 6] = [0., -4., 8., 0., -8., 0.];

fn adapter(embed: bool, rows: [f32; 6]) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 256,
    });
    if embed {
        let ids = g.input("id", DataType::Int64, vec![1.into(), 1.into()])?;
        let table = g.ops().constant(&nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![6, 1, 2],
            rows.into_iter()
                .flat_map(|x| [x, 0.])
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))?;
        let row = g
            .ops()
            .onnx("Gather", &[(&table).into(), (&ids).into()], &[])?;
        g.output("row", &row)?;
    } else {
        let x = g.input(
            "features",
            DataType::Float32,
            vec![1.into(), 1.into(), 1.into(), 2.into()],
        )?;
        let weights = g.ops().constant(&nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![2, 6],
            [0f32, 0., 0., 0., 1., -1., 0., 0., 0., 0., 0., 0.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ))?;
        let row = g.ops().reshape_to(&x, &[1, 2])?;
        let scores = g.ops().gemm(&row, &weights)?;
        g.output("out", &scores)?;
    }
    Ok(g.finish()?)
}

fn fixture(root: &Path) -> anyhow::Result<serde_json::Value> {
    fs::create_dir_all(root)?;
    for (name, graph) in [
        ("embed", adapter(true, ROWS)?),
        ("pair", pair_graph()?),
        ("head", adapter(false, ROWS)?),
    ] {
        fs::write(
            root.join(format!("{name}.onnx")),
            nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?,
        )?;
    }
    fs::write(root.join("tokenizer.json"), json!({
        "version":"1.0","pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordLevel","vocab":{"[UNK]":0,"user":1,"hello":2,"assistant":3,"reply":4,"[EOS]":5},"unk_token":"[UNK]"}
    }).to_string())?;
    fs::write(
        root.join("chat.jinja"),
        "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}",
    )?;
    let workflow: serde_json::Value = serde_yaml::from_str(
        r#"
inputs:
  token:
    contract: {dtype: int64, shape: [1,1]}
    role: {kind: opaque}
    source: {kind: application, name: submitted_id}
outputs:
  scores: {contract: {dtype: float32, shape: [1,6]}, role: tensor, stage: pre_adapter}
components:
  embed: {implementation: {kind: onnx, artifact: embed.onnx}}
  populate: {implementation: {kind: onnx, artifact: pair.onnx}}
  project: {implementation: {kind: onnx, artifact: head.onnx}}
slot_groups:
  history:
    recovery: {branch_access: allowed}
    binding:
      slots:
        left:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: empty
          bindings: {populate: {input: a, successor: a_out}}
        right:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: empty
          bindings: {populate: {input: b, successor: b_out}}
steps:
  - {kind: invoke, component: embed, inputs: {id: token}, outputs: {row: xrow}}
  - {kind: invoke, component: populate, inputs: {x: xrow}, outputs: {z: hidden}}
  - {kind: invoke, component: project, inputs: {features: hidden}, outputs: {out: logits}}
  - {kind: emit, value: logits, output: scores, mode: replace}
"#,
    )?;
    let doc = json!({"schema_version":"v1","package":{"tokenizer":{"vocab_size":6,"artifacts":[{"location":"tokenizer.json"}],"special_tokens":{"eos_token_id":[5]}}},"profiles":{"text":{"kind":"chat","version":"1","generation_affecting":true,"chat":{"template":"chat.jinja","token_input":"token"},"outputs":{"logits":"scores"}}},"pipeline":{"workflow":workflow}});
    save(root, &doc)?;
    Ok(doc)
}

fn open(root: &Path, profile: Option<&str>) -> anyhow::Result<ManagedChat> {
    open_bounded(root, profile, 4096)
}

fn open_bounded(root: &Path, profile: Option<&str>, bytes: usize) -> anyhow::Result<ManagedChat> {
    let mut opts = options(Default::default())?;
    opts.mapping_admission = None;
    ManagedChat::open_package(
        root,
        profile,
        opts,
        ChatLimits {
            template: TemplateLimits {
                max_output_bytes: 4096.try_into()?,
                max_operations: 10000.try_into()?,
            },
            reply_bytes: bytes.try_into()?,
        },
    )
}

#[test]
fn moved_chat_matches_explicit_history() -> anyhow::Result<()> {
    for zip in [false, true] {
        let source = tempfile::tempdir()?;
        let clean = tempfile::tempdir()?;
        let original = source.path().join("original");
        fixture(&original)?;
        let root = clean.path().join("chat.nxpkg");
        if zip {
            pack(&original, &root)?;
        } else {
            fs::rename(&original, &root)?;
        }
        source.close()?;
        let mut program = open(&root, None)?;
        let messages = [ChatMessage::user("hello")];
        let abort = GenerationControl::new().with_checkpoint(|at| {
            if at == GenerationBoundary::AfterDecoderForward {
                anyhow::bail!("cancel after prompt")
            }
            Ok(())
        });
        let err = program
            .complete(&messages, 2.try_into()?, &abort)
            .err()
            .unwrap();
        assert!(
            format!("{err:#}").contains("cancel after prompt"),
            "{err:#}"
        );
        let mut writer = pair(&KvOwner::dense(16.try_into()?))?;
        let mut a = writer.empty("a")?;
        let mut b = writer.empty("b")?;
        for id in [1, 2, 3, 4] {
            let x = Tensor::from_f32(&[1, 1, 1, 2], &[ROWS[id], 0.])?;
            let out = writer.invoke(&[("x", &x)], &[("a", &a), ("b", &b)])?;
            a = out.state("a_out")?.clone();
            b = out.state("b_out")?.clone();
            let score = out.tensor("z")?.to_vec_f32()[0];
            if id == 3 {
                assert!(score > 0.);
            }
            if id == 4 {
                assert!(score < 0.);
            }
        }
        for limit in [1, 2] {
            let reply =
                program.complete(&messages, limit.try_into()?, &GenerationControl::new())?;
            assert_eq!(reply.prompt_tokens, 3);
            assert_eq!(reply.tokens, [4]);
            assert_eq!(reply.text, "reply");
            assert_eq!(reply.stopped_on_eos, limit == 2);
            assert_eq!(reply.state.turn(), 4);
            for (id, value) in [("left", &a), ("right", &b)] {
                for (actual, expected) in reply.state.export_kv(id)?.iter().zip(value.export()?) {
                    assert_eq!(actual.shape, expected.shape);
                    assert_eq!(actual.to_vec_f32(), expected.to_vec_f32());
                }
            }
        }
        let reply = program.complete(
            &[ChatMessage::user("other")],
            2.try_into()?,
            &GenerationControl::new(),
        )?;
        assert!(reply.tokens.is_empty() && reply.stopped_on_eos);
        assert_eq!(reply.state.turn(), 3);
    }
    Ok(())
}

#[test]
fn chat_rejects_unbound_or_ambiguous_profiles_before_execution() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let valid = fixture(root)?;
    let reject = |expected: &str| {
        let err = open(root, None).err().expect("must fail at open");
        assert!(format!("{err:#}").contains(expected), "{expected}: {err:#}");
    };
    assert!(open(root, Some("unknown")).is_err());
    for (key, value, expected) in [
        ("/profiles/text/version", json!("2"), "version"),
        (
            "/profiles/text/chat/token_input",
            json!("submitted_id"),
            "token_input",
        ),
        (
            "/profiles/text/chat/template",
            json!("../outside.jinja"),
            "template",
        ),
        (
            "/profiles/text/chat/template",
            json!("missing.jinja"),
            "missing.jinja",
        ),
        (
            "/package/tokenizer/special_tokens/eos_token_id",
            json!([]),
            "eos_token_id",
        ),
        (
            "/pipeline/workflow/outputs/scores/contract/shape",
            json!([1, 5]),
            "logits",
        ),
        (
            "/pipeline/workflow/inputs/token/contract/dtype",
            json!("float32"),
            "token_input",
        ),
    ] {
        let mut bad = valid.clone();
        *bad.pointer_mut(key).unwrap() = value;
        save(root, &bad)?;
        reject(expected);
    }
    let mut named = valid.clone();
    let mut program = named["pipeline"]["workflow"].clone();
    program.as_object_mut().unwrap().remove("components");
    named["pipeline"]["additional_workflows"] = json!({"step": program});
    named["profiles"]["text"]["chat"]["workflow"] = json!("step");
    named["pipeline"]["workflow"]["inputs"]["token"]["source"]["name"] = json!("different");
    save(root, &named)?;
    let reply = open(root, None)?.complete(
        &[ChatMessage::user("hello")],
        2.try_into()?,
        &GenerationControl::new(),
    )?;
    assert_eq!(reply.text, "reply");
    let mut unsupported = valid.clone();
    unsupported["generation"] = json!({"defaults":{"do_sample":true}});
    save(root, &unsupported)?;
    reject("greedy text");
    let mut ambiguous = valid.clone();
    ambiguous["profiles"]["alternative"] = valid["profiles"]["text"].clone();
    save(root, &ambiguous)?;
    reject("ambiguous");
    open(root, Some("alternative"))?;
    save(root, &valid)?;
    fs::write(root.join("chat.jinja"), "{{")?;
    reject("chat.jinja");
    fs::write(root.join("chat.jinja"), "{{ eos_token }}")?;
    let mut chat = open(root, None)?;
    let request = [ChatMessage::user("hello")];
    let err = chat
        .complete(&request, 16.try_into()?, &GenerationControl::new())
        .err()
        .unwrap();
    assert!(format!("{err:#}").contains("exceeds capacity"), "{err:#}");
    let reply = chat.complete(&request, 1.try_into()?, &GenerationControl::new())?;
    assert_eq!(reply.prompt_tokens, 1);
    assert_eq!(reply.state.export_kv("left")?[0].to_vec_f32()[0], ROWS[5]);
    fs::write(root.join("chat.jinja"), "X".repeat(4097))?;
    let err = open(root, None)?
        .complete(&request, 1.try_into()?, &GenerationControl::new())
        .err()
        .unwrap();
    assert!(
        format!("{err:#}").contains("exceeded configured limits"),
        "{err:#}"
    );
    Ok(())
}

#[test]
fn chat_stream_commits_only_complete_text_and_drops_private_history_on_failure()
-> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("original");
    let mut doc = fixture(&root)?;
    let prompt = [ChatMessage::user("hello")];
    let limit = 3.try_into()?;
    let mut disabled = open(&root, None)?;
    assert!(!disabled.supports_streaming());
    assert!(
        disabled
            .stream(
                &prompt,
                limit,
                &StreamingGenerationControl::new(),
                |_, _| unreachable!()
            )
            .is_err()
    );

    // The answer now feeds a zero query, so all three tokens predict "reply".
    let mut rows = ROWS;
    rows[4] = 0.;
    fs::write(
        root.join("embed.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&adapter(true, rows)?))?,
    )?;
    doc["profiles"]["text"]["chat"]["streaming"] = json!(true);
    save(&root, &doc)?;
    let path = dir.path().join("stream.nxpkg");
    pack(&root, &path)?;
    let mut chat = open(&path, None)?;
    assert!(chat.supports_streaming());

    let veto = GenerationControl::new()
        .with_checkpoint(|boundary| {
            if boundary == GenerationBoundary::BeforeSemanticCommit {
                anyhow::bail!("veto before first delta")
            }
            Ok(())
        })
        .into_streaming()?;
    let err = chat
        .stream(&prompt, limit, &veto, |_, _| unreachable!())
        .err()
        .unwrap();
    assert!(format!("{err:#}").contains("veto before first delta"));
    assert!(veto.is_cancelled());

    let mut calls = 0;
    let cancelled = StreamingGenerationControl::new();
    let result = chat.stream(&prompt, limit, &cancelled, |receipt, text| {
        assert!(receipt.belongs_to(&cancelled));
        assert_eq!(text, "reply");
        calls += 1;
        cancelled.cancel();
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(calls, 1);
    assert!(cancelled.finish_response().is_err());

    let failed = StreamingGenerationControl::new();
    let err = chat
        .stream(&prompt, limit, &failed, |_, _| {
            anyhow::bail!("disconnected")
        })
        .err()
        .unwrap();
    assert!(format!("{err:#}").contains("disconnected"));
    assert!(failed.is_cancelled());

    let interrupted = StreamingGenerationControl::new();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = chat.stream(&prompt, limit, &interrupted, |_, _| {
            panic!("failed transport")
        });
    }));
    assert!(panic.is_err());
    assert!(interrupted.is_cancelled());
    assert!(interrupted.finish_response().is_err());
    let mut small = open_bounded(&path, None, 4)?;
    assert!(
        small
            .complete(&prompt, limit, &GenerationControl::new())
            .is_err()
    );
    let overflow = StreamingGenerationControl::new();
    assert!(
        small
            .stream(&prompt, limit, &overflow, |_, _| unreachable!())
            .is_err()
    );
    assert!(overflow.is_cancelled());

    let complete = chat.complete(&prompt, limit, &GenerationControl::new())?;
    let stream = StreamingGenerationControl::new();
    let mut chunks = Vec::new();
    let (terminal, reply) = chat.stream(&prompt, limit, &stream, |receipt, text| {
        assert_eq!(receipt.id().get(), chunks.len() as u64);
        assert!(receipt.belongs_to(&stream));
        chunks.push(text.to_owned());
        Ok(())
    })?;
    assert!(terminal.belongs_to(&stream));
    assert!(!stream.is_cancelled());
    assert_eq!(terminal.committed_quanta(), 3);
    assert!(stream.finish_response().is_err());
    assert_eq!(chunks, ["reply", " reply", " reply"]);
    assert_eq!(chunks.concat(), complete.text);
    assert_eq!(reply.text, complete.text);
    assert_eq!(reply.tokens, [4, 4, 4]);
    assert_eq!(reply.state.turn(), 6);
    for slot in ["left", "right"] {
        for (a, b) in reply
            .state
            .export_kv(slot)?
            .iter()
            .zip(complete.state.export_kv(slot)?)
        {
            assert_eq!(a.to_vec_f32(), b.to_vec_f32());
        }
    }
    let stop = StreamingGenerationControl::new();
    let (terminal, empty) = chat.stream(
        &[ChatMessage::user("other")],
        limit,
        &stop,
        |_, _| unreachable!(),
    )?;
    assert_eq!(terminal.committed_quanta(), 0);
    assert!(empty.stopped_on_eos && empty.text.is_empty());
    Ok(())
}
