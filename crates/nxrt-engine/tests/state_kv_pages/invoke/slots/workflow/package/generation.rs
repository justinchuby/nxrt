//! Multi-token prefill, policy selection and feedback on the public generation API.
use super::*;
use nxrt_engine::{Engine, EngineConfig, EngineDecodeBackend, GenerateOptions};

use super::workflow_package::fixture;

pub(super) fn open(root: &Path) -> anyhow::Result<Engine> {
    let config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        ..Default::default()
    };
    Engine::from_workflow_package(root, None, &config, 32.try_into()?, None)
}

fn input(id: &str) -> PipelineGenerateRequest {
    PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![1, 2, 3]),
        options: GenerateOptions {
            temperature: 0.,
            max_new_tokens: 3,
            ..Default::default()
        },
    })
    .with_session_id(id)
}

// Independent caller: open only the five ONNX files and wire named ports.
// No metadata, workflow runner, token policy host or package loader.
fn explicit(root: &Path) -> anyhow::Result<(Vec<u32>, [Tensor; 2])> {
    let load = |name: &str| {
        let bytes = fs::read(root.join(format!("{name}.onnx")))?;
        Ok::<_, anyhow::Error>(nxrt_loader::load_model_ir_bytes_with_weights(
            &bytes,
            root,
            &Default::default(),
        )?)
    };
    let tensor = |name| {
        let (graph, weights) = load(name)?;
        Ok::<_, anyhow::Error>(nxrt_session::InferenceSession::from_graph_with_providers(
            graph,
            weights,
            root,
            cpu()?,
            None,
        )?)
    };
    let owner = KvOwner::dense(32.try_into()?);
    let with_history = |name| {
        let (graph, weights) = load(name)?;
        Ok::<_, anyhow::Error>(InvocationSession::new(
            graph,
            weights,
            cpu()?,
            &[("a", owner.clone())],
        )?)
    };
    let mut prefill = with_history("prefill")?;
    let mut decode = with_history("decode")?;
    let mut head = tensor("head")?;
    let mut embed = tensor("embed")?;
    let prompt = Tensor::from_i64(&[1, 3], &[1, 2, 3])?;
    let rows = tensor("prompt")?.run(&[("id", &prompt)])?;
    let query = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
    let empty = prefill.empty("a")?;
    let mut out = prefill.invoke(&[("x", &rows[0]), ("q", &query)], &[("a", &empty)])?;
    let mut tokens = Vec::new();
    for _ in 0..3 {
        let logits = head.run(&[("features", out.tensor("z")?)])?[0].to_vec_f32();
        let (selected, _) = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        let id = Tensor::from_i64(&[1, 1], &[selected.try_into()?])?;
        let row = embed.run(&[("id", &id)])?;
        out = decode.invoke(
            &[("x", &row[0]), ("q", &query)],
            &[("a", out.state("a_out")?)],
        )?;
        tokens.push(selected.try_into()?);
        if selected == 5 {
            break;
        }
    }
    Ok((tokens, out.state("a_out")?.export()?))
}

#[test]
fn prepared_generation_capacity_respects_both_limits() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut metadata = fixture(root.path())?;
    let capacity = |limit| -> anyhow::Result<usize> {
        let config = EngineConfig {
            context_limit: limit,
            ..Default::default()
        };
        let package =
            nxrt_engine::managed::PreparedWorkflowPackage::discover(root.path(), None, &config)?
                .expect("the root workflow declares slots");
        Ok(package.generation_capacity()?.get())
    };
    assert_eq!(capacity(None)?, 32);
    assert_eq!(capacity(Some(8.try_into()?))?, 8);
    assert_eq!(capacity(Some(64.try_into()?))?, 32);
    metadata.as_object_mut().unwrap().remove("model");
    save(root.path(), &metadata)?;
    assert_eq!(capacity(Some(16.try_into()?))?, 16);
    assert!(
        capacity(None)
            .unwrap_err()
            .to_string()
            .contains("max_sequence_length")
    );
    Ok(())
}

#[test]
fn inspection_checks_text_assets_without_loading_graph_bodies() -> anyhow::Result<()> {
    use nxrt_engine::managed::PreparedWorkflowPackage;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    let mut doc = fixture(&root)?;
    let inspect = || -> anyhow::Result<PreparedWorkflowPackage> {
        Ok(PreparedWorkflowPackage::discover(&root, None, &EngineConfig::default())?.unwrap())
    };
    // Inspection checks selected paths. Only execution parses graph contents.
    fs::write(root.join("decode.onnx"), b"invalid graph")?;
    let package = inspect()?;
    package.check_text_generation()?;
    assert!(package.into_engine(32.try_into()?, None).is_err());

    doc.as_object_mut().unwrap().remove("package");
    save(&root, &doc)?;
    let error = inspect()?.check_text_generation().unwrap_err();
    assert!(error.to_string().contains("package.tokenizer"), "{error:#}");
    Ok(())
}

#[test]
fn named_generation_admits_only_the_selected_closure() -> anyhow::Result<()> {
    use nxrt_engine::managed::PreparedWorkflowPackage;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    let mut doc = fixture(&root)?;
    let mut named = doc["pipeline"]["workflow"].clone();
    named.as_object_mut().unwrap().remove("components");
    doc["pipeline"]["additional_workflows"] = json!({"root": named});
    // Only the default requires this missing input. The string "root" is an
    // ordinary exact key, distinct from the implicit default.
    let query = &mut doc["pipeline"]["workflow"]["inputs"]["query"];
    query.as_object_mut().unwrap().remove("default");
    query["required"] = json!(true);
    query["source"] = json!({"kind":"artifact", "path":"missing.f32"});
    save(&root, &doc)?;
    let archive = temp.path().join("package.nxrtpackage");
    pack(&root, &archive)?;
    let config = EngineConfig::default();
    for source in [&root, &archive] {
        for (name, expected) in [
            (None, "missing.f32"),
            (Some("Root"), "absent"),
            (Some(" root"), "exact"),
        ] {
            let Err(error) = PreparedWorkflowPackage::discover(source, name, &config) else {
                panic!("unexpected admission or fallback for {name:?}");
            };
            assert!(format!("{error:#}").contains(expected), "{error:#}");
        }
        let package = PreparedWorkflowPackage::discover(source, Some("root"), &config)?.unwrap();
        package.check_text_generation()?;
        let err = package.check_explicit_workflow().unwrap_err();
        assert!(
            err.to_string().contains("delegates token selection"),
            "{err:#}"
        );
        let capacity = package.generation_capacity()?;
        let mut engine = package.into_engine(capacity, None)?;
        let result = engine.generate_with_pipeline_callbacks(input("named"), None, None)?;
        assert_eq!(result.token_ids.as_slice(), [4, 5]);
    }
    Ok(())
}

#[test]
fn ordinary_generation_with_opaque_history() -> anyhow::Result<()> {
    for zip in [false, true] {
        let source = tempfile::tempdir()?;
        let clean = tempfile::tempdir()?;
        let original = source.path().join("original");
        fixture(&original)?;
        let (reference, kv) = explicit(&original)?;
        let root = clean.path().join("program.nxpkg");
        if zip {
            pack(&original, &root)?;
        } else {
            fs::rename(&original, &root)?;
        }
        source.close()?;
        let mut engine = open(&root)?;
        let rendered = engine.models()?.prompt_template.as_ref().unwrap().render(
            &[nxrt_model_io::ChatMessage::user("hello")],
            None,
            true,
        )?;
        assert_eq!(rendered, "user hello assistant");
        let mut from_text = input("a");
        from_text.request.prompt = GeneratePrompt::Text(rendered);
        let mut stream = String::new();
        let result = engine.generate_with_pipeline_callbacks(
            from_text,
            None,
            Some(&mut |event| {
                stream.push_str(&event.text);
                Ok(())
            }),
        )?;
        assert_eq!(reference, [4, 5]);
        assert_eq!(result.token_ids.as_slice(), reference);
        for (observed, expected) in engine.export_workflow_kv("a", "left")?.iter().zip(kv) {
            assert_eq!(observed.shape, expected.shape);
            assert_eq!(observed.to_vec_f32(), expected.to_vec_f32());
        }
        assert_eq!(stream, result.text.as_str());
        assert_eq!(result.finish_reason, nxrt_engine::FinishReason::EosToken);
        let history = engine.export_workflow_kv("a", "left")?[0].to_vec_f32();
        assert_eq!(history, [-4., 0., 8., 0., 0., 0., -8., 0., 0., 0.]);
        let mut biased = input("b");
        biased
            .request
            .options
            .logit_bias
            .insert(5, nxrt_engine::logits::LogitBias::Add(20.));
        let other = engine.generate_with_pipeline_request(biased)?;
        assert_eq!(other.token_ids.as_slice(), [5]);
        assert_eq!(
            engine.export_workflow_kv("b", "left")?[0].to_vec_f32(),
            [-4., 0., 8., 0., 0., 0., 0., 0.]
        );
        assert_eq!(
            engine.export_workflow_kv("a", "left")?[0].to_vec_f32(),
            history
        );
        let direct = engine.generate(input("unused").request)?;
        assert_eq!(direct.token_ids.as_slice(), result.token_ids.as_slice());
        assert_eq!(direct.finish_reason, result.finish_reason);
        assert_eq!(direct.text.as_str(), stream);
    }
    Ok(())
}

#[test]
fn managed_package_sessions_fork_the_committed_frame() -> anyhow::Result<()> {
    use nxrt_engine::{SessionForkError, SessionForkParticipantKind};
    let source = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    fixture(source.path())?;
    let archive = dest.path().join("generation.nxrtpackage");
    pack(source.path(), &archive)?;
    source.close()?;
    let mut engine = open(&archive)?;
    let parent = engine.create_session()?;
    let zero = engine.session_position(parent)?;
    let initial = engine.prepare_session_fork(parent, zero)?;
    let empty = engine.fork_session(initial)?;
    assert!(
        engine
            .export_workflow_kv(&empty.to_string(), "left")
            .is_err()
    );
    let first = engine.generate_in_session(parent, input("unused").request)?;
    assert_eq!(first.token_ids.as_slice(), [4, 5]);
    let position = engine.session_position(parent)?;
    assert_eq!(position.get(), first.token_ids.len());
    let history = |engine: &Engine, id: String| -> anyhow::Result<_> {
        Ok(engine
            .export_workflow_kv(&id, "left")?
            .map(|v| v.to_vec_f32()))
    };
    let prefix = history(&engine, parent.to_string())?;
    assert_eq!(prefix[0].len(), 10);
    let plan = engine.prepare_session_fork(parent, position)?;
    assert!(
        plan.participants()
            .iter()
            .any(|p| p.kind == SessionForkParticipantKind::OpaqueSlot
                && p.name == "left"
                && p.state_type.contains("pkg.nxrt.state::KVCache"))
    );
    let child = engine.fork_session(plan)?;
    assert_eq!(engine.session_position(child)?, position);
    assert_eq!(history(&engine, child.to_string())?, prefix);
    let stale = engine.prepare_session_fork(child, position)?;
    let mut biased = input("unused").request;
    biased
        .options
        .logit_bias
        .insert(5, nxrt_engine::logits::LogitBias::Add(20.));
    let second = engine.generate_in_session(child, biased)?;
    assert_eq!(second.token_ids.as_slice(), [5]);
    assert!(matches!(
        engine.fork_session(stale),
        Err(SessionForkError::StalePlan { .. })
    ));
    assert_eq!(history(&engine, parent.to_string())?, prefix);
    assert_eq!(engine.session_position(parent)?, position);
    let continued = history(&engine, child.to_string())?;
    for (before, after) in prefix.iter().zip(&continued) {
        assert!(after.starts_with(before));
        assert_eq!(after.len(), before.len() + 8);
    }
    engine.close_session(parent)?;
    assert!(history(&engine, parent.to_string()).is_err());
    assert_eq!(history(&engine, child.to_string())?, continued);
    engine.generate_in_session(child, input("unused").request)?;
    let pending = engine.prepare_session_fork(empty, zero)?;
    engine.reset_session(empty)?;
    assert!(matches!(
        engine.fork_session(pending),
        Err(SessionForkError::StalePlan { .. })
    ));
    engine.reset_session(child)?;
    assert_eq!(engine.session_position(child)?, zero);
    assert!(history(&engine, child.to_string()).is_err());
    Ok(())
}

#[test]
fn managed_package_session_keeps_tensor_carries_and_slots_together() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("mixed");
    write_package(&root)?;
    let mut engine = open(&root)?;
    let turn = |id: &str, delta| -> anyhow::Result<_> {
        let mut turn = request(delta)?.with_session_id(id);
        turn.inputs.remove("seed");
        Ok(turn)
    };
    // A caller can bind a numeric name before the engine mints it.
    engine.run_pipeline(turn("1", 4.)?)?;
    let parent = engine.create_session()?;
    assert_ne!(parent.to_string(), "1");
    let id = parent.to_string();
    let pos = engine.session_position(parent)?;
    let stale = engine.prepare_session_fork(parent, pos)?;
    engine.run_pipeline(turn(&id, 1.)?)?;
    assert_eq!(engine.session_position(parent)?, pos);
    assert!(matches!(
        engine.fork_session(stale),
        Err(nxrt_engine::SessionForkError::StalePlan { .. })
    ));
    let plan = engine.prepare_session_fork(parent, pos)?;
    assert!(plan.participants().iter().any(|p| p.name == "accumulator"));
    assert_eq!(
        plan.participants()
            .iter()
            .filter(|p| p.kind == nxrt_engine::SessionForkParticipantKind::OpaqueSlot)
            .count(),
        2
    );
    engine.run_pipeline(turn("3", 5.)?)?;
    let child = engine.fork_session(plan)?;
    assert_ne!(child.to_string(), "3");
    let key = child.to_string();
    let before = engine.export_workflow_kv(&id, "left")?[1].to_vec_f32();
    let mut bad = turn(&key, 2.)?;
    bad.inputs.remove("increment");
    assert!(engine.run_pipeline(bad).is_err());
    for slot in ["left", "right"] {
        assert_eq!(
            engine.export_workflow_kv(&key, slot)?[1].to_vec_f32(),
            before
        );
    }
    engine.run_pipeline(turn(&key, 2.)?)?;
    for slot in ["left", "right"] {
        assert_eq!(
            engine.export_workflow_kv(&id, slot)?[1].to_vec_f32(),
            before
        );
        assert_eq!(
            engine.export_workflow_kv(&key, slot)?[1].to_vec_f32(),
            [5., 7., 6.5, 9., 9., 12., 11.5, 15.]
        );
    }
    Ok(())
}

#[test]
fn managed_package_session_honors_denied_slot_forks() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let mut doc = fixture(temp.path())?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["recovery"]["branch_access"] =
        json!("denied");
    save(temp.path(), &doc)?;
    let mut engine = open(temp.path())?;
    let session = engine.create_session()?;
    for _ in 0..2 {
        let pos = engine.session_position(session)?;
        let err = engine.prepare_session_fork(session, pos).unwrap_err();
        assert!(
            matches!(
                err,
                nxrt_engine::SessionForkError::UnsupportedParticipant { .. }
            ) && err.to_string().contains("history")
                && err.to_string().contains("branch_access"),
            "{err:#}"
        );
        engine.generate_in_session(session, input("unused").request)?;
    }
    assert!(
        engine
            .checkpoint_workflow_session(&session.to_string())
            .is_err()
    );
    Ok(())
}

#[test]
fn aborted_turn_preserves_history_and_retry() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    fixture(root.path())?;
    let mut engine = open(root.path())?;
    let cancel = || {
        GenerationControl::new().with_checkpoint(|at| {
            if at == GenerationBoundary::BeforeSemanticCommit {
                anyhow::bail!("cancel at commit");
            }
            Ok(())
        })
    };
    let mut delivered = 0;
    for has_history in [false, true] {
        let error = engine
            .generate_with_pipeline_callbacks(
                input("a").with_generation_control(cancel()),
                None,
                Some(&mut |_| {
                    delivered += 1;
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("cancel at commit"),
            "{error:#}"
        );
        assert_eq!(delivered, 0);
        let head = engine.export_workflow_kv("a", "left");
        if has_history {
            assert_eq!(
                head?[0].to_vec_f32(),
                [-4., 0., 8., 0., 0., 0., -8., 0., 0., 0.]
            );
        } else {
            assert!(head.is_err());
        }
        let mut retry = input("a");
        if has_history {
            retry.request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 3]);
        }
        engine.generate_with_pipeline_request(retry)?;
    }
    assert_eq!(
        engine.export_workflow_kv("a", "left")?[0].to_vec_f32(),
        [
            -4., 0., 8., 0., 0., 0., -8., 0., 0., 0., -4., 0., -4., 0., 0., 0., 0., 0.
        ]
    );
    assert!(engine.checkpoint_workflow_session("a").is_err());
    engine.forget_workflow_session("a")?;
    assert!(engine.export_workflow_kv("a", "left").is_err());
    let error = engine
        .generate_with_pipeline_callbacks(
            input("a"),
            None,
            Some(&mut |_| anyhow::bail!("closed stream")),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("closed stream"), "{error:#}");
    // This workflow delivers the buffered output after semantic commit.
    assert_eq!(
        engine.export_workflow_kv("a", "left")?[0].to_vec_f32(),
        [-4., 0., 8., 0., 0., 0., -8., 0., 0., 0.]
    );
    Ok(())
}

#[test]
fn invalid_assets_bindings_and_old_profile_fail_closed() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let original = fixture(root.path())?;
    let mismatch = ManagedWorkflow::open_package(root.path(), None, options(Default::default())?)
        .err()
        .unwrap();
    assert!(
        format!("{mismatch:#}").contains("Engine::from_workflow_package"),
        "{mismatch:#}"
    );
    let rejected = |doc: &serde_json::Value, field: &str| -> anyhow::Result<()> {
        save(root.path(), doc)?;
        let error = open(root.path()).err().expect("invalid package admitted");
        assert!(format!("{error:#}").contains(field), "{error:#}");
        Ok(())
    };
    let mut doc = original.clone();
    doc["profiles"] = json!({"obsolete":{"kind":"chat","version":"1","requirement":"required","generation_affecting":true,"outputs":{"logits":"tokens"}}});
    rejected(&doc, "chat")?;
    let mut doc = original.clone();
    doc["pipeline"]["workflow"]["components"]["select"]["contract"]["id"] =
        json!("unsupported.policy");
    rejected(&doc, "select")?;
    let mut doc = original.clone();
    doc["package"]["prompt_template"] = json!("../outside");
    rejected(&doc, "prompt_template")?;
    fs::write(root.path().join("chat.jinja"), "{% if %}")?;
    rejected(&original, "prompt_template")?;
    fs::remove_file(root.path().join("chat.jinja"))?;
    rejected(&original, "chat.jinja")?;
    Ok(())
}

#[test]
fn invalid_final_output_cannot_publish_slots() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut doc = fixture(root.path())?;
    let workflow = &mut doc["pipeline"]["workflow"];
    workflow["outputs"]["extra"] = json!({"contract":{"dtype":"int64","shape":[1,1,1,2]},"role":"tensor","stage":"pre_adapter"});
    workflow["steps"]
        .as_array_mut()
        .unwrap()
        .push(json!({"kind":"emit","value":"first","output":"extra","mode":"replace"}));
    save(root.path(), &doc)?;
    let error = open(root.path())
        .err()
        .expect("statically incompatible emit");
    assert!(
        format!("{error:#}").contains("incompatible tensor contracts"),
        "{error:#}"
    );

    // An external producer can omit the optional port inventory. The same
    // mismatch must still abort publication after the final inference.
    doc["pipeline"]["workflow"]["components"]["prefill"]
        .as_object_mut()
        .unwrap()
        .remove("ports");
    save(root.path(), &doc)?;
    let mut engine = open(root.path())?;
    let error = engine
        .generate_with_pipeline_request(input("a"))
        .unwrap_err();
    assert!(format!("{error:#}").contains("expected int64"), "{error:#}");
    assert!(engine.export_workflow_kv("a", "left").is_err());
    Ok(())
}

#[test]
fn storage_capacity_does_not_require_a_delegated_sampler() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut doc = fixture(root)?;
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 64,
    });
    let logits = graph.input("logits", DataType::Float32, vec![1.into(), 6.into()])?;
    let token = graph.ops().onnx(
        "ArgMax",
        &[(&logits).into()],
        &[
            ("axis", nxrt_ir::Attribute::Int(1)),
            ("keepdims", nxrt_ir::Attribute::Int(1)),
        ],
    )?;
    // Use the authored stopping test, independently of the host tokenizer.
    let keep = graph.ops().onnx(
        "Less",
        &[(&token).into(), nxrt_mobius::builder::Input::I64(5)],
        &[],
    )?;
    let active = graph.ops().reshape_to(&keep, &[1])?;
    graph.output("token", &token)?;
    graph.output("active", &active)?;
    fs::write(
        root.join("select.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph.finish()?))?,
    )?;
    let sampler = &mut doc["pipeline"]["workflow"]["components"]["select"];
    sampler.as_object_mut().unwrap().remove("contract");
    sampler["implementation"] = json!({"kind":"onnx","artifact":"select.onnx"});
    save(root, &doc)?;
    let mut engine = open(root)?;
    let mut request = input("graph");
    request.request.options = GenerateOptions {
        max_new_tokens: 3,
        ..Default::default()
    };
    let result = engine.generate_with_pipeline_request(request)?;
    assert_eq!(result.token_ids.as_slice(), [4, 5]);
    let history = engine.export_workflow_kv("graph", "left")?[0].to_vec_f32();
    assert_eq!(history, [-4., 0., 8., 0., 0., 0., -8., 0., 0., 0.]);
    let mut unsupported = input("graph");
    unsupported
        .request
        .options
        .logit_bias
        .insert(4, nxrt_engine::logits::LogitBias::Ban);
    let error = engine
        .generate_with_pipeline_request(unsupported)
        .unwrap_err();
    assert!(format!("{error:#}").contains("logit_bias"), "{error:#}");
    assert_eq!(
        engine.export_workflow_kv("graph", "left")?[0].to_vec_f32(),
        history
    );
    Ok(())
}
