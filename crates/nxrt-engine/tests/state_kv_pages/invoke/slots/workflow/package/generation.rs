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
        let root = clean.path().join("program.nxrtpackage");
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
fn managed_workers_share_admitted_sources_and_isolate_equal_session_names() -> anyhow::Result<()> {
    use nxrt_engine::managed::{ManagedKvStorage, PreparedWorkflowPackage};
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    fixture(&root)?;
    let (tokens, kv) = explicit(&root)?;
    let archive = temp.path().join("generate.nxrtpackage");
    pack(&root, &archive)?;
    for (path, managed_kv) in [
        (&root, ManagedKvStorage::Paged),
        (&archive, ManagedKvStorage::Contiguous),
    ] {
        let config = EngineConfig {
            managed_kv,
            page_size: 2,
            host_placement: match managed_kv {
                ManagedKvStorage::Contiguous => Some(Arc::new(placement::Route::default())),
                _ => None,
            },
            ..Default::default()
        };
        let package = PreparedWorkflowPackage::discover(path, None, &config)?.unwrap();
        let factory = package.into_worker_factory(32.try_into()?, None)?;
        // Even the first worker must use the admitted sources.
        fs::rename(path, path.with_extension("moved"))?;
        let mut first = factory.build_worker()?;
        let accounting = first.governor().memory_accounting();
        let first_reply = first.generate_with_pipeline_request(input("same"))?;
        assert_eq!(first_reply.token_ids.as_slice(), tokens);
        {
            let cut = first.checkpoint_workflow_session("same")?;
            let mut peer = factory.build_worker()?;
            let error = peer
                .restore_workflow_session_checkpoint("same", &cut)
                .unwrap_err();
            assert!(error.to_string().contains("worker"), "{error:#}");
            assert!(peer.export_workflow_kv("same", "left").is_err());
        }
        let before = factory.weight_stats();
        assert!(before.active_sessions >= 3);
        std::thread::scope(|scope| {
            scope
                .spawn(|| -> anyhow::Result<()> {
                    let mut second = factory.build_worker()?;
                    assert_eq!(
                        second.governor().memory_accounting().host_authority_id(),
                        accounting.host_authority_id()
                    );
                    let mut biased = input("same");
                    biased
                        .request
                        .options
                        .logit_bias
                        .insert(5, nxrt_engine::logits::LogitBias::Add(20.));
                    let reply = second.generate_with_pipeline_request(biased)?;
                    assert_eq!(reply.token_ids.as_slice(), [5]);
                    assert_eq!(
                        second.export_workflow_kv("same", "left")?[0].to_vec_f32(),
                        [-4., 0., 8., 0., 0., 0., 0., 0.]
                    );
                    let both = factory.weight_stats();
                    assert_eq!(both.active_sessions, 2 * before.active_sessions);
                    assert_eq!(both.unique_weights, before.unique_weights);
                    assert!(
                        both.deduplicated_hits > before.deduplicated_hits,
                        "{both:?}"
                    );
                    Ok(())
                })
                .join()
                .unwrap()
        })?;
        assert_eq!(
            factory.weight_stats().active_sessions,
            before.active_sessions
        );
        drop(factory);
        for (actual, expected) in first.export_workflow_kv("same", "left")?.iter().zip(&kv) {
            assert_eq!(actual.to_vec_f32(), expected.to_vec_f32());
        }
        assert_eq!(
            first.generate(input("new").request)?.token_ids.as_slice(),
            tokens
        );
        drop(first);
        // The caller owns the returned text and token allocations even
        // after the last worker exits.
        assert!(accounting.host_snapshot().used > 0);
        assert_eq!(first_reply.token_ids.as_slice(), tokens);
        drop(first_reply);
        assert_eq!(accounting.host_snapshot().used, 0);
    }
    Ok(())
}

#[test]
fn versioned_pipeline_keeps_workflow_tensors_with_the_observed_owner() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut doc = fixture(root.path())?;
    let query = &mut doc["pipeline"]["workflow"]["inputs"]["query"];
    query.as_object_mut().unwrap().remove("default");
    query["required"] = json!(true);
    query["source"] = json!({"kind":"request"});
    query["role"] = json!({"kind":"runtime","version":"1.0","role":"media"});
    save(root.path(), &doc)?;
    let call = || -> anyhow::Result<_> {
        Ok(
            PipelineGenerateRequest::new(input("unused").request).with_input(
                "query",
                nxrt_model_io::Value::from_slice_f32(&[0., 0.], &[1, 1, 1, 2])?,
            ),
        )
    };
    let mut engine = open(root.path())?;
    let id = engine.create_session()?;
    let other = engine.create_session()?;
    let base = engine.session_version(id)?;
    let untouched = engine.session_version(other)?;
    for wrong in [other.to_string(), format!("0{id}"), "raw".into()] {
        let err = engine
            .generate_with_pipeline_at_version(&base, input(&wrong), Default::default())
            .unwrap_err();
        assert!(err.to_string().contains("omit the name"), "{err:#}");
    }
    let first = engine.generate_with_pipeline_at_version(&base, call()?, Default::default())?;
    assert_eq!(first.token_ids.as_slice(), [4, 5]);
    let head = engine.session_version(id)?;
    assert_ne!(base, head);
    assert_eq!(engine.session_token_count(id)?, first.token_ids.len());
    let rows = engine.export_workflow_kv(&id.to_string(), "left")?[0].to_vec_f32();
    let stale = engine
        .generate_with_pipeline_at_version(&base, input(&id.to_string()), Default::default())
        .unwrap_err();
    assert!(
        stale.is::<nxrt_engine::SessionVersionConflict>(),
        "{stale:#}"
    );
    assert_eq!(
        engine.export_workflow_kv(&id.to_string(), "left")?[0].to_vec_f32(),
        rows
    );
    engine.generate_with_pipeline_at_version(
        &head,
        call()?.with_session_id(id.to_string()),
        Default::default(),
    )?;
    assert_ne!(engine.session_version(id)?, head);
    assert_eq!(engine.session_version(other)?, untouched);
    Ok(())
}

#[test]
fn raw_cleanup_cannot_split_a_registered_workflow_owner() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    fixture(root.path())?;
    let mut engine = open(root.path())?;
    let id = engine.create_session()?;
    let name = id.to_string();
    let raw = format!("0{name}");
    engine.generate_in_session(id, input("unused").request)?;
    engine.generate_with_pipeline_request(input(&raw))?;
    let base = engine.session_version(id)?;
    let count = engine.session_token_count(id)?;
    let rows = engine.export_workflow_kv(&name, "left")?[0].to_vec_f32();
    let err = engine.forget_workflow_session(&name).unwrap_err();
    assert!(err.to_string().contains("close_session"), "{err:#}");
    engine.forget_workflow_session(&raw)?;
    assert!(engine.export_workflow_kv(&raw, "left").is_err());
    assert_eq!(engine.session_version(id)?, base);
    assert_eq!(engine.session_token_count(id)?, count);
    assert_eq!(
        engine.export_workflow_kv(&name, "left")?[0].to_vec_f32(),
        rows
    );
    engine.close_session(id)?;
    assert!(engine.session_version(id).is_err());
    assert!(engine.export_workflow_kv(&name, "left").is_err());
    // Once the owner closes, the spelling is available as a raw name.
    engine.generate_with_pipeline_request(input(&name))?;
    engine.forget_workflow_session(&name)?;
    assert!(engine.export_workflow_kv(&name, "left").is_err());
    Ok(())
}

#[test]
fn pipeline_generation_counts_only_the_owners_committed_tokens() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    fixture(root.path())?;
    let mut engine = open(root.path())?;
    let parent = engine.create_session()?;
    let name = parent.to_string();
    let base = engine.session_version(parent)?;

    // A different raw workflow key can parse to the same scheduler number.
    engine.generate_with_pipeline_request(input(&format!("0{name}")))?;
    assert_eq!(engine.session_version(parent)?, base);
    assert_eq!(engine.session_token_count(parent)?, 0);

    let cancelled = GenerationControl::new().with_checkpoint(|at| {
        if at == GenerationBoundary::BeforeSemanticCommit {
            anyhow::bail!("discard staged turn");
        }
        Ok(())
    });
    let error = engine
        .generate_with_pipeline_request(input(&name).with_generation_control(cancelled))
        .unwrap_err();
    assert!(format!("{error:#}").contains("discard staged turn"));
    assert_eq!(engine.session_version(parent)?, base);
    assert_eq!(engine.session_token_count(parent)?, 0);

    // Delivery starts after the whole turn commits, even if the first
    // callback fails. Count the complete turn once and fork that exact cut.
    let mut delivered = 0;
    let error = engine
        .generate_with_pipeline_callbacks(
            input(&name),
            None,
            Some(&mut |_| {
                delivered += 1;
                anyhow::bail!("receiver gone")
            }),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("receiver gone"), "{error:#}");
    assert_eq!(delivered, 1);
    let committed = engine.session_version(parent)?;
    assert_ne!(committed, base);
    assert_eq!(engine.session_token_count(parent)?, 2);

    // A watchdog can propagate a previous delivery error during a later
    // attempt. Its token count is evidence only for the original commit.
    let prior = std::sync::Mutex::new(Some(error));
    let failed = GenerationControl::new().with_checkpoint(move |at| {
        if at == GenerationBoundary::BeforeSemanticCommit {
            return Err(prior.lock().unwrap().take().unwrap());
        }
        Ok(())
    });
    let error = engine
        .generate_with_pipeline_request(input(&name).with_generation_control(failed))
        .unwrap_err();
    assert!(format!("{error:#}").contains("receiver gone"));
    assert_eq!(engine.session_version(parent)?, committed);
    assert_eq!(engine.session_token_count(parent)?, 2);
    let plan = engine.prepare_session_fork(parent, nxrt_engine::SessionPosition::new(2))?;
    let child = engine.fork_session(plan)?;
    assert_eq!(engine.session_token_count(child)?, 2);
    let a = engine.generate_in_session(parent, input(&name).request)?;
    let b = engine.generate_with_pipeline_request(input(&child.to_string()))?;
    assert_eq!(a.token_ids, b.token_ids);
    assert!(!a.token_ids.is_empty());
    for id in [parent, child] {
        assert_eq!(engine.session_token_count(id)?, 2 + a.token_ids.len());
    }
    Ok(())
}

#[test]
fn shared_slot_transfer_binds_the_factory_and_budgets_the_whole_cut() -> anyhow::Result<()> {
    use nxrt_engine::{
        NativeStateFilePolicy, SessionTransferLimits, SessionTransferStorage,
        managed::{ManagedKvStorage, PreparedWorkflowPackage},
    };
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    let mut doc = fixture(&root)?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    save(&root, &doc)?;
    for managed_kv in [
        ManagedKvStorage::Dense,
        ManagedKvStorage::Contiguous,
        ManagedKvStorage::Paged,
    ] {
        let config = EngineConfig {
            managed_kv,
            native_state_files: NativeStateFilePolicy::Required,
            page_size: 2,
            ..Default::default()
        };
        let build = || {
            PreparedWorkflowPackage::discover(&root, None, &config)?
                .unwrap()
                .into_worker_factory(32.try_into()?, None)
        };
        let factory = build()?;
        let mut first = factory.build_worker()?;
        let from = first.create_session()?;
        first.generate_in_session(from, input("x").request)?;
        let history = |engine: &Engine, id: String| -> anyhow::Result<_> {
            Ok(engine
                .export_workflow_kv(&id, "left")?
                .map(|t| t.to_vec_f32()))
        };
        let expected = history(&first, from.to_string())?;
        let mut limits = SessionTransferLimits {
            storage: SessionTransferStorage::SharedSlots,
            ..Default::default()
        };
        let (file, _) = first.capture_session_transfer(from, Default::default())?;
        let (pin, stamp) = first.capture_session_transfer(from, limits)?;
        assert_eq!(file.pinned_slot_bytes(), 0);
        assert_eq!(pin.pinned_slot_bytes(), 80);
        let total = pin.retained_bytes() + pin.pinned_slot_bytes();
        assert_eq!(file.retained_bytes(), total);
        let cost = file.estimate_slot_restore(&first)?;
        assert_eq!(cost.groups["history"].import_bytes, 80);
        assert!(cost.host.retained_bytes >= 80 && cost.fits_limit());
        let cost = pin.estimate_slot_restore(&first)?;
        assert_eq!(cost.host, Default::default());
        assert_eq!(cost.groups["history"].shared_bytes, 80);
        drop((pin, file));
        limits.workflow.max_bytes = total - 1;
        let refusal = first.capture_session_transfer(from, limits).err().unwrap();
        assert!(
            format!("{refusal:#}").contains("80 logical slot bytes"),
            "{refusal:#}"
        );
        assert!(stamp.is_current());
        limits.workflow.max_bytes = total;
        // A sibling retains the original slot grants in either pinned mode.
        limits.workflow.max_restore_slot_host_bytes = Some(0);
        let (cut, _) = first.capture_session_transfer(from, limits)?;
        let mut foreign = build()?.build_worker()?;
        let other = foreign.create_session()?;
        let unchanged = foreign.session_version(other)?;
        let denial = cut.estimate_slot_restore(&foreign).unwrap_err();
        assert!(format!("{denial:#}").contains("different worker factory"));
        let err = cut
            .restore_at_version(&mut foreign, &unchanged)
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("different worker factory"),
            "{err:#}"
        );
        foreign.require_session_version(other, &unchanged)?;
        let (mobile, _) = first.capture_session_transfer(
            from,
            SessionTransferLimits {
                storage: SessionTransferStorage::MigratableSlots,
                ..limits
            },
        )?;
        let denial = mobile.estimate_slot_restore(&foreign).unwrap_err();
        assert!(format!("{denial:#}").contains("memory authority"));
        let err = mobile
            .restore_at_version(&mut foreign, &unchanged)
            .unwrap_err();
        assert!(format!("{err:#}").contains("memory authority"), "{err:#}");
        foreign.require_session_version(other, &unchanged)?;
        let mut sibling = factory.build_worker()?;
        let id = sibling.create_session()?;
        let version = sibling.session_version(id)?;
        mobile.restore_at_version(&mut sibling, &version)?;
        drop(mobile);
        let version = sibling.session_version(id)?;
        cut.restore_at_version(&mut sibling, &version)?;
        assert_eq!(history(&sibling, id.to_string())?, expected);
        sibling.generate_in_session(id, input("x").request)?;
        assert_eq!(history(&first, from.to_string())?, expected);
        let after = history(&sibling, id.to_string())?;
        assert_ne!(after, expected);
        drop(first);
        drop(factory);
        assert!(cut.restore_at_version(&mut sibling, &version).is_err());
        let current = sibling.session_version(id)?;
        cut.restore_at_version(&mut sibling, &current)?;
        drop(cut);
        assert_eq!(history(&sibling, id.to_string())?, expected);
        sibling.generate_in_session(id, input("x").request)?;
        assert_eq!(history(&sibling, id.to_string())?, after);
    }
    Ok(())
}

#[test]
fn initial_transfer_clears_a_live_destination_without_materializing_slots() -> anyhow::Result<()> {
    use nxrt_engine::{
        NativeStateFilePolicy, ResourceLimit, SessionTransferLimits, SessionTransferStorage,
        SessionVersionConflict,
        managed::{ManagedKvStorage, PreparedWorkflowPackage},
    };
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    let mut doc = fixture(&root)?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    save(&root, &doc)?;
    let archive = temp.path().join("generation.nxrtpackage");
    pack(&root, &archive)?;
    let mut config = EngineConfig {
        managed_kv: ManagedKvStorage::Paged,
        native_state_files: NativeStateFilePolicy::Required,
        page_size: 2,
        ..Default::default()
    };
    config.limits.disk_spill_limit = Some(ResourceLimit::Bytes(1024 * 1024));
    let factory = PreparedWorkflowPackage::discover(&archive, None, &config)?
        .unwrap()
        .into_worker_factory(32.try_into()?, None)?;
    let mut source = factory.build_worker()?;
    let mut peer = factory.build_worker()?;
    let from = source.create_session()?;
    let to = peer.create_session()?;
    let step = |e: &mut Engine, id| e.generate_in_session(id, input("unused").request);
    let rows = |e: &Engine, id: nxrt_engine::SessionId| -> anyhow::Result<_> {
        Ok(e.export_workflow_kv(&id.to_string(), "left")?
            .map(|t| t.to_vec_f32()))
    };
    let stale = peer.session_version(to)?;
    let expected = step(&mut peer, to)?.token_ids;
    let first = rows(&peer, to)?;
    for storage in [
        SessionTransferStorage::Host,
        SessionTransferStorage::Disk,
        SessionTransferStorage::SharedSlots,
        SessionTransferStorage::MigratableSlots,
    ] {
        let (cut, stamp) = source.capture_session_transfer(
            from,
            SessionTransferLimits {
                storage,
                ..Default::default()
            },
        )?;
        assert_eq!(cut.pinned_slot_bytes(), 0);
        assert_eq!(cut.storage(), storage);
        let old = peer.observe_session_revision(to)?;
        let estimate = cut.estimate_slot_restore(&peer)?;
        assert!(estimate.groups.is_empty());
        assert_eq!(estimate.host, Default::default());
        assert!(old.is_current());
        assert!(
            cut.restore_at_version(&mut peer, &stale)
                .unwrap_err()
                .is::<SessionVersionConflict>()
        );
        assert!(old.is_current());
        assert_eq!(rows(&peer, to)?, first);
        let current = peer.session_version(to)?;
        let restored = cut.restore_at_version(&mut peer, &current)?;
        assert_eq!(restored.logical_tokens, 0);
        assert_eq!(peer.session_token_count(to)?, 0);
        assert!(stamp.is_current() && !old.is_current());
        assert!(rows(&peer, to).is_err());
        assert_eq!(step(&mut peer, to)?.token_ids, expected);
        assert_eq!(rows(&peer, to)?, first);
        // A reset is also an initial cut, even after earlier publications.
        step(&mut source, from)?;
        source.reset_session(from)?;
        assert!(!stamp.is_current());
    }
    let src = source.session_version(from)?;
    let dst = peer.session_version(to)?;
    let report = source.handoff_managed_session_at_version(&src, &mut peer, &dst, 0)?;
    assert_eq!((report.host_copy_bytes, report.kv_staging_bytes), (0, 0));
    assert_eq!((report.migrated_slots, report.shared_slots), (0, 0));
    assert!(source.session_position(from).is_err());
    assert!(rows(&peer, to).is_err());
    assert_eq!(peer.session_token_count(to)?, 0);
    assert_eq!(step(&mut peer, to)?.token_ids, expected);
    assert_eq!(rows(&peer, to)?, first);
    Ok(())
}

fn handoff_package(dir: &Path) -> anyhow::Result<std::path::PathBuf> {
    let root = dir.join("package");
    let mut doc = fixture(&root)?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    save(&root, &doc)?;
    let archive = dir.join("generation.nxrtpackage");
    pack(&root, &archive)?;
    Ok(archive)
}

fn handoff_engine(
    archive: &Path,
    storage: nxrt_engine::managed::ManagedKvStorage,
    rows: usize,
    owner: Option<KvOwner>,
) -> anyhow::Result<Engine> {
    funded_handoff_engine(archive, storage, rows, owner, None)
}

fn funded_handoff_engine(
    archive: &Path,
    storage: nxrt_engine::managed::ManagedKvStorage,
    rows: usize,
    owner: Option<KvOwner>,
    authority: Option<Arc<dyn nxrt_engine::MemoryAuthorityProvider>>,
) -> anyhow::Result<Engine> {
    use nxrt_engine::{NativeStateFilePolicy, managed::PreparedWorkflowPackage};
    let config = EngineConfig {
        native_state_files: NativeStateFilePolicy::Required,
        managed_kv: storage,
        page_size: 2,
        ..Default::default()
    };
    PreparedWorkflowPackage::discover(archive, None, &config)?
        .unwrap()
        .into_engine_with(rows.try_into()?, authority, |bindings| {
            if let Some(owner) = owner {
                bindings.kv_owners.insert("left", owner);
            }
            Ok(())
        })
}

#[test]
fn pinned_restore_rechecks_receiver_after_source_exit() -> anyhow::Result<()> {
    use nxrt_engine::{
        SessionTransferLimits, SessionTransferStorage, WorkflowStateFileLimits,
        managed::ManagedKvStorage::Paged,
    };
    let temp = tempfile::tempdir()?;
    let package = handoff_package(temp.path())?;
    let authority = crate::host_authority::shared_host_policy()?;
    let mut source = funded_handoff_engine(&package, Paged, 32, None, Some(authority.clone()))?;
    let from = source.create_session()?;
    source.generate_in_session(from, input("x").request)?;
    let (pin, _) = source.capture_session_transfer(
        from,
        SessionTransferLimits {
            storage: SessionTransferStorage::MigratableSlots,
            workflow: WorkflowStateFileLimits {
                max_restore_slot_host_bytes: Some(112),
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let expected = source.generate_in_session(from, input("x").request)?;
    drop(source);

    let store = Arc::new(ChangingStore::new(pool(32)?));
    let owner = KvOwner::with_store(32.try_into()?, store.clone());
    let foreign = handoff_engine(&package, Paged, 32, Some(owner.clone()))?;
    let error = pin.estimate_slot_restore(&foreign).unwrap_err();
    assert!(
        format!("{error:#}").contains("another memory authority"),
        "{error:#}"
    );
    assert_eq!(store.forecasts.load(Ordering::Relaxed), 0);
    drop(foreign);
    let mut peer = funded_handoff_engine(&package, Paged, 32, Some(owner), Some(authority))?;
    let to = peer.create_session()?;
    let base = peer.session_version(to)?;
    let estimate = pin.estimate_slot_restore(&peer)?;
    assert_eq!(estimate.host.peak_bytes(), 112);
    store.grow_after_forecast.store(true, Ordering::Relaxed);
    let err = pin.restore_at_version(&mut peer, &base).unwrap_err();
    assert!(format!("{err:#}").contains("replan"), "{err:#}");
    peer.require_session_version(to, &base)?;
    assert_eq!(store.imports.load(Ordering::Relaxed), 0);
    assert_eq!(store.pool.live_page_counts()?, (0, 0));

    store.grown.store(false, Ordering::Relaxed);
    pin.restore_at_version(&mut peer, &base)?;
    let next = peer.generate_in_session(to, input("x").request)?;
    assert_eq!(next.token_ids, expected.token_ids);
    Ok(())
}

#[test]
fn generation_offers_bind_both_versions_and_price_physical_storage() -> anyhow::Result<()> {
    use nxrt_engine::{
        SessionVersionConflict,
        managed::{ManagedKvStorage, SwitchBudget, SwitchEstimate},
    };
    let temp = tempfile::tempdir()?;
    let package = handoff_package(temp.path())?;
    let open = |storage| -> anyhow::Result<_> {
        let mut engine = handoff_engine(&package, storage, 32, None)?;
        let id = engine.create_session()?;
        Ok((engine, id))
    };
    let (mut source, from) = open(ManagedKvStorage::Paged)?;
    let (mut bank, fixed) = open(ManagedKvStorage::Contiguous)?;
    let (mut pages, to) = open(ManagedKvStorage::Paged)?;
    let budget = SwitchBudget {
        turns: 4.try_into()?,
        current_turn_ns: 100.try_into()?,
        min_savings_ns: 4,
        host_headroom: 112,
    };
    let estimate = SwitchEstimate {
        turn_ns: 60.try_into()?,
        setup_ns: 0,
        copy_bytes_per_second: 1_000_000_000.try_into()?,
        execution_host_bytes: 8,
    };
    let empty = source.session_version(from)?;
    let b = bank.session_version(fixed)?;
    use nxrt_engine::managed::SwitchWorkload;
    let workload = SwitchWorkload {
        budget,
        kv_appends: &[("left", 2.try_into()?)],
    };
    let error = source
        .quote_managed_session_handoff(&empty, &bank, &b, workload, estimate)
        .unwrap_err();
    assert!(
        error.to_string().contains("no committed slots"),
        "{error:#}"
    );
    let earlier = source.quote_managed_session_handoff(&empty, &bank, &b, budget, estimate)?;
    assert_eq!(earlier.quote().peak_host_bytes, 8);
    assert_eq!(earlier.slot_group_estimates().count(), 0);
    source.generate_in_session(from, input("x").request)?;
    assert!(
        earlier
            .install(&mut source, &mut bank)
            .unwrap_err()
            .is::<SessionVersionConflict>()
    );
    let a = source.session_version(from)?;
    let c = pages.session_version(to)?;
    let stale = source.quote_managed_session_handoff(&a, &pages, &c, budget, estimate)?;
    pages.generate_in_session(to, input("y").request)?;
    assert!(
        stale
            .install(&mut source, &mut pages)
            .unwrap_err()
            .is::<SessionVersionConflict>()
    );
    let c = pages.session_version(to)?;
    let full = source.quote_managed_session_handoff(&a, &bank, &b, budget, estimate)?;
    let padded = source.quote_managed_session_handoff(&a, &pages, &c, budget, estimate)?;
    assert_eq!(
        (full.quote().copy_bytes, full.quote().peak_host_bytes),
        (88, 528)
    );
    assert_eq!(
        (padded.quote().copy_bytes, padded.quote().peak_host_bytes),
        (88, 112)
    );
    // The output is copied separately from the opaque group.
    let [(name, bank_group)] = full.slot_group_estimates().collect::<Vec<_>>()[..] else {
        panic!("expected one committed group")
    };
    assert_eq!(name, "history");
    assert_eq!(bank_group.kv_direct, 1);
    assert_eq!(bank_group.host.retained_bytes, 512);
    let (_, group) = padded.slot_group_estimates().next().unwrap();
    assert_eq!(group.transfer, bank_group.transfer);
    assert_eq!(group.transfer.host_copy_bytes, 80);
    assert_eq!(group.kv_row_loans, 1);
    assert_eq!(group.host.retained_bytes, 96);
    assert_eq!(group.host.scratch_bytes, 0);
    assert_eq!(padded.quote().retained_bytes - group.host.retained_bytes, 8);
    assert_eq!(padded.quote().savings_ns, 72);
    assert!(!full.quote().eligible && padded.quote().eligible);
    // The migrated five-row cut has only one spare row. Crossing that
    // boundary adds one 32-byte page, but a fresh bank has room already.
    let growing = source.quote_managed_session_handoff(&a, &pages, &c, workload, estimate)?;
    let price = growing.quote();
    assert_eq!((price.write_bytes, price.peak_host_bytes), (32, 144));
    assert_eq!(price.copy_bytes, padded.quote().copy_bytes);
    assert_eq!(price.savings_ns, padded.quote().savings_ns);
    assert!(!price.eligible);
    let (name, rows, cost) = growing.kv_appends().next().unwrap();
    assert_eq!(
        (name, rows.get(), cost.private_bytes, cost.cow_bytes),
        ("left", 2, 32, 0)
    );
    assert!(growing.install(&mut source, &mut pages).is_err());
    let backed = source.quote_managed_session_handoff(&a, &bank, &b, workload, estimate)?;
    assert_eq!(backed.quote().write_bytes, 0);
    let single = SwitchWorkload {
        budget,
        kv_appends: &[("left", 1.try_into()?)],
    };
    let fits = source.quote_managed_session_handoff(&a, &pages, &c, single, estimate)?;
    assert_eq!(fits.quote(), padded.quote());
    let error = full.install(&mut source, &mut bank).unwrap_err();
    assert!(
        error.to_string().contains("528 peak Host bytes"),
        "{error:#}"
    );
    let tied = SwitchBudget {
        min_savings_ns: 72,
        ..budget
    };
    let marginal = source.quote_managed_session_handoff(&a, &pages, &c, tied, estimate)?;
    assert!(!marginal.quote().eligible);
    assert!(marginal.install(&mut source, &mut pages).is_err());
    source.require_session_version(from, &a)?;
    bank.require_session_version(fixed, &b)?;
    pages.require_session_version(to, &c)?;

    // Neither engine advances, but the receiver can change its import offer.
    let store = Arc::new(ChangingStore::new(pool(32)?));
    let owner = KvOwner::with_store(32.try_into()?, store.clone());
    let mut volatile = handoff_engine(&package, ManagedKvStorage::Paged, 32, Some(owner))?;
    let slot = volatile.create_session()?;
    let stamp = volatile.session_version(slot)?;
    let room = SwitchBudget {
        host_headroom: 128,
        ..budget
    };
    let grow = source.quote_managed_session_handoff(&a, &volatile, &stamp, room, estimate)?;
    let pair = source.quote_managed_session_handoff(&a, &volatile, &stamp, room, estimate)?;
    assert_eq!(grow.quote().peak_host_bytes, 128);
    store.grown.store(true, Ordering::Relaxed);
    let (_, group) = grow.slot_group_estimates().next().unwrap();
    assert_eq!((group.kv_blocks, group.host.scratch_bytes), (1, 16));
    assert_eq!(group.host.retained_bytes, 96);
    assert_eq!(store.forecasts.load(Ordering::Relaxed), 2, "one per offer");
    let err = grow.install(&mut source, &mut volatile).unwrap_err();
    assert!(err.to_string().contains("destination storage"), "{err:#}");
    store.grown.store(false, Ordering::Relaxed);
    store.block_rows.store(0, Ordering::Relaxed);
    let err = pair.install(&mut source, &mut volatile).unwrap_err();
    assert!(err.to_string().contains("KV staging"), "{err:#}");
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    volatile.require_session_version(slot, &stamp)?;

    let err = source
        .quote_managed_session_handoff(&a, &volatile, &stamp, workload, estimate)
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("implement imported_append_footprint"),
        "{err:#}"
    );

    // A whole pair and a five-row block need exactly the same staging.
    let room = SwitchBudget {
        host_headroom: 192,
        ..budget
    };
    let whole = source.quote_managed_session_handoff(&a, &volatile, &stamp, room, estimate)?;
    assert_eq!(whole.slot_group_estimates().next().unwrap().1.kv_pairs, 1);
    store.block_rows.store(5, Ordering::Relaxed);
    let chunk = source.quote_managed_session_handoff(&a, &volatile, &stamp, room, estimate)?;
    assert_eq!(chunk.slot_group_estimates().next().unwrap().1.kv_blocks, 1);
    assert_eq!(whole.quote(), chunk.quote());
    assert!(whole.quote().eligible);
    let err = whole.install(&mut source, &mut volatile).unwrap_err();
    assert!(
        err.to_string().contains("route changed for slot \"left\""),
        "{err:#}"
    );
    // Even the same route count and byte totals can hide a new block size.
    store.block_rows.store(6, Ordering::Relaxed);
    let err = chunk.install(&mut source, &mut volatile).unwrap_err();
    assert!(err.to_string().contains("replan"), "{err:#}");
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    source.require_session_version(from, &a)?;
    volatile.require_session_version(slot, &stamp)?;

    assert_eq!(store.imports.load(Ordering::Relaxed), 0);
    // The group still fits at preflight. The same transfer now needs
    // another page by the time the receiver is ready to import.
    store.block_rows.store(1, Ordering::Relaxed);
    let late = source.quote_managed_session_handoff(&a, &volatile, &stamp, room, estimate)?;
    assert!(late.quote().eligible);
    store.grow_after_forecast.store(true, Ordering::Relaxed);
    let err = late.install(&mut source, &mut volatile).unwrap_err();
    assert!(format!("{err:#}").contains("replan"), "{err:#}");
    assert_eq!(store.imports.load(Ordering::Relaxed), 0);
    source.require_session_version(from, &a)?;
    volatile.require_session_version(slot, &stamp)?;
    let fork = source.prepare_session_fork_at_version(from, &a)?;
    let control = source.fork_session(fork)?;
    let report = padded.install(&mut source, &mut pages)?;
    assert_eq!(report.host_copy_bytes, 88);
    assert!(source.session_version(from).is_err());
    assert!(pages.require_session_version(to, &c).is_err());
    let next = pages.generate_in_session(to, input("y").request)?;
    let expected = source.generate_in_session(control, input("x").request)?;
    assert_eq!(next.token_ids, expected.token_ids);
    Ok(())
}

#[test]
fn generation_offer_rechecks_writable_tail_across_sessions() -> anyhow::Result<()> {
    use nxrt_engine::managed::{
        ManagedKvStorage::Paged, SwitchBudget, SwitchEstimate, SwitchWorkload,
    };
    let temp = tempfile::tempdir()?;
    let package = handoff_package(temp.path())?;
    let owner = KvOwner::with_store(32.try_into()?, Arc::new(pool(32)?));
    let mut source = handoff_engine(&package, Paged, 32, Some(owner.clone()))?;
    let mut target = handoff_engine(&package, Paged, 32, Some(owner))?;
    let from = source.create_session()?;
    let to = target.create_session()?;
    source.generate_in_session(from, input("x").request)?;
    let a = source.session_version(from)?;
    let b = target.session_version(to)?;
    let fork = source.prepare_session_fork_at_version(from, &a)?;
    let sibling = source.fork_session(fork)?;
    let workload = SwitchWorkload {
        budget: SwitchBudget {
            turns: 1.try_into()?,
            current_turn_ns: 100.try_into()?,
            min_savings_ns: 0,
            host_headroom: 32,
        },
        kv_appends: &[("left", 1.try_into()?)],
    };
    let estimate = SwitchEstimate {
        turn_ns: 1.try_into()?,
        setup_ns: 0,
        copy_bytes_per_second: 1_000_000_000.try_into()?,
        execution_host_bytes: 0,
    };
    let offer = source.quote_managed_session_handoff(&a, &target, &b, workload, estimate)?;
    assert_eq!(offer.quote().write_bytes, 0);
    assert!(offer.quote().eligible);
    source.generate_in_session(sibling, input("y").request)?;
    let err = offer.install(&mut source, &mut target).unwrap_err();
    assert!(format!("{err:#}").contains("KV append"), "{err:#}");
    source.require_session_version(from, &a)?;
    target.require_session_version(to, &b)?;
    let next = source.quote_managed_session_handoff(&a, &target, &b, workload, estimate)?;
    assert_eq!(next.quote().write_bytes, 32);
    assert_eq!(next.kv_appends().next().unwrap().2.cow_bytes, 32);
    assert!(!next.quote().eligible);
    Ok(())
}

#[test]
fn generation_handoff_commits_only_with_the_first_response() -> anyhow::Result<()> {
    use nxrt_engine::{
        GenerationBoundary, GenerationControl, SessionVersionConflict,
        managed::{
            ManagedKvStorage::{Contiguous, Paged},
            SwitchBudget, SwitchEstimate,
        },
    };
    let temp = tempfile::tempdir()?;
    let package = handoff_package(temp.path())?;
    let budget = SwitchBudget {
        turns: 2.try_into()?,
        current_turn_ns: 1_000.try_into()?,
        min_savings_ns: 0,
        host_headroom: 4096,
    };
    let estimate = SwitchEstimate {
        turn_ns: 100.try_into()?,
        setup_ns: 0,
        copy_bytes_per_second: 1_000_000_000.try_into()?,
        execution_host_bytes: 2048,
    };
    let history = |e: &Engine, id: nxrt_engine::SessionId| -> anyhow::Result<_> {
        Ok(e.export_workflow_kv(&id.to_string(), "left")?
            .map(|t| t.to_vec_f32()))
    };
    for (initial, shared) in [(true, false), (false, false), (false, true)] {
        let pages = shared.then(|| pool(32)).transpose()?;
        let capacity = 32.try_into()?;
        let owner = pages
            .as_ref()
            .map(|p| KvOwner::with_store(capacity, Arc::new(p.clone())));
        let mut source = handoff_engine(&package, Paged, 32, owner.clone())?;
        let mut peer = handoff_engine(&package, Contiguous, 32, owner)?;
        let from = source.create_session()?;
        let to = peer.create_session()?;
        let name = to.to_string();
        if !initial {
            source.generate_in_session(from, input("x").request)?;
        }
        let mut biased = input("y").request;
        biased
            .options
            .logit_bias
            .insert(5, nxrt_engine::logits::LogitBias::Add(20.));
        let old_count = peer.generate_in_session(to, biased)?.token_ids.len();
        let old = history(&peer, to)?;
        let a = source.session_version(from)?;
        let b = peer.session_version(to)?;
        let source_fork = source.prepare_session_fork_at_version(from, &a)?;
        let control = source.fork_session(source_fork)?;
        let peer_fork = peer.prepare_session_fork_at_version(to, &b)?;
        let other = peer.fork_session(peer_fork)?;
        let original = source.observe_session_revision(from)?;
        let replaced = peer.observe_session_revision(to)?;
        let survivor = peer.observe_session_revision(other)?;
        let live = || pages.as_ref().map(|p| p.live_page_counts()).transpose();
        let baseline = live()?;
        let quote = |src: &Engine, dst: &Engine| {
            src.quote_managed_session_handoff(&a, dst, &b, budget, estimate)
        };
        // Refuse a mismatched request before importing. A short
        // prompt fails inside the private worker after the import.
        let mut invalid = input(&name);
        invalid.request.prompt = GeneratePrompt::TokenIds(vec![1, 2]);
        let late = GenerationControl::new().with_checkpoint(|boundary| {
            if boundary == GenerationBoundary::BeforeSemanticCommit {
                anyhow::bail!("reject completed private response")
            }
            Ok(())
        });
        let stop = Arc::new(AtomicBool::new(false));
        let probe = stop.clone();
        let cancelled =
            GenerationControl::from_cancellation_probe(move || probe.load(Ordering::Acquire))
                .with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::BeforeSemanticCommit {
                        stop.store(true, Ordering::Release);
                    }
                    Ok(())
                });
        for (request, message) in [
            (input("different"), "different session"),
            (invalid, "prompt' axis 1"),
            (
                input(&name).with_generation_control(cancelled),
                "generation cancelled before semantic commit",
            ),
            (
                input(&name).with_generation_control(late),
                "reject completed private response",
            ),
        ] {
            let err = quote(&source, &peer)?
                .generate(&mut source, &mut peer, request)
                .unwrap_err();
            assert!(format!("{err:#}").contains(message), "{err:#}");
            assert!(original.is_current() && replaced.is_current() && survivor.is_current());
            source.require_session_version(from, &a)?;
            peer.require_session_version(to, &b)?;
            assert_eq!(
                source.session_token_count(from)?,
                if initial { 0 } else { 2 }
            );
            assert_eq!(peer.session_token_count(to)?, old_count);
            assert_eq!(live()?, baseline, "private pages survived a refused move");
            assert_eq!(history(&peer, to)?, old);
            assert_eq!(history(&peer, other)?, old);
            if !initial {
                assert_eq!(history(&source, from)?, history(&source, control)?);
            }
        }
        // The five-row import fits exactly. Only running the next
        // forward reveals the capacity error with a plain budget.
        if !initial && !shared {
            let mut short = handoff_engine(&package, Contiguous, 5, None)?;
            let empty = short.create_session()?;
            let stamp = short.session_version(empty)?;
            let offer =
                source.quote_managed_session_handoff(&a, &short, &stamp, budget, estimate)?;
            assert!(offer.quote().eligible);
            let err = offer
                .generate(&mut source, &mut short, input(&empty.to_string()))
                .unwrap_err();
            assert!(format!("{err:#}").contains("capacity"), "{err:#}");
            short.require_session_version(empty, &stamp)?;
            assert_eq!(short.session_token_count(empty)?, 0);
            assert!(history(&short, empty).is_err());
            assert!(original.is_current());
        }
        let stale = quote(&source, &peer)?;
        let lifecycle = GenerationControl::new();
        let request = PipelineGenerateRequest::new(input("x").request)
            .with_generation_control(lifecycle.clone());
        let committed = quote(&source, &peer)?.generate(&mut source, &mut peer, request)?;
        committed.retirement?;
        assert!(!lifecycle.cancel());
        assert_eq!(
            committed.handoff.host_copy_bytes,
            if initial {
                0
            } else if shared {
                8
            } else {
                88
            }
        );
        assert!(!original.is_current() && !replaced.is_current() && survivor.is_current());
        assert_eq!(history(&peer, other)?, old);
        assert!(source.session_version(from).is_err());
        assert!(
            stale
                .generate(&mut source, &mut peer, input(&name))
                .unwrap_err()
                .is::<SessionVersionConflict>()
        );
        let expected = source.generate_in_session(control, input("x").request)?;
        assert_eq!(committed.output.token_ids, expected.token_ids);
        assert_eq!(
            peer.session_token_count(to)?,
            source.session_token_count(control)?
        );
        assert_eq!(history(&peer, to)?, history(&source, control)?);
        let next = peer.generate_in_session(to, input("y").request)?;
        let reference = source.generate_in_session(control, input("x").request)?;
        assert_eq!(next.token_ids, reference.token_ids);
        assert_eq!(history(&peer, to)?, history(&source, control)?);
    }
    Ok(())
}

#[test]
fn managed_handoff_prices_real_rows_and_preserves_forks() -> anyhow::Result<()> {
    use nxrt_engine::{
        SessionVersionConflict,
        managed::ManagedKvStorage::{Contiguous, Paged},
    };
    let temp = tempfile::tempdir()?;
    let archive = handoff_package(temp.path())?;
    let load = |storage, rows, owner| handoff_engine(&archive, storage, rows, owner);
    let shared = KvOwner::dense(32.try_into()?);
    let bad = load(Paged, 4, Some(shared.clone())).err().unwrap();
    assert!(format!("{bad:#}").contains("effective capacity"), "{bad:#}");
    let history = |e: &Engine, id: String| -> anyhow::Result<_> {
        Ok(e.export_workflow_kv(&id, "left")?.map(|t| t.to_vec_f32()))
    };
    // Five rows of two f32 values for each of K and V, but only two tokens.
    for (start, end, owner, kv_bytes) in [
        (Paged, Contiguous, None, 80),
        (Contiguous, Paged, None, 80),
        (Paged, Paged, None, 80),
        (Paged, Paged, Some(shared), 0),
    ] {
        // The retained tensor payload also crosses allocation scopes.
        let bytes = kv_bytes + 8;
        let mut source = load(start, 32, owner.clone())?;
        let mut peer = load(end, 32, owner)?;
        let from = source.create_session()?;
        let to = peer.create_session()?;
        let stale_source = source.session_version(from)?;
        let stale_target = peer.session_version(to)?;
        source.generate_in_session(from, input("x").request)?;
        let mut biased = input("y").request;
        biased
            .options
            .logit_bias
            .insert(5, nxrt_engine::logits::LogitBias::Add(20.));
        peer.generate_in_session(to, biased)?;
        let expected = history(&source, from.to_string())?;
        let old = history(&peer, to.to_string())?;
        assert_ne!(old, expected);
        let plan = source.prepare_session_fork(from, source.session_position(from)?)?;
        let branch = source.fork_session(plan)?;
        let a = source.session_version(from)?;
        let b = peer.session_version(to)?;
        let original = source.observe_session_revision(from)?;
        let replaced = peer.observe_session_revision(to)?;
        let stale = peer.prepare_session_fork_at_version(to, &b)?;
        for (s, t) in [(&stale_source, &b), (&a, &stale_target)] {
            assert!(
                source
                    .handoff_managed_session_at_version(s, &mut peer, t, 0)
                    .unwrap_err()
                    .is::<SessionVersionConflict>()
            );
        }
        let err = source
            .handoff_managed_session_at_version(&a, &mut peer, &b, bytes - 1)
            .unwrap_err();
        assert!(
            format!("{err:#}").contains(&format!("requires {bytes} Host payload bytes")),
            "{err:#}"
        );
        assert!(original.is_current() && replaced.is_current());
        assert_eq!(history(&peer, to.to_string())?, old);
        assert_eq!(history(&source, from.to_string())?, expected);
        let report = source.handoff_managed_session_at_version(&a, &mut peer, &b, bytes)?;
        assert_eq!(report.host_copy_bytes, bytes);
        assert_eq!(report.kv_staging_bytes, 0);
        assert_eq!(report.shared_slots, usize::from(kv_bytes == 0));
        assert_eq!(report.migrated_slots, usize::from(kv_bytes > 0));
        assert!(!original.is_current() && !replaced.is_current());
        assert!(source.session_position(from).is_err());
        assert!(peer.fork_session(stale).is_err());
        assert_eq!(peer.session_token_count(to)?, 2);
        assert_eq!(history(&peer, to.to_string())?, expected);
        let resumed = peer.generate_in_session(to, input("y").request)?;
        assert_eq!(history(&source, branch.to_string())?, expected);
        let control = source.generate_in_session(branch, input("x").request)?;
        assert_eq!(resumed.token_ids.as_slice(), control.token_ids.as_slice());
        let after = history(&source, branch.to_string())?;
        drop(source);
        assert_eq!(history(&peer, to.to_string())?, after);
    }
    Ok(())
}

#[test]
fn managed_session_file_rebinds_history_without_publishing_failed_imports() -> anyhow::Result<()> {
    use nxrt_engine::{NativeStateFilePolicy, managed::ManagedKvStorage};
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("export");
    let mut doc = fixture(&root)?;
    let load = |path: &Path, storage, policy, rows: usize| {
        let config = EngineConfig {
            native_state_files: policy,
            managed_kv: storage,
            page_size: 2,
            ..Default::default()
        };
        Engine::from_workflow_package(path, None, &config, rows.try_into()?, None)
    };
    let required =
        |path: &Path, storage, rows| load(path, storage, NativeStateFilePolicy::Required, rows);
    let error = required(&root, ManagedKvStorage::Paged, 32).err().unwrap();
    assert!(
        format!("{error:#}").contains("slot_groups.history is private"),
        "{error:#}"
    );
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    save(&root, &doc)?;
    let mut disabled = open(&root)?;
    let id = disabled.create_session()?;
    disabled.generate_in_session(id, input("x").request)?;
    let error = disabled
        .write_workflow_session_state(id, &mut vec![], Default::default())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("native_state_files=Required"),
        "{error:#}"
    );
    let mut source = required(&root, ManagedKvStorage::Paged, 32)?;
    let from = source.create_session()?;
    let mut file = vec![];
    let initial = source.write_workflow_session_state(from, &mut file, Default::default())?;
    assert_eq!(initial.logical_tokens, 0);
    assert_eq!(initial.bytes as usize, file.len());
    assert_eq!(&file[48..56], &0u64.to_le_bytes());
    assert!(
        source
            .export_workflow_kv(&from.to_string(), "left")
            .is_err()
    );
    let mut corrupt = std::mem::take(&mut file);
    *corrupt.last_mut().unwrap() ^= 1;
    source.generate_with_pipeline_request(input(&from.to_string()))?;
    let live = source.session_version(from)?;
    let err = source
        .restore_workflow_session_state(from, &mut corrupt.as_slice(), Default::default())
        .unwrap_err();
    assert!(format!("{err:#}").contains("checksum"), "{err:#}");
    source.require_session_version(from, &live)?;
    let summary = source.write_workflow_session_state(from, &mut file, Default::default())?;
    assert_eq!(summary.logical_tokens, 2);
    assert_eq!(summary.bytes as usize, file.len());
    let history = |e: &Engine, id: String| -> anyhow::Result<_> {
        Ok(e.export_workflow_kv(&id, "left")?.map(|t| t.to_vec_f32()))
    };
    let expected = history(&source, from.to_string())?;
    assert_eq!(expected[0].len(), 10);

    // One wire format, three receiving costs. The stored five rows are
    // 80 B. A paged receiver needs three pages plus two staging rows.
    let payload = u64::from_le_bytes(file[48..56].try_into()?);
    for (storage, needed) in [
        (ManagedKvStorage::Dense, 80),
        (ManagedKvStorage::Paged, 96 + 32),
        (ManagedKvStorage::Contiguous, 32 * 16),
    ] {
        let mut dest = required(&root, storage, 32)?;
        let id = dest.create_session()?;
        dest.generate_in_session(id, input("y").request)?;
        let revision = dest.session_version(id)?;
        let prior = history(&dest, id.to_string())?;
        let mut limits = nxrt_engine::WorkflowStateFileLimits {
            max_restore_slot_host_bytes: Some(needed - 1),
            ..Default::default()
        };
        let mut inventory = file.as_slice();
        let cost = dest.estimate_workflow_slot_restore(&mut inventory, limits)?;
        assert_eq!(inventory.len() as u64, payload + 32);
        assert_eq!(cost.groups["history"].import_bytes, 80);
        assert_eq!(cost.host.peak_bytes(), u128::from(needed));
        assert!(!cost.fits_limit());
        dest.require_session_version(id, &revision)?;
        let mut reader = file.as_slice();
        let err = dest
            .restore_workflow_session_state(id, &mut reader, limits)
            .unwrap_err();
        assert!(
            format!("{err:#}").contains(&format!("requires {needed} Host bytes")),
            "{err:#}"
        );
        assert_eq!(reader.len() as u64, payload + 32, "no payload reads");
        dest.require_session_version(id, &revision)?;
        assert_eq!(history(&dest, id.to_string())?, prior);
        limits.max_restore_slot_host_bytes = Some(needed);
        dest.restore_workflow_session_state(id, &mut file.as_slice(), limits)?;
        assert_eq!(history(&dest, id.to_string())?, expected);
    }

    // Claim an initial session but retain the turn's tensor maps. Reject
    // the inconsistency at the manifest, before reading any payload.
    let json_len = usize::try_from(u64::from_le_bytes(file[40..48].try_into()?))?;
    let mut manifest: serde_json::Value = serde_json::from_slice(&file[56..56 + json_len])?;
    manifest["components"] = json!("initial");
    let json = serde_json::to_vec(&manifest)?;
    let payload = u64::from_le_bytes(file[48..56].try_into()?) - 80; // omit five FP32 K/V rows
    let mut invalid = file[..40].to_vec();
    invalid.extend_from_slice(&(json.len() as u64).to_le_bytes());
    invalid.extend_from_slice(&payload.to_le_bytes());
    invalid.extend_from_slice(&json);
    let denial = source
        .estimate_workflow_slot_restore(&mut invalid.as_slice(), Default::default())
        .unwrap_err();
    assert!(
        format!("{denial:#}").contains("initial checkpoint"),
        "{denial:#}"
    );
    let err = source
        .restore_workflow_session_state(from, &mut invalid.as_slice(), Default::default())
        .unwrap_err();
    assert!(format!("{err:#}").contains("initial checkpoint"), "{err:#}");
    source.require_session_version(from, &live)?;
    assert_eq!(history(&source, from.to_string())?, expected);
    let archive = temp.path().join("moved.nxrtpackage");
    pack(&root, &archive)?;
    let mut short = required(&archive, ManagedKvStorage::Contiguous, 4)?;
    assert!(
        short
            .estimate_workflow_slot_restore(&mut file.as_slice(), Default::default())
            .is_err()
    );
    let small = short.create_session()?;
    let live = source.session_version(from)?;
    let empty = short.session_version(small)?;
    let blocked = disabled.session_version(id)?;
    for (dest, stamp, why) in [
        (&mut short, &empty, "KV capacity"),
        (&mut disabled, &blocked, "native_state_files"),
    ] {
        let err = source
            .handoff_managed_session_at_version(&live, dest, stamp, u64::MAX)
            .unwrap_err();
        assert!(format!("{err:#}").contains(why), "{err:#}");
        dest.require_session_version(stamp.session_id(), stamp)?;
        source.require_session_version(from, &live)?;
    }
    assert!(
        short
            .restore_workflow_session_state(small, &mut file.as_slice(), Default::default())
            .is_err()
    );
    assert_eq!(short.session_token_count(small)?, 0);
    let mut peer = load(
        &archive,
        ManagedKvStorage::Contiguous,
        NativeStateFilePolicy::WhenSupported,
        32,
    )?;
    let to = peer.create_session()?;
    let mut biased = input("y").request;
    biased
        .options
        .logit_bias
        .insert(5, nxrt_engine::logits::LogitBias::Add(20.));
    peer.generate_in_session(to, biased)?;
    let old = history(&peer, to.to_string())?;
    assert_ne!(old, expected);
    let watch = |engine: &mut Engine| {
        let stamp = engine.session_version(to)?;
        engine
            .write_session_checkpoint_at_version(
                &stamp,
                |_| Ok(std::io::sink()),
                Default::default(),
            )
            .map(|(_, revision)| revision)
    };
    let original = watch(&mut peer)?;
    let mut damaged = file.clone();
    *damaged.last_mut().unwrap() ^= 1;
    for mut bad in [damaged.as_slice(), &file[..file.len() - 1]] {
        // Pricing only reads the inventory. It cannot authorize a restore.
        let estimate = peer.estimate_workflow_slot_restore(&mut &bad[..], Default::default())?;
        assert_eq!(estimate.host.peak_bytes(), 512);
        assert!(
            peer.restore_workflow_session_state(to, &mut bad, Default::default())
                .is_err()
        );
        assert_eq!(peer.session_token_count(to)?, 1);
        assert_eq!(history(&peer, to.to_string())?, old);
    }
    assert!(
        original.is_current(),
        "refused imports preserve the old cut"
    );
    let stale = peer.prepare_session_fork(to, peer.session_position(to)?)?;
    let restored =
        peer.restore_workflow_session_state(to, &mut file.as_slice(), Default::default())?;
    assert_eq!(restored.logical_tokens, 2);
    assert!(!original.is_current());
    let replaced = peer.observe_workflow_session_revision(to)?;
    assert!(replaced.is_current());
    peer.restore_workflow_session_state(to, &mut file.as_slice(), Default::default())?;
    assert!(
        !replaced.is_current(),
        "same-length replacement mints a new revision"
    );
    let before_turn = watch(&mut peer)?;
    assert!(peer.fork_session(stale).is_err());
    assert_eq!(history(&peer, to.to_string())?, expected);
    assert_eq!(peer.session_position(to)?, source.session_position(from)?);
    let reference = source.generate_in_session(from, input("x").request)?;
    let resumed = peer.generate_in_session(to, input("y").request)?;
    assert!(!before_turn.is_current());
    assert_eq!(reference.token_ids.as_slice(), resumed.token_ids.as_slice());
    assert_eq!(
        history(&peer, to.to_string())?,
        history(&source, from.to_string())?
    );
    let before_reset = watch(&mut peer)?;
    peer.reset_session(to)?;
    assert!(!before_reset.is_current());
    peer.restore_workflow_session_state(to, &mut file.as_slice(), Default::default())?;
    let before_close = peer.observe_workflow_session_revision(to)?;
    peer.close_session(to)?;
    assert!(!before_close.is_current());
    assert!(peer.observe_workflow_session_revision(to).is_err());
    Ok(())
}

fn checkpointed_mixed_package(root: &Path) -> anyhow::Result<serde_json::Value> {
    let mut doc = write_package(root)?;
    let workflow = &mut doc["pipeline"]["workflow"];
    workflow["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    let cell = &mut workflow["state"]["accumulator"];
    cell["management"] = json!("workflow");
    cell.as_object_mut().unwrap().remove("release_boundary");
    save(root, &doc)?;
    Ok(doc)
}

#[test]
fn estimate_slot_restore_prices_serial_groups_without_importing() -> anyhow::Result<()> {
    use nxrt_engine::{
        NativeStateFilePolicy, ResourceLimit, SessionTransferLimits, SessionTransferStorage,
        WorkflowStateFileLimits, managed::ManagedKvStorage,
    };
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("groups");
    let mut doc = checkpointed_mixed_package(&root)?;
    split_history_groups(&mut doc["pipeline"]["workflow"]["slot_groups"]);
    save(&root, &doc)?;
    let mut config = EngineConfig {
        native_state_files: NativeStateFilePolicy::Required,
        managed_kv: ManagedKvStorage::Paged,
        page_size: 3,
        ..Default::default()
    };
    config.limits.disk_spill_limit = Some(ResourceLimit::Bytes(1024 * 1024));
    let load = || Engine::from_workflow_package(&root, None, &config, 32.try_into()?, None);
    let mut source = load()?;
    let from = source.create_session()?;
    let mut first = request(1.)?.with_session_id(from.to_string());
    first.inputs.remove("seed");
    source.run_pipeline(first)?;
    let expected = source
        .export_workflow_kv(&from.to_string(), "left")?
        .map(|v| v.to_vec_f32());
    for storage in [SessionTransferStorage::Host, SessionTransferStorage::Disk] {
        let (cut, stamp) = source.capture_session_transfer(
            from,
            SessionTransferLimits {
                storage,
                workflow: WorkflowStateFileLimits {
                    max_restore_slot_host_bytes: Some(128),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let mut peer = load()?;
        // No target session yet. The Disk reader must rewind on every use.
        let quote = cut.estimate_slot_restore(&peer)?;
        assert_eq!(quote.groups.len(), 2);
        for name in ["history", "peer"] {
            let group = quote.groups[name];
            assert_eq!(
                (group.shared_slots, group.imported_slots, group.import_bytes),
                (0, 1, 32)
            );
            assert_eq!(
                (group.host.retained_bytes, group.host.scratch_bytes),
                (48, 32)
            );
        }
        assert_eq!(quote.host.peak_bytes(), 128);
        assert!(quote.fits_limit());
        assert_eq!(cut.estimate_slot_restore(&peer)?.groups, quote.groups);
        let id = cut.create_destination(&mut peer)?;
        let base = peer.session_version(id)?;
        cut.restore_at_version(&mut peer, &base)?;
        for slot in ["left", "right"] {
            assert_eq!(
                peer.export_workflow_kv(&id.to_string(), slot)?
                    .map(|v| v.to_vec_f32()),
                expected
            );
        }
        assert!(stamp.is_current());
    }
    Ok(())
}

#[test]
fn migratable_pin_reuses_only_explicit_owners_across_factories() -> anyhow::Result<()> {
    use nxrt_engine::{
        NativeStateFilePolicy, SessionTransferLimits, SessionTransferStorage,
        WorkflowStateFileLimits,
        managed::{ManagedKvStorage, PreparedWorkflowPackage},
    };
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    checkpointed_mixed_package(&root)?;
    let package = temp.path().join("mixed.nxrtpackage");
    pack(&root, &package)?;
    let config = EngineConfig {
        managed_kv: ManagedKvStorage::Paged,
        native_state_files: NativeStateFilePolicy::Required,
        page_size: 3,
        ..Default::default()
    };
    let authority = crate::host_authority::shared_host_policy()?;
    let capacity = 32.try_into()?;
    let weights = nxrt_session::SharedWeightGroup::new("trusted peers");
    let left = KvOwner::dense(capacity);
    let right = KvOwner::dense(capacity);
    let make = |slots: &[(&str, &KvOwner)]| {
        PreparedWorkflowPackage::discover(&package, None, &config)?
            .unwrap()
            .into_worker_factory_with(capacity, Some(authority.clone()), |bindings| {
                bindings.weights = Some(&weights);
                for &(id, owner) in slots {
                    bindings.kv_owners.insert(id, owner.clone());
                }
                Ok(())
            })
    };
    let wrong = KvOwner::dense(16.try_into()?);
    let err = make(&[("left", &wrong)]).err().unwrap();
    assert!(format!("{err:#}").contains("effective capacity"), "{err:#}");
    let turn = |e: &mut Engine, id: nxrt_engine::SessionId, delta| -> anyhow::Result<()> {
        let mut turn = request(delta)?.with_session_id(id.to_string());
        turn.inputs.remove("seed");
        e.run_pipeline(turn)?;
        Ok(())
    };
    let rows = |e: &Engine, id: nxrt_engine::SessionId, slot| -> anyhow::Result<_> {
        Ok(e.export_workflow_kv(&id.to_string(), slot)?
            .map(|v| v.to_vec_f32()))
    };
    let original = make(&[("left", &left), ("right", &right)])?;
    let mut source = original.build_worker()?;
    let from = source.create_session()?;
    turn(&mut source, from, 1.)?;
    let expected = rows(&source, from, "left")?;
    let mut capture = |storage, cap| {
        source.capture_session_transfer(
            from,
            SessionTransferLimits {
                storage,
                workflow: WorkflowStateFileLimits {
                    max_restore_slot_host_bytes: Some(cap),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    };
    use SessionTransferStorage::{MigratableSlots, SharedSlots};
    let (local, _) = capture(SharedSlots, 0)?;
    let (reuse, _) = capture(MigratableSlots, 0)?;
    let (short, _) = capture(MigratableSlots, 47)?;
    let (mixed, _) = capture(MigratableSlots, 48)?;
    assert_eq!(mixed.pinned_slot_bytes(), 64);
    let partial = make(&[("left", &left)])?;
    let mut peer = partial.build_worker()?;
    assert_eq!(
        partial.weight_stats().active_sessions,
        weights.active_session_count()
    );
    assert!(weights.active_session_count() > 0);
    let to = peer.create_session()?;
    turn(&mut peer, to, 4.)?;
    let old = rows(&peer, to, "right")?;
    assert_ne!(expected, old);
    let base = peer.session_version(to)?;
    drop((source, original));

    // One two-row KV value needs one three-row page. Fail before
    // replacing either slot or the carried tensor, even after source exit.
    let cost = short.estimate_slot_restore(&peer)?;
    assert!(!cost.fits_limit());
    let history = cost.groups["history"];
    assert_eq!((history.shared_slots, history.imported_slots), (1, 1));
    assert_eq!((history.shared_bytes, history.import_bytes), (32, 32));
    assert_eq!(cost.host, history.host);
    assert_eq!((cost.host.retained_bytes, cost.host.scratch_bytes), (48, 0));
    assert!(mixed.estimate_slot_restore(&peer)?.fits_limit());
    peer.require_session_version(to, &base)?;
    for (point, reason) in [
        (&local, "different worker factory"),
        (&short, "requires 48 Host bytes"),
    ] {
        let err = point.restore_at_version(&mut peer, &base).unwrap_err();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
        peer.require_session_version(to, &base)?;
        for slot in ["left", "right"] {
            assert_eq!(rows(&peer, to, slot)?, old);
        }
    }
    mixed.restore_at_version(&mut peer, &base)?;
    let mut all = make(&[("left", &left), ("right", &right)])?.build_worker()?;
    let cost = reuse.estimate_slot_restore(&all)?;
    assert_eq!(cost.groups["history"].shared_slots, 2);
    assert_eq!(cost.host, Default::default());
    assert_eq!(cost.max_host_bytes, Some(0));
    assert!(cost.fits_limit());
    let id = all.create_session()?;
    let empty = all.session_version(id)?;
    assert!(local.restore_at_version(&mut all, &empty).is_err());
    reuse.restore_at_version(&mut all, &empty)?;
    turn(&mut peer, to, 2.)?;
    for slot in ["left", "right"] {
        assert_eq!(rows(&all, id, slot)?, expected);
    }
    turn(&mut all, id, 2.)?;
    for slot in ["left", "right"] {
        let next = rows(&peer, to, slot)?;
        assert_eq!(next, rows(&all, id, slot)?);
        assert_eq!(next[1], [5., 7., 6.5, 9., 9., 12., 11.5, 15.]);
    }
    drop((all, peer, partial));
    assert_eq!(weights.active_session_count(), 0);
    Ok(())
}

#[test]
fn managed_session_migration_preserves_carries_and_rejects_foreign_weights() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("mixed");
    checkpointed_mixed_package(&root)?;
    let load = |path: &Path| {
        Engine::from_workflow_package(
            path,
            None,
            &EngineConfig {
                native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
                ..Default::default()
            },
            32.try_into()?,
            None,
        )
    };
    let archive = temp.path().join("original.nxrtpackage");
    pack(&root, &archive)?;
    let mut source = load(&archive)?;
    let mut peer = load(&archive)?;
    fs::write(
        root.join("bias.bin"),
        [2.0f32, 3.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let mut foreign = load(&root)?;
    let from = source.create_session()?;
    let target = peer.create_session()?;
    let other = foreign.create_session()?;
    let turn = |id: String, delta| -> anyhow::Result<_> {
        let mut turn = request(delta)?.with_session_id(id);
        turn.inputs.remove("seed");
        Ok(turn)
    };
    source.run_pipeline(turn(from.to_string(), 1.)?)?;
    peer.run_pipeline(turn(target.to_string(), 4.)?)?;
    let limits = Default::default();
    let mut file = vec![];
    source.write_workflow_session_state(from, &mut file, limits)?;
    let mut unread = file.as_slice();
    assert!(
        foreign
            .restore_workflow_session_state(other, &mut unread, limits)
            .is_err()
    );
    assert_eq!(file.len() - unread.len(), 40);
    assert!(
        foreign
            .export_workflow_kv(&other.to_string(), "left")
            .is_err()
    );
    let source_version = source.session_version(from)?;
    let target_version = peer.session_version(target)?;
    let wrong = foreign.session_version(other)?;
    let err = source
        .handoff_managed_session_at_version(&source_version, &mut foreign, &wrong, u64::MAX)
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("package identity differs"),
        "{err:#}"
    );
    foreign.require_session_version(other, &wrong)?;
    let (cut, live) = source.capture_session_transfer(from, Default::default())?;
    let denial = cut.estimate_slot_restore(&foreign).unwrap_err();
    assert!(
        format!("{denial:#}").contains("package identity differs"),
        "{denial:#}"
    );
    let old = peer.observe_session_revision(target)?;
    // Both sessions have zero logical tokens even after another opaque write.
    peer.run_pipeline(turn(target.to_string(), 3.)?)?;
    assert!(!old.is_current());
    let replaced = peer.session_version(target)?;
    let check = peer.observe_session_revision(target)?;
    assert!(
        cut.restore_at_version(&mut peer, &target_version)
            .unwrap_err()
            .is::<nxrt_engine::SessionVersionConflict>()
    );
    assert!(
        source
            .migrate_session_at_version(
                &source_version,
                &mut peer,
                &target_version,
                Default::default()
            )
            .unwrap_err()
            .is::<nxrt_engine::SessionVersionConflict>()
    );
    assert!(live.is_current() && check.is_current());
    let stale = peer.prepare_session_fork_at_version(target, &replaced)?;
    drop(cut);
    let result = source.migrate_session_at_version(
        &source_version,
        &mut peer,
        &replaced,
        nxrt_engine::SessionTransferLimits {
            workflow: limits,
            ..Default::default()
        },
    )?;
    assert_eq!(result.logical_tokens, 0);
    assert!(result.materialized_tokens.is_none());
    assert!(!live.is_current() && !check.is_current());
    assert!(source.session_position(from).is_err());
    // Both cuts have zero tokens. Only the local incarnation distinguishes them.
    assert!(matches!(
        peer.fork_session(stale),
        Err(nxrt_engine::SessionForkError::StalePlan { .. })
    ));
    // Re-key both slots and the accumulator together into another live worker.
    let factory = nxrt_engine::managed::PreparedWorkflowPackage::discover(
        &archive,
        None,
        &EngineConfig {
            native_state_files: nxrt_engine::NativeStateFilePolicy::Required,
            ..Default::default()
        },
    )?
    .unwrap()
    .into_worker_factory(32.try_into()?, None)?;
    let mut resumed = factory.build_worker()?;
    let id = resumed.create_session()?;
    let src = peer.session_version(target)?;
    let dst = resumed.session_version(id)?;
    let report = peer.handoff_managed_session_at_version(&src, &mut resumed, &dst, u64::MAX)?;
    assert_eq!(report.migrated_slots, 2);
    // The sibling receives the tensor carry through the envelope and
    // both opaque histories through a single immutable frame.
    let (cut, _) = resumed.capture_session_transfer(
        id,
        nxrt_engine::SessionTransferLimits {
            storage: nxrt_engine::SessionTransferStorage::SharedSlots,
            ..Default::default()
        },
    )?;
    let mut sibling = factory.build_worker()?;
    let child = sibling.create_session()?;
    let base = sibling.session_version(child)?;
    cut.restore_at_version(&mut sibling, &base)?;
    for (worker, session) in [(&mut resumed, id), (&mut sibling, child)] {
        worker.run_pipeline(turn(session.to_string(), 2.)?)?;
        for slot in ["left", "right"] {
            assert_eq!(
                worker.export_workflow_kv(&session.to_string(), slot)?[1].to_vec_f32(),
                [5., 7., 6.5, 9., 9., 12., 11.5, 15.]
            );
        }
    }
    Ok(())
}

#[test]
fn managed_checkpoint_restores_empty_and_committed_frames_with_their_counts() -> anyhow::Result<()>
{
    use nxrt_engine::managed::ManagedKvStorage;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    fixture(&root)?;
    let archive = temp.path().join("generation.nxrtpackage");
    pack(&root, &archive)?;
    for managed_kv in [ManagedKvStorage::Paged, ManagedKvStorage::Contiguous] {
        let config = EngineConfig {
            managed_kv,
            page_size: 2,
            ..Default::default()
        };
        let mut engine =
            Engine::from_workflow_package(&archive, None, &config, 32.try_into()?, None)?;
        let owner = engine.create_session()?;
        let sibling = engine.create_session()?;
        let name = owner.to_string();
        let other = sibling.to_string();
        let empty = engine.checkpoint_workflow_session(&name)?;
        let step = |e: &mut Engine, id| e.generate_in_session(id, input("unused").request);
        let rows = |e: &Engine, id: &str| -> anyhow::Result<_> {
            Ok(e.export_workflow_kv(id, "left")?.map(|t| t.to_vec_f32()))
        };
        let first = step(&mut engine, owner)?.token_ids;
        let cut = engine.checkpoint_workflow_session(&name)?;
        let expected = rows(&engine, &name)?;
        let second = step(&mut engine, owner)?.token_ids;
        let advanced = rows(&engine, &name)?;
        assert_ne!(expected, advanced);
        let old = engine.session_version(owner)?;
        engine.restore_workflow_session_checkpoint(&other, &cut)?;
        assert_eq!(engine.session_token_count(sibling)?, first.len());
        assert_eq!(rows(&engine, &other)?, expected);
        assert_eq!(engine.session_version(owner)?, old);
        let pinned = engine.session_version(sibling)?;
        for _ in 0..2 {
            let revision = engine.observe_session_revision(owner)?;
            engine.restore_workflow_session_checkpoint(&name, &cut)?;
            assert!(!revision.is_current());
            assert_eq!(engine.session_token_count(owner)?, first.len());
            assert_eq!(rows(&engine, &name)?, expected);
            assert_eq!(step(&mut engine, owner)?.token_ids, second);
            assert_eq!(rows(&engine, &name)?, advanced);
        }
        engine.restore_workflow_session_checkpoint(&name, &empty)?;
        assert!(rows(&engine, &name).is_err());
        assert_eq!(engine.session_token_count(owner)?, 0);
        assert_eq!(step(&mut engine, owner)?.token_ids, first);
        assert_eq!(rows(&engine, &name)?, expected);
        assert_eq!(engine.session_version(sibling)?, pinned);
        assert_eq!(rows(&engine, &other)?, expected);
    }
    Ok(())
}

#[test]
fn versioned_pin_managed_keeps_private_slots_after_child_close() -> anyhow::Result<()> {
    use nxrt_engine::managed::ManagedKvStorage;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    fixture(&root)?;
    let archive = temp.path().join("generation.nxrtpackage");
    pack(&root, &archive)?;
    let step = |e: &mut Engine, id| e.generate_in_session(id, input("unused").request);
    let rows = |e: &Engine, id: nxrt_engine::SessionId| -> anyhow::Result<_> {
        Ok(e.export_workflow_kv(&id.to_string(), "left")?
            .map(|t| t.to_vec_f32()))
    };
    for managed_kv in [ManagedKvStorage::Paged, ManagedKvStorage::Contiguous] {
        let config = EngineConfig {
            managed_kv,
            page_size: 2,
            ..Default::default()
        };
        let mut engine =
            Engine::from_workflow_package(&archive, None, &config, 32.try_into()?, None)?;
        let parent = engine.create_session()?;
        step(&mut engine, parent)?;
        let base = engine.session_version(parent)?;
        let original = engine.checkpoint_session_at_version(&base)?;
        let prefix = rows(&engine, parent)?;
        let plan = engine.prepare_session_fork_at_version(parent, &base)?;
        let child = engine.fork_session(plan)?;
        step(&mut engine, child)?;
        let tip = engine.session_version(child)?;
        let count = engine.session_token_count(child)?;
        let saved = engine.checkpoint_session_at_version(&tip)?;
        let pin = saved.clone();
        drop(saved);
        let accepted = rows(&engine, child)?;
        let next = step(&mut engine, child)?.token_ids;
        let advanced = rows(&engine, child)?;
        assert_ne!(advanced, accepted);
        engine.close_session(child)?;
        let historical = pin.fork(&mut engine)?;
        assert_eq!(engine.session_token_count(historical)?, count);
        assert_eq!(rows(&engine, historical)?, accepted);
        let grandchild = engine.session_version(historical)?;
        assert!(
            engine
                .promote_session_at_version(&base, &grandchild)
                .is_err()
        );
        assert_eq!(step(&mut engine, historical)?.token_ids, next);
        assert_eq!(rows(&engine, historical)?, advanced);
        engine.close_session(historical)?;
        assert_eq!(rows(&engine, parent)?, prefix);
        let selected = pin.promote_at_version(&mut engine, &base)?;
        assert_eq!(engine.session_token_count(parent)?, count);
        assert_eq!(rows(&engine, parent)?, accepted);
        assert_eq!(step(&mut engine, parent)?.token_ids, next);
        assert_eq!(rows(&engine, parent)?, advanced);
        assert!(original.restore_at_version(&mut engine, &selected).is_err());
        let now = engine.session_version(parent)?;
        let rolled = original.restore_at_version(&mut engine, &now)?;
        assert_eq!(rows(&engine, parent)?, prefix);
        assert!(pin.promote_at_version(&mut engine, &rolled).is_err());
    }
    Ok(())
}

#[test]
fn session_path_workflow_publishes_private_slots_once() -> anyhow::Result<()> {
    use nxrt_engine::managed::ManagedKvStorage::{Contiguous, Dense, Paged};
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    fixture(&root)?;
    let archive = temp.path().join("generation.nxrtpackage");
    pack(&root, &archive)?;
    let step = |e: &mut Engine, id| e.generate_in_session(id, input("unused").request);
    let rows = |e: &Engine, id: nxrt_engine::SessionId| -> anyhow::Result<_> {
        Ok(e.export_workflow_kv(&id.to_string(), "left")?
            .map(|t| t.to_vec_f32()))
    };
    for managed_kv in [Dense, Paged, Contiguous] {
        let config = EngineConfig {
            managed_kv,
            page_size: 2,
            ..Default::default()
        };
        for pinned in [false, true] {
            let mut engine =
                Engine::from_workflow_package(&archive, None, &config, 32.try_into()?, None)?;
            let parent = engine.create_session()?;
            step(&mut engine, parent)?;
            let prefix = rows(&engine, parent)?;
            let base = engine.session_version(parent)?;
            let plan = engine.prepare_session_fork_at_version(parent, &base)?;
            let child = engine.fork_session(plan)?;
            step(&mut engine, child)?;
            let intermediate = rows(&engine, child)?;
            let via = [engine.session_version(child)?];
            let plan = engine.prepare_session_fork_at_version(child, &via[0])?;
            let leaf = engine.fork_session(plan)?;
            step(&mut engine, leaf)?;
            let tip = engine.session_version(leaf)?;
            let chosen = rows(&engine, leaf)?;
            let count = engine.session_token_count(leaf)?;
            let saved = engine.checkpoint_session_at_version(&tip)?;
            assert!(saved.promote_at_version(&mut engine, &base).is_err());
            assert_eq!(rows(&engine, parent)?, prefix);
            let next = if pinned {
                step(&mut engine, leaf)?;
                assert!(
                    engine
                        .promote_session_path_at_version(&base, &via, &tip)
                        .is_err()
                );
                engine.close_session(leaf)?;
                saved.promote_path_at_version(&mut engine, &base, &via)?
            } else {
                let result = engine.promote_session_path_at_version(&base, &via, &tip)?;
                assert_eq!(engine.session_version(leaf)?, tip);
                result
            };
            assert_ne!(next, base);
            assert_eq!(engine.session_version(parent)?, next);
            assert_eq!(engine.session_version(child)?, via[0]);
            assert_eq!(rows(&engine, child)?, intermediate);
            assert_eq!(rows(&engine, parent)?, chosen);
            assert_eq!(engine.session_token_count(parent)?, count);
            assert!(
                saved
                    .promote_path_at_version(&mut engine, &next, &via)
                    .is_err()
            );
            let fresh = engine.create_session()?;
            for _ in 0..3 {
                step(&mut engine, fresh)?;
            }
            assert_eq!(
                step(&mut engine, parent)?.token_ids,
                step(&mut engine, fresh)?.token_ids
            );
            assert_eq!(rows(&engine, parent)?, rows(&engine, fresh)?);
            step(&mut engine, child)?;
            assert_eq!(rows(&engine, child)?, chosen);
        }
    }
    Ok(())
}

#[test]
fn managed_session_selection_replaces_private_slots_and_keeps_siblings_isolated()
-> anyhow::Result<()> {
    use nxrt_engine::managed::ManagedKvStorage;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    fixture(&root)?;
    let archive = temp.path().join("generation.nxrtpackage");
    pack(&root, &archive)?;
    let history = |engine: &Engine, id: String| -> anyhow::Result<_> {
        Ok(engine
            .export_workflow_kv(&id, "left")?
            .map(|v| v.to_vec_f32()))
    };
    for managed_kv in [ManagedKvStorage::Paged, ManagedKvStorage::Contiguous] {
        let config = EngineConfig {
            managed_kv,
            page_size: 2,
            ..Default::default()
        };
        let mut engine =
            Engine::from_workflow_package(&archive, None, &config, 32.try_into()?, None)?;
        let parent = engine.create_session()?;
        engine.generate_in_session(parent, input("unused").request)?;
        let base = engine.session_version(parent)?;
        let prefix = history(&engine, parent.to_string())?;
        let plan = engine.prepare_session_fork_at_version(parent, &base)?;
        let sibling = engine.fork_session(plan)?;
        let plan = engine.prepare_session_fork_at_version(parent, &base)?;
        let child = engine.fork_session(plan)?;
        engine.generate_in_session(child, input("unused").request)?;
        let tip = engine.session_version(child)?;
        let chosen = history(&engine, child.to_string())?;
        assert_ne!(chosen, prefix);
        let next = engine.promote_session_at_version(&base, &tip)?;
        assert_eq!(engine.session_version(parent)?, next);
        assert_eq!(engine.session_version(child)?, tip);
        assert_eq!(
            engine.session_position(parent)?,
            engine.session_position(child)?
        );
        assert_eq!(history(&engine, parent.to_string())?, chosen);
        engine.generate_in_session(parent, input("unused").request)?;
        assert_ne!(history(&engine, parent.to_string())?, chosen);
        assert_eq!(history(&engine, child.to_string())?, chosen);
        assert_eq!(history(&engine, sibling.to_string())?, prefix);
        engine.close_session(child)?;
        engine.close_session(sibling)?;
        let fresh = engine.create_session()?;
        for _ in 0..3 {
            engine.generate_in_session(fresh, input("unused").request)?;
        }
        assert_eq!(
            history(&engine, parent.to_string())?,
            history(&engine, fresh.to_string())?
        );
    }
    Ok(())
}

#[test]
fn slot_retention_counts_pinned_backing_after_the_writer_closes() -> anyhow::Result<()> {
    use nxrt_engine::managed::{
        ManagedKvStorage::{Contiguous, Dense, Paged},
        SlotScope::{All, Group, Slot},
        WorkflowSlotPin::{Session, Workflow},
    };
    let temp = tempfile::tempdir()?;
    let package = handoff_package(temp.path())?;
    for storage in [Dense, Paged, Contiguous] {
        let mut engine = handoff_engine(&package, storage, 32, None)?;
        let parent = engine.create_session()?;
        let name = parent.to_string();
        let empty = engine.checkpoint_workflow_session(&name)?;
        let err = engine
            .workflow_slot_retention(&[], &[Workflow(&empty)], All)
            .unwrap_err();
        assert!(err.to_string().contains("no committed slots"), "{err:#}");
        engine.generate_in_session(parent, input("x").request)?;
        let stamp = engine.session_version(parent)?;
        let base = engine.checkpoint_session_at_version(&stamp)?;
        let clone = base.clone();
        let err = engine
            .workflow_slot_retention(&[], &[Session(&base), Session(&clone)], All)
            .unwrap_err();
        assert!(err.to_string().contains("duplicate checkpoint"), "{err:#}");
        let shared = engine.workflow_slot_retention(&[&name], &[Session(&base)], All)?;
        assert_eq!(shared.additional_bytes(), 0);
        assert_eq!(shared.additional_units(), 0);
        assert_eq!(shared.combined.shared_bytes, shared.live.unique_bytes);
        let child = base.fork(&mut engine)?;
        engine.generate_in_session(parent, input("x").request)?;
        engine.generate_in_session(child, input("x").request)?;
        let child_name = child.to_string();
        let local = engine.checkpoint_workflow_session(&child_name)?;
        let child_version = engine.session_version(child)?;
        let tip = engine.checkpoint_session_at_version(&child_version)?;
        let scope = Slot("left");
        let both = engine.workflow_slot_storage(&[&name, &child_name], scope)?;
        let only_child = engine.workflow_slot_storage(&[&child_name], scope)?;
        let only_parent = engine.workflow_slot_storage(&[&name], scope)?;
        engine.close_session(child)?;
        let report =
            engine.workflow_slot_retention(&[&name], &[Session(&tip)], Group("history"))?;
        assert_eq!(report.live, only_parent);
        assert_eq!(report.combined, both);
        assert_eq!(
            report.additional_bytes(),
            only_child.unique_bytes - both.shared_bytes
        );
        assert_eq!(
            report.additional_units(),
            only_child.unique_units - both.shared_units
        );
        assert!(report.additional_bytes() > 0);
        // Distinct pins of the same worker count as two references but
        // neither adds a second physical copy of any page or live split.
        let saved = [Workflow(&local), Session(&tip)];
        let union = engine.workflow_slot_retention(&[&name], &saved, All)?;
        assert_eq!(union.additional_bytes(), report.additional_bytes());
        assert_eq!(union.combined.cow_bytes, both.cow_bytes);
        assert_eq!(
            union.combined.referenced_bytes,
            both.referenced_bytes + only_child.referenced_bytes
        );
        let alone = engine.workflow_slot_retention(&[], &saved, scope)?;
        assert_eq!(alone.live.unique_bytes, 0);
        assert_eq!(alone.additional_bytes(), only_child.unique_bytes);
        assert_eq!(alone.combined.shared_bytes, only_child.unique_bytes);
        let other = handoff_engine(&package, storage, 32, None)?;
        for pin in saved {
            let err = other.workflow_slot_retention(&[], &[pin], All).unwrap_err();
            assert!(
                err.to_string().contains("different plan or worker"),
                "{err:#}"
            );
        }
        let resumed = tip.fork(&mut engine)?;
        assert_eq!(
            engine.workflow_slot_storage(&[&resumed.to_string()], scope)?,
            only_child
        );
        engine.close_session(resumed)?;
        engine.close_session(parent)?;
    }
    Ok(())
}

#[test]
fn live_slot_storage_counts_only_selected_branches_and_backing() -> anyhow::Result<()> {
    use nxrt_engine::managed::ManagedKvStorage::{Contiguous, Dense, Paged};
    use nxrt_engine::managed::SlotScope::{All, Group, Slot};
    let left = Slot("left");
    let temp = tempfile::tempdir()?;
    let package = handoff_package(temp.path())?;
    for (storage, bytes, units) in [(Dense, 80, 2), (Paged, 96, 3), (Contiguous, 512, 1)] {
        let mut engine = handoff_engine(&package, storage, 32, None)?;
        let parent = engine.create_session()?;
        let p = parent.to_string();
        assert!(engine.workflow_slot_storage(&[&p], left).is_err());
        engine.generate_in_session(parent, input("x").request)?;
        let fork = |engine: &mut Engine| -> anyhow::Result<_> {
            let plan = engine.prepare_session_fork(parent, engine.session_position(parent)?)?;
            Ok(engine.fork_session(plan)?)
        };
        let child = fork(&mut engine)?;
        let sibling = fork(&mut engine)?;
        let c = child.to_string();
        let s = sibling.to_string();
        let old = engine.session_version(parent)?;
        let pins = engine.workflow_slot_storage(&[&p, &c, &s], left)?;
        assert_eq!(
            engine.workflow_slot_storage(&[&p, &c, &s], Group("history"))?,
            pins
        );
        assert_eq!(engine.workflow_slot_storage(&[&p, &c, &s], All)?, pins);
        let err = engine
            .workflow_slot_storage(&[&p], Group("left"))
            .unwrap_err();
        assert!(err.to_string().contains("workflow.slot_groups"), "{err:#}");
        assert!(engine.workflow_slot_storage(&[], All).is_err());
        assert_eq!(pins.logical_bytes, 3 * 80);
        assert_eq!((pins.unique_units, pins.shared_units), (units, units));
        assert_eq!((pins.unique_bytes, pins.shared_bytes), (bytes, bytes));
        assert_eq!(pins.saved_bytes(), 2 * bytes);
        assert_eq!(engine.workflow_slot_storage(&[&p], left)?.shared_bytes, 0);
        let err = engine.workflow_slot_storage(&[&p, &p], left).unwrap_err();
        assert!(err.to_string().contains("duplicate session"), "{err:#}");
        assert!(
            engine
                .workflow_slot_storage(&[&p], Slot("missing"))
                .is_err()
        );
        engine.require_session_version(parent, &old)?;

        // Same contents and local page numbers, independent backing.
        let other = engine.create_session()?;
        engine.generate_in_session(other, input("x").request)?;
        let independent = engine.workflow_slot_storage(&[&p, &other.to_string()], left)?;
        assert_eq!(
            (independent.unique_bytes, independent.shared_bytes),
            (2 * bytes, 0)
        );
        engine.close_session(other)?;

        engine.generate_in_session(child, input("x").request)?;
        let first = engine.workflow_slot_storage(&[&p, &c], left)?;
        // The first writer extends unused space in the same bank or
        // last page. A second writer must detach to preserve it.
        assert_eq!(
            first.shared_bytes,
            match storage {
                Dense => 0,
                Paged => 96,
                Contiguous => 512,
            }
        );
        engine.generate_in_session(sibling, input("x").request)?;
        let both = engine.workflow_slot_storage(&[&c, &s], left)?;
        assert_eq!(both.shared_bytes, if storage == Paged { 64 } else { 0 });
        assert_eq!(both.shared_units, if storage == Paged { 2 } else { 0 });
        assert_eq!((first.cow_units, first.cow_bytes), (0, 0));
        let copied = match storage {
            Dense => (0, 0),
            Paged => (1, 32),
            Contiguous => (1, 80),
        };
        assert_eq!((both.cow_units, both.cow_bytes), copied, "{storage:?}");
        let original = engine.workflow_slot_storage(&[&p, &c], All)?;
        assert_eq!((original.cow_units, original.cow_bytes), (0, 0));
        let scope = Group("history");
        let baseline = engine.workflow_slot_storage(&[&p, &c], scope)?;
        let combined = engine.workflow_slot_storage(&[&p, &c, &s], scope)?;
        assert_eq!(combined.cow_bytes - baseline.cow_bytes, copied.1);
        let isolated = engine.workflow_slot_storage(&[&s], scope)?;
        assert_eq!((isolated.cow_units, isolated.cow_bytes), copied);
        assert_eq!(both.referenced_bytes, both.unique_bytes + both.shared_bytes);
        engine.close_session(parent)?;
        assert_eq!(engine.workflow_slot_storage(&[&c, &s], left)?, both);
        engine.close_session(child)?;
        assert!(engine.workflow_slot_storage(&[&c, &s], left).is_err());
        assert_eq!(engine.workflow_slot_storage(&[&s], left)?.saved_bytes(), 0);
    }
    Ok(())
}

#[test]
fn generation_storage_policy_follows_live_branches() -> anyhow::Result<()> {
    use nxrt_engine::managed::ManagedKvStorage;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    fixture(&root)?;
    let (tokens, kv) = explicit(&root)?;
    let archive = temp.path().join("generate.nxrtpackage");
    pack(&root, &archive)?;
    for managed_kv in [ManagedKvStorage::Paged, ManagedKvStorage::Contiguous] {
        let config = EngineConfig {
            managed_kv,
            page_size: 2,
            ..Default::default()
        };
        let mut engine =
            Engine::from_workflow_package(&archive, None, &config, 32.try_into()?, None)?;
        let accounting = engine.governor().memory_accounting();
        let parent = engine.create_session()?;
        let reply = engine.generate_in_session(parent, input("unused").request)?;
        assert_eq!(reply.token_ids.as_slice(), tokens);
        let plan = engine.prepare_session_fork(parent, engine.session_position(parent)?)?;
        let child = engine.fork_session(plan)?;
        engine.close_session(parent)?;
        for (actual, expected) in engine
            .export_workflow_kv(&child.to_string(), "left")?
            .iter()
            .zip(&kv)
        {
            assert_eq!(actual.to_vec_f32(), expected.to_vec_f32());
        }
        engine.generate_in_session(child, input("unused").request)?;
        let rows = engine.export_workflow_kv(&child.to_string(), "left")?[0].shape[2];
        assert!(rows > 5);
        let before = accounting.host_snapshot().used;
        engine.close_session(child)?;
        let released = before - accounting.host_snapshot().used;
        // FP32 key and value each have two elements per row. Closing the
        // final branch must retire its pool or its capacity-sized bank.
        let min_rows = if managed_kv == ManagedKvStorage::Paged {
            rows.next_multiple_of(2)
        } else {
            32
        };
        assert!(
            released >= (min_rows * 16) as u64,
            "{managed_kv:?} released {released}"
        );
    }
    Ok(())
}

#[test]
fn generation_storage_policy_rejects_invalid_pages_at_load() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    fixture(temp.path())?;
    for (page_size, expected) in [
        (0, "page_size must be greater than zero"),
        (usize::MAX, "addressable pages"),
    ] {
        let config = EngineConfig {
            managed_kv: nxrt_engine::managed::ManagedKvStorage::Paged,
            page_size,
            ..Default::default()
        };
        let error = Engine::from_workflow_package(temp.path(), None, &config, 32.try_into()?, None)
            .err()
            .expect("invalid page size was admitted");
        assert!(format!("{error:#}").contains(expected), "{error:#}");
    }
    Ok(())
}

#[test]
fn generation_storage_policy_charges_on_use_and_honors_slot_overrides() -> anyhow::Result<()> {
    use nxrt_engine::managed::{ManagedKvStorage, PreparedWorkflowPackage};
    let root = tempfile::tempdir()?;
    fixture(root.path())?;
    // A single page needs 32 MiB. Discovery and admission do not reserve it.
    let mut config = EngineConfig {
        managed_kv: ManagedKvStorage::Paged,
        page_size: 2 << 20,
        ..Default::default()
    };
    config.limits.host_ram_limit = nxrt_engine::ResourceLimit::Bytes(16 << 20);
    let discover = || {
        PreparedWorkflowPackage::discover(root.path(), None, &config)
            .map(|p| p.expect("managed package"))
    };
    let mut engine = discover()?.into_engine(32.try_into()?, None)?;
    for _ in 0..2 {
        let error = engine
            .generate_with_pipeline_request(input("a"))
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("Host memory budget"),
            "{error:#}"
        );
        assert!(engine.export_workflow_kv("a", "left").is_err());
    }
    drop(engine);
    let mut engine = discover()?.into_engine_with(32.try_into()?, None, |bindings| {
        bindings.bind_kv_store("left", Arc::new(bindings.contiguous_kv()));
        Ok(())
    })?;
    let reply = engine.generate_with_pipeline_request(input("a"))?;
    assert_eq!(reply.token_ids.as_slice(), [4, 5]);
    Ok(())
}

#[test]
fn generation_binds_governed_kv_and_prepared_components() -> anyhow::Result<()> {
    use nxrt_engine::managed::{ManagedPreparation, PreparedWorkflowPackage};
    use nxrt_kv::LayerTensorConfig;
    use nxrt_session::SharedWeightGroup;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    fixture(&root)?;
    let (tokens, kv) = explicit(&root)?;
    let target = super::stage_artifact(&root, "project", "head.onnx", "cache-v1")?;
    let archive = temp.path().join("generate.nxrtpackage");
    pack(&root, &archive)?;
    let config = EngineConfig {
        // Explicit per-slot pools must win over the configured engine policy.
        managed_kv: nxrt_engine::managed::ManagedKvStorage::Contiguous,
        host_placement: Some(Arc::new(placement::Route::default())),
        context_limit: Some(12.try_into()?),
        ..Default::default()
    };
    for (source, paged, factory) in [
        (&root, false, false),
        (&archive, true, false),
        (&archive, true, true),
    ] {
        let package = PreparedWorkflowPackage::discover(source, None, &config)?.unwrap();
        let group = SharedWeightGroup::new("generation");
        let mut pages = None;
        let mut banks = None;
        let expected = target.clone();
        let installed = Arc::new(AtomicUsize::default());
        let count = installed.clone();
        let configure =
            |bindings: &mut nxrt_engine::managed::ManagedEngineBindings<'_>| -> anyhow::Result<()> {
                assert_eq!(bindings.capacity().get(), 12);
                let store: Arc<dyn nxrt_session::state::KvRowStore> = if paged {
                    let pool = bindings.paged_kv(
                        LayerTensorConfig::new(1, 2),
                        2.try_into()?,
                        4.try_into()?,
                    )?;
                    pages = Some(pool.clone());
                    Arc::new(pool)
                } else {
                    let pool = bindings.contiguous_kv();
                    banks = Some(pool.clone());
                    Arc::new(pool)
                };
                bindings.bind_kv_store("left", store);
                bindings.prepared.insert(
                    "project",
                    ManagedPreparation {
                        selection: onnx_model_package::SelectionRequest::named("cpu"),
                        stages: vec![nxrt_engine::StagePreparation::file(
                            target.profile.clone(),
                            4,
                            temp.path().into(),
                            move |actual, reader| {
                                assert_eq!(actual, &expected);
                                let mut bytes = Vec::new();
                                reader.read_to_end(&mut bytes)?;
                                assert_eq!(bytes, b"plan");
                                Ok(())
                            },
                            move |_, _| {
                                count.fetch_add(1, Ordering::Relaxed);
                                Ok(())
                            },
                        )],
                    },
                );
                Ok(())
            };
        let mut engine = if factory {
            let workers = package.into_worker_factory_with(32.try_into()?, None, |bindings| {
                bindings.weights = Some(&group);
                configure(bindings)
            })?;
            assert_eq!(installed.load(Ordering::Relaxed), 0);
            workers.build_worker()?
        } else {
            package.into_engine_with(32.try_into()?, None, |bindings| {
                bindings.weights = Some(&group);
                configure(bindings)
            })?
        };
        assert_eq!(installed.load(Ordering::Relaxed), 1);
        assert!(group.active_session_count() >= 3);
        let accounting = engine.governor().memory_accounting();
        let parent = engine.create_session()?;
        let result = engine.generate_in_session(parent, input("unused").request)?;
        assert_eq!(result.token_ids.as_slice(), tokens);
        let position = engine.session_position(parent)?;
        let plan = engine.prepare_session_fork(parent, position)?;
        let child = engine.fork_session(plan)?;
        if let Some(pool) = &pages {
            assert_eq!(pool.live_page_counts()?, (3, 0));
        }
        engine.generate_in_session(child, input("unused").request)?;
        for (actual, expected) in engine
            .export_workflow_kv(&parent.to_string(), "left")?
            .iter()
            .zip(&kv)
        {
            assert_eq!(actual.to_vec_f32(), expected.to_vec_f32());
        }
        if let Some(pool) = &pages {
            assert!(pool.live_page_counts()?.1 >= 2, "share the sealed prefix");
        }
        // Only the child has advanced. Its new tail occupies previously
        // unpinned rows, so a contiguous bank still owes no prefix copy.
        if let Some(pool) = &banks {
            assert!(pool.invocation_bytes_read() > 0);
            assert_eq!(pool.fork_bytes_copied(), 0);
        }
        let history = |engine: &Engine| -> anyhow::Result<_> {
            Ok(engine
                .export_workflow_kv(&child.to_string(), "left")?
                .map(|v| v.to_vec_f32()))
        };
        let advanced = history(&engine)?;
        let mut different = input("unused").request;
        different.prompt = GeneratePrompt::TokenIds(vec![2, 1, 3]);
        engine.generate_in_session(parent, different)?;
        assert_eq!(history(&engine)?, advanced);
        assert_ne!(
            engine.export_workflow_kv(&parent.to_string(), "left")?[0].to_vec_f32(),
            advanced[0]
        );
        if let Some(pool) = &banks {
            assert_eq!(pool.fork_bytes_copied(), 5 * 4 * 4);
        }
        assert_eq!(installed.load(Ordering::Relaxed), 1);
        let live = pages.as_ref().map(|p| p.live_page_counts()).transpose()?;
        drop(engine);
        assert_eq!(group.active_session_count(), 0);
        if let Some(pool) = pages {
            assert_eq!(pool.live_page_counts()?, (0, 0));
            let held = accounting.host_snapshot().used;
            drop(pool);
            let live_pages = live.unwrap().0;
            assert!(live_pages > 4, "pool must grow beyond its initial grant");
            assert!(held - accounting.host_snapshot().used >= live_pages as u64 * 2 * 4 * 4);
        }
    }
    Ok(())
}

#[test]
fn generation_pool_pressure_reclaims_private_pages_and_retries_the_same_turn() -> anyhow::Result<()>
{
    use nxrt_engine::managed::PreparedWorkflowPackage;
    let root = tempfile::tempdir()?;
    fixture(root.path())?;
    let package =
        PreparedWorkflowPackage::discover(root.path(), None, &EngineConfig::default())?.unwrap();
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};
    // Isolate the KV grant from ordinary Host allocations. No spill or
    // growth beyond seven pages is possible with this external authority.
    let ledger = LeaseLedger::new(0, 7 * 2 * 4 * 4, 0);
    let pool = nxrt_engine::native_decode::PagedKvStore::new(nxrt_kv::PagedKvCache::new_leased(
        2,
        nxrt_kv::KvQuantConfig::homogeneous(nxrt_kv::KvDType::F32, 1),
        vec![nxrt_kv::LayerTensorConfig::new(1, 2)],
        7,
        &LedgerGovernor::new(ledger.clone()),
        Tier::Host,
        HolderId::new(1),
    )?)?;
    let mut engine = package.into_engine_with(32.try_into()?, None, |bindings| {
        bindings.bind_kv_store("left", Arc::new(pool.clone()));
        Ok(())
    })?;
    let active = engine.create_session()?;
    let peer = engine.create_session()?;
    let history = |engine: &Engine| -> anyhow::Result<_> {
        Ok(engine
            .export_workflow_kv(&active.to_string(), "left")?
            .map(|v| v.to_vec_f32()))
    };
    // Each session pins three pages. A private three-row append needs
    // both a detached tail and a new page, but only one page is free.
    for id in [active, peer] {
        engine.generate_in_session(id, input("unused").request)?;
    }
    let before = history(&engine)?;
    let position = engine.session_position(active)?;
    assert_eq!(pool.live_page_counts()?, (6, 0));
    let error = engine
        .generate_in_session(active, input("unused").request)
        .expect_err("a single free page cannot admit the private suffix");
    assert!(format!("{error:#}").contains("pages"), "{error:#}");
    assert_eq!(engine.session_position(active)?, position);
    assert_eq!(history(&engine)?, before);
    assert_eq!(pool.live_page_counts()?, (6, 0));
    engine.reset_session(peer)?;
    assert_eq!(pool.live_page_counts()?, (3, 0));
    let retried = engine.generate_in_session(active, input("unused").request)?;
    let mut reference = open(root.path())?;
    let id = reference.create_session()?;
    reference.generate_in_session(id, input("unused").request)?;
    let uninterrupted = reference.generate_in_session(id, input("unused").request)?;
    assert_eq!(retried.token_ids, uninterrupted.token_ids);
    assert_eq!(
        history(&engine)?,
        reference
            .export_workflow_kv(&id.to_string(), "left")?
            .map(|v| v.to_vec_f32())
    );
    drop((engine, pool));
    assert_eq!(ledger.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn generation_rejects_invalid_pool_and_unknown_slot_before_execution() -> anyhow::Result<()> {
    use nxrt_engine::managed::PreparedWorkflowPackage;
    use nxrt_kv::LayerTensorConfig;
    let root = tempfile::tempdir()?;
    fixture(root.path())?;
    let mut config = EngineConfig::default();
    config.limits.host_ram_limit = nxrt_engine::ResourceLimit::Bytes(16 << 20);
    let package = PreparedWorkflowPackage::discover(root.path(), None, &config)?.unwrap();
    let err = package
        .into_engine_with(32.try_into()?, None, |bindings| {
            let pool = |width| {
                bindings.paged_kv(
                    LayerTensorConfig::new(1, width),
                    64.try_into()?,
                    1024.try_into()?,
                )
            };
            let err = pool(0).err().expect("zero width");
            assert!(format!("{err:#}").contains("geometry"), "{err:#}");
            let err = pool(128).err().expect("64 MiB exceeds Host budget");
            assert!(format!("{err:#}").contains("Host memory budget"), "{err:#}");
            let admitted = pool(2)?;
            bindings.bind_kv_store("unknown", Arc::new(admitted));
            Ok(())
        })
        .err()
        .expect("unknown slot");
    assert!(
        format!("{err:#}").contains("unknown owner overrides"),
        "{err:#}"
    );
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
    let saved = engine.export_workflow_kv("a", "left")?[0].to_vec_f32();
    let cut = engine.checkpoint_workflow_session("a")?;
    engine.forget_workflow_session("a")?;
    assert!(engine.export_workflow_kv("a", "left").is_err());
    engine.restore_workflow_session_checkpoint("a", &cut)?;
    assert_eq!(
        engine.export_workflow_kv("a", "left")?[0].to_vec_f32(),
        saved
    );
    engine.forget_workflow_session("a")?;
    drop(cut);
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

#[path = "placement.rs"]
mod placement;
