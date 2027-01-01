use super::*;

#[test]
fn declared_boundary_ids_and_empty_control_candidates_share_terminal_grammar_state() {
    // These normal/user-defined spellings are outside upstream's automatic
    // CONTROL spelling overrides. Their ordinary bytes remain real events.
    for kind in [1, 4] {
        for scheme in ["always", "first"] {
            let name = format!("{kind}-true-{scheme}");
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("boundary.data");
            std::fs::write(
                &path,
                std::fs::read(
                    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../nxrt-model-io/tests/fixtures")
                        .join(format!("spm-boundary-{name}.gguf")),
                )
                .unwrap(),
            )
            .unwrap();
            let tokenizer = nxrt_model_io::TokenizerAsset {
                path,
                format: nxrt_metadata::TokenizerArtifactFormat::GgufVocabulary,
            }
            .load()
            .unwrap();
            drop(root);
            let candidates = [1, 2, 260, 274].map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: false,
            });
            let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
            for (target, endings, history, expected, eof_before, eof_after) in [
                (
                    "h[boundary_end]",
                    vec![],
                    vec![260, 2],
                    [false, true, false, true],
                    false,
                    true,
                ),
                (
                    "h",
                    vec![2],
                    vec![260],
                    [false, true, false, true],
                    true,
                    true,
                ),
                (
                    "h[boundary_end]",
                    vec![2],
                    vec![260],
                    [false, false, false, true],
                    false,
                    false,
                ),
            ] {
                let constraint = ContentConstraint::text(
                    &tokenizer,
                    &crate::config::TextGrammar::Regex(regex_syntax::escape(target)),
                    ProjectionKind::Plain,
                    "",
                    256,
                    ConstraintTokens::decoded(endings, &Default::default(), None, 8),
                )
                .unwrap();
                let context = ProcessorContext {
                    generated_tokens: &history,
                    ..Default::default()
                };
                let mut prepared = constraint.prepare(&context, &scope).unwrap();
                let mut actual = [false; 4];
                constraint
                    .allowed_next_tokens(
                        &context,
                        TokenCandidateSource::from_slice(&candidates),
                        &mut actual,
                        &mut prepared,
                    )
                    .unwrap();
                assert_eq!(
                    actual, expected,
                    "{name}, target={target}, history={history:?}"
                );
                assert_eq!(constraint.can_finish(&context, &scope).unwrap(), eof_before);
                let mut after = history.clone();
                after.push(274);
                let after_context = ProcessorContext {
                    generated_tokens: &after,
                    ..Default::default()
                };
                assert_eq!(
                    constraint.can_finish(&after_context, &scope).unwrap(),
                    eof_after
                );
                // Candidate checks and EOF forks never consume the saved
                // pending EOS. Repeating the exact mask must stay equal.
                let mut repeated = constraint.prepare(&context, &scope).unwrap();
                let mut again = [false; 4];
                constraint
                    .allowed_next_tokens(
                        &context,
                        TokenCandidateSource::from_slice(&candidates),
                        &mut again,
                        &mut repeated,
                    )
                    .unwrap();
                assert_eq!(again, actual);
            }
        }
    }
}

#[test]
fn canonical_descriptor_is_lazy_fallible_admitted_and_refunded_with_payload_owners()
-> anyhow::Result<()> {
    use nxrt_memory_api::{MemoryError, Tier};
    let layout = OwnedCanonicalDecoder::layout();
    let bytes = u64::try_from(layout.size())?;
    let small = crate::ProcessorAllocationScope::standalone(bytes - 1);
    let built = std::cell::Cell::new(false);
    let allocated = std::cell::Cell::new(false);
    let allocate = |requested| {
        allocated.set(true);
        // SAFETY: production allocate_with supplies its exact nonzero Box layout.
        unsafe { std::alloc::alloc(requested) }
    };
    // SAFETY: the callback returns null or correctly aligned global storage.
    let refused = unsafe {
        OwnedCanonicalDecoder::allocate_with(
            &small,
            || {
                built.set(true);
                Ok(TokenTextDecoder::from_preserved_owner(
                    Arc::new(Default::default()),
                    &small,
                ))
            },
            allocate,
        )
    }
    .err()
    .context("actual descriptor layout must not fit below its size")?;
    assert!(refused.chain().any(|cause| matches!(cause.downcast_ref::<MemoryError>(), Some(MemoryError::TierExhausted { requested, .. }) if *requested == bytes)), "{refused:#}");
    assert!(
        !built.get() && !allocated.get(),
        "descriptor admission must precede state construction and its backing allocator"
    );
    assert_eq!(small.memory_governor().used(Tier::Host), 0);

    let oom_scope = crate::ProcessorAllocationScope::standalone(bytes);
    let called = std::cell::Cell::new(None);
    let null_allocate = |requested: std::alloc::Layout| {
        assert_eq!(
            oom_scope.memory_governor().used(Tier::Host),
            bytes,
            "hold the real permit when entering the allocator"
        );
        called.set(Some((requested.size(), requested.align())));
        std::ptr::null_mut()
    };
    // SAFETY: null is an explicitly permitted fallible allocator result.
    let oom = unsafe {
        OwnedCanonicalDecoder::allocate_with(
            &oom_scope,
            || {
                Ok(TokenTextDecoder::from_preserved_owner(
                    Arc::new(Default::default()),
                    &oom_scope,
                ))
            },
            null_allocate,
        )
    }
    .err()
    .context("simulated backing allocator refusal must propagate")?;
    assert!(oom.chain().any(|cause| matches!(cause.downcast_ref::<MemoryError>(), Some(MemoryError::AllocationFailed { requested, .. }) if *requested == bytes)), "{oom:#}");
    assert_eq!(called.get(), Some((layout.size(), layout.align())));
    assert_eq!(oom_scope.memory_governor().used(Tier::Host), 0);

    let exact = crate::ProcessorAllocationScope::standalone(bytes);
    let mut lazy = CanonicalDecoderSlot::unbound(&Default::default());
    assert!(lazy.live.is_none());
    assert_eq!(
        exact.memory_governor().used(Tier::Host),
        0,
        "unbound seed creates no claimed descriptor backing"
    );
    let pressure = exact.allocate::<u8>(1, crate::ProcessorAllocationRole::Scratch)?;
    let error = lazy
        .bind(&exact)
        .err()
        .context("one byte of real pressure must deny exact descriptor capacity")?;
    assert!(
        error.chain().any(|cause| cause.is::<MemoryError>()),
        "{error:#}"
    );
    assert!(lazy.live.is_none());
    assert_eq!(exact.memory_governor().used(Tier::Host), 1);
    drop(pressure);
    lazy.bind(&exact)?;
    assert_eq!(exact.memory_governor().used(Tier::Host), bytes);
    drop(lazy);
    assert_eq!(exact.memory_governor().used(Tier::Host), 0);

    let budget = crate::GenerateOptions::default().max_constraint_bytes as u64;
    let scope = crate::ProcessorAllocationScope::standalone(budget);
    let tokenizer = tokenizer(false);
    let mut source = CanonicalDecoderSlot::unbound(&Default::default());
    assert_eq!(
        source.bind(&scope)?.step(&tokenizer, 4)?,
        tokenizer.decode(&[4])?
    );
    let live = source.live.as_ref().context("source descriptor")?;
    let pointer = std::ptr::from_ref(live.decoder.as_ref());
    let used = scope.memory_governor().used(Tier::Host);
    assert_eq!(used, bytes + live.decoder.retained_canonical_bytes());
    let foreign = crate::ProcessorAllocationScope::standalone(budget);
    assert!(source.try_clone(&foreign).is_err());
    assert_eq!(foreign.memory_governor().used(Tier::Host), 0);
    assert_eq!(
        scope.memory_governor().used(Tier::Host),
        used,
        "foreign caller must not charge the old authority before rejection"
    );
    let pressure = scope.allocate::<u8>(
        usize::try_from(budget - used - bytes + 1)?,
        crate::ProcessorAllocationRole::Scratch,
    )?;
    let error = source
        .try_clone(&scope)
        .err()
        .context("old plus new descriptor must require its full actual layout")?;
    assert!(
        error.chain().any(|cause| cause.is::<MemoryError>()),
        "{error:#}"
    );
    assert_eq!(
        std::ptr::from_ref(source.live.as_ref().unwrap().decoder.as_ref()),
        pointer
    );
    assert_eq!(scope.memory_governor().used(Tier::Host), budget - bytes + 1);
    drop(pressure);
    assert_eq!(scope.memory_governor().used(Tier::Host), used);
    let mut fork = source.try_clone(&scope)?;
    assert_ne!(
        std::ptr::from_ref(fork.live.as_ref().unwrap().decoder.as_ref()),
        pointer
    );
    assert_eq!(
        scope.memory_governor().used(Tier::Host),
        used + bytes,
        "two descriptors, shared immutable payload owners funded once"
    );
    drop(source);
    assert_eq!(
        scope.memory_governor().used(Tier::Host),
        used,
        "the surviving descriptor retains the shared token/text backing"
    );
    assert_eq!(fork.bind(&scope)?.finish(&tokenizer)?, "");
    assert_eq!(
        scope.memory_governor().used(Tier::Host),
        bytes
            + fork
                .live
                .as_ref()
                .unwrap()
                .decoder
                .retained_canonical_bytes()
    );
    drop(fork);
    assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    Ok(())
}

#[test]
fn content_history_quota_refusal_precedes_decoder_mutation_and_retry_preserves_truncated_backing() {
    use nxrt_memory_api::Tier;
    let scope = crate::ProcessorAllocationScope::standalone(12);
    let constraint = history_constraint();
    let source = [TokenCandidate {
        token_id: 3,
        text: "",
        is_eos: true,
    }];
    let candidates = TokenCandidateSource::from_slice(&source);
    let context = ProcessorContext {
        generated_tokens: &[4, 5],
        ..Default::default()
    };
    let blocker = scope
        .allocate::<u8>(5, crate::ProcessorAllocationRole::Scratch)
        .unwrap();
    let failure = constraint
        .prepare(&context, &scope)
        .err()
        .expect("eight-byte history must not fit beside the five-byte blocker");
    assert!(format!("{failure:#}").contains("response content committed token history"));
    {
        let state = constraint.state.lock().unwrap();
        assert!(state.history.is_empty());
        assert_eq!(state.history.capacity(), 0);
        assert!(state.raw.is_empty());
    }
    assert_eq!(scope.memory_governor().used(Tier::Host), 5);
    drop(blocker);
    let capacity = constraint
        .prepare_capacity(context.generated_tokens.len(), &scope)
        .unwrap();
    assert_eq!(
        constraint.state.lock().unwrap().history.capacity(),
        0,
        "preparation owns but does not publish replacement storage"
    );
    constraint.install_capacity(capacity).unwrap();
    let execution = crate::ProcessorAllocationScope::standalone(
        crate::GenerateOptions::default().max_constraint_bytes as u64,
    );
    let mut prepared = constraint.prepare(&context, &execution).unwrap();
    let mut allowed = [false];
    constraint
        .allowed_next_tokens(&context, candidates, &mut allowed, &mut prepared)
        .unwrap();
    assert_eq!(allowed, [true]);
    let pointer = constraint.state.lock().unwrap().history.as_ptr();
    assert_eq!(&*constraint.state.lock().unwrap().history, &[4, 5]);
    for (history, complete) in [(&[4][..], false), (&[4, 5][..], true)] {
        let context = ProcessorContext {
            generated_tokens: history,
            ..Default::default()
        };
        let mut prepared = constraint.prepare(&context, &execution).unwrap();
        constraint
            .allowed_next_tokens(&context, candidates, &mut allowed, &mut prepared)
            .unwrap();
        assert_eq!(allowed, [complete]);
        assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
        assert_eq!(scope.memory_governor().used(Tier::Host), 8);
    }
    drop(constraint);
    assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    assert_eq!(execution.memory_governor().used(Tier::Host), 0);
}

#[test]
fn managed_content_capacity_candidates_retire_on_drop_error_poison_and_overshadow_without_retiring_committed_history()
-> anyhow::Result<()> {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{AllocationRegistry, LeaseLedger, MemoryAuthority, MemoryLedger};
    let manager = AllocationRegistry::new()?;
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        4096,
        0,
    )));
    let memory = nxrt_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
    let scope = crate::ProcessorAllocationScope::host(
        books.clone(),
        &manager,
        crate::processor_memory::tests::allocator_in_memory(memory.clone()),
    )?;
    let constraint = history_constraint();
    constraint.install_capacity(constraint.prepare_capacity(2, &scope)?)?;
    {
        let mut state = constraint.state.lock().unwrap();
        state.history.push(4)?;
        state.history.push(5)?;
    }
    let pointer = constraint.state.lock().unwrap().history.as_ptr();
    let original = manager.snapshot()?.allocations[0].identity;
    let verify = || -> anyhow::Result<()> {
        let state = constraint.state.lock().unwrap();
        assert_eq!(&*state.history, &[4, 5]);
        assert_eq!(state.history.as_ptr(), pointer);
        assert_eq!(books.used(Tier::Host), 8);
        assert_eq!(manager.process_used(Tier::Host), 8);
        assert_eq!(memory.retained_bytes(), 0);
        let snapshot = manager.snapshot()?;
        assert_eq!(snapshot.allocations.len(), 1);
        assert_eq!(snapshot.allocations[0].identity, original);
        Ok(())
    };
    drop(constraint.prepare_capacity(4, &scope)?);
    verify()?;
    let context = ProcessorContext {
        generated_tokens: &[4, 5, 6],
        ..Default::default()
    };
    drop(constraint.prepare(&context, &scope)?);
    verify()?;
    let wrong_context = ProcessorContext {
        generated_tokens: &[4, 5, 7],
        ..Default::default()
    };
    let context_error = (|| -> anyhow::Result<()> {
        let mut outer = constraint.prepare(&context, &scope)?;
        constraint.allowed_next_tokens(
            &wrong_context,
            TokenCandidateSource::empty(),
            &mut [],
            &mut outer,
        )
    })()
    .unwrap_err();
    verify()?;
    assert!(context_error.to_string().contains("different"));
    let nested_error = (|| -> anyhow::Result<()> {
        let mut outer = crate::PreparedConstraint::empty(&context, &scope)
            .with_content_capacity(constraint.prepare_capacity(4, &scope)?);
        outer.begin(&wrong_context)
    })()
    .unwrap_err();
    verify()?;
    assert!(nested_error.to_string().contains("different"));

    let late_error = (|| -> anyhow::Result<()> {
        let _candidate = constraint.prepare_capacity(4, &scope)?;
        anyhow::bail!("later recognizer preparation refused")
    })()
    .unwrap_err();
    verify()?;
    assert!(late_error.to_string().contains("later recognizer"));
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _candidate = constraint.prepare_capacity(4, &scope).unwrap();
        panic!("outer preparation unwinds")
    }));
    assert!(unwind.is_err());
    verify()?;
    let wrong = history_constraint();
    let wrong_error = wrong
        .install_capacity(constraint.prepare_capacity(4, &scope)?)
        .unwrap_err();
    verify()?;
    assert!(wrong_error.to_string().contains("another grammar"));
    let poisoned = history_constraint();
    let pending = poisoned.prepare_capacity(4, &scope)?;
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _state = poisoned.state.lock().unwrap();
        panic!("test actual poisoned mutex")
    }));
    assert!(panic.is_err());
    let poison_error = poisoned.install_capacity(pending).unwrap_err();
    verify()?;
    assert!(poison_error.to_string().contains("poisoned"));
    drop(poisoned);
    let retry = constraint.prepare_capacity(4, &scope)?;
    {
        let mut state = constraint.state.lock().unwrap();
        state.history.clear();
        state.history.push(7)?;
        state.history.push(8)?;
    }
    constraint.install_capacity(retry)?;
    assert_eq!(&*constraint.state.lock().unwrap().history, &[7, 8]);
    assert_eq!(memory.retained_bytes(), 8);
    assert_eq!(books.used(Tier::Host), 24);
    assert_eq!(manager.process_used(Tier::Host), 24);
    let smaller = constraint.prepare_capacity(8, &scope)?;
    let larger = constraint.prepare_capacity(16, &scope)?;
    constraint.install_capacity(larger)?;
    let current = constraint.state.lock().unwrap().history.as_ptr();
    assert_eq!(books.used(Tier::Host), 120);
    assert_eq!(manager.process_used(Tier::Host), 120);
    assert_eq!(memory.retained_bytes(), 24);
    let retained_ids = manager
        .snapshot()?
        .allocations
        .into_iter()
        .filter(|allocation| allocation.charged_bytes != 32)
        .map(|allocation| allocation.identity)
        .collect::<Vec<_>>();
    constraint.install_capacity(smaller)?;
    assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), current);
    assert_eq!(&*constraint.state.lock().unwrap().history, &[7, 8]);
    assert_eq!(books.used(Tier::Host), 88);
    assert_eq!(manager.process_used(Tier::Host), 88);
    assert_eq!(memory.retained_bytes(), 24);
    assert_eq!(
        manager
            .snapshot()?
            .allocations
            .into_iter()
            .map(|allocation| allocation.identity)
            .collect::<Vec<_>>(),
        retained_ids,
        "discarded smaller capacity cannot change original committed allocation IDs"
    );
    assert_eq!(manager.snapshot()?.allocations.len(), 3);
    drop(wrong);
    drop(constraint);
    drop(scope);
    assert_eq!(memory.retained_bytes(), 88);
    drop(memory);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    assert!(manager.snapshot()?.allocations.is_empty());
    Ok(())
}

#[test]
fn content_history_capacity_stages_old_plus_new_peak_and_copies_current_prefix_only_at_commit() {
    use nxrt_memory_api::Tier;
    let scope = crate::ProcessorAllocationScope::standalone(24);
    let constraint = history_constraint();
    let context = ProcessorContext {
        generated_tokens: &[4, 5],
        ..Default::default()
    };
    let capacity = constraint
        .prepare_capacity(context.generated_tokens.len(), &scope)
        .unwrap();
    constraint.install_capacity(capacity).unwrap();
    let execution = crate::ProcessorAllocationScope::standalone(
        crate::GenerateOptions::default().max_constraint_bytes as u64,
    );
    let mut prepared = constraint.prepare(&context, &execution).unwrap();
    constraint
        .allowed_next_tokens(
            &context,
            TokenCandidateSource::empty(),
            &mut [],
            &mut prepared,
        )
        .unwrap();
    let pointer = constraint.state.lock().unwrap().history.as_ptr();
    let blocker = scope
        .allocate::<u8>(8, crate::ProcessorAllocationRole::Scratch)
        .unwrap();
    assert!(constraint.prepare_capacity(4, &scope).is_err());
    assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
    assert_eq!(&*constraint.state.lock().unwrap().history, &[4, 5]);
    drop(blocker);
    let candidate = constraint.prepare_capacity(4, &scope).unwrap();
    assert_eq!(
        scope.memory_governor().used(Tier::Host),
        24,
        "old and unpublished new capacities remain funded simultaneously"
    );
    assert_eq!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
    constraint.install_capacity(candidate).unwrap();
    assert_eq!(&*constraint.state.lock().unwrap().history, &[4, 5]);
    assert_ne!(constraint.state.lock().unwrap().history.as_ptr(), pointer);
    assert_eq!(scope.memory_governor().used(Tier::Host), 16);
    let wrong = history_constraint();
    let candidate = constraint
        .prepare_capacity(8, &crate::ProcessorAllocationScope::standalone(32))
        .unwrap();
    assert!(
        wrong.install_capacity(candidate).is_err(),
        "capacity proof cannot transfer across recognizer identities"
    );
    drop(constraint);
    assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    assert_eq!(execution.memory_governor().used(Tier::Host), 0);
}

#[test]
fn raw_json_seed_handles_partial_utf8_rejection_and_reactivation() {
    let tokenizer = tokenizer(true);
    let preserved = tokenizer
        .inner()
        .get_vocab(true)
        .values()
        .copied()
        .collect();
    let constraint = ContentConstraint::json_schema(
        &tokenizer,
        &json!({"const":"é"}),
        ProjectionKind::Plain,
        "",
        128,
        crate::response_constraint::ConstraintTokens::decoded(vec![], &preserved, None, 16),
    )
    .unwrap();
    constraint.seed_raw_bytes(b"\"\xc3").unwrap();
    assert!(
        !constraint
            .can_finish(
                &ProcessorContext::default(),
                &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
            )
            .unwrap()
    );
    let candidate = TokenCandidate {
        token_id: 5,
        text: "",
        is_eos: false,
    };
    assert_mask_eq!(
        constraint
            .mask_owned_for_test(&ProcessorContext::default(), &[candidate])
            .unwrap(),
        [true]
    );
    assert!(constraint.seed_raw_bytes(b"\"wrong\"").is_err());
    constraint.seed_raw_bytes("\"é\"".as_bytes()).unwrap();
    assert!(
        constraint
            .can_finish(
                &ProcessorContext::default(),
                &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
            )
            .unwrap()
    );
    constraint.seed_raw_bytes(b"\"\\u00e9\"").unwrap();
    assert!(
        constraint
            .can_finish(
                &ProcessorContext::default(),
                &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
            )
            .unwrap()
    );
    assert!(constraint.seed_raw_bytes(&[b' '; 129]).is_err());
    constraint.seed_raw_bytes("\"é\"".as_bytes()).unwrap();
    assert!(
        constraint
            .can_finish(
                &ProcessorContext::default(),
                &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
            )
            .unwrap()
    );
}

#[test]
fn logical_text_grammar_checks_ordinary_eos_without_special_registration() {
    let tokenizer = Tokenizer::from_file(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime/tokenizer.json"),
    )
    .unwrap();
    let grammar = ContentConstraint::text(
        &tokenizer,
        &crate::config::TextGrammar::Regex("hello world <eos>".into()),
        ProjectionKind::Plain,
        "",
        4096,
        crate::response_constraint::ConstraintTokens::decoded(
            vec![3],
            &Default::default(),
            None,
            16,
        ),
    )
    .unwrap();
    let eos = [TokenCandidate {
        token_id: 3,
        text: "<eos>",
        is_eos: true,
    }];
    let execution = crate::ProcessorAllocationScope::standalone(
        crate::GenerateOptions::default().max_constraint_bytes as u64,
    );
    let mask = |constraint: &ContentConstraint, context: &ProcessorContext| {
        let mut prepared = constraint.prepare(context, &execution).unwrap();
        let mut allowed = vec![false; eos.len()];
        constraint
            .allowed_next_tokens(
                context,
                TokenCandidateSource::from_slice(&eos),
                &mut allowed,
                &mut prepared,
            )
            .unwrap();
        allowed
    };
    for (tokens, expected) in [(vec![], false), (vec![4], false), (vec![4, 5], true)] {
        let context = ProcessorContext {
            generated_tokens: &tokens,
            ..Default::default()
        };
        assert_mask_eq!(mask(&grammar, &context), [expected]);
    }
    let plain = ContentConstraint::text(
        &tokenizer,
        &crate::config::TextGrammar::Regex("hello world".into()),
        ProjectionKind::Plain,
        "",
        4096,
        crate::response_constraint::ConstraintTokens::decoded(
            vec![3],
            &Default::default(),
            None,
            16,
        ),
    )
    .unwrap();
    let context = ProcessorContext {
        generated_tokens: &[4, 5],
        ..Default::default()
    };
    assert!(plain.can_finish(&context, &execution).unwrap());
    assert_mask_eq!(
        mask(&plain, &context),
        [false],
        "an ordinary ending piece would add unwanted text after the completed root"
    );
}
