use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[test]
fn dflash_named_versions_are_admitted_before_forward_and_publish_only_on_commit()
-> anyhow::Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/dflash-session-version");
    let mut engine = crate::Engine::from_dir(
        &root,
        crate::EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )?;
    let owner = engine.create_session()?;
    let name = owner.to_string();
    {
        let runtime = &engine.workflow;
        let scope = engine.processor_allocation_scope()?;
        let run = |control: super::super::GenerationControl| {
            let request = crate::PipelineGenerateRequest::new(crate::GenerateRequest {
                prompt: crate::GeneratePrompt::TokenIds(vec![1, 2]),
                options: crate::GenerateOptions {
                    max_new_tokens: 4,
                    greedy: true,
                    stop_on_eos: false,
                    ..Default::default()
                },
            })
            .with_session_id(name.clone())
            .with_generation_control(control);
            runtime.run_dflash_generation(
                request,
                runtime.package_tokenizer(),
                None,
                None,
                scope.clone(),
                None,
                None,
            )
        };
        let lease = super::super::workflow::SessionLeaseGuard::acquire(
            &runtime.worker.session_leases,
            &name,
        )?;
        let error = run(super::super::GenerationControl::new())
            .err()
            .context("a leased DFlash owner unexpectedly forwarded")?;
        assert!(
            format!("{error:#}").contains("already has a turn in flight"),
            "{error:#}"
        );
        assert_eq!(runtime.session_turn_version(&name), 0);
        drop(lease);
        let native_runs = runtime
            .native_component_run_count()
            .expect("Native components");
        let first = run(super::super::GenerationControl::new())?;
        assert!(runtime.native_component_run_count().unwrap() > native_runs);
        assert_eq!(
            &*first.token_ids,
            &[2, 2, 2, 2],
            "the published real target/proposer fixture must execute its actual token stream"
        );
        assert_eq!(runtime.session_turn_version(&name), 1);
        for cancellation in [false, true] {
            let before = runtime.session_turn_version(&name);
            let forwarded = Arc::new(AtomicBool::new(false));
            let witness = Arc::clone(&forwarded);
            let control = super::super::GenerationControl::new();
            let cancel = control.clone();
            let control = control.with_checkpoint(move |boundary| {
                if boundary == super::super::GenerationBoundary::AfterVerifier {
                    witness.store(true, Ordering::SeqCst);
                }
                if boundary == super::super::GenerationBoundary::BeforeSemanticCommit {
                    if cancellation {
                        assert!(cancel.cancel());
                    } else {
                        anyhow::bail!("injected named DFlash precommit failure");
                    }
                }
                Ok(())
            });
            let error = run(control)
                .err()
                .context("DFlash fault/cancel unexpectedly committed")?;
            assert!(
                forwarded.load(Ordering::SeqCst),
                "the real verifier must forward before the injected failure"
            );
            if cancellation {
                assert!(
                    error.downcast_ref::<DFlashGenerationCancelled>().is_some(),
                    "{error:#}"
                );
            } else {
                assert!(
                    format!("{error:#}").contains("injected named DFlash precommit failure"),
                    "{error:#}"
                );
            }
            assert_eq!(
                runtime.session_turn_version(&name),
                before,
                "failed/cancelled specialized turns cannot advance the committed version"
            );
            assert_eq!(
                run(super::super::GenerationControl::new())?.token_ids.len(),
                4
            );
            assert_eq!(runtime.session_turn_version(&name), before + 1);
        }
        runtime
            .worker
            .session_turn_versions
            .borrow_mut()
            .get_mut(&name)
            .unwrap()
            .value = u64::MAX;
        let forwarded = Arc::new(AtomicBool::new(false));
        let witness = Arc::clone(&forwarded);
        let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == super::super::GenerationBoundary::AfterVerifier {
                witness.store(true, Ordering::SeqCst);
            }
            Ok(())
        });
        let error = run(control)
            .err()
            .context("exhausted DFlash version unexpectedly forwarded")?;
        assert!(
            format!("{error:#}").contains("cannot advance committed version"),
            "{error:#}"
        );
        assert!(!forwarded.load(Ordering::SeqCst));
        assert_eq!(runtime.session_turn_version(&name), u64::MAX);
    }
    engine.close_session(owner)?;
    assert!(
        !engine
            .workflow
            .worker
            .session_turn_versions
            .borrow()
            .contains_key(&name),
        "closing an exhausted specialized owner releases its version slot"
    );
    assert!(engine.session_token_count(owner).is_err());
    Ok(())
}
