#[cfg(all(target_os = "linux", feature = "native-cuda"))]
use super::*;

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
#[ignore = "requires device 0 and the configured CUDA cdylib discoverable by ordinary Engine selection"]
fn explicit_cuda_disposable_resident_turns_match_host_control() -> anyhow::Result<()> {
    use crate::native_decode::resident::disposable_successor_retired;
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    let (_directory, mut engine, mut host) = authored_fixed_resident_engines()?;
    let authority = engine.resources().device_authority();
    let wait_for_bytes = |expected| -> anyhow::Result<()> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while authority.used_bytes() != expected {
            anyhow::ensure!(
                std::time::Instant::now() < deadline,
                "resident retirement expected {expected} Device bytes, retained {}",
                authority.used_bytes(),
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Ok(())
    };
    let request = |token, cold| disposable_request(vec![token], cold);
    let compare = |engine: &mut Engine, host: &mut Engine, token, cold| -> anyhow::Result<()> {
        let expected = host.generate(request(token, true))?;
        let actual = engine.generate(request(token, cold))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.token_ids, if token > 7 { [0, 1] } else { [1, 1] });
        assert_eq!(actual.retained_cache_tokens, 0);
        assert!(disposable_successor_retired());
        Ok(())
    };
    compare(&mut engine, &mut host, 6, false)?;
    compare(&mut engine, &mut host, 8, true)?;
    assert!(engine.native_sessions.is_empty());
    let named = engine.create_session()?;
    engine.generate_in_session(named, request(7, false))?;
    let cursor = engine.native_session.as_ref().unwrap().current_len();
    let history = engine.session_token_count(named)?;
    assert!(authority.used_bytes() > 0);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let error = engine
        .generate_with_control_callbacks(
            request(8, false),
            control.with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(cancel.cancel());
                }
                Ok(())
            }),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some(),
        "{error:#}"
    );
    assert!(disposable_successor_retired());
    compare(&mut engine, &mut host, 8, false)?;
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        cursor
    );
    assert_eq!(engine.session_token_count(named)?, history);
    assert_eq!(engine.native_active_session, Some(named));
    assert_eq!(engine.native_sessions.len(), 1);
    drop(engine);
    wait_for_bytes(0)
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
#[ignore = "requires device 0 and the configured CUDA cdylib discoverable by ordinary Engine selection"]
fn explicit_cuda_symbolic_prefill_commits_chunks_and_restores_prior_owner() -> anyhow::Result<()> {
    for (indexed, hidden, masked) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        check_cuda_symbolic_prefill(indexed, hidden, masked).with_context(|| {
            format!(
                "symbolic prefill with indexed roles={indexed}, hidden={hidden}, masked={masked}"
            )
        })?;
    }
    Ok(())
}
