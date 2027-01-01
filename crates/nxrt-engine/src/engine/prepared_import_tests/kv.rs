use super::*;

#[test]
fn bare_gguf_mixed_kv_replays_native_and_connector_snapshots() {
    use crate::connector_bridge::{ConnectorFetchOutcome, FetchedChunk};
    use ImportedKvStorage::{Bfloat16, Float8E4M3Fn as F8, Float16, Float32};
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("mixed.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![4, 4, 4]).bare_container(),
    )
    .unwrap();
    let prepared =
        Engine::prepare_model_source(&path, &config(), None, ModelLoadControl::uncancelled())
            .unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut identities = std::collections::HashSet::new();
    assert!(
        prepared
            .inference_metadata()
            .unwrap()
            .decoder_io()
            .unwrap()
            .state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .all(|p| p.contract.dtype == "float32")
    );
    let types = [Float16, Bfloat16, F8, Float32];
    for (key, value) in types.into_iter().flat_map(|k| types.map(|v| (k, v))) {
        let mut policy = config();
        policy.gguf_import.cache_type_k = Some(key);
        policy.gguf_import.cache_type_v = Some(value);
        let mut engine = Engine::from_prepared(prepared.clone(), policy).unwrap();
        let identity = engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .execution_identity()
            .unwrap();
        assert!(identities.insert(identity));
        assert_eq!(engine.tiered_prefix_identity.execution, Some(identity));
        let model = engine.kv_model.clone().unwrap();
        let session = engine.native_decode_session_mut().unwrap();
        assert!(session.admits_connector(&model), "{model:?}");
        drop(session.decode(&[1, 3], 0).unwrap());
        let snapshot = session.snapshot_past().unwrap();
        assert!(
            snapshot.cpu_kv_snapshot().is_some(),
            "CPU must consume typed KV directly"
        );
        let payload = session.connector_chunk(&model, 0, 2).unwrap();
        let bytes = |dtype: ImportedKvStorage| dtype.scalar().unwrap().byte_size();
        assert_eq!(payload.dtype.key.bytes(), bytes(key));
        assert_eq!(payload.dtype.value.bytes(), bytes(value));
        let next = |session: &mut crate::native_decode::NativeDecodeSession| {
            session.decode(&[2], 2).unwrap().get(0).unwrap().to_vec()
        };
        let expected = next(session);
        session.restore_past_snapshot(&snapshot).unwrap();
        assert_eq!(next(session), expected);
        session.reset().unwrap();
        let fetch = |payload| ConnectorFetchOutcome {
            chunk_hits: 1,
            fetched_tokens: 2,
            chunks: vec![FetchedChunk {
                start: 0,
                num_tokens: 2,
                payload,
            }],
        };
        let mut wrong = payload.clone();
        if key == value {
            wrong.dtype.key = if key == Float32 {
                nxrt_kv::KvElement::F16
            } else {
                nxrt_kv::KvElement::F32
            };
        } else {
            std::mem::swap(&mut wrong.dtype.key, &mut wrong.dtype.value);
        }
        assert!(session.restore_connector(&model, fetch(wrong)).is_err());
        session
            .restore_connector(&model, fetch(payload.clone()))
            .unwrap();
        assert_eq!(session.connector_chunk(&model, 0, 2).unwrap(), payload);
        assert_eq!(next(session), expected);
    }
}

#[test]
fn preferred_fixed_attention_resolves_against_the_decoder() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("causal.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )?;
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(16);
    for prefer in [false, true] {
        policy.gguf_import.prefer_fixed_attention = prefer;
        let prepared =
            Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
        assert_eq!(prepared.import().unwrap().fixed_attention, prefer);
        let mut decoder = prepared.open_host_staged_decoder(&[], Ok)?;
        assert_eq!(decoder.fixed_prefix_identity.is_some(), prefer);
        if prefer {
            decoder
                .declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
            for accepted in 0..=2 {
                decoder.reset()?;
                decoder.decode(&[0, 1], 0)?;
                let snapshot = decoder.snapshot_recurrent_state()?;
                let draft = [3, 4, 5];
                assert_eq!(decoder.decode_verify(&draft, 2)?.len(), draft.len());
                let names = prepared
                    .inference_metadata()
                    .unwrap()
                    .decoder_io()
                    .unwrap()
                    .state_groups
                    .iter()
                    .flat_map(|group| &group.ports)
                    .map(|port| port.input.clone())
                    .collect::<Vec<_>>();
                let original = names
                    .iter()
                    .map(|n| decoder.host_state_bytes_for_test(n).unwrap().to_vec())
                    .collect::<Vec<_>>();
                decoder.commit_verified_prefix(&snapshot, 2, &draft[..accepted])?;
                let keep = 2 + accepted;
                assert_eq!(decoder.current_len(), keep);
                for (name, bytes) in names.iter().zip(&original) {
                    let after = decoder.host_state_bytes_for_test(name)?;
                    // Fixture has one KV head, with 16 physical rows.
                    let cut = keep * bytes.len() / 16;
                    assert_eq!(&after[..cut], &bytes[..cut]);
                    assert!(after[cut..].iter().all(|b| *b == 0));
                }
                let mut oracle = prepared.open_host_staged_decoder(&[], Ok)?;
                oracle.decode(&[0, 1, 3, 4][..keep], 0)?;
                // The reference uses a different prefill width and reduction order.
                let actual = decoder.decode(&[6], keep)?;
                let expected = oracle.decode(&[6], keep)?;
                assert_eq!(actual[0].len(), expected[0].len());
                for (a, b) in actual[0].iter().zip(&expected[0]) {
                    assert!((a - b).abs() < 1e-6, "accepted={accepted}: {a} vs {b}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn fixed_prefix_handoff_keeps_admitted_weights_and_continues_after_source_drop()
-> anyhow::Result<()> {
    use crate::native_decode::NativeDecodeSession;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("fixed.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )?;
    let mut policy = config();
    policy.gguf_import.fixed_attention = true;
    policy.context_limit = std::num::NonZeroUsize::new(16);
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
    let names = prepared
        .inference_metadata()
        .unwrap()
        .decoder_io()
        .unwrap()
        .state_groups
        .iter()
        .flat_map(|group| &group.ports)
        .map(|p| p.input.clone())
        .collect::<Vec<_>>();
    assert_eq!(names.len(), 6);
    let open = || prepared.open_host_staged_decoder(&[], Ok);
    let mut source = open()?;
    let mut target = open()?;
    let mut oracle = open()?;
    drop(prepared);
    let weights = |d: &NativeDecodeSession| {
        let session = d.inference_session();
        session
            .graph()
            .initializers()
            .iter()
            .filter_map(|(&id, w)| {
                let key = session.initializer_store().external_mapping_key(w)?;
                Some((session.graph().value(id).name.clone().unwrap(), key))
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let shared = weights(&source);
    assert!(!shared.is_empty());
    assert_eq!(shared, weights(&target));
    let slots = |d: &NativeDecodeSession| {
        names
            .iter()
            .map(|name| {
                let bytes = d.host_state_bytes_for_test(name).unwrap();
                assert!(!bytes.is_empty());
                (bytes.as_ptr(), bytes.len())
            })
            .collect::<Vec<_>>()
    };
    let check_history =
        |d: &NativeDecodeSession, reference: &NativeDecodeSession| -> anyhow::Result<()> {
            for name in &names {
                assert_eq!(
                    d.host_state_bytes_for_test(name)?,
                    reference.host_state_bytes_for_test(name)?,
                    "{name}"
                );
            }
            Ok(())
        };

    // The source must remain usable after a refused move.
    let prompt = [0, 1, 3];
    assert_eq!(source.decode(&prompt, 0)?, oracle.decode(&prompt, 0)?);
    // Identical bytes and geometry do not grant access to another
    // preparation's Host budget, even if both callers own their sessions.
    {
        let independent =
            Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
        let mut foreign = independent.open_host_staged_decoder(&[], Ok)?;
        let live = slots(&source);
        let seed = slots(&foreign);
        let error = source.transfer_fixed_prefix_to(&mut foreign).unwrap_err();
        assert!(
            error.to_string().contains("Host memory authority"),
            "{error:#}"
        );
        assert_eq!((source.current_len(), foreign.current_len()), (3, 0));
        assert_eq!(slots(&source), live);
        assert_eq!(slots(&foreign), seed);
        check_history(&source, &oracle)?;
    }
    target.decode(&[5], 0)?;
    let live = slots(&source);
    let occupied = slots(&target);
    assert!(
        source
            .transfer_fixed_prefix_to(&mut target)
            .unwrap_err()
            .to_string()
            .contains("reset destination")
    );
    check_history(&source, &oracle)?;
    assert_eq!(live, slots(&source));
    assert_eq!(occupied, slots(&target));
    assert_eq!(source.decode(&[2], 3)?, oracle.decode(&[2], 3)?);
    target.reset()?;
    let live = slots(&source);
    let seed = slots(&target);
    assert!(live.iter().zip(&seed).all(|(a, b)| a.0 != b.0));
    source.transfer_fixed_prefix_to(&mut target)?;
    assert_eq!(slots(&target), live);
    assert_eq!(slots(&source), seed);
    assert_eq!((source.current_len(), target.current_len()), (0, 4));
    for refused in [source.decode(&[4], 4), target.decode(&[4], 0)] {
        assert!(
            refused
                .unwrap_err()
                .to_string()
                .contains("past length mismatch")
        );
    }
    source.reset()?;
    source.decode(&[6], 0)?;
    drop(source);
    check_history(&target, &oracle)?;
    assert_eq!(weights(&target), shared);
    for (i, token) in [4, 5, 6, 1].into_iter().enumerate() {
        assert_eq!(
            target.decode(&[token], 4 + i)?,
            oracle.decode(&[token], 4 + i)?
        );
        check_history(&target, &oracle)?;
    }
    Ok(())
}

#[test]
fn fixed_capacity_dense_grows_without_replay() -> anyhow::Result<()> {
    use std::num::NonZeroUsize;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("fixed.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )?;
    let nz = |x| NonZeroUsize::new(x).unwrap();
    for storage in [ImportedKvStorage::Float32, ImportedKvStorage::Float16] {
        let mut policy = config();
        policy.context_limit = Some(nz(16));
        policy.gguf_import.kv_storage = storage;
        let prepared =
            Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
        let mut grow = prepared.open_fixed_capacity_host_decoder(nz(4))?;
        let mut full = prepared.open_fixed_capacity_host_decoder(nz(16))?;
        let mut automatic = prepared.open_fixed_capacity_host_decoder(nz(4))?;
        assert_eq!(grow.capacity_limit(), 16);
        assert_eq!(full.capacity_limit(), 16);
        drop(prepared);
        assert_eq!(grow.pending_capacity(), None);
        grow.prepare_growth(nz(8))?;
        for tokens in [&[0, 1, 3][..], &[2]] {
            let expected = full.decode(tokens)?;
            assert_eq!(grow.decode(tokens)?, expected);
            assert_eq!(automatic.decode(tokens)?, expected);
        }
        grow.grow()?;
        assert_eq!((grow.capacity(), grow.current_len()), (8, 4));
        grow.prepare_growth(nz(16))?;
        let expected = full.decode(&[4, 5])?;
        assert_eq!(grow.decode(&[4, 5])?, expected);
        assert_eq!(
            automatic.ensure_capacity(6)?,
            crate::KvCapacityGrowth::Grew {
                old_capacity: 4,
                new_capacity: nxrt_kv::kv_capacity_bucket(6, 16),
                valid_len: 4,
            }
        );
        assert_eq!(automatic.decode(&[4, 5])?, expected);
        grow.grow()?;
        assert_eq!((grow.capacity(), grow.current_len()), (16, 6));
        for tokens in [&[6][..], &[1], &[2, 3], &[5]] {
            let expected = full.decode(tokens)?;
            assert_eq!(grow.decode(tokens)?, expected);
            automatic.ensure_capacity(automatic.current_len() + tokens.len())?;
            assert_eq!(automatic.decode(tokens)?, expected);
        }
    }
    Ok(())
}
