//! The chained speculative proposal loop, driven by the universal interpreter.
//!
//! These cases exercise the interpreter-owned chained proposal driver against
//! the hermetic `gemma4_chained` package: a tiny Gemma4-shaped target plus a
//! borrowed-KV assistant declaring `proposal_execution: {kind: chained}` with an
//! explicit folded carry. Nothing here names a model: the driver reads
//! `folded_carry_seed`, `folded_carry_output`, and `token_embedding` from the
//! package contract, so the same code drives the real Gemma4-E2B packages that
//! carry the identical field shape.
//!
//! `native_workflow_parity.rs` runs the same package under the native backend
//! and asserts the two agree token for token.

use std::path::Path;

use nxrt_engine::pipeline::speculative::ChainedPrediction;
use nxrt_engine::{Engine, EngineConfig};

#[path = "common/chained.rs"]
mod chained;

use chained::{
    ChainedFixture, HIDDEN, PROMPT_TOKENS, fixture_root, greedy_reference, target_greedy_map,
};

fn engine(root: &Path) -> anyhow::Result<Engine> {
    Engine::from_dir(root, EngineConfig::default())
}

#[test]
fn chained_contract_is_read_from_the_package() -> anyhow::Result<()> {
    let engine = engine(&fixture_root())?;
    let contract = engine
        .speculative_contract()
        .expect("gemma4_chained declares a speculative contract");
    assert_eq!(contract.proposer, "assistant");
    assert_eq!(contract.target, "target");
    assert_eq!(contract.max_proposal_width, 4);
    assert!(contract.distribution_preserving);
    // The folded carry is recomputed from committed tokens, never restored, so
    // it must not appear among the cells a rejection rolls back.
    assert!(
        !contract
            .rollback_state
            .iter()
            .any(|cell| cell.contains("projected_state")),
        "a folded carry must not be rollback state: {:?}",
        contract.rollback_state
    );
    assert_eq!(contract.rollback_state.len(), 4);
    Ok(())
}

/// The embedding half of the fused input is gathered from the table the contract
/// names, not from a heuristic scan of the proposer graph.
///
/// The tiny drafter deliberately ignores the embedding half (it slices only the
/// carry), so the parity case cannot prove the gather is right. This does: the
/// package ships the same table twice — as the target's `hidden_table`
/// initializer and as the raw `input_embedding.f32` the legacy proposer read —
/// and the two must agree row for row.
#[test]
fn token_embedding_gather_matches_the_declared_table() -> anyhow::Result<()> {
    let root = fixture_root();
    let engine = engine(&root)?;
    let contract = engine.speculative_contract().expect("speculative contract");
    let source = chained::token_embedding_source(contract);
    assert_eq!(source.component, "target");

    let table = engine.embedding_table(&source)?;
    assert_eq!(table.hidden_size(), HIDDEN);

    let raw = std::fs::read(root.join("input_embedding.f32"))?;
    let reference = raw
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect::<Vec<_>>();
    assert_eq!(
        reference.len(),
        table.vocab_size() * table.hidden_size(),
        "the raw embedding file and the declared table disagree on size"
    );
    for token in 0..table.vocab_size() {
        let row = table.row(token as i64)?;
        let expected = &reference[token * HIDDEN..(token + 1) * HIDDEN];
        assert_eq!(row, expected, "embedding row {token} diverged");
    }
    // An id outside the table is an error, not a clamp onto row 0.
    assert!(table.row(table.vocab_size() as i64).is_err());
    assert!(table.row(-1).is_err());
    Ok(())
}

/// A chained proposal costs one proposer invocation per block position and
/// threads the folded carry forward without ever touching a state cell.
#[test]
fn chained_proposal_drives_the_declared_chain() -> anyhow::Result<()> {
    let mut fixture = ChainedFixture::new(engine(&fixture_root())?)?;
    let proposal = fixture.propose(PROMPT_TOKENS, 4)?;
    assert_eq!(proposal.tokens.len(), 4);
    assert_eq!(
        proposal.proposer_invocations, 4,
        "one invocation per block position, including the bootstrap step"
    );
    assert_eq!(
        proposal.tokens[0],
        fixture.target_next_token(PROMPT_TOKENS)?,
        "position 0 of a proposal block is the target's own guaranteed token"
    );
    Ok(())
}

/// The proposal block is verified by the target and its matching prefix is
/// accepted; the first divergence is rejected and the target's own token is
/// committed in its place.
#[test]
fn proposal_acceptance_follows_the_target() -> anyhow::Result<()> {
    let mut fixture = ChainedFixture::new(engine(&fixture_root())?)?;
    let proposal = fixture.propose(PROMPT_TOKENS, 4)?;
    let greedy = target_greedy_map(&fixture_root())?;

    // The target's tokens for the block positions, i.e. what verification of
    // `[guaranteed, drafts...]` produces.
    let target_tokens = fixture.verify(&proposal.tokens)?;
    let acceptance = fixture
        .engine()
        .accept_chained_proposal(&proposal, &target_tokens)?;

    assert!(
        !acceptance.materialized().is_empty(),
        "position 0 is always the target's token"
    );
    assert_eq!(
        acceptance.committed().len(),
        acceptance.materialized().len() + 1,
        "a verification pass always commits one token beyond its accepted prefix"
    );
    // Every committed token must be what plain greedy decoding would produce.
    let mut expected = Vec::new();
    let mut token = *PROMPT_TOKENS.last().expect("prompt is non-empty");
    for _ in 0..acceptance.committed().len() {
        token = greedy[token as usize];
        expected.push(token);
    }
    assert_eq!(
        acceptance.committed(),
        expected,
        "speculative commits must equal plain greedy decoding"
    );
    Ok(())
}

#[test]
fn verification_separates_materialized_inputs_from_pending_token() -> anyhow::Result<()> {
    use nxrt_engine::pipeline::speculative::ChainedProposal;
    let e = engine(&fixture_root())?;
    let mut proposal = ChainedProposal {
        tokens: vec![2, 7, 8],
        proposer_invocations: 3,
    };
    for (target, confirmed, pending) in [
        ([2, 3, 4, 5], 1, 3),
        ([2, 7, 4, 5], 2, 4),
        ([2, 7, 8, 5], 3, 5),
    ] {
        let decision = e.accept_chained_proposal(&proposal, &target)?;
        assert_eq!(decision.materialized(), &proposal.tokens[..confirmed]);
        assert_eq!(decision.pending_token(), pending);
        assert_eq!(decision.committed(), &target[..=confirmed]);
        assert_eq!(
            decision.requires_rollback(),
            confirmed < proposal.tokens.len()
        );
    }
    proposal.tokens.clear();
    assert!(proposal.drafts().is_empty());
    let error = e.accept_chained_proposal(&proposal, &[3]).unwrap_err();
    assert!(error.to_string().contains("empty proposal"), "{error:#}");
    Ok(())
}

fn token_rows_fixture() -> anyhow::Result<tempfile::TempDir> {
    use std::fs;

    // The base fixture fills every KV row with zeros. Encode the consumed
    // token in each row so stale tails and wrong strides are observable.
    let scratch = editable_fixture()?;
    let dir = scratch.path();
    let manifest = "inference_metadata.yaml";
    fs::copy(fixture_root().join(manifest), dir.join(manifest))?;
    let path = dir.join("target/model.onnx.textproto");
    let graph = fs::read_to_string(&path)?
        .replace(r#"input: "new_kv_zeros""#, r#"input: "token_rows""#)
        .replacen(
            r#"    input: "past_key_values.0.key""#,
            r#"
    input: "input_ids" output: "ids_f32" op_type: "Cast"
    attribute { name: "to" i: 1 type: INT }
  }
  initializer { name: "axes" dims: 2 data_type: 7 int64_data: 1 int64_data: 3 }
  node { input: "ids_f32" input: "axes" output: "ids_4d" op_type: "Unsqueeze" }
  node { input: "new_kv_zeros" input: "ids_4d" output: "token_rows" op_type: "Add" }
  node {
    input: "past_key_values.0.key""#,
            1,
        );
    fs::write(path, graph)?;
    Ok(scratch)
}

/// A rejected proposal rolls every declared `rollback_state` cell back to the
/// accepted length, and leaves the folded carry alone.
#[test]
fn rejection_rolls_declared_state_back() -> anyhow::Result<()> {
    use nxrt_engine::pipeline::speculative::ChainedProposalOptions;
    let scratch = token_rows_fixture()?;
    let mut engine = engine(scratch.path())?;
    let request = |tokens: &[i64]| chained::verification_request(tokens, 0, chained::HOMOGENEOUS);
    let pass = engine.run_pipeline_retained(request(PROMPT_TOKENS)?)?;
    let proposal = engine.propose_chained(
        &pass,
        ChainedProposalOptions {
            seed_token: *PROMPT_TOKENS.last().unwrap(),
            guaranteed_token: i64::from(pass.get("logits").unwrap().argmax_last_row()?),
            width: 4,
        },
    )?;
    drop(pass);

    // Predictions and rollback cells must come from the same verification.
    let prefix = PROMPT_TOKENS.len();
    let mut block = PROMPT_TOKENS.to_vec();
    block.extend_from_slice(&proposal.tokens);
    let verified = engine.run_pipeline_retained(request(&block)?)?;
    let predictions = chained::block_aligned_predictions(&verified, prefix, proposal.tokens.len())?;
    let acceptance = engine.accept_chained_proposal(&proposal, &predictions)?;
    let mut state = engine.speculative_rollback_state(verified)?;
    let before = state
        .get("past_key_values.1.key")
        .expect("target KV cell")
        .shape()
        .to_vec();
    assert_eq!(
        before[2] as usize,
        prefix + proposal.tokens.len(),
        "verification extends the KV by the whole proposal block"
    );

    assert!(acceptance.requires_rollback());
    let materialized = prefix + acceptance.materialized().len();
    assert_ne!(block[materialized], acceptance.pending_token());
    let rows = state["past_key_values.1.key"].to_vec_f32()?;
    assert_eq!(
        rows[materialized * chained::HEAD_DIM],
        block[materialized] as f32
    );
    engine.rollback_speculative_state(&mut state, materialized)?;
    let fresh = engine.run_pipeline_retained(request(&block[..materialized])?)?;
    let reference = engine.speculative_rollback_state(fresh)?;
    for cell in &engine.speculative_contract().unwrap().rollback_state {
        let rolled = state.get(cell).expect("rolled back cell");
        assert_eq!(
            rolled.as_raw_bytes()?,
            reference[cell].as_raw_bytes()?,
            "{cell}"
        );
        assert_eq!(
            rolled.shape()[2] as usize,
            materialized,
            "state cell '{cell}' retained an unverified row"
        );
    }
    assert!(
        !state.contains_key("projected_state"),
        "the folded carry owns no state cell"
    );
    Ok(())
}

#[test]
fn suffix_verification_and_pending_resume_match_fresh_history() -> anyhow::Result<()> {
    let scratch = token_rows_fixture()?;
    let mut e = engine(scratch.path())?;
    let request = |tokens: &[i64]| chained::verification_request(tokens, 0, chained::HOMOGENEOUS);
    for width in [4, 1] {
        let prefix = e.run_pipeline_retained(request(PROMPT_TOKENS)?)?;
        let prefix = e.chained_prefix(prefix, ())?;
        let _ = e.take_committed_workflow_publications();
        let block = e.verify_chained_block(
            &prefix,
            width,
            chained::suffix_request(width, PROMPT_TOKENS.len())?,
            |state, prediction| {
                if let ChainedPrediction::Verified { pass, .. } = prediction {
                    assert_eq!(pass.get("logits").unwrap().shape()[1] as usize, width);
                }
                chained::select_greedy(state, prediction)
            },
        )?;
        assert!(
            e.take_committed_workflow_publications().is_empty(),
            "private verification was published"
        );
        assert_eq!(block.decision().requires_rollback(), width == 4);
        let mut tokens = PROMPT_TOKENS.to_vec();
        tokens.extend_from_slice(block.decision().committed());
        let position = block.materialized_len();
        assert_eq!(position + 1, tokens.len());
        let resumed = e.resume_chained_block(&block, chained::suffix_request(1, position)?)?;
        assert!(
            e.take_committed_workflow_publications().is_empty(),
            "private resume was published"
        );
        assert_eq!(resumed.pass().get("logits").unwrap().shape()[1], 1);
        let fresh = e.run_pipeline_retained(request(&tokens)?)?;
        let logits = fresh.get("logits").unwrap().to_vec_f32()?;
        assert_eq!(
            resumed.pass().get("logits").unwrap().to_vec_f32()?,
            &logits[position * chained::VOCAB..]
        );
        for (name, expected) in e.speculative_rollback_state(fresh)? {
            let value = resumed.pass().get(&format!("target.{name}")).unwrap();
            assert_eq!(value.shape(), expected.shape());
            let values = value.as_slice_f32()?;
            assert!(
                values
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(expected.as_slice_f32()?.iter().map(|v| v.to_bits())),
                "{name}"
            );
            for (index, token) in tokens.iter().enumerate() {
                assert_eq!(values[index * chained::HEAD_DIM], *token as f32);
            }
        }
    }
    Ok(())
}

#[test]
fn suffix_verification_retries_exact_sampling_cut_after_cancel() -> anyhow::Result<()> {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha12Rng;

    let scratch = token_rows_fixture()?;
    let mut e = engine(scratch.path())?;
    let mut reference = ChainedFixture::new(engine(scratch.path())?)?;
    let proposal = reference.propose(PROMPT_TOKENS, 4)?;

    // A constrained sampler makes the first two tokens legal, bans the
    // third draft and leaves the remaining vocabulary open. Draw once per
    // target decision, including constrained rows and the correction.
    let sample = |rng: &mut ChaCha12Rng, input: ChainedPrediction<'_>| -> anyhow::Result<i64> {
        let mut logits = chained::logits_row(input)?.to_vec();
        match rng.get_word_pos() {
            n @ 0..=1 => {
                logits.fill(f32::NEG_INFINITY);
                logits[proposal.tokens[n as usize] as usize] = 0.0;
            }
            2 => logits[proposal.tokens[2] as usize] = f32::NEG_INFINITY,
            _ => {}
        }
        Ok(i64::from(nxrt_engine::sampling::sample_categorical(
            &logits,
            rng.random(),
        )))
    };
    let baseline = ChaCha12Rng::seed_from_u64(371);
    let mut serial = baseline.clone();
    let mut tokens = PROMPT_TOKENS.to_vec();
    for _ in 0..3 {
        let pass = reference.run(&tokens)?;
        tokens.push(sample(&mut serial, ChainedPrediction::Prefix(&pass))?);
    }
    let pass = e.run_pipeline_retained(chained::verification_request(
        PROMPT_TOKENS,
        0,
        chained::HOMOGENEOUS,
    )?)?;
    let prefix = e.chained_prefix(pass, baseline)?;
    let request = || chained::suffix_request(4, PROMPT_TOKENS.len());
    let error = e
        .verify_chained_block(&prefix, 4, request()?, |rng, input| {
            let token = sample(rng, input)?;
            anyhow::ensure!(rng.get_word_pos() < 3, "cancelled after correction");
            Ok(token)
        })
        .err()
        .unwrap();
    assert!(error.to_string().contains("cancelled after correction"));
    let cancelled = e.verify_chained_block(&prefix, 4, request()?, sample)?;
    assert_eq!(cancelled.decision().materialized(), &proposal.tokens[..2]);
    assert_eq!(cancelled.selection_state().get_word_pos(), 3);
    drop(cancelled);
    assert_eq!(prefix.selection_state().get_word_pos(), 0);

    let block = e.verify_chained_block(&prefix, 4, request()?, sample)?;
    assert_eq!(block.decision().committed(), &tokens[PROMPT_TOKENS.len()..]);
    let position = block.materialized_len();
    let failed = e.resume_chained_block(&block, chained::suffix_request(2, position)?);
    assert!(failed.is_err(), "mismatched auxiliary width must fail");
    assert_eq!(block.selection_state().get_word_pos(), 3);
    let resumed = e.resume_chained_block(&block, chained::suffix_request(1, position)?)?;
    let mut recovered = resumed.selection_state().clone();
    let fresh = reference.run(&tokens)?;
    assert_eq!(recovered.get_word_pos(), serial.get_word_pos());
    assert_eq!(
        chained::logits_row(ChainedPrediction::Prefix(resumed.pass()))?,
        chained::logits_row(ChainedPrediction::Prefix(&fresh))?
    );
    assert_eq!(
        sample(&mut recovered, ChainedPrediction::Prefix(resumed.pass()))?,
        sample(&mut serial, ChainedPrediction::Prefix(&fresh))?
    );
    assert_eq!(recovered.random::<u64>(), serial.random::<u64>());
    Ok(())
}

#[test]
fn suffix_verification_full_acceptance_draws_one_bonus_and_no_resume_draw() -> anyhow::Result<()> {
    let root = fixture_root();
    let mut fixture = ChainedFixture::new(engine(&root)?)?;
    let proposal = fixture.propose(PROMPT_TOKENS, 4)?;
    let mut e = engine(&root)?;
    let prefix = e.run_pipeline_retained(chained::verification_request(
        PROMPT_TOKENS,
        0,
        chained::HOMOGENEOUS,
    )?)?;
    let prefix = e.chained_prefix(prefix, Vec::new())?;
    let block = e.verify_chained_block(
        &prefix,
        4,
        chained::suffix_request(4, PROMPT_TOKENS.len())?,
        |history: &mut Vec<i64>, prediction| {
            let step = match prediction {
                ChainedPrediction::Prefix(_) => 0,
                ChainedPrediction::Verified { row, .. } => row + 1,
            };
            assert_eq!(step, history.len());
            let token = proposal.tokens.get(step).copied().unwrap_or(9);
            history.push(token);
            Ok(token)
        },
    )?;
    assert!(prefix.selection_state().is_empty());
    assert!(!block.decision().requires_rollback());
    assert_eq!(block.decision().materialized(), proposal.tokens);
    assert_eq!(block.decision().pending_token(), 9);
    let committed = block.decision().committed().to_vec();
    assert_eq!(block.selection_state(), &committed);
    let request = chained::suffix_request(1, block.materialized_len())?;
    let next = e.resume_chained_block(&block, request)?;
    assert_eq!(next.selection_state(), &committed);
    assert_eq!(next.pass().get("logits").unwrap().shape()[1], 1);
    Ok(())
}

#[test]
fn suffix_verification_branches_share_inputs_and_keep_independent_futures() -> anyhow::Result<()> {
    use nxrt_engine::RetainedWorkflowPass;

    fn history<'a>(pass: &'a RetainedWorkflowPass, binding: &str) -> anyhow::Result<&'a [f32]> {
        Ok(pass.get(binding).unwrap().as_slice_f32()?)
    }
    let scratch = token_rows_fixture()?;
    let mut e = engine(scratch.path())?;
    let pass = e.run_pipeline_retained(chained::verification_request(
        PROMPT_TOKENS,
        0,
        chained::HOMOGENEOUS,
    )?)?;
    let input = "request.past_key_values.0.key";
    let output = "target.past_key_values.0.key";
    let original = history(&pass, output)?.as_ptr();
    let prefix = e.chained_prefix(pass, Vec::<i64>::new())?;
    let mut branch = |first: i64| {
        e.verify_chained_block(
            &prefix,
            1,
            chained::suffix_request(1, prefix.materialized_len())?,
            |policy, prediction| {
                if let ChainedPrediction::Verified { pass, .. } = prediction {
                    assert_eq!(history(pass, input)?.as_ptr(), original);
                }
                let token = first + policy.len() as i64;
                policy.push(token);
                Ok(token)
            },
        )
    };
    let left = branch(5)?;
    let right = branch(10)?;
    assert_eq!(left.selection_state(), &[5, 6]);
    assert_eq!(right.selection_state(), &[10, 11]);
    assert!(prefix.selection_state().is_empty());
    let request = || chained::suffix_request(1, left.materialized_len());
    let first = e.resume_chained_block(&left, request()?)?;
    let other = e.resume_chained_block(&right, request()?)?;
    let replay = e.resume_chained_block(&left, request()?)?;
    assert_eq!(
        history(first.pass(), input)?.as_ptr(),
        history(replay.pass(), input)?.as_ptr()
    );
    assert_eq!(
        history(first.pass(), output)?,
        history(replay.pass(), output)?
    );
    assert_eq!(first.selection_state(), replay.selection_state());
    drop((prefix, left, right));
    for next in [&first, &other, &replay] {
        let values = history(next.pass(), output)?;
        for (index, &token) in PROMPT_TOKENS
            .iter()
            .chain(next.selection_state())
            .enumerate()
        {
            assert_eq!(values[index * chained::HEAD_DIM], token as f32);
        }
    }
    Ok(())
}

#[test]
fn suffix_verification_rejects_conflicting_owners_before_dispatch() -> anyhow::Result<()> {
    let mut e = engine(&fixture_root())?;
    let pass = e.run_pipeline_retained(chained::verification_request(
        PROMPT_TOKENS,
        0,
        chained::HOMOGENEOUS,
    )?)?;
    let prefix = e.chained_prefix(pass, ())?;
    let request = || chained::suffix_request(2, PROMPT_TOKENS.len());
    let before = e.native_component_run_count();
    let error = e
        .verify_chained_block(&prefix, 0, request()?, |_, _| {
            panic!("invalid width reached sampler")
        })
        .err()
        .unwrap();
    assert!(error.to_string().contains("at least 1"), "{error:#}");
    assert_eq!(e.native_component_run_count(), before);
    for name in [
        "request.input_ids",
        "request.past_key_values.0.key",
        "past_key_values.1.value",
    ] {
        let before = e.native_component_run_count();
        let conflict =
            request()?.with_input(name, nxrt_model_io::Value::from_slice_i64(&[1], &[1])?);
        let error = e
            .verify_chained_block(&prefix, 2, conflict, chained::select_greedy)
            .err()
            .unwrap();
        assert!(error.to_string().contains("already supplied"), "{error:#}");
        assert_eq!(e.native_component_run_count(), before);
    }
    let before = e.native_component_run_count();
    let error = e
        .verify_chained_block(
            &prefix,
            2,
            request()?.with_session_id("live"),
            chained::select_greedy,
        )
        .err()
        .unwrap();
    assert!(error.to_string().contains("anonymous"), "{error:#}");
    assert_eq!(e.native_component_run_count(), before);
    let error = e
        .verify_chained_block(&prefix, 2, request()?, |_, prediction| match prediction {
            ChainedPrediction::Prefix(_) => Ok(1),
            _ => Ok(-1),
        })
        .err()
        .unwrap();
    assert!(error.to_string().contains("negative token ID"), "{error:#}");

    assert!(e.take_committed_workflow_publications().iter().any(|entry| matches!(
        entry, nxrt_engine::pipeline::WorkflowOutputPublication::Materialized { output, payload, .. }
            if output == "logits" && payload.shape()[1] == PROMPT_TOKENS.len() as i64
    )), "failed verification displaced the public prefix");

    let block = e.verify_chained_block(&prefix, 2, request()?, chained::select_greedy)?;
    let next = chained::suffix_request(1, block.materialized_len())?;
    let mut foreign = engine(&fixture_root())?;
    let before = foreign.native_component_run_count();
    let error = foreign.resume_chained_block(&block, next).err().unwrap();
    assert!(error.to_string().contains("original engine"), "{error:#}");
    assert_eq!(foreign.native_component_run_count(), before);
    let next = chained::suffix_request(1, block.materialized_len())?;
    let resumed = e.resume_chained_block(&block, next)?;
    assert_eq!(resumed.materialized_len(), block.materialized_len() + 1);
    Ok(())
}

/// A bad last participant must leave even the first provider's input intact.
#[test]
fn failed_recovery_preserves_the_entire_pass_and_can_retry() -> anyhow::Result<()> {
    let mut fixture = ChainedFixture::new(engine(&fixture_root())?)?;
    let proposal = fixture.propose(PROMPT_TOKENS, 4)?;
    let mut state = fixture.verification_state(&proposal.tokens)?;
    let engine = fixture.engine();
    let names = &engine.speculative_contract().unwrap().rollback_state;
    assert!(names.len() > 1);
    let cut = PROMPT_TOKENS.len() + 1;
    let last = names.last().unwrap();
    let saved = state.remove(last).unwrap();
    let initial = state
        .iter()
        .map(|(name, value)| Ok((name.clone(), value.shape().to_vec(), value.to_vec_f32()?)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let verify_original = |values: &nxrt_engine::PipelineTensors| -> anyhow::Result<()> {
        for (name, shape, contents) in &initial {
            assert_eq!(values[name].shape(), shape, "partial update of {name}");
            assert_eq!(&values[name].to_vec_f32()?, contents);
        }
        Ok(())
    };
    let err = engine
        .rollback_speculative_state(&mut state, cut)
        .unwrap_err();
    assert!(err.to_string().contains(last), "{err}");
    verify_original(&state)?;
    state.insert(
        last.clone(),
        nxrt_model_io::Value::from_slice_i64(&[9], &[1])?,
    );
    let err = engine
        .rollback_speculative_state(&mut state, cut)
        .unwrap_err();
    assert!(err.to_string().contains(last), "{err}");
    verify_original(&state)?;
    state.insert(last.clone(), saved);
    let end = PROMPT_TOKENS.len() + proposal.tokens.len();
    assert!(
        engine
            .rollback_speculative_state(&mut state, end + 1)
            .is_err()
    );
    verify_original(&state)?;
    state.insert(
        "unrelated".into(),
        nxrt_model_io::Value::from_slice_i64(&[9], &[1])?,
    );
    for length in (0..=proposal.tokens.len())
        .rev()
        .map(|accepted| PROMPT_TOKENS.len() + accepted)
    {
        engine.rollback_speculative_state(&mut state, length)?;
        for name in names {
            assert_eq!(state[name].shape()[2] as usize, length);
        }
        assert_eq!(state["unrelated"].to_vec_i64()?, [9]);
    }
    Ok(())
}

fn editable_fixture() -> anyhow::Result<tempfile::TempDir> {
    let root = fixture_root();
    let scratch = tempfile::tempdir()?;
    let dir = scratch.path();
    for component in ["assistant", "target"] {
        std::fs::create_dir(dir.join(component))?;
        let path = format!("{component}/model.onnx.textproto");
        std::fs::copy(root.join(&path), dir.join(path))?;
    }
    for file in ["tokenizer.json", "input_embedding.f32"] {
        std::fs::copy(root.join(file), dir.join(file))?;
    }
    Ok(scratch)
}

#[test]
fn retained_pass_rejects_another_worker_with_identical_bindings() -> anyhow::Result<()> {
    use nxrt_engine::pipeline::speculative::ChainedProposalOptions;

    let root = fixture_root();
    let mut original = engine(&root)?;
    let other = engine(&root)?;
    let pass = original.run_pipeline_retained(chained::verification_request(
        PROMPT_TOKENS,
        0,
        chained::HOMOGENEOUS,
    )?)?;
    let options = ChainedProposalOptions {
        seed_token: *PROMPT_TOKENS.last().unwrap(),
        guaranteed_token: i64::from(pass.get("logits").unwrap().argmax_last_row()?),
        width: 3,
    };
    let expected = original.propose_chained(&pass, options)?;
    let foreign_draft = other.propose_chained(&pass, options);
    let second = original.run_pipeline_retained(chained::verification_request(
        PROMPT_TOKENS,
        0,
        chained::HOMOGENEOUS,
    )?)?;
    let foreign_state = other.speculative_rollback_state(second);
    assert!(
        foreign_draft.is_err() && foreign_state.is_err(),
        "foreign worker accepted draft={}, rollback={}",
        foreign_draft.is_ok(),
        foreign_state.is_ok()
    );
    for error in [foreign_draft.err().unwrap(), foreign_state.err().unwrap()] {
        assert!(error.to_string().contains("original engine"), "{error:#}");
    }
    assert_eq!(original.propose_chained(&pass, options)?, expected);
    assert_eq!(original.speculative_rollback_state(pass)?.len(), 4);
    Ok(())
}

#[test]
fn chained_recurrence_belongs_to_the_retained_pass() -> anyhow::Result<()> {
    use nxrt_engine::pipeline::speculative::ChainedProposalOptions;
    use nxrt_model_io::Value;
    use serde_json::json;
    use std::fs;

    // Give the proposer a real recurrent port. Its sign alternates on
    // every call so reading the input seed or a newer turn changes drafts.
    let scratch = editable_fixture()?;
    let dir = scratch.path();
    let path = dir.join("assistant/model.onnx.textproto");
    let graph = fs::read_to_string(&path)?
        .replacen("output: \"logits\"", "output: \"raw_logits\"", 1)
        .replacen("  name: \"tiny_gemma4_assistant\"", r#"
  node { input: "raw_logits" input: "prior" output: "logits" op_type: "Add" }
  node { input: "prior" output: "next" op_type: "Neg" }
  input { name: "prior" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_value: 32 } } } } }
  output { name: "next" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_value: 32 } } } } }
  name: "tiny_gemma4_assistant""#, 1);
    fs::write(path, graph)?;
    let file = "inference_metadata.yaml";
    let mut doc: serde_json::Value =
        serde_yaml::from_str(&fs::read_to_string(fixture_root().join(file))?)?;
    let w = &mut doc["pipeline"]["workflow"];
    let ty = json!({"dtype":"float32","shape":["batch",1,32],"batch_layout":{"kind":"request_aligned","axis":0}});
    w["inputs"]["seed"] = json!({"contract":ty,"role":{"kind":"opaque"},"source":{"kind":"application","name":"seed"},"required":true});
    w["state"]["memory"] = json!({"contract":ty,"scope":"session","initializer":"seed",
        "recurrence":{"kind":"invariant"},"management":"runtime","release_boundary":"session","service_group":"draft"});
    w["components"]["assistant"]["ports"]["inputs"]["prior"] = ty.clone();
    w["components"]["assistant"]["ports"]["outputs"]["next"] = ty;
    w["steps"][1]["inputs"]["prior"] = json!("seed");
    w["steps"][1]["outputs"]["next"] = json!("after");
    w["serving"]["state_service"]["groups"]["draft"] = json!({"binding":{"kind":"recurrent","layout":"scalar",
        "update":{"kind":"replace"},"ports":{"assistant":{"memory":{"input":"prior","output":"next"}}}}});
    doc["speculative"]["proposal_execution"]["recurrent"] =
        json!([{"state":"memory","input":"prior","output":"next"}]);
    doc["speculative"]["rollback_state"]
        .as_array_mut()
        .unwrap()
        .push(json!("memory"));
    fs::write(dir.join(file), serde_yaml::to_string(&doc)?)?;
    let mut e = engine(dir)?;
    let request = |session: &str, positive: usize, negative: usize| -> anyhow::Result<_> {
        let mut scores = vec![0.; 32];
        scores[positive] = 1000.;
        scores[negative] = -1000.;
        Ok(
            chained::verification_request(PROMPT_TOKENS, 0, chained::HOMOGENEOUS)?
                .with_input("seed", Value::from_vec_f32(scores, &[1, 1, 32])?)
                .with_session_id(session.to_owned()),
        )
    };
    let a = e.run_pipeline_retained(request("a", 7, 8)?)?;
    let b = e.run_pipeline_retained(request("b", 9, 10)?)?;
    let newer = e.run_pipeline_retained(request("a", 7, 8)?)?;
    let propose = |run: &nxrt_engine::RetainedWorkflowPass| {
        e.propose_chained(
            run,
            ChainedProposalOptions {
                seed_token: 1,
                guaranteed_token: 2,
                width: 3,
            },
        )
    };
    assert_eq!(propose(&a)?.tokens, [2, 7, 8]);
    assert_eq!(propose(&b)?.tokens, [2, 9, 10]);
    assert_eq!(propose(&newer)?.tokens, [2, 8, 7]);
    let memory = a.get("after").unwrap().to_vec_f32()?;
    let mut saved = e.speculative_rollback_state(a)?;
    assert_eq!(saved.len(), 5);
    assert_eq!(saved["memory"].to_vec_f32()?, memory);
    assert!(e.rollback_speculative_state(&mut saved, 1).is_err());
    let mut exported = b.into_tensors();
    exported.remove("after").unwrap();
    assert_eq!(propose(&newer)?.tokens, [2, 8, 7]);
    Ok(())
}

#[test]
fn dense_recovery_rejects_retention_and_missing_companions() -> anyhow::Result<()> {
    let root = fixture_root();
    let scratch = editable_fixture()?;
    let dir = scratch.path();
    let file = "inference_metadata.yaml";
    let source = std::fs::read_to_string(root.join(file))?;
    let mut fixture = ChainedFixture::new(engine(&root)?)?;
    let proposal = fixture.propose(PROMPT_TOKENS, 4)?;
    let mut state = fixture.verification_state(&proposal.tokens)?;
    for (retained, expected) in [
        (true, "requires recovery through its store"),
        (false, "omits coordinated group 'full_attention'"),
    ] {
        let mut doc: serde_yaml::Value = serde_yaml::from_str(&source)?;
        let group = &mut doc["pipeline"]["workflow"]["serving"]["state_service"]["groups"]["sliding_attention"];
        if retained {
            group["retention"] = serde_yaml::from_str("{window_size: 4}")?;
        } else {
            group["recovery"]["coordinate_with"] = serde_yaml::from_str("[full_attention]")?;
            doc["speculative"]["rollback_state"] =
                serde_yaml::from_str("[past_key_values.0.key, past_key_values.0.value]")?;
        }
        std::fs::write(dir.join(file), serde_yaml::to_string(&doc)?)?;
        let engine = engine(dir)?;
        for _ in 0..2 {
            let error = engine
                .rollback_speculative_state(&mut state, PROMPT_TOKENS.len())
                .unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
            assert!(
                state.values().all(|value| value.shape()[2] as usize
                    == PROMPT_TOKENS.len() + proposal.tokens.len())
            );
        }
    }
    Ok(())
}

/// The requested proposal width must respect the workflow bound.
#[test]
fn proposal_width_is_bounded_by_the_contract() -> anyhow::Result<()> {
    let mut fixture = ChainedFixture::new(engine(&fixture_root())?)?;
    let error = fixture
        .propose(PROMPT_TOKENS, 5)
        .expect_err("width 5 exceeds max_proposal_width 4");
    let message = format!("{error:#}");
    assert!(
        message.contains("max_proposal_width"),
        "unhelpful diagnostic: {message}"
    );
    Ok(())
}

/// The whole point of a distribution-preserving speculative package: driving it
/// through propose → verify → accept/reject → rollback must reproduce plain
/// greedy decoding token for token, and must actually exercise both branches.
#[test]
fn speculative_decode_equals_greedy_decode() -> anyhow::Result<()> {
    let root = fixture_root();
    let mut fixture = ChainedFixture::new(engine(&root)?)?;
    let (tokens, tally) = fixture.speculative_decode(8, 4)?;
    assert_eq!(
        tokens,
        greedy_reference(&root, 8)?,
        "speculative decoding diverged from plain greedy decoding"
    );
    assert!(
        tally.proposer_invocations >= tally.proposed,
        "every block position costs a proposer invocation: {tally:?}"
    );
    assert!(
        tally.rejections > 0,
        "this fixture's constant drafter must be rejected at least once: {tally:?}"
    );
    assert!(
        tally.rolled_back_cells > 0,
        "a rejection must roll the declared state cells back: {tally:?}"
    );
    Ok(())
}

/// Heterogeneous per-layer KV geometry (layer 0 sliding: head_dim 8, layer 1
/// full: head_dim 16), the workflow-runtime successor to the direct-`Engine`
/// `tiny-gemma4-assistant-mixed` regression.
///
/// Under the deleted `SharedKvProposerConfig` path a Rust KV *slicer* had to
/// pick each shared-KV group's head width out of a materialized paged cache,
/// which is exactly what got a uniform global geometry wrong. Here each group's
/// ports declare their own head_dim and the interpreter binds them straight
/// through, so the property is proven where it now lives: speculative decoding
/// on a mixed-geometry package is still token-identical to plain greedy.
#[test]
fn mixed_head_dim_speculative_decode_equals_greedy_decode() -> anyhow::Result<()> {
    let root = chained::mixed_fixture_root();
    let mut fixture = ChainedFixture::with_geometry(engine(&root)?, chained::MIXED)?;
    let (tokens, tally) = fixture.speculative_decode(8, 4)?;
    assert_eq!(
        tokens,
        greedy_reference(&root, 8)?,
        "mixed head_dim: speculative output must be token-identical to plain greedy"
    );
    assert!(tally.proposed > 0, "the proposer was not active: {tally:?}");
    Ok(())
}

/// A proposal chain narrows and scores where its tensors already are.
///
/// On the host backend every value is host-resident, so the driver has nothing
/// to stage and the count is zero for the uninteresting reason. What this pins
/// is the *shape* of the claim, in the place the native-CUDA case extends: the
/// chain performs no device→host materialization of its own. A future change
/// that reintroduces one — narrowing a borrowed KV binding by copying it down,
/// or argmaxing a logits row on the host — fails here instead of surfacing
/// months later as "it got slower", attributed to anything but the line
/// responsible.
///
/// The embedding table is read once and cached for the runtime's life, so a
/// multi-round decode reads the `[vocab, hidden]` initializer exactly once.
#[test]
fn a_proposal_chain_stages_nothing_of_its_own() -> anyhow::Result<()> {
    let mut fixture = ChainedFixture::new(engine(&fixture_root())?)?;
    let before = fixture.engine().host_staging_count();
    let (committed, tally) = fixture.speculative_decode(6, 2)?;
    assert!(!committed.is_empty(), "the chain must commit tokens");
    assert!(
        tally.proposed > 0,
        "the chain must have proposed: {tally:?}"
    );
    assert_eq!(
        fixture.engine().host_staging_count(),
        before,
        "the proposal chain performed a device→host materialization of its own"
    );
    Ok(())
}
