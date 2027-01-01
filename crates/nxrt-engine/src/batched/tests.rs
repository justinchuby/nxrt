/// The authored row-major body every manager in this module iterates.
///
/// Built from the same canonical decoder workflow a real minimal package
/// declares, re-authored by the metadata emitter into the body whose node
/// names `onnx-genai.continuous-batch`. Using it here rather than a bespoke
/// document is what keeps these cases on the production path: a manager
/// that stopped selecting the declared executor would fail here first.
fn batch_runtime() -> std::rc::Rc<crate::pipeline::WorkflowRuntime> {
    crate::pipeline::generation::test_decoder_runtime()
        .expect("a minimal decoder is expressible as a workflow")
        .iteration_runtime(nxrt_metadata::decoder_workflow::IterationPolicy::ContinuousBatch)
        .expect("its loop is re-authorable as a row-major batch")
}

use super::*;
use crate::sampling::sample_categorical;
use nxrt_decode::batch::BatchedDecodeSession;
use nxrt_model_io::ModelIoError;
use std::path::Path;

struct RejectAssignDecode;

impl<'a> BatchedDecodeSession<'a> for RejectAssignDecode {
    fn batch_size(&self) -> usize {
        1
    }

    fn max_len(&self) -> usize {
        32
    }

    fn row_len(&self, _row: usize) -> nxrt_model_io::Result<usize> {
        Ok(0)
    }

    fn active_rows(&self) -> Vec<usize> {
        Vec::new()
    }

    fn deactivate_row(&mut self, _row: usize) -> nxrt_model_io::Result<()> {
        Ok(())
    }

    fn assign_row(&mut self, _row: usize) -> nxrt_model_io::Result<()> {
        Err(ModelIoError::InvalidArgument(
            "deliberate row assignment failure".to_string(),
        ))
    }

    fn snapshot_row(
        &mut self,
        row: usize,
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
        Ok(nxrt_decode::batch::BatchedRowSnapshot::new(row, 0, false))
    }

    fn restore_row(
        &mut self,
        _row: usize,
        _snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
    ) -> nxrt_model_io::Result<()> {
        Ok(())
    }

    fn step_select(
        &mut self,
        _next_token_ids: &[i64],
        _position_ids: &[i64],
        _advance_rows: &[bool],
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
        unreachable!("a rejected row must never decode")
    }

    fn step_active(
        &mut self,
        _next_token_ids: &[i64],
        _position_ids: &[i64],
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
        unreachable!("a rejected row must never decode")
    }
}

struct AcceptAssignDecode;

impl<'a> BatchedDecodeSession<'a> for AcceptAssignDecode {
    fn batch_size(&self) -> usize {
        1
    }

    fn max_len(&self) -> usize {
        32
    }

    fn row_len(&self, _row: usize) -> nxrt_model_io::Result<usize> {
        Ok(0)
    }

    fn active_rows(&self) -> Vec<usize> {
        Vec::new()
    }

    fn deactivate_row(&mut self, _row: usize) -> nxrt_model_io::Result<()> {
        Ok(())
    }

    fn assign_row(&mut self, _row: usize) -> nxrt_model_io::Result<()> {
        Ok(())
    }

    fn snapshot_row(
        &mut self,
        row: usize,
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
        Ok(nxrt_decode::batch::BatchedRowSnapshot::new(row, 0, true))
    }

    fn restore_row(
        &mut self,
        _row: usize,
        _snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
    ) -> nxrt_model_io::Result<()> {
        Ok(())
    }

    fn step_select(
        &mut self,
        _next_token_ids: &[i64],
        _position_ids: &[i64],
        _advance_rows: &[bool],
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
        unreachable!("admission must not require backend generation")
    }

    fn step_active(
        &mut self,
        _next_token_ids: &[i64],
        _position_ids: &[i64],
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
        unreachable!("admission must not require backend generation")
    }
}

fn test_tokenizer() -> Tokenizer {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm/tokenizer.json");
    Tokenizer::from_file(path).expect("load tiny tokenizer")
}

// ---- Per-row device routing (#1022) ---------------------------------

use crate::sampling::sample_greedy;
use nxrt_decode::batch::{BatchStepLogits, DeviceRowLogits};
use std::collections::HashMap;

/// A device-resident logits buffer stand-in.
///
/// It runs the *host* reference selection so a device-routed row is provably
/// byte-identical to the host path for the same RNG draw (the routing seam,
/// not the device kernel, is what this exercises — the CUDA filter math has
/// its own host-oracle parity in `device_sampler.rs`). Accounting lives in
/// the manager, so this only has to select tokens and hand back rows.
struct MockDeviceRowLogits {
    logits: Vec<Vec<f32>>,
    vocab: usize,
}

impl DeviceRowLogits for MockDeviceRowLogits {
    fn rows(&self) -> usize {
        self.logits.len()
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn sample_row(
        &mut self,
        row: usize,
        params: &nxrt_ir::sample_logits::DeviceSampleParams,
    ) -> nxrt_model_io::Result<u32> {
        let logits = &self.logits[row];
        let token = if params.greedy {
            sample_greedy(logits)
        } else {
            sample_categorical(logits, params.rng_value)
        };
        Ok(token)
    }

    fn copy_row_to_host(&mut self, row: usize) -> nxrt_model_io::Result<Vec<f32>> {
        Ok(self.logits[row].clone())
    }
}

/// Scripted batched backend that returns fixed per-row logits every step,
/// either as a device-resident buffer (`device = true`) or as host rows.
/// A one-token prompt makes the first decode step complete each row's
/// context, so `step()` immediately produces routed pending tokens.
struct ScriptedBatchDecode {
    batch: usize,
    vocab: usize,
    max_len: usize,
    row_len: Vec<usize>,
    active: Vec<bool>,
    row_logits: Vec<Vec<f32>>,
    device: bool,
    steps: usize,
    fail_on_step: Option<usize>,
}

impl ScriptedBatchDecode {
    fn new(row_logits: Vec<Vec<f32>>, vocab: usize, device: bool) -> Self {
        let batch = row_logits.len();
        Self {
            batch,
            vocab,
            max_len: 4096,
            row_len: vec![0; batch],
            active: vec![false; batch],
            row_logits,
            device,
            steps: 0,
            fail_on_step: None,
        }
    }

    fn fail_once_on_step(mut self, step: usize) -> Self {
        self.fail_on_step = Some(step);
        self
    }

    fn begin_step(&mut self) -> nxrt_model_io::Result<()> {
        self.steps += 1;
        if self.fail_on_step == Some(self.steps) {
            self.fail_on_step = None;
            return Err(ModelIoError::InvalidArgument(format!(
                "deliberate batched forward failure at step {}",
                self.steps
            )));
        }
        Ok(())
    }

    fn wrap(&self, buffer: Vec<Vec<f32>>) -> BatchStepLogits {
        if self.device {
            BatchStepLogits::Device(Box::new(MockDeviceRowLogits {
                logits: buffer,
                vocab: self.vocab,
            }))
        } else {
            BatchStepLogits::HostRows(buffer.into_iter().map(Some).collect())
        }
    }
}

impl<'a> BatchedDecodeSession<'a> for ScriptedBatchDecode {
    fn batch_size(&self) -> usize {
        self.batch
    }

    fn max_len(&self) -> usize {
        self.max_len
    }

    fn row_len(&self, row: usize) -> nxrt_model_io::Result<usize> {
        Ok(self.row_len[row])
    }

    fn active_rows(&self) -> Vec<usize> {
        (0..self.batch).filter(|&r| self.active[r]).collect()
    }

    fn deactivate_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
        self.active[row] = false;
        Ok(())
    }

    fn assign_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
        self.active[row] = true;
        self.row_len[row] = 0;
        Ok(())
    }

    fn snapshot_row(
        &mut self,
        row: usize,
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
        Ok(nxrt_decode::batch::BatchedRowSnapshot::new(
            row,
            self.row_len[row],
            self.active[row],
        ))
    }

    fn restore_row(
        &mut self,
        row: usize,
        snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
    ) -> nxrt_model_io::Result<()> {
        snapshot.validate_row(row)?;
        if snapshot.logical_len() > self.row_len[row] {
            return Err(ModelIoError::InvalidArgument(format!(
                "cannot restore scripted row {row} forward from {} to {}",
                self.row_len[row],
                snapshot.logical_len()
            )));
        }
        self.row_len[row] = snapshot.logical_len();
        self.active[row] = snapshot.active();
        Ok(())
    }

    fn step_select(
        &mut self,
        _next_token_ids: &[i64],
        _position_ids: &[i64],
        advance_rows: &[bool],
    ) -> nxrt_model_io::Result<BatchStepLogits> {
        self.begin_step()?;
        // Physical-row indexed buffer.
        let buffer = (0..self.batch)
            .map(|r| self.row_logits[r].clone())
            .collect();
        for row in 0..self.batch {
            if self.active[row] && advance_rows.get(row).copied().unwrap_or(false) {
                self.row_len[row] += 1;
            }
        }
        Ok(self.wrap(buffer))
    }

    fn step_active(
        &mut self,
        _next_token_ids: &[i64],
        _position_ids: &[i64],
    ) -> nxrt_model_io::Result<BatchStepLogits> {
        self.begin_step()?;
        // Active-row ordered buffer.
        let active = self.active_rows();
        let buffer = active.iter().map(|&r| self.row_logits[r].clone()).collect();
        for &row in &active {
            self.row_len[row] += 1;
        }
        Ok(self.wrap(buffer))
    }
}

fn one_hot(vocab: usize, token: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; vocab];
    v[token] = 10.0;
    v
}

fn greedy_req(prompt: TokenId) -> GenerateRequest {
    GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![prompt]),
        options: GenerateOptions {
            greedy: true,
            stop_on_eos: false,
            max_new_tokens: 6,
            ..Default::default()
        },
    }
}

fn drive_to_completion(manager: &mut ContinuousBatchManager) -> HashMap<usize, Vec<TokenId>> {
    let mut tokens: HashMap<usize, Vec<TokenId>> = HashMap::new();
    let mut guard = 0;
    while manager.has_pending_work() {
        manager.step().unwrap();
        for event in manager.poll() {
            if let ContinuousBatchEvent::Token { handle, token } = event {
                tokens.entry(handle.id).or_default().push(token.token_id);
            }
        }
        guard += 1;
        assert!(guard < 1000, "runaway decode loop");
    }
    tokens
}

// ---- Co-decoded batch occupancy -------------------------------------

/// Drive to completion recording, per handle, the tokens it received *and*
/// the order they arrived in, so a routing mix-up is detectable.
fn drive_recording_rows(
    manager: &mut ContinuousBatchManager,
    mut on_step: impl FnMut(&mut ContinuousBatchManager),
) -> HashMap<usize, Vec<TokenId>> {
    let mut tokens: HashMap<usize, Vec<TokenId>> = HashMap::new();
    let mut guard = 0;
    while manager.has_pending_work() {
        manager.step().unwrap();
        for event in manager.poll() {
            if let ContinuousBatchEvent::Token { handle, token } = event {
                tokens.entry(handle.id).or_default().push(token.token_id);
            }
        }
        on_step(manager);
        guard += 1;
        assert!(guard < 1000, "runaway decode loop");
    }
    tokens
}

fn capped_greedy_req(prompt: TokenId, max_new_tokens: usize) -> GenerateRequest {
    let mut req = greedy_req(prompt);
    req.options.max_new_tokens = max_new_tokens;
    req
}

#[derive(Clone, Copy, PartialEq)]
enum RowFault {
    Restore,
    WrongCursor,
    Fused,
    Forward(usize),
}

struct ScriptedChunkedDecode {
    independent: bool,
    fault: Option<RowFault>,
    chunked: bool,
    batch: usize,
    vocab: usize,
    row_len: Vec<usize>,
    active: Vec<bool>,
    row_tokens: Vec<Vec<i64>>,
    row_logits: Vec<Vec<f32>>,
    prefix_restore_len: usize,
    prefill_chunks: std::rc::Rc<std::cell::RefCell<Vec<(usize, usize, bool)>>>,
    decode_steps: std::rc::Rc<std::cell::RefCell<Vec<Vec<usize>>>>,
    timeline: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
    restored_rows: std::rc::Rc<std::cell::RefCell<Vec<usize>>>,
}

impl ScriptedChunkedDecode {
    fn new(row_logits: Vec<Vec<f32>>, vocab: usize, prefix_restore_len: usize) -> Self {
        let batch = row_logits.len();
        Self {
            independent: false,
            fault: None,
            chunked: true,
            batch,
            vocab,
            row_len: vec![0; batch],
            active: vec![false; batch],
            row_tokens: vec![Vec::new(); batch],
            row_logits,
            prefix_restore_len,
            prefill_chunks: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
            decode_steps: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
            timeline: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
            restored_rows: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
        }
    }
}

impl<'a> BatchedDecodeSession<'a> for ScriptedChunkedDecode {
    fn batch_size(&self) -> usize {
        self.batch
    }

    fn max_len(&self) -> usize {
        4096
    }

    fn row_len(&self, row: usize) -> nxrt_model_io::Result<usize> {
        Ok(self.row_len[row])
    }

    fn active_rows(&self) -> Vec<usize> {
        self.active
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| a.then_some(i))
            .collect()
    }

    fn deactivate_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
        self.active[row] = false;
        self.row_len[row] = 0;
        self.row_tokens[row].clear();
        Ok(())
    }

    fn assign_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
        self.active[row] = true;
        self.row_len[row] = 0;
        self.row_tokens[row].clear();
        Ok(())
    }

    fn snapshot_row(
        &mut self,
        row: usize,
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
        Ok(nxrt_decode::batch::BatchedRowSnapshot::with_backend_state(
            row,
            self.row_len[row],
            self.active[row],
            self.row_tokens[row].clone(),
        ))
    }

    fn restore_row(
        &mut self,
        row: usize,
        snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
    ) -> nxrt_model_io::Result<()> {
        self.row_len[row] = snapshot.logical_len();
        self.active[row] = snapshot.active();
        if let Some(tokens) = snapshot.backend_state::<Vec<i64>>() {
            self.row_tokens[row] = tokens.clone();
        }
        self.restored_rows.borrow_mut().push(row);
        Ok(())
    }

    fn step_select(
        &mut self,
        next_token_ids: &[i64],
        position_ids: &[i64],
        advance_rows: &[bool],
    ) -> nxrt_model_io::Result<BatchStepLogits> {
        let mut stepped = Vec::new();
        let mut rows = vec![None; self.batch];
        for row in 0..self.batch {
            if !advance_rows[row] {
                continue;
            }
            assert_eq!(position_ids[row] as usize, self.row_len[row]);
            self.row_tokens[row].push(next_token_ids[row]);
            self.row_len[row] += 1;
            if row == 1 && self.fault == Some(RowFault::Fused) {
                self.fault = None;
                return Err(ModelIoError::InvalidArgument(
                    "injected row failure in shared forward".into(),
                ));
            }
            stepped.push(row);
            rows[row] = Some(self.row_logits[row].clone());
        }
        self.decode_steps.borrow_mut().push(stepped.clone());
        self.timeline
            .borrow_mut()
            .push(format!("decode:{stepped:?}"));
        Ok(BatchStepLogits::HostRows(rows))
    }

    fn step_active(
        &mut self,
        next_token_ids: &[i64],
        position_ids: &[i64],
    ) -> nxrt_model_io::Result<BatchStepLogits> {
        let active = self.active_rows();
        let mut rows = Vec::with_capacity(active.len());
        for (idx, &row) in active.iter().enumerate() {
            assert_eq!(position_ids[idx] as usize, self.row_len[row]);
            self.row_tokens[row].push(next_token_ids[idx]);
            self.row_len[row] += 1;
            rows.push(Some(self.row_logits[row].clone()));
        }
        self.decode_steps.borrow_mut().push(active);
        Ok(BatchStepLogits::HostRows(rows))
    }

    fn interleaves_independent_rows(&self) -> bool {
        self.independent
    }

    fn supports_chunked_prefill(&self) -> bool {
        self.chunked
    }

    fn try_restore_prefix_for_row(
        &mut self,
        row: usize,
        prompt_tokens: &[u32],
        _scope: Option<&[u8; 32]>,
        _semantic_prefix_len: Option<usize>,
    ) -> nxrt_model_io::Result<usize> {
        if row == 1 && self.fault == Some(RowFault::WrongCursor) {
            self.row_len[row] = 1;
            self.fault = None;
            return Ok(2);
        }
        if row == 1 && self.fault == Some(RowFault::Restore) {
            self.row_len[row] = 1;
            self.fault = None;
            return Err(ModelIoError::InvalidArgument(
                "injected row failure after restore".into(),
            ));
        }
        if self.prefix_restore_len > 0 && prompt_tokens.len() > self.prefix_restore_len {
            self.row_len[row] = self.prefix_restore_len;
            self.row_tokens[row] = prompt_tokens[..self.prefix_restore_len]
                .iter()
                .map(|&t| i64::from(t))
                .collect();
            Ok(self.prefix_restore_len)
        } else {
            Ok(0)
        }
    }

    fn prefill_row_chunk(
        &mut self,
        row: usize,
        token_ids: &[i64],
        start_pos: usize,
        want_logits: bool,
    ) -> nxrt_model_io::Result<Option<Vec<f32>>> {
        assert_eq!(start_pos, self.row_len[row]);
        self.row_tokens[row].extend_from_slice(token_ids);
        self.row_len[row] += token_ids.len();
        if row == 1 && self.fault == Some(RowFault::Forward(start_pos)) {
            self.fault = None;
            return Err(ModelIoError::InvalidArgument(
                "injected row failure after write".into(),
            ));
        }
        self.prefill_chunks
            .borrow_mut()
            .push((row, token_ids.len(), want_logits));
        self.timeline.borrow_mut().push(format!(
            "prefill:row={row}:len={}:done={want_logits}",
            token_ids.len()
        ));
        let _ = self.vocab;
        Ok(want_logits.then(|| self.row_logits[row].clone()))
    }
}

fn check_chunked_failure(fault: RowFault, independent: bool, prompt_len: usize) {
    let tokenizer = test_tokenizer();
    let mut backend =
        ScriptedChunkedDecode::new((1..=3).map(|token| one_hot(8, token)).collect(), 8, 0);
    backend.independent = independent;
    backend.fault = Some(fault);
    let restored = backend.restored_rows.clone();
    let mut manager = ContinuousBatchManager::new(
        Box::new(backend),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        Some(8),
        3,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1 << 20),
    )
    .unwrap();
    let mut victim = greedy_req(1);
    victim.prompt = GeneratePrompt::TokenIds(vec![1; prompt_len]);
    let first = manager.submit(greedy_req(1)).unwrap();
    let failed = manager.submit(victim.clone()).unwrap();
    let last = manager.submit(greedy_req(1)).unwrap();

    // A restore or prefill can fail before the first selection. A
    // subsequent decode can fail after every row has staged a token.
    let prior_steps = match fault {
        RowFault::Forward(position) => position,
        _ => 0,
    };
    for _ in 0..prior_steps {
        manager.step().unwrap();
        assert!(manager.poll().is_empty());
    }
    manager.step().unwrap();
    let mut aborted = Vec::new();
    for event in manager.poll() {
        let ContinuousBatchEvent::Aborted { handle, error, .. } = event else {
            panic!("provisional output leaked");
        };
        let expected = if fault == RowFault::WrongCursor {
            "2 cached rows at cursor 1"
        } else {
            "injected row failure"
        };
        assert!(error.contains(expected), "{error}");
        aborted.push(handle);
    }
    let view = manager.diagnostic().unwrap();
    assert!(view.committed_output_journal.iter().all(Vec::is_empty));
    if independent {
        assert_eq!(aborted, [failed]);
        assert_eq!(restored.borrow().as_slice(), [1]);
        for (slot, handle) in [(0, first), (2, last)] {
            assert_eq!(view.rows[slot].handle, Some(handle));
            assert_eq!(view.rows[slot].resident_tokens, prior_steps + 1);
        }
    } else {
        assert_eq!(aborted, [first, failed, last]);
        assert_eq!(restored.borrow().as_slice(), [0, 1, 2]);
    }
    assert_eq!(view.rows[1].resident_tokens, 0);
    let retry = manager.submit(victim).unwrap();
    let tokens = drive_to_completion(&mut manager);
    manager.drain().unwrap();
    if independent {
        assert_eq!(tokens[&first.id], vec![1; 6]);
        assert_eq!(tokens[&retry.id], vec![2; 6]);
        assert_eq!(tokens[&last.id], vec![3; 6]);
    } else {
        assert_eq!(tokens[&retry.id], vec![1; 6]);
    }
    assert!(!tokens.contains_key(&failed.id));
}

// One greedy token isolates time to first publication in manager steps.
// Count actual forwards separately because one step can run multiple rows.
fn prefill_trace(
    width: usize,
    prompts: &[usize],
    restore: usize,
    chunked: bool,
) -> (Vec<usize>, Vec<usize>) {
    let tokenizer = test_tokenizer();
    let mut logits = vec![0.0; 8];
    logits[2] = 5.0;
    let mut backend = ScriptedChunkedDecode::new(vec![logits; width], 8, restore);
    backend.chunked = chunked;
    let chunks = backend.prefill_chunks.clone();
    let steps = backend.decode_steps.clone();
    let mut manager = ContinuousBatchManager::new(
        Box::new(backend),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        Some(8),
        width,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let mut indices = HashMap::new();
    for (index, &len) in prompts.iter().enumerate() {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; len]));
        request.options.greedy = true;
        request.options.max_new_tokens = 1;
        indices.insert(manager.submit(request).unwrap(), index);
    }
    let mut finished = vec![0; prompts.len()];
    let mut turn = 0;
    while manager.has_pending_work() {
        turn += 1;
        assert!(turn <= prompts.iter().sum::<usize>() + prompts.len());
        manager.step().unwrap();
        for event in manager.poll() {
            match event {
                ContinuousBatchEvent::Finished { handle, result } => {
                    assert_eq!(result.token_ids, [2]);
                    assert_eq!(result.prefix_cache_hit_len, restore);
                    finished[indices.remove(&handle).unwrap()] = turn;
                }
                ContinuousBatchEvent::Aborted { error, .. } => panic!("{error}"),
                ContinuousBatchEvent::Token { .. } => {}
            }
        }
    }
    manager.drain().unwrap();
    assert!(indices.is_empty());
    let chunks = chunks.borrow();
    let work = chunks.iter().map(|&(_, len, _)| len).sum::<usize>()
        + steps.borrow().iter().map(Vec::len).sum::<usize>();
    assert_eq!(work, prompts.iter().map(|len| len - restore).sum::<usize>());
    eprintln!(
        "width={width} chunked={chunked} turns={turn} forwards={} work={work} finished={finished:?}",
        chunks.len() + steps.borrow().len()
    );
    (finished, chunks.iter().map(|&(row, _, _)| row).collect())
}

fn tiered_batch_fixture(cache: &Path) -> anyhow::Result<Engine> {
    Engine::from_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
        crate::EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: Some(2),
            kv_cache_dir: Some(cache.to_owned()),
            kv_cache_block_tokens: Some(3),
            kv_cache_ram_bytes: Some(1 << 20),
            kv_cache_disk_bytes: Some(1 << 20),
            ..Default::default()
        },
    )
}

fn tiered_request(len: u32) -> GenerateRequest {
    let mut req = greedy_req(1);
    req.prompt = GeneratePrompt::TokenIds((1..=len).collect());
    req.options.max_new_tokens = 2;
    req
}

mod failure;
mod rows;
mod scopes;
mod setup;
mod stopping;
