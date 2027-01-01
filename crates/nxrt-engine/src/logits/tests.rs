macro_rules! assert_mask_eq {($left:expr,$right:expr $(,$($rest:tt)*)?)=>{assert_eq!(core::convert::AsRef::<[bool]>::as_ref(&$left),core::convert::AsRef::<[bool]>::as_ref(&$right) $(,$($rest)*)?)};}

use super::*;
use crate::sampling::{sample_categorical, sample_greedy};
use crate::token_candidate::ConstraintMaskTestExt as _;

fn test_scope() -> ProcessorAllocationScope {
    ProcessorAllocationScope::standalone(64 * 1024 * 1024)
}
fn reference_probabilities(logits: &[f32]) -> Option<Vec<f32>> {
    let maximum = logits
        .iter()
        .copied()
        .filter(|value| !value.is_nan())
        .fold(f32::NEG_INFINITY, f32::max);
    if !maximum.is_finite() {
        return None;
    }
    let values: Vec<f32> = logits
        .iter()
        .map(|&value| {
            if value.is_nan() {
                0.0
            } else {
                (value - maximum).exp()
            }
        })
        .collect();
    let total: f32 = values.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    Some(values.into_iter().map(|value| value / total).collect())
}
fn reference_compare_probabilities(a: &(usize, f32), b: &(usize, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}
fn reference_ranked_probabilities(values: &[f32]) -> Vec<(usize, f32)> {
    let mut ranked: Vec<_> = values.iter().copied().enumerate().collect();
    ranked.sort_unstable_by(reference_compare_probabilities);
    ranked
}
fn deterministic_logits(len: usize) -> Vec<f32> {
    let mut state = 0x5EBA_571A_CAFE_F00D_u64;
    (0..len)
        .map(|index| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            if index % 997 == 0 {
                f32::NAN
            } else {
                let bucket = (state >> 32) as u32;
                (bucket as f32 / u32::MAX as f32) * 40.0 - 20.0
            }
        })
        .collect()
}

fn full_sort_top_k_threshold(logits: &[f32], top_k: usize) -> Option<f32> {
    if top_k == 0 || top_k >= logits.len() {
        return None;
    }
    let mut sorted: Vec<f32> = logits
        .iter()
        .copied()
        .filter(|value| !value.is_nan())
        .collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_unstable_by(|left, right| {
        right.partial_cmp(left).unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(sorted[top_k.saturating_sub(1).min(sorted.len() - 1)])
}

fn full_sort_top_k(logits: &mut [f32], top_k: usize) {
    if top_k == 0 || top_k >= logits.len() {
        return;
    }
    let mut ranked: Vec<_> = logits
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, value)| !value.is_nan())
        .collect();
    ranked.sort_unstable_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap()
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut kept = vec![false; logits.len()];
    for &(index, _) in ranked.iter().take(top_k) {
        kept[index] = true;
    }
    for (index, logit) in logits.iter_mut().enumerate() {
        if !kept[index] {
            *logit = f32::NEG_INFINITY;
        }
    }
}

fn full_sort_top_p(logits: &mut [f32], top_p: f32) {
    if !top_p.is_finite() || top_p >= 1.0 || logits.is_empty() {
        return;
    }
    let Some(probabilities) = reference_probabilities(logits) else {
        return;
    };
    let probs = reference_ranked_probabilities(&probabilities);
    let mut cumulative = 0.0;
    let mut keep_count = 0;
    let cutoff = top_p.max(0.0);
    for &(_, probability) in &probs {
        keep_count += 1;
        cumulative += probability;
        if cumulative >= cutoff {
            break;
        }
    }
    for &(index, _) in probs.iter().skip(keep_count) {
        logits[index] = f32::NEG_INFINITY;
    }
}

fn context<'a>(
    prompt_tokens: &'a [TokenId],
    generated_tokens: &'a [TokenId],
) -> ProcessorContext<'a> {
    ProcessorContext {
        prompt_tokens,
        generated_tokens,
        generated_text: "",
        step: 0,
    }
}

fn infill_fixture(
    pieces: &[&[u8]],
    endings: Vec<TokenId>,
    fallback: TokenId,
) -> std::sync::Arc<InfillContract> {
    std::sync::Arc::new(
        InfillContract::from_pieces(
            0..pieces.len() as u32,
            pieces.iter().map(|p| p.to_vec()).collect(),
            endings,
            fallback,
        )
        .unwrap(),
    )
}

// Literal small-input reference of upstream's rank-ordered double loop.
fn reference_infill(
    contract: &InfillContract,
    logits: &mut [f32],
    candidates: &mut SamplingCandidates,
) -> anyhow::Result<()> {
    let mut ids = candidates.indices().to_vec();
    ids.sort_unstable_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let max = logits[*ids.first().unwrap()];
    anyhow::ensure!(max.is_finite(), "unusable row");
    let mut p = vec![0.0; logits.len()];
    let mut sum = 0.0;
    for &id in &ids {
        p[id] = (logits[id] - max).exp();
        sum += p[id];
    }
    let mut text = 0.0;
    let mut end = 0.0;
    for &id in &ids {
        p[id] /= sum;
        if contract.endings.contains(&id) {
            end += p[id]
        } else {
            text += p[id]
        }
    }
    if 3.0 * end * ids.len() as f32 > text {
        ids.retain(|id| contract.endings.contains(id));
        for id in candidates.indices() {
            if !contract.endings.contains(id) {
                logits[*id] = f32::NEG_INFINITY;
            }
        }
        candidates.length = ids.len();
        candidates.indices.as_mut_slice()[..ids.len()].copy_from_slice(&ids);
        return Ok(());
    }
    for &a in &ids {
        for &b in &ids {
            if logits[a] == f32::NEG_INFINITY {
                break;
            }
            if a == b || logits[b] == f32::NEG_INFINITY {
                continue;
            }
            let a_bytes = &contract.pieces[contract.positions[&a]];
            let b_bytes = &contract.pieces[contract.positions[&b]];
            if !a_bytes.is_empty() && b_bytes.starts_with(a_bytes) {
                let (dst, src) = if p[b] > p[a] { (b, a) } else { (a, b) };
                p[dst] += p[src];
                p[src] = 0.0;
                logits[src] = f32::NEG_INFINITY;
            }
        }
    }
    ids.retain(|id| {
        let keep = p[*id] >= 0.2 || contract.endings.contains(id);
        if !keep {
            logits[*id] = f32::NEG_INFINITY;
        }
        keep
    });
    let n = ids
        .iter()
        .filter(|id| !contract.endings.contains(id))
        .count();
    if n == 0 {
        anyhow::ensure!(
            candidates.hard_allowed.as_slice()[contract.fallback],
            "mandatory exclusion"
        );
        logits.fill(f32::NEG_INFINITY);
        logits[contract.fallback] = 1.0;
        candidates.indices.as_mut_slice()[0] = contract.fallback;
        candidates.length = 1;
        return Ok(());
    }
    let total: f32 = ids.iter().map(|id| p[*id]).sum();
    ids.retain(|id| {
        let keep = p[*id] / total >= 1.0 / (n + 1) as f32 || contract.endings.contains(id);
        if !keep {
            logits[*id] = f32::NEG_INFINITY;
        }
        keep
    });
    candidates.length = ids.len();
    candidates.indices.as_mut_slice()[..ids.len()].copy_from_slice(&ids);
    Ok(())
}

fn json_token_texts() -> Vec<Option<String>> {
    vec![
        Some("not-json".to_string()),
        Some("{".to_string()),
        Some("\"".to_string()),
        Some("a".to_string()),
        Some("\":".to_string()),
        Some("1".to_string()),
        Some("}".to_string()),
        Some("[".to_string()),
        Some("true".to_string()),
        Some(",".to_string()),
        Some("null".to_string()),
        Some("]".to_string()),
        Some("\"ok\"".to_string()),
        Some("-12.3e+4".to_string()),
        Some(String::new()),
        Some("\n".to_string()),
    ]
}

fn json_processor(texts: Vec<Option<String>>, eos: TokenId, prefix: &str) -> ConstraintProcessor {
    let vocab = texts
        .iter()
        .enumerate()
        .map(|(id, text)| {
            (
                if id == eos as usize {
                    "<eos>".to_string()
                } else {
                    text.clone().unwrap()
                },
                serde_json::json!(id),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    let config = serde_json::json!({"version":"1.0", "added_tokens":[{"id":eos,"content":"<eos>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],
            "decoder":{"type":"ByteFallback"}, "model":{"type":"BPE","vocab":vocab,"merges":[],"byte_fallback":true,"unk_token":null}});
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    let tokenizer = nxrt_model_io::Tokenizer::from_file(path).unwrap();
    let constraint = crate::response_constraint::ContentConstraint::json_schema(
        &tokenizer,
        &serde_json::Value::Bool(true),
        crate::text_projection::ProjectionKind::Plain,
        prefix,
        4096,
        crate::response_constraint::ConstraintTokens::decoded(
            vec![eos],
            &Default::default(),
            None,
            16,
        ),
    )
    .unwrap();
    ConstraintProcessor::new(Box::new(constraint), texts, vec![eos])
}

fn generate_scripted_json(script: &[TokenId], eos_token_id: TokenId) -> String {
    let processor = json_processor(json_token_texts(), eos_token_id, "");
    let mut generated_text = String::new();
    let mut generated_tokens = Vec::new();

    for (step, &desired) in script.iter().enumerate() {
        let context = ProcessorContext {
            generated_tokens: &generated_tokens,
            generated_text: &generated_text,
            step,
            ..Default::default()
        };
        let mut logits = vec![f32::NEG_INFINITY; json_token_texts().len()];
        logits[desired as usize] = 1.0;
        processor.process_for_test(&mut logits, &context).unwrap();
        let selected = sample_greedy(&logits);
        assert_eq!(selected, desired);
        if selected == eos_token_id {
            break;
        }
        generated_tokens.push(selected);
        generated_text.push_str(
            json_token_texts()[selected as usize]
                .as_deref()
                .expect("test token text"),
        );
    }

    generated_text
}

#[derive(Debug, thiserror::Error)]
#[error("injected response boundary parsing failure")]
struct MaskFailure;
struct FailingMask;
impl Constraint for FailingMask {
    fn allowed_next_tokens(
        &self,
        _: &ProcessorContext,
        _: TokenCandidateSource<'_>,
        _: &mut [bool],
        _: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        Err(MaskFailure.into())
    }
    fn name(&self) -> &str {
        "failing_boundary"
    }
}

struct MalformedMask;
impl Constraint for MalformedMask {
    fn allowed_next_tokens(
        &self,
        _: &ProcessorContext,
        _: TokenCandidateSource<'_>,
        _: &mut [bool],
        _: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        panic!("malformed caller workspace must be rejected before invoking the constraint")
    }
    fn name(&self) -> &str {
        "malformed_boundary"
    }
}

fn grammar_token_texts() -> Vec<Option<String>> {
    vec![
        Some("x".to_string()),
        Some("{".to_string()),
        Some("\"name\"".to_string()),
        Some(":".to_string()),
        Some("\"bob\"".to_string()),
        Some(",".to_string()),
        Some("\"age\"".to_string()),
        Some("42".to_string()),
        Some("}".to_string()),
        Some(String::new()),
        Some("\"extra\"".to_string()),
        Some("true".to_string()),
        Some("A".to_string()),
        Some("B".to_string()),
        Some("Z".to_string()),
        Some("1".to_string()),
        Some("2".to_string()),
    ]
}

fn generate_scripted_grammar(
    kind: GrammarConstraintKind,
    grammar: &str,
    script: &[TokenId],
    eos_token_id: TokenId,
) -> anyhow::Result<String> {
    let token_texts = grammar_token_texts();
    let processor = ConstraintProcessor::new(
        Box::new(LlguidanceConstraint::from_token_texts(
            kind,
            grammar,
            &token_texts,
            Some(eos_token_id),
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
            4096,
        )?),
        token_texts.clone(),
        vec![eos_token_id],
    );
    let mut generated_text = String::new();
    let mut generated_tokens = Vec::new();

    for (step, &desired) in script.iter().enumerate() {
        let context = ProcessorContext {
            generated_tokens: &generated_tokens,
            generated_text: &generated_text,
            step,
            ..Default::default()
        };
        let mut logits = vec![0.0; token_texts.len()];
        logits[0] = 100.0;
        logits[desired as usize] = 101.0;
        processor.process_for_test(&mut logits, &context).unwrap();
        assert!(
            logits[desired as usize].is_finite(),
            "desired token {desired} was masked at {generated_text:?}"
        );
        assert_eq!(logits[0], f32::NEG_INFINITY);
        let selected = sample_greedy(&logits);
        assert_eq!(selected, desired);
        if selected == eos_token_id {
            break;
        }
        generated_tokens.push(selected);
        generated_text.push_str(token_texts[selected as usize].as_deref().unwrap());
    }

    Ok(generated_text)
}

struct ForceTokenProcessor {
    token_id: TokenId,
}

impl LogitProcessor for ForceTokenProcessor {
    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        for (idx, logit) in logits.iter_mut().enumerate() {
            *logit = if idx as TokenId == self.token_id {
                0.0
            } else {
                f32::NEG_INFINITY
            };
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "force_token"
    }
}

struct EvenTokenConstraint;

impl Constraint for EvenTokenConstraint {
    fn allowed_next_tokens(
        &self,
        _context: &ProcessorContext,
        candidates: TokenCandidateSource<'_>,
        allowed: &mut [bool],
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        candidates.validate_mask(allowed)?;
        prepared.begin(_context)?;
        for (target, candidate) in allowed.iter_mut().zip(candidates.iter()) {
            *target = candidate.token_id % 2 == 0;
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "even_token_constraint"
    }
}

mod grammar_limits;
mod infill;
mod masking;
mod probability;
mod repetition;
mod schema;
