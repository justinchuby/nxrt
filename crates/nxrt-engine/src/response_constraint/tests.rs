use crate::logits::TokenCandidate;
macro_rules! assert_mask_eq {($left:expr,$right:expr $(,$($rest:tt)*)?)=>{assert_eq!(core::convert::AsRef::<[bool]>::as_ref(&$left),core::convert::AsRef::<[bool]>::as_ref(&$right) $(,$($rest)*)?)};}

use super::*;
use crate::config::{GenerateConstraint, GenerateOptions};
use crate::processors::build_processor_chain;
use crate::response_template::ResponseTemplate;
use crate::token_candidate::ConstraintMaskTestExt as _;
use serde_json::{Value, json};

fn tokenizer(byte_level: bool) -> Tokenizer {
    let mut value: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/tiny-llm/tokenizer.json"
    )))
    .unwrap();
    let vocab = value["model"]["vocab"].as_object_mut().unwrap();
    for (old, new, id) in [
        ("hello", if byte_level { "Ã" } else { "hello" }, 4),
        ("world", if byte_level { "©" } else { "world" }, 5),
        ("tok16", if byte_level { "ÿ" } else { "tok16" }, 16),
        ("tok22", "[/r]{\"n\":1}", 22),
        ("tok23", "[/r]{\"n\":2}", 23),
        ("tok24", "[/r]bad", 24),
        ("tok25", "thought", 25),
    ] {
        vocab.remove(old);
        vocab.insert(new.into(), json!(id));
    }
    if byte_level {
        value["model"] = json!({"type":"BPE","unk_token":"<unk>","byte_fallback":false,
                "vocab":value["model"]["vocab"],"merges":[]});
        value["decoder"] = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
    }
    value["added_tokens"] = json!([{"id":3,"content":"<eos>","single_word":false,"lstrip":false,
            "rstrip":false,"normalized":false,"special":true}]);
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    Tokenizer::from_file(path).unwrap()
}

fn history_constraint() -> ContentConstraint {
    ContentConstraint::text(
        &tokenizer(false),
        &crate::config::TextGrammar::Regex("hello world".into()),
        ProjectionKind::Plain,
        "",
        4096,
        ConstraintTokens::decoded(vec![3], &Default::default(), None, 16),
    )
    .unwrap()
}

fn project(
    options: &mut GenerateOptions,
    template: std::sync::Arc<ResponseTemplate>,
    prefix: &str,
    tokenizer: &Tokenizer,
) {
    options.response_projection = Some(
        crate::response_template::ResponseProjection::resolve(
            template,
            prefix.to_owned(),
            options.max_constraint_bytes,
            Some(tokenizer),
        )
        .unwrap(),
    );
}

fn options(tokenizer: &Tokenizer) -> GenerateOptions {
    GenerateOptions {
            max_constraint_bytes: 4096,
            eos_token_id: Some(3),
            greedy: true,
            response_projection: Some(crate::response_template::ResponseProjection::resolve(ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                    "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{"close":"<eos>"}
                }}))
                .unwrap(), "A[r]old".into(), 4096, Some(tokenizer)).unwrap()),
            constraint: Some(GenerateConstraint::JsonSchema { schema: (json!({"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false})).to_string(), prefix: String::new() }),
            ..Default::default()
        }
}

fn byte_tokenizer(fallback: bool, overrides: &[(u32, &str)]) -> Tokenizer {
    let mut value: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/tiny-llm/tokenizer.json"
    )))
    .unwrap();
    let vocab = value["model"]["vocab"].as_object_mut().unwrap();
    for (id, text) in overrides {
        let old = vocab
            .iter()
            .find(|(_, value)| value.as_u64() == Some(u64::from(*id)))
            .unwrap()
            .0
            .clone();
        vocab.remove(&old);
        assert!(
            vocab.insert((*text).into(), json!(id)).is_none(),
            "duplicate test token piece {text:?}"
        );
    }
    value["model"] = json!({"type":"BPE","unk_token":"<unk>","byte_fallback":fallback,
            "vocab":value["model"]["vocab"],"merges":[]});
    value["decoder"] = if fallback {
        json!({"type":"ByteFallback"})
    } else {
        json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})
    };
    value["added_tokens"] = json!([{"id":3,"content":"<eos>","single_word":false,"lstrip":false,
            "rstrip":false,"normalized":false,"special":true}]);
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    Tokenizer::from_file(path).unwrap()
}

fn mask(chain: &crate::ProcessorChain, ids: &[u32]) -> Vec<f32> {
    let mut logits = vec![0.0; 32];
    chain
        .process(
            &mut logits,
            &ProcessorContext {
                generated_tokens: ids,
                ..Default::default()
            },
        )
        .unwrap();
    logits
}

#[derive(Clone, Copy, Debug)]
enum VocabDistribution {
    DistinctWords,
    SharedWordPrefix,
    SingleScalar,
}

fn contextual_fifty_thousand_mask_case(
    options: crate::GenerateOptions,
    pattern: &str,
    mask_bytes: u64,
    plain_fuse: bool,
    trailing_stop: usize,
    distribution: VocabDistribution,
) {
    let base = byte_tokenizer(
        true,
        &[
            (4, "a"),
            (5, "b"),
            (6, if plain_fuse { "<0x61>" } else { "z" }),
        ],
    );
    let mut value: Value = serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
    let vocab = value["model"]["vocab"].as_object_mut().unwrap();
    let start = vocab.len();
    for id in start..start + 50000 {
        let piece = match distribution {
            VocabDistribution::DistinctWords => format!("noise_{id}"),
            VocabDistribution::SharedWordPrefix => format!("a_common_{id}"),
            VocabDistribution::SingleScalar => {
                char::from_u32(0x20000 + u32::try_from(id - start).unwrap())
                    .unwrap()
                    .to_string()
            }
        };
        assert!(vocab.insert(piece, json!(id)).is_none());
    }
    let mut stages = Vec::new();
    if !plain_fuse {
        stages.push(json!({"type":"ByteFallback"}));
    }
    stages.extend([
        json!({"type":"Fuse"}),
        json!({"type":"Replace","pattern":{"Regex":pattern},"content":"7"}),
    ]);
    if trailing_stop > 0 {
        stages.push(json!({"type":"Strip","content":" ","start":0,"stop":trailing_stop}));
    }
    value["decoder"] = json!({"type":"Sequence","decoders":stages});
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(&path).unwrap();
    let original =
        crate::tokenization::sparse_inventory_tests::sparse_decoder_reference(&path).unwrap();
    if trailing_stop > 0 {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || original.decode(&[], &tokenizers::DecodeOptions::default())
            ))
            .is_err(),
            "unmodified Strip has a real undefined empty EOS boundary"
        );
    }
    assert_eq!(
        options.max_new_tokens, 128,
        "exercise the actual default rather than a reduced search depth"
    );
    let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
    let prepared = crate::publication_decoder::PreparedPublicationDecoder::prepare(
        &tokenizer, &options, &scope, None,
    )
    .unwrap()
    .unwrap();
    assert!(prepared.contract().is_some());
    let constraint = ContentConstraint::json_schema(
        &tokenizer,
        &json!({"const":7}),
        ProjectionKind::Plain,
        "",
        options.max_constraint_bytes,
        ConstraintTokens::decoded(
            vec![3],
            &Default::default(),
            Some(prepared),
            options.max_new_tokens,
        ),
    )
    .unwrap();
    let candidates = [3, 4, 5, 6]
        .into_iter()
        .chain((start..start + 50000).map(|id| u32::try_from(id).unwrap()))
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    for prefix in [&[][..], &[4][..]] {
        for candidate in &candidates {
            let mut ids = prefix.to_vec();
            ids.push(candidate.token_id);
            let expected = if prefix.is_empty() {
                matches!(candidate.token_id, 4 | 5)
            } else {
                matches!(candidate.token_id, 3..=5)
            };
            if trailing_stop > 0 && prefix.is_empty() && candidate.is_eos {
                continue;
            }
            assert_eq!(
                original
                    .decode(&ids, &tokenizers::DecodeOptions::default())
                    .unwrap()
                    == "7",
                expected,
                "independent full decoder terminal oracle: distribution={distribution:?}, prefix={prefix:?}, candidate={}",
                candidate.token_id
            );
        }
    }
    let mask_scope = crate::ProcessorAllocationScope::standalone(mask_bytes);
    let mask_for = |context: &ProcessorContext| {
        let mut mask = mask_scope
            .allocate(candidates.len(), crate::ProcessorAllocationRole::Scratch)
            .unwrap();
        let mut prepared = constraint.prepare(context, &mask_scope).unwrap();
        constraint
            .allowed_next_tokens(
                context,
                TokenCandidateSource::from_slice(&candidates),
                mask.as_mut_slice(),
                &mut prepared,
            )
            .unwrap();
        assert_eq!(
            constraint.can_finish(context, &mask_scope).unwrap(),
            !context.generated_tokens.is_empty(),
            "terminal validity must use the real decoded unit and reject only its undefined empty ending"
        );
        mask
    };
    let mask = mask_for(&ProcessorContext::default());
    for (candidate, allowed) in candidates.iter().zip(mask.as_slice().iter().copied()) {
        assert_eq!(
            allowed,
            matches!(candidate.token_id, 4 | 5),
            "actual candidate {}",
            candidate.token_id
        );
    }
    let context = ProcessorContext {
        generated_tokens: &[4],
        ..Default::default()
    };
    let mask = mask_for(&context);
    for (candidate, allowed) in candidates.iter().zip(mask.as_slice().iter().copied()) {
        assert_eq!(
            allowed,
            matches!(candidate.token_id, 3..=5),
            "committed candidate {}",
            candidate.token_id
        );
    }
}

fn contextual_test_tokenizer(
    decoders: Value,
    long_piece: &str,
) -> (tempfile::TempDir, Tokenizer, tokenizers::Tokenizer) {
    let base = byte_tokenizer(true, &[(4, "a"), (5, "X"), (6, long_piece)]);
    let mut value: Value = serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
    value["decoder"] = json!({"type":"Sequence","decoders":decoders});
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(&path).unwrap();
    let original =
        crate::tokenization::sparse_inventory_tests::sparse_decoder_reference(&path).unwrap();
    (directory, tokenizer, original)
}

mod contextual;
mod history;
mod json;
mod replace;
mod strip;
