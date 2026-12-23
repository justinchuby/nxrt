use super::*;
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};

#[derive(Debug)]
struct MetadataMapping;
impl ExternalMappingAdmission for MetadataMapping {
    fn reserve(
        &self,
        _path: &std::path::Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(Self))
    }
}

#[test]
#[ignore = "requires only the hash-verified original tokenizer metadata, template, and thinker JSON"]
fn original_omni_structural_audio_preserves_prepared_token_boundary() -> anyhow::Result<()> {
    let directory = std::path::PathBuf::from(
        std::env::var_os("OMNI_TYPED_AUDIO_ROOT")
            .context("set OMNI_TYPED_AUDIO_ROOT to the prepared original metadata fixture")?,
    );
    let source = nxrt_loader::OpenedWeightSource::open_confined(
        &directory,
        std::path::Path::new("tokenizer.gguf"),
        "original Omni metadata-only tokenizer",
    )?
    .admit_and_map(Arc::new(MetadataMapping), || Ok(()))?;
    let nxrt_model_io::PreparedGgufTokenizer {
        tokenizer,
        facts,
        primary_eos_token_id,
    } = nxrt_model_io::TokenizerAsset {
        path: source.source().path().to_path_buf(),
        format: nxrt_metadata::TokenizerArtifactFormat::GgufVocabulary,
    }
    .load_from_gguf_source(&source)?;
    let thinker = onnx_gguf_importer::CompanionModelConfig::parse(
        &std::fs::read(directory.join("config.json"))?,
        "original Omni thinker",
        1 << 20,
    )?;
    let roles = Qwen2aWindowRecipe::audio_token_ids(&thinker)?;
    assert_eq!(roles, [151647, 151646, 151648]);
    let added = tokenizer.inner().get_added_tokens_decoder();
    assert!(
        roles
            .iter()
            .all(|role| added.get(role).is_some_and(|t| t.special))
    );
    let template = ChatTemplate::from_source_with_special_tokens(
        std::fs::read_to_string(directory.join("chat_template.jinja"))?,
        facts
            .bos_token_id
            .and_then(|id| tokenizer.inner().id_to_token(id)),
        primary_eos_token_id.and_then(|id| tokenizer.inner().id_to_token(id)),
    );
    let message = |before: &str, slot| {
        ChatMessage::user("").with_content_parts(vec![
            TemplateContentPart::Text {
                text: before.into(),
            },
            slot,
            TemplateContentPart::Text {
                text: "After.".into(),
            },
        ])
    };
    let limits = TemplateLimits {
        max_output_bytes: NonZeroUsize::new(4096).unwrap(),
        max_operations: std::num::NonZeroU64::new(100_000).unwrap(),
    };
    let joined = message("Before.", TemplateContentPart::Audio {});
    let empty = message(
        "Before.",
        TemplateContentPart::Text {
            text: String::new(),
        },
    );
    assert_eq!(
        template
            .render(std::slice::from_ref(&joined), None, true)?
            .replacen("<|audio_bos|><|AUDIO|><|audio_eos|>", "", 1),
        template.render(&[empty], None, true)?,
    );
    let error =
        prepare_chat_prompt(roles, &template, &tokenizer, &facts, &[joined], limits).unwrap_err();
    assert!(
        error.to_string().contains("changed tokens outside"),
        "{error:#}"
    );

    let audio = message("Before.\n", TemplateContentPart::Audio {});
    let (tokens, insertion, rendered) = prepare_chat_prompt(
        roles,
        &template,
        &tokenizer,
        &facts,
        std::slice::from_ref(&audio),
        limits,
    )?;
    assert_eq!(&tokens[insertion - 1..=insertion], &[roles[0], roles[2]]);
    assert!(!tokens.contains(&roles[1]));
    eprintln!(
        "original Omni structural audio: roles={roles:?}, lexical_ids={}, insertion={insertion}",
        tokens.len()
    );
    assert!(rendered.contains("Before.\n<|audio_bos|><|AUDIO|><|audio_eos|>After."));
    let mut reconstructed = tokens;
    reconstructed.insert(insertion, roles[1]);
    assert_eq!(
        reconstructed,
        tokenizer.encode_with_options(
            &rendered,
            TokenizationOptions {
                add_special: false,
                parse_special: true
            }
        )?
    );
    assert!(
        template
            .render(
                &[message("Before.", TemplateContentPart::Image)],
                None,
                true
            )?
            .contains("Before.<|vision_bos|><|IMAGE|><|vision_eos|>After.")
    );
    Ok(())
}
