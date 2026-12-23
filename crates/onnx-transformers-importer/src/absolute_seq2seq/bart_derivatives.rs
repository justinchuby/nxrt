//! BART-compatible inference layouts from the pinned Transformers classes.
use super::{FamilyRegistration, Profile, registration};

pub(crate) const PLBART: FamilyRegistration = registration("plbart");
pub(crate) const MVP: FamilyRegistration = registration("mvp");

pub(super) fn profile(model_type: &str, bart: Profile) -> Option<Profile> {
    Some(match model_type {
        // PLBART uses the same post-norm layout. Generation starts at a language ID.
        "plbart" => Profile {
            architecture: "PLBartForConditionalGeneration",
            scale_embedding: true,
            decoder_start: None,
            ..bart
        },
        // Without learned prompts MVP has the same BART post-norm blocks,
        // offset-two learned tables, and tied embedding/logit roles.
        "mvp" => Profile {
            architecture: "MvpForConditionalGeneration",
            ..bart
        },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::super::prepare;
    use serde_json::{Value, json};

    fn config(model: &str, class: &str) -> Value {
        json!({
            "model_type": model, "architectures": [class], "dtype": "float32",
            "vocab_size": 9, "d_model": 4, "max_position_embeddings": 8,
            "encoder_layers": 1, "decoder_layers": 1,
            "encoder_ffn_dim": 8, "decoder_ffn_dim": 8,
            "encoder_attention_heads": 2, "decoder_attention_heads": 2
        })
    }

    #[test]
    fn plbart_admits_translation_but_not_its_causal_wrapper_on_the_seq2seq_route() {
        let source = config("plbart", "PLBartForConditionalGeneration");
        assert!(prepare(&serde_json::to_vec(&source).unwrap(), None).is_ok());
        let causal = config("plbart", "PLBartForCausalLM");
        assert!(prepare(&serde_json::to_vec(&causal).unwrap(), None).is_err());
    }

    #[test]
    fn mvp_checkpoint_must_not_request_learned_prompts() {
        let mut source = config("mvp", "MvpForConditionalGeneration");
        source["use_prompt"] = json!(false);
        assert!(prepare(&serde_json::to_vec(&source).unwrap(), None).is_ok());
        source["use_prompt"] = json!(true);
        let outcome = prepare(&serde_json::to_vec(&source).unwrap(), None);
        assert!(outcome.err().unwrap().to_string().contains("use_prompt"));
    }
}
