//! Text-only chat for callers that delegate prompt formatting to a package.
use anyhow::{Context, Result, ensure};
use nxrt_model_io::{ChatMessage, ChatTemplate, TemplateLimits, TokenizationOptions};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}

pub(crate) fn history(json: &str) -> Result<Vec<ChatMessage>> {
    ensure!(json.len() <= 1024 * 1024, "chat history exceeds 1 MiB");
    let history: Vec<Message> = serde_json::from_str(json)
        .context("provide a JSON array of text messages with role and content")?;
    ensure!(
        (1..=4096).contains(&history.len()),
        "provide 1 to 4096 chat messages"
    );
    let messages = history
        .into_iter()
        .map(|message| {
            ensure!(
                matches!(message.role.as_str(), "system" | "user" | "assistant"),
                "text chat supports system, user and assistant roles"
            );
            Ok(ChatMessage::new(message.role.as_str(), message.content))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(messages)
}

pub(crate) fn limits() -> TemplateLimits {
    TemplateLimits {
        max_output_bytes: 1_048_576.try_into().unwrap(),
        max_operations: 1_000_000.try_into().unwrap(),
    }
}

fn render(template: &ChatTemplate, json: &str) -> Result<String> {
    let messages = history(json)?;
    template
        .render_with_limited_kwargs(&messages, None, true, None, &Default::default(), limits())
        .context("render package.prompt_template for text chat")
}

impl super::Engine {
    /// Format a complete JSON history of system, user and assistant text
    /// messages with the admitted workflow's own generation prompt.
    /// The template owns BOS/EOS. Pass the returned IDs to GenerateRequest
    /// directly to avoid applying tokenizer post-processing a second time.
    pub fn text_chat_prompt(&self, json: &str) -> Result<crate::GeneratePrompt> {
        let template = self.workflow.package_prompt_template()
            .context("text chat requires package.prompt_template, use raw generation for unformatted prompts")?;
        let text = render(template, json)?;
        let tokenizer = self
            .workflow
            .package_tokenizer()
            .context("chat requires the package tokenizer")?;
        let ids = tokenizer.encode_with_options(
            &text,
            TokenizationOptions {
                add_special: false,
                parse_special: true,
            },
        )?;
        ensure!(
            !ids.is_empty(),
            "package.prompt_template produced no prompt tokens"
        );
        Ok(crate::GeneratePrompt::TokenIds(ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_history_preserves_turns_and_rejects_lossy_inputs() {
        let template = ChatTemplate::from_source(
            "{% for m in messages %}{{ m.role }}={{ m.content }}|{% endfor %}{% if add_generation_prompt %}assistant={% endif %}",
        );
        let json = r#"[{"role":"system","content":"中文"},{"role":"assistant","content":"ok"},{"role":"user","content":"{{ x }}"}]"#;
        assert_eq!(
            render(&template, json).unwrap(),
            "system=中文|assistant=ok|user={{ x }}|assistant="
        );
        for bad in [
            "[]",
            r#"[{"role":"tool","content":"x"}]"#,
            r#"[{"role":"user","content":[]}]"#,
            r#"[{"role":"assistant","content":"","tool_calls":[]}]"#,
        ] {
            assert!(render(&template, bad).is_err());
        }
        assert!(render(&ChatTemplate::from_source("{% for i in range(50000) %}{{ messages[2].content }}{{ messages[2].content }}{{ messages[2].content }}{{ messages[2].content }}{% endfor %}"), json).is_err());
    }
}
