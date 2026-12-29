//! A pasted file URL identifies a selection. Never send a request to the input URL.
use crate::{metadata_url, valid_file};
use anyhow::{Context, Result, ensure};
use percent_encoding::percent_decode_str;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct FileLink {
    pub repository: String,
    pub revision: String,
    pub filename: String,
}

fn decode(component: &str) -> Result<String> {
    let bytes = component.as_bytes();
    for (i, byte) in bytes.iter().enumerate() {
        if *byte == b'%' {
            ensure!(
                bytes
                    .get(i + 1..i + 3)
                    .is_some_and(|hex| hex.iter().all(u8::is_ascii_hexdigit)),
                "invalid percent escape in Hub file link"
            );
        }
    }
    Ok(percent_decode_str(component)
        .decode_utf8()
        .context("expected UTF-8 in Hub file link")?
        .into_owned())
}

impl FileLink {
    /// Accept canonical public file pages and download links. Never echo the
    /// supplied URL in diagnostics, as pasted URLs may contain credentials.
    pub fn parse(input: &str) -> Result<Self> {
        let hint = "Paste https://huggingface.co/owner/model/blob/revision/file or a resolve link without credentials";
        ensure!(
            input.len() <= 16384 && !input.chars().any(char::is_control),
            "{hint}"
        );
        let path = input
            .trim()
            .strip_prefix("https://huggingface.co/")
            .context(hint)?;
        let path = path.strip_suffix("?download=true").unwrap_or(path);
        ensure!(!path.contains(['?', '#', '\\']), "{hint}");
        let mut fields = path.splitn(5, '/');
        let owner = fields.next().context(hint)?;
        let model = fields.next().context(hint)?;
        ensure!(matches!(fields.next(), Some("blob" | "resolve")), "{hint}");
        let repository = format!("{owner}/{model}");
        let revision = decode(fields.next().context(hint)?)?;
        let filename = decode(fields.next().context(hint)?)?;
        ensure!(
            metadata_url(&repository, &revision).is_ok() && valid_file(&filename),
            "{hint}"
        );
        Ok(Self {
            repository,
            revision,
            filename,
        })
    }

    pub fn to_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_once_and_never_forwards_query() {
        for route in ["blob", "resolve"] {
            let link = FileLink::parse(&format!(
                " https://huggingface.co/org/model/{route}/refs%2Fpr%2F4/a/b%20%23%3F+%2520.onnx?download=true "
            )).unwrap();
            assert_eq!(link.repository, "org/model");
            assert_eq!(link.revision, "refs/pr/4");
            assert_eq!(link.filename, "a/b #?+%20.onnx");
        }
    }

    #[test]
    fn rejects_ambiguous_or_private_urls_without_echoing_them() {
        for url in [
            "http://huggingface.co/a/b/blob/main/file",
            "https://huggingface.co.evil/a/b/blob/main/file",
            "https://secret@huggingface.co/a/b/blob/main/file",
            "https://huggingface.co/a/b/tree/main/file",
            "https://huggingface.co/a/b/blob/main/file?token=secret",
            "https://huggingface.co/a/b/blob/main/file#secret",
            "https://huggingface.co/a/b/blob/main/%2e%2e%2ffile",
            "https://huggingface.co/a/b/blob/main/%ff",
            "https://huggingface.co/a/b/blob/main/%A",
            "https://huggingface.co/a/b/blob/main/secret%00",
            "https://huggingface.co/a/b/blob//file",
            "https://huggingface.co/a/b/blob/main/",
        ] {
            assert!(
                !FileLink::parse(url)
                    .unwrap_err()
                    .to_string()
                    .contains("secret")
            );
        }
    }
}
