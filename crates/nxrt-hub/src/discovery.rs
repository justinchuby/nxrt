//! Read-only discovery. A search result identifies a commit, never an installation.
use crate::{
    HubLimits, RepositoryInfo, admit_files, commit_pin, metadata_url, validate_commit,
    validate_repository,
};
use anyhow::{Context, Result, ensure};
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const SEARCH_BYTES: usize = 256 * 1024;
const RESULTS: usize = 12;

pub fn search_url(query: &str) -> Result<String> {
    let query = query.trim();
    ensure!(
        !query.is_empty()
            && query.len() <= 128
            && !query.chars().any(char::is_control)
            && !query.contains("://")
            && !query.contains('?'),
        "Enter a model name or owner up to 128 bytes. Use File link for URLs."
    );
    Ok(format!(
        "https://huggingface.co/api/models?search={}&limit={RESULTS}&expand=sha&expand=gated&expand=private",
        utf8_percent_encode(query, NON_ALPHANUMERIC)
    ))
}

#[derive(Deserialize)]
struct Hit {
    id: String,
    sha: Option<String>,
    private: bool,
    gated: serde_json::Value,
}

#[derive(Serialize)]
struct Model {
    repository: String,
    revision: String,
    restricted: bool,
}

/// Limit results to repositories with an immutable revision usable by the SDK.
pub fn search_results(data: &[u8]) -> Result<Vec<u8>> {
    ensure!(data.len() <= SEARCH_BYTES, "Hub search response too large");
    let hits: Vec<Hit> = serde_json::from_slice(data).context("invalid Hub search response")?;
    ensure!(hits.len() <= RESULTS, "too many Hub search results");
    let mut seen = BTreeSet::new();
    let mut models = Vec::new();
    for hit in hits {
        let Some(revision) = hit.sha else { continue };
        if validate_repository(&hit.id).is_err()
            || validate_commit(&revision, &hit.id).is_err()
            || !seen.insert(hit.id.to_ascii_lowercase())
        {
            continue;
        }
        models.push(Model {
            repository: hit.id,
            revision,
            restricted: hit.private || hit.gated != false,
        });
    }
    Ok(serde_json::to_vec(&models)?)
}

/// Browse all sized files, including large weights and files without LFS evidence.
/// The selected file alone is subject to the user's installation byte limit.
pub fn browse(
    repository: &str,
    revision: &str,
    listing: &[u8],
    max_files: usize,
) -> Result<Vec<u8>> {
    #[derive(Serialize)]
    struct Snapshot {
        revision: String,
        files: Vec<crate::DownloadFile>,
    }
    metadata_url(repository, revision)?;
    let info = RepositoryInfo::parse(listing, repository, commit_pin(revision))?;
    let selection = admit_files(
        repository,
        info,
        HubLimits {
            bytes: u64::MAX,
            files: max_files,
        },
    )?;
    Ok(serde_json::to_vec(&Snapshot {
        revision: selection.commit,
        files: selection.files,
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn query_cannot_override_limits_and_private_results_are_marked() -> Result<()> {
        assert!(
            search_url("x&limit=900")
                .unwrap()
                .contains("x%26limit%3D900&limit=12")
        );
        assert!(search_url("https://example.org/?token=x").is_err());
        let sha = "a".repeat(40);
        let mut hit = json!({"id":"org/a","sha":sha,"private":false,"gated":false});
        let mut hits = vec![hit.clone(), hit.clone()];
        hit["id"] = json!("org/b");
        hit["gated"] = json!("manual");
        hits.push(hit.clone());
        hit["id"] = json!("../bad");
        hits.push(hit.clone());
        let results: Value = serde_json::from_slice(&search_results(&serde_json::to_vec(&hits)?)?)?;
        assert_eq!(
            results,
            json!([
                {"repository":"org/a","revision":sha,"restricted":false},
                {"repository":"org/b","revision":sha,"restricted":true}
            ])
        );
        assert!(search_results(&serde_json::to_vec(&vec![hit; RESULTS + 1])?).is_err());
        assert!(search_results(&vec![0; SEARCH_BYTES + 1]).is_err());
        Ok(())
    }

    #[test]
    fn snapshot_binds_commit_and_preserves_unverified_files() -> Result<()> {
        let sha = "b".repeat(40);
        let file = json!({"rfilename":"f.onnx","size":3,"lfs":{"size":3,"sha256":"a".repeat(64)}});
        let mut body = json!({"id":"org/a","sha":sha,"siblings":[file,{"rfilename":"other","size":9000000000u64}]});
        let bytes = serde_json::to_vec(&body)?;
        let view: Value = serde_json::from_slice(&browse("org/a", &sha, &bytes, 2)?)?;
        assert_eq!(view["revision"], sha);
        assert_eq!(view["files"][0]["sha256"], "a".repeat(64));
        assert!(view["files"][1]["sha256"].is_null());
        assert!(browse("org/a", &"c".repeat(40), &bytes, 2).is_err());
        assert!(browse("org/a", &sha, &bytes, 1).is_err());
        body["siblings"][1] = file;
        assert!(browse("org/a", &sha, &serde_json::to_vec(&body)?, 2).is_err());
        Ok(())
    }
}
