use super::*;
use crate::MetadataError;
use serde_yaml::Value;

/// Both JSON and YAML enter through a parser that rejects duplicate keys. Reject
/// non-string keys before conversion can silently stringify them.
pub fn parse(source: &str, limits: Limits) -> Result<CheckedDocument, MetadataError> {
    decode(read_tree(source, limits)?, limits)
}

/// Inspect the revision without attempting to interpret unrelated declarations.
/// A recognized program must pass the full syntax and structural checks.
pub fn discover(source: &str, limits: Limits) -> Result<Option<CheckedDocument>, MetadataError> {
    let tree = read_tree(source, limits)?;
    if tree.get("schema_version").and_then(Value::as_str) != Some("v3") {
        return Ok(None);
    }
    decode(tree, limits).map(Some)
}

fn read_tree(source: &str, limits: Limits) -> Result<Value, MetadataError> {
    if source.len() > limits.source_bytes {
        return Err(MetadataError::Parse(format!(
            "metadata is {} bytes, limit is {}. Split the package or increase the source budget",
            source.len(),
            limits.source_bytes
        )));
    }
    let tree: Value = serde_yaml::from_str(source)
        .map_err(|e| MetadataError::Parse(format!("repair inference metadata syntax: {e}")))?;
    Ok(tree)
}

fn decode(tree: Value, limits: Limits) -> Result<CheckedDocument, MetadataError> {
    check_tree(&tree, 0)?;
    let json = serde_json::to_value(tree)
        .map_err(|e| MetadataError::Parse(format!("use JSON-compatible scalar values: {e}")))?;
    let doc: Document = serde_path_to_error::deserialize(json).map_err(|e| {
        MetadataError::Parse(format!(
            "invalid v3 declaration at {e}. Check the field against specs/INFERENCE_METADATA.md"
        ))
    })?;
    doc.check(limits)
}

fn check_tree(tree: &Value, depth: usize) -> Result<(), MetadataError> {
    if depth > 96 {
        return Err(MetadataError::Parse(
            "metadata nesting exceeds 96, split the definition into smaller functions".into(),
        ));
    }
    match tree {
        Value::Mapping(fields) => {
            for (key, child) in fields {
                if key.as_str().is_none_or(str::is_empty) {
                    return Err(MetadataError::Parse(format!(
                        "invalid key {key:?}, use nonempty quoted string names"
                    )));
                }
                check_tree(child, depth + 1)?;
            }
        }
        Value::Sequence(nodes) => {
            for child in nodes {
                check_tree(child, depth + 1)?;
            }
        }
        Value::Tagged(_) | Value::Null => {
            return Err(MetadataError::Parse(
                "unexpected tag or null, omit absent fields and use explicit scalar values".into(),
            ));
        }
        Value::Number(n) if n.as_f64().is_none_or(|v| !v.is_finite()) => {
            return Err(MetadataError::Parse(format!(
                "use a finite number instead of {n}"
            )));
        }
        _ => {}
    }
    Ok(())
}
