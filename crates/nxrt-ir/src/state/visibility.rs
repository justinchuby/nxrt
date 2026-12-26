//! Per-reader rules on the logical sequence, independent of the page layout.
use super::*;

/// Align the last query with the last key of the observed version. Bounds
/// are inclusive distances, intersected with causality and any explicit mask.
/// Default is unrestricted, including for reads of a newly appended block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvVisibility {
    pub causal: bool,
    pub left: Option<i64>,
    pub right: Option<i64>,
}

impl KvVisibility {
    pub(super) fn parse(node: &Node) -> Result<Self, String> {
        let mut rule = Self::default();
        for (name, value) in &node.attributes {
            let invalid = || {
                error(format!(
                    "KVAttention {name}={value:?} is invalid. Use is_causal (0 or 1) and left_window_size or right_window_size (-1 or a nonnegative distance)"
                ))
            };
            let n = value.as_int().ok_or_else(invalid)?;
            match name.as_str() {
                "is_causal" if matches!(n, 0 | 1) => rule.causal = n == 1,
                "left_window_size" if n >= -1 => rule.left = (n >= 0).then_some(n),
                "right_window_size" if n >= -1 => rule.right = (n >= 0).then_some(n),
                _ => return Err(invalid()),
            }
        }
        Ok(rule)
    }

    /// Emit the same rule on a fresh native read or its ONNX projection.
    pub fn attributes(self) -> Result<HashMap<String, Attribute>, String> {
        let mut attributes = HashMap::new();
        if self.causal {
            attributes.insert("is_causal".into(), Attribute::Int(1));
        }
        for (name, bound) in [
            ("left_window_size", self.left),
            ("right_window_size", self.right),
        ] {
            if let Some(n) = bound {
                if n < 0 {
                    return Err(error(format!(
                        "KVAttention {name}={n} requires a nonnegative distance or None for unbounded"
                    )));
                }
                attributes.insert(name.into(), Attribute::Int(n));
            }
        }
        Ok(attributes)
    }
}
