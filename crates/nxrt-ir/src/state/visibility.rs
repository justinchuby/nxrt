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
    /// Upper bound relative to the aligned query. The caller must
    /// separately prove where that query lies in the observed history.
    pub(super) fn excludes_future(self) -> bool {
        self.causal || self.right == Some(0)
    }
}

/// Per-read numerical semantics never change which K/V version is retained.
/// Positive scales and caps are explicit. None selects the standard defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KvAttentionOptions {
    pub visibility: KvVisibility,
    pub scale: Option<f32>,
    pub softcap: Option<f32>,
}

/// ONNX Attention qk_matmul_output_mode. A score tensor is only produced
/// on explicit request and costs B * Hq * U * L FP32 elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i64)]
pub enum KvScoreMode {
    /// Scaled QK product, before softcap.
    Raw = 0,
    /// After optional softcap, before mask and bias.
    Capped = 1,
    /// After mask and bias, before softmax.
    Masked = 2,
    /// Softmax probabilities.
    Probabilities = 3,
}

impl KvScoreMode {
    /// The softmax denominator describes the masked scores only. Its log
    /// reduction can replace the whole score matrix exactly when the key axis
    /// is the sole reduction and nobody observes the unreduced scores.
    /// Returns the reduced value and its immutable axis operand.
    pub fn log_normalizer(self, g: &Graph, scores: ValueId) -> Option<(ValueId, ValueId)> {
        if self != Self::Masked || g.try_value(scores)?.is_graph_output() {
            return None;
        }
        let [(id, 0)] = g.uses(scores)[..] else {
            return None;
        };
        let n = g.node(id);
        let [Some(output)] = n.outputs() else {
            return None;
        };
        let axis = n.inputs().get(1).copied().flatten()?;
        (projection::reduced_scores(g, *output)? == scores).then_some((*output, axis))
    }
}

fn positive(name: &str, n: f32) -> Result<f32, String> {
    if n.is_finite() && n > 0. {
        Ok(n)
    } else {
        Err(error(format!(
            "KVAttention {name}={n} must be finite and positive, omit it for the default"
        )))
    }
}

impl KvAttentionOptions {
    pub(super) fn parse(node: &Node) -> Result<(Self, KvScoreMode), String> {
        let mut mode = KvScoreMode::Raw;
        let mut opts = Self::default();
        let rule = &mut opts.visibility;
        for (name, value) in &node.attributes {
            let invalid = || {
                error(format!(
                    "KVAttention {name}={value:?} is invalid. Use is_causal (0 or 1), left_window_size or right_window_size (-1 or a nonnegative distance), positive FLOAT scale or nonnegative FLOAT softcap"
                ))
            };
            match name.as_str() {
                // Both native and recognized tensor rows are FP32. An
                // explicit FLOAT cast is identical to their default.
                "softmax_precision" => crate::storage_attention::validate_f32_softmax(node)?,
                "qk_matmul_output_mode" => {
                    mode = match value.as_int() {
                        Some(0) => KvScoreMode::Raw,
                        Some(1) => KvScoreMode::Capped,
                        Some(2) => KvScoreMode::Masked,
                        Some(3) => KvScoreMode::Probabilities,
                        _ => {
                            return Err(error(
                                "KVAttention qk_matmul_output_mode must be an INT in 0..=3",
                            ));
                        }
                    };
                }
                "scale" => {
                    opts.scale = Some(positive(name, value.as_float().ok_or_else(invalid)?)?)
                }
                "softcap" => {
                    let cap = value.as_float().ok_or_else(invalid)?;
                    if cap != 0. {
                        opts.softcap = Some(positive(name, cap)?);
                    }
                }
                "is_causal" => {
                    rule.causal = match value.as_int() {
                        Some(n @ (0 | 1)) => n == 1,
                        _ => return Err(invalid()),
                    }
                }
                "left_window_size" | "right_window_size" => {
                    let n = value.as_int().filter(|&n| n >= -1).ok_or_else(invalid)?;
                    let bound = if name == "left_window_size" {
                        &mut rule.left
                    } else {
                        &mut rule.right
                    };
                    *bound = (n >= 0).then_some(n);
                }
                _ => return Err(invalid()),
            }
        }
        Ok((opts, mode))
    }

    /// Emit the same options on a fresh native read or its ONNX projection.
    pub fn attributes(self) -> Result<HashMap<String, Attribute>, String> {
        let mut attributes = HashMap::new();
        for (name, n) in [("scale", self.scale), ("softcap", self.softcap)] {
            if let Some(n) = n {
                attributes.insert(name.into(), Attribute::Float(positive(name, n)?));
            }
        }
        if self.visibility.causal {
            attributes.insert("is_causal".into(), Attribute::Int(1));
        }
        for (name, bound) in [
            ("left_window_size", self.visibility.left),
            ("right_window_size", self.visibility.right),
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
