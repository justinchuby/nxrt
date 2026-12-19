//! Shared schema facts for the ONNX-ML ZipMap operator.

use crate::{Attribute, DataType, Node};

pub const DOMAIN: &str = "ai.onnx.ml";
pub const OP: &str = "ZipMap";

pub enum Labels<'a> {
    Ints(&'a [i64]),
    Strings(&'a [Vec<u8>]),
}

impl<'a> Labels<'a> {
    pub fn parse(node: &'a Node) -> Result<Self, String> {
        if node.domain() != DOMAIN
            || node.op_type != OP
            || !node.overload.is_empty()
            || !matches!(node.inputs(), [Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(
                "bind one Float32 input and one map-sequence output to standard ZipMap".into(),
            );
        }
        let mut labels = None;
        for (name, value) in &node.attributes {
            let next = match (name.as_str(), value) {
                ("classlabels_int64s", Attribute::Ints(keys)) if !keys.is_empty() => {
                    Self::Ints(keys)
                }
                ("classlabels_strings", Attribute::Strings(keys)) if !keys.is_empty() => {
                    for (index, key) in keys.iter().enumerate() {
                        std::str::from_utf8(key).map_err(|error| {
                            format!("classlabels_strings[{index}] is not UTF-8: {error}; provide UTF-8 map keys")
                        })?;
                    }
                    Self::Strings(keys)
                }
                _ => {
                    return Err(format!(
                        "invalid ZipMap attribute '{name}'; provide one nonempty classlabels_int64s or classlabels_strings list"
                    ));
                }
            };
            if labels.replace(next).is_some() {
                return Err(
                    "provide either classlabels_int64s or classlabels_strings, not both".into(),
                );
            }
        }
        labels.ok_or_else(|| {
            "provide a nonempty classlabels_int64s or classlabels_strings list".into()
        })
    }

    pub fn key_dtype(&self) -> DataType {
        match self {
            Self::Ints(_) => DataType::Int64,
            Self::Strings(_) => DataType::String,
        }
    }

    pub fn count(&self) -> usize {
        match self {
            Self::Ints(keys) => keys.len(),
            Self::Strings(keys) => keys.len(),
        }
    }
}
