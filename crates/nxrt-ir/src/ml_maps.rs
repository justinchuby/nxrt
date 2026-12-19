//! Shared schema facts for ONNX-ML map operators.

use crate::{Attribute, DataType, Node};

pub const DOMAIN: &str = "ai.onnx.ml";
pub const ZIP_MAP: &str = "ZipMap";
pub const DICT_VECTORIZER: &str = "DictVectorizer";

pub enum Labels<'a> {
    Ints(&'a [i64]),
    Strings(&'a [Vec<u8>]),
}

impl<'a> Labels<'a> {
    pub fn zip_map(node: &'a Node) -> Result<Self, String> {
        let labels = Self::parse(node, ZIP_MAP, "classlabels_int64s", "classlabels_strings")?;
        if labels.count() == 0 {
            return Err(
                "ZipMap class labels must be nonempty; provide one label per score column".into(),
            );
        }
        Ok(labels)
    }

    pub fn dict_vectorizer(node: &'a Node) -> Result<Self, String> {
        Self::parse(
            node,
            DICT_VECTORIZER,
            "int64_vocabulary",
            "string_vocabulary",
        )
    }

    fn parse(node: &'a Node, op: &str, ints: &str, strings: &str) -> Result<Self, String> {
        if node.domain() != DOMAIN
            || node.op_type != op
            || !node.overload.is_empty()
            || !matches!(node.inputs(), [Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(format!("bind one input and one output to standard {op}"));
        }
        let mut labels = None;
        for (name, value) in &node.attributes {
            let next = match (name.as_str(), value) {
                (name, Attribute::Ints(keys)) if name == ints => Self::Ints(keys),
                (name, Attribute::Strings(keys)) if name == strings => {
                    for (index, key) in keys.iter().enumerate() {
                        std::str::from_utf8(key).map_err(|error| {
                            format!(
                                "{strings}[{index}] is not UTF-8: {error}; provide UTF-8 map keys"
                            )
                        })?;
                    }
                    Self::Strings(keys)
                }
                _ => {
                    return Err(format!(
                        "invalid {op} attribute '{name}'; provide one {ints} or {strings} list"
                    ));
                }
            };
            if labels.replace(next).is_some() {
                return Err(format!("provide either {ints} or {strings}, not both"));
            }
        }
        labels.ok_or_else(|| format!("provide a {ints} or {strings} list"))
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
