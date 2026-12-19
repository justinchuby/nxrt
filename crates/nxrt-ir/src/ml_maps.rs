//! Shared schema facts for ONNX-ML map operators.

use crate::{Attribute, DataType, Node};

pub const DOMAIN: &str = "ai.onnx.ml";
pub const ZIP_MAP: &str = "ZipMap";
pub const DICT_VECTORIZER: &str = "DictVectorizer";
pub const CAST_MAP: &str = "CastMap";

/// ML operators with map-valued inputs or outputs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MapOperator {
    ZipMap,
    DictVectorizer,
    CastMap,
}

impl MapOperator {
    pub fn from_tag(op_type: &str, domain: &str) -> Option<Self> {
        if domain != DOMAIN {
            return None;
        }
        match op_type {
            ZIP_MAP => Some(Self::ZipMap),
            DICT_VECTORIZER => Some(Self::DictVectorizer),
            CAST_MAP => Some(Self::CastMap),
            _ => None,
        }
    }
}

pub fn dict_vectorizer_types(key: DataType, value: DataType) -> bool {
    matches!(
        (key, value),
        (
            DataType::Int64,
            DataType::Float32 | DataType::Float64 | DataType::String
        ) | (
            DataType::String,
            DataType::Float32 | DataType::Float64 | DataType::Int64
        )
    )
}

pub fn cast_map_types(key: DataType, value: DataType) -> bool {
    key == DataType::Int64 && matches!(value, DataType::Float32 | DataType::String)
}

#[derive(Clone, Copy)]
pub enum MapCastTarget {
    Float32,
    Int64,
    String,
}

impl MapCastTarget {
    pub fn dtype(self) -> DataType {
        match self {
            Self::Float32 => DataType::Float32,
            Self::Int64 => DataType::Int64,
            Self::String => DataType::String,
        }
    }
}

#[derive(Clone, Copy)]
pub struct CastMap {
    pub target: MapCastTarget,
    /// The output width in sparse mode; `None` means dense in sorted key order.
    pub sparse_width: Option<usize>,
}

impl CastMap {
    pub fn parse(node: &Node) -> Result<Self, String> {
        check_node(node, CAST_MAP)?;
        let mut target = MapCastTarget::Float32;
        let mut sparse = false;
        let mut max_map = 1;
        for (name, attr) in &node.attributes {
            match (name.as_str(), attr) {
                ("cast_to", Attribute::String(value)) => {
                    target = match value.as_slice() {
                        b"TO_FLOAT" => MapCastTarget::Float32,
                        b"TO_INT64" => MapCastTarget::Int64,
                        b"TO_STRING" => MapCastTarget::String,
                        _ => return Err("cast_to must be TO_FLOAT, TO_INT64, or TO_STRING".into()),
                    };
                }
                ("map_form", Attribute::String(value)) => {
                    sparse = match value.as_slice() {
                        b"DENSE" => false,
                        b"SPARSE" => true,
                        _ => return Err("map_form must be DENSE or SPARSE".into()),
                    };
                }
                ("max_map", Attribute::Int(value)) => max_map = *value,
                _ => {
                    return Err(format!(
                        "invalid CastMap attribute '{name}'; use cast_to, map_form, or max_map with its declared type"
                    ));
                }
            }
        }
        let sparse_width =
            sparse
                .then(|| {
                    usize::try_from(max_map).map_err(|_| {
                format!("SPARSE max_map={max_map} must be a nonnegative representable output width")
            })
                })
                .transpose()?;
        Ok(Self {
            target,
            sparse_width,
        })
    }
}

fn check_node(node: &Node, op: &str) -> Result<(), String> {
    if node.domain() != DOMAIN
        || node.op_type != op
        || !node.overload.is_empty()
        || !matches!(node.inputs(), [Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return Err(format!("bind one input and one output to standard {op}"));
    }
    Ok(())
}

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
        check_node(node, op)?;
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
