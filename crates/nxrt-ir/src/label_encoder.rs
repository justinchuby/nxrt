//! Shared schema facts for the implicit LabelEncoder-1 table.

use crate::{Attribute, DataType, Node};

/// Explicit key and value lists with the same indices as the implicit table.
pub struct LegacyTable {
    pub keys: (&'static str, Attribute),
    pub values: (&'static str, Attribute),
    pub key_dtype: DataType,
    pub value_dtype: DataType,
}

impl LegacyTable {
    pub fn parse(node: &Node) -> Result<Self, String> {
        let Some(Attribute::Strings(classes)) = node.attr("classes_strings") else {
            return Err("LabelEncoder-1 requires a literal classes_strings list; bind the attribute or keep ML opset 1".into());
        };
        match (node.attr("default_int64"), node.attr("default_string")) {
            (Some(Attribute::Int(_)), None) => {
                let mut seen = std::collections::HashSet::new();
                let mut keys = Vec::new();
                let mut values = Vec::new();
                for (index, label) in classes.iter().enumerate() {
                    if seen.insert(label) {
                        keys.push(label.clone());
                        values.push(i64::try_from(index).map_err(|_| "LabelEncoder class index exceeds INT64")?);
                    }
                }
                Ok(Self {
                    keys: ("keys_strings", Attribute::Strings(keys)),
                    values: ("values_int64s", Attribute::Ints(values)),
                    key_dtype: DataType::String,
                    value_dtype: DataType::Int64,
                })
            }
            (None, Some(Attribute::String(_))) => {
                let count = i64::try_from(classes.len()).map_err(|_| "LabelEncoder class count exceeds INT64")?;
                Ok(Self {
                    keys: ("keys_int64s", Attribute::Ints((0..count).collect())),
                    values: ("values_strings", Attribute::Strings(classes.clone())),
                    key_dtype: DataType::Int64,
                    value_dtype: DataType::String,
                })
            }
            _ => Err("LabelEncoder-1 requires exactly one literal default_int64 or default_string to select the mapping direction; supply the matching default or keep ML opset 1".into()),
        }
    }

    pub fn install(self, attributes: &mut std::collections::HashMap<String, Attribute>) {
        attributes.remove("classes_strings");
        attributes.insert(self.keys.0.into(), self.keys.1);
        attributes.insert(self.values.0.into(), self.values.1);
    }
}
