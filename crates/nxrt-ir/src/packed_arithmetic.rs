//! Activation arithmetic is independent of compressed weight storage.
use crate::Node;

pub const ATTRIBUTE: &str = "activation_arithmetic";

/// Arithmetic requested by a native packed projection, not a provider hint.
/// A provider must decline a mode it cannot implement instead of ignoring it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ActivationArithmetic {
    #[default]
    Float32,
    /// Per-32 activation amax/127, reciprocal multiplication and nearest integer
    /// (ties away from zero),
    /// f16 stored scale, and scaled i32 block dots. This can change outputs.
    Q8_0,
    /// ggml Q8_K activations: per-256 signed maximum-magnitude scale
    /// `d = max/-127` stored as f32, nearest integer with ties to even, codes
    /// clamped to at most 127, and per-16 code sums. Weight blocks combine
    /// exact i32 super-block dots with f32 scales. This can change outputs.
    Q8K,
}
impl ActivationArithmetic {
    pub fn from_node(node: &Node) -> Result<Self, String> {
        let arithmetic = match node.attr(ATTRIBUTE) {
            None => Self::Float32,
            Some(value) => match value.as_str() {
                Some("float32") => Self::Float32,
                Some("q8_0") => Self::Q8_0,
                Some("q8_k") => Self::Q8K,
                _ => {
                    return Err(format!(
                        "{}: {ATTRIBUTE} must be the UTF-8 string 'float32', 'q8_0' or 'q8_k', got {value:?}; select supported arithmetic independently of weight format",
                        node.op_type
                    ));
                }
            },
        };
        let required = arithmetic.layout_version();
        match node.attr("block_layout_version") {
            None if arithmetic == Self::Float32 => {}
            Some(crate::Attribute::Int(version)) if *version == required => {}
            value => {
                return Err(format!(
                    "{}: block_layout_version must be integer {required} for activation_arithmetic='{}', got {value:?}; export that explicit ABI tag (q8_0 requires version 2 and q8_k version 3 so older runtimes refuse instead of ignoring the new arithmetic)",
                    node.op_type,
                    arithmetic.name()
                ));
            }
        }
        Ok(arithmetic)
    }

    /// Each active arithmetic has one ABI tag. The new mode must carry its tag
    /// explicitly, because version-1 factories may ignore unknown attributes.
    pub fn layout_version(self) -> i64 {
        match self {
            Self::Float32 => 1,
            Self::Q8_0 => 2,
            Self::Q8K => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Q8_0 => "q8_0",
            Self::Q8K => "q8_k",
        }
    }

    /// Parse an explicit arithmetic name such as a provider policy value.
    pub fn parse(name: &str) -> Option<Self> {
        [Self::Float32, Self::Q8_0, Self::Q8K]
            .into_iter()
            .find(|arithmetic| arithmetic.name() == name)
    }

    /// The validated arithmetic a node declares explicitly, or None when it
    /// carries neither arithmetic attribute (implicit float32 default).
    pub fn declared(node: &Node) -> Result<Option<Self>, String> {
        if !node.attributes.keys().any(|name| is_attribute(name)) {
            return Ok(None);
        }
        Self::from_node(node).map(Some)
    }
}

/// Whether `name` is one of the canonical arithmetic declaration attributes.
pub fn is_attribute(name: &str) -> bool {
    name == ATTRIBUTE || name == LAYOUT_ATTRIBUTE
}

pub const LAYOUT_ATTRIBUTE: &str = "block_layout_version";

/// Model metadata key that selects the activation arithmetic of the model's
/// packed projections. Absent keeps float32 arithmetic.
pub const MODEL_METADATA_KEY: &str = "pkg.nxrt.packed_activation_arithmetic";

/// An ordered preference of integer activation arithmetics for a model's
/// packed projections. Each projection takes the first entry its provider
/// implements for its weight format; formats none implement, and an empty
/// preference, keep float32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ArithmeticPreference([Option<ActivationArithmetic>; 2]);

impl ArithmeticPreference {
    /// Float32 activations for every projection.
    pub const FLOAT32: Self = Self([None, None]);
    /// Q8_K for K-quant weights, then Q8_0 for Q4_0/Q5_0/Q8_0 weights: the
    /// integer activation dots llama.cpp uses for the same formats.
    pub const Q8: Self = Self([
        Some(ActivationArithmetic::Q8K),
        Some(ActivationArithmetic::Q8_0),
    ]);

    /// Parse `float32`, one integer arithmetic, or an ordered comma-separated
    /// list of distinct integer arithmetics such as `q8_k,q8_0`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let remedy = "use 'float32', 'q8_k', 'q8_0', or an ordered comma-separated list of distinct integer arithmetics such as 'q8_k,q8_0'";
        if text == ActivationArithmetic::Float32.name() {
            return Ok(Self::FLOAT32);
        }
        let mut entries = [None; 2];
        for (index, item) in text.split(',').enumerate() {
            let arithmetic = ActivationArithmetic::parse(item)
                .filter(|arithmetic| *arithmetic != ActivationArithmetic::Float32)
                .ok_or_else(|| {
                    format!(
                        "packed activation arithmetic {text:?}: {item:?} is not an integer arithmetic (float32 is only valid alone); {remedy}"
                    )
                })?;
            if entries.contains(&Some(arithmetic)) {
                return Err(format!(
                    "packed activation arithmetic {text:?} lists '{}' more than once; {remedy}",
                    arithmetic.name()
                ));
            }
            // Two distinct integer arithmetics exist, so a third entry is
            // always a duplicate and was rejected above.
            entries[index] = Some(arithmetic);
        }
        Ok(Self(entries))
    }

    /// The preference a model declares under [`MODEL_METADATA_KEY`], or
    /// float32 when it declares none.
    pub fn from_model_metadata(
        props: &[crate::onnx::StringStringEntryProto],
    ) -> Result<Self, String> {
        match props.iter().find(|entry| entry.key == MODEL_METADATA_KEY) {
            None => Ok(Self::FLOAT32),
            Some(entry) => Self::parse(&entry.value)
                .map_err(|error| format!("model metadata {MODEL_METADATA_KEY}: {error}")),
        }
    }

    /// Record this preference in model metadata, replacing any earlier value.
    pub fn stamp_model_metadata(self, graph: &mut crate::Graph) {
        let mut props: Vec<_> = graph
            .model_metadata_props
            .iter()
            .filter(|entry| entry.key != MODEL_METADATA_KEY)
            .cloned()
            .collect();
        props.push(crate::onnx::StringStringEntryProto {
            key: MODEL_METADATA_KEY.into(),
            value: self.to_string(),
        });
        graph.model_metadata_props = props.into();
    }

    /// The preferred integer arithmetics, in order.
    pub fn arithmetics(self) -> impl Iterator<Item = ActivationArithmetic> {
        self.0.into_iter().flatten()
    }

    pub fn is_float32(self) -> bool {
        self == Self::FLOAT32
    }
}

impl std::fmt::Display for ArithmeticPreference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_float32() {
            return f.write_str(ActivationArithmetic::Float32.name());
        }
        let names: Vec<_> = self.arithmetics().map(ActivationArithmetic::name).collect();
        f.write_str(&names.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attribute, NodeId};
    #[test]
    fn preference_round_trips_through_model_metadata() {
        for (text, expected) in [
            ("float32", ArithmeticPreference::FLOAT32),
            ("q8_k,q8_0", ArithmeticPreference::Q8),
        ] {
            let parsed = ArithmeticPreference::parse(text).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string(), text);
        }
        assert_eq!(
            ArithmeticPreference::parse("q8_0")
                .unwrap()
                .arithmetics()
                .collect::<Vec<_>>(),
            [ActivationArithmetic::Q8_0]
        );
        for bad in ["", "q8_k,q8_k", "float32,q8_0", "Q8_K"] {
            assert!(ArithmeticPreference::parse(bad).is_err(), "{bad}");
        }
        let mut graph = crate::Graph::new();
        assert_eq!(
            ArithmeticPreference::from_model_metadata(&graph.model_metadata_props).unwrap(),
            ArithmeticPreference::FLOAT32
        );
        ArithmeticPreference::FLOAT32.stamp_model_metadata(&mut graph);
        ArithmeticPreference::Q8.stamp_model_metadata(&mut graph);
        assert_eq!(graph.model_metadata_props.len(), 1);
        assert_eq!(
            ArithmeticPreference::from_model_metadata(&graph.model_metadata_props).unwrap(),
            ArithmeticPreference::Q8
        );
    }
    #[test]
    fn default_and_explicit_modes_are_distinct_from_weight_format() {
        let mut node = Node::new(NodeId(0), "BlockQuantizedMatMul", vec![], vec![]);
        node.attributes
            .insert("format".into(), Attribute::String(b"q8_0".to_vec()));
        assert_eq!(
            ActivationArithmetic::from_node(&node).unwrap(),
            ActivationArithmetic::Float32
        );
        for (name, expected) in [
            ("float32", ActivationArithmetic::Float32),
            ("q8_0", ActivationArithmetic::Q8_0),
            ("q8_k", ActivationArithmetic::Q8K),
        ] {
            node.attributes.insert(
                ATTRIBUTE.into(),
                Attribute::String(name.as_bytes().to_vec()),
            );
            node.attributes.insert(
                "block_layout_version".into(),
                Attribute::Int(expected.layout_version()),
            );
            assert_eq!(ActivationArithmetic::from_node(&node).unwrap(), expected);
            assert_eq!(expected.name(), name);
        }
    }
    #[test]
    fn invalid_modes_include_operation_argument_and_remedy() {
        for value in [
            Attribute::Int(1),
            Attribute::String(vec![255]),
            Attribute::String(b"auto".to_vec()),
        ] {
            let mut node = Node::new(NodeId(0), "BlockQuantizedMoE", vec![], vec![]);
            node.attributes.insert(ATTRIBUTE.into(), value);
            let error = ActivationArithmetic::from_node(&node).unwrap_err();
            assert!(
                error.contains("BlockQuantizedMoE")
                    && error.contains(ATTRIBUTE)
                    && error.contains("float32")
                    && error.contains("q8_0")
                    && error.contains("q8_k"),
                "{error}"
            );
        }
    }
    #[test]
    fn q8_k_requires_its_own_abi_tag() {
        let mut node = Node::new(NodeId(0), "BlockQuantizedMatMul", vec![], vec![]);
        node.attributes
            .insert(ATTRIBUTE.into(), Attribute::String(b"q8_k".to_vec()));
        node.attributes
            .insert("block_layout_version".into(), Attribute::Int(2));
        assert!(
            ActivationArithmetic::from_node(&node)
                .unwrap_err()
                .contains("integer 3")
        );
        node.attributes
            .insert("block_layout_version".into(), Attribute::Int(3));
        assert_eq!(
            ActivationArithmetic::from_node(&node).unwrap(),
            ActivationArithmetic::Q8K
        );
        assert_eq!(
            ActivationArithmetic::parse("q8_k"),
            Some(ActivationArithmetic::Q8K)
        );
        assert_eq!(ActivationArithmetic::parse("Q8_K"), None);
    }
    #[test]
    fn quantized_arithmetic_requires_the_explicit_non_downgradable_abi_tag() {
        let mut node = Node::new(NodeId(0), "BlockQuantizedMatMul", vec![], vec![]);
        node.attributes
            .insert(ATTRIBUTE.into(), Attribute::String(b"q8_0".to_vec()));
        for value in [
            None,
            Some(Attribute::Int(1)),
            Some(Attribute::Int(3)),
            Some(Attribute::String(b"2".to_vec())),
        ] {
            node.attributes.remove("block_layout_version");
            if let Some(value) = value {
                node.attributes.insert("block_layout_version".into(), value);
            }
            let error = ActivationArithmetic::from_node(&node).unwrap_err();
            assert!(
                error.contains("block_layout_version")
                    && error.contains("integer 2")
                    && error.contains("q8_0"),
                "{error}"
            );
        }
        node.attributes
            .insert("block_layout_version".into(), Attribute::Int(2));
        assert_eq!(
            ActivationArithmetic::from_node(&node).unwrap(),
            ActivationArithmetic::Q8_0
        );
        node.attributes
            .insert(ATTRIBUTE.into(), Attribute::String(b"float32".to_vec()));
        assert!(
            ActivationArithmetic::from_node(&node)
                .unwrap_err()
                .contains("integer 1")
        );
    }
}
