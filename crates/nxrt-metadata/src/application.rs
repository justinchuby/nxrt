//! Logical application inputs. Public names belong to the package. The
//! executable bindings supply the type, defaults and constraints for each use.
use crate::schema::{
    FieldSource, GridTransform, LiteralValue, RuntimeInputRole, SemanticInputRole, TensorDimension,
    WorkflowInputSource, WorkflowSpec,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ApplicationProgram {
    pub inputs: BTreeMap<String, Binding>,
    pub transform: Transform,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Transform {
    RegularGrid(GridTransform),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "usage", rename_all = "snake_case", deny_unknown_fields)]
pub enum Binding {
    Fields,
    FirstTimestamp,
    ExternalFeatures,
    Iterations {
        default: usize,
        minimum: usize,
        maximum: Option<usize>,
    },
    Replicas {
        default: usize,
        minimum: usize,
        maximum: Option<usize>,
    },
    Seed {
        default: u64,
    },
    RandomSamples,
    OutputSelection,
    FinalOnly {
        default: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Usage {
    Fields,
    FirstTimestamp,
    ExternalFeatures,
    Iterations,
    Replicas,
    Seed,
    RandomSamples,
    OutputSelection,
    FinalOnly,
}

impl Binding {
    pub fn usage(&self) -> Usage {
        match self {
            Self::Fields => Usage::Fields,
            Self::FirstTimestamp => Usage::FirstTimestamp,
            Self::ExternalFeatures => Usage::ExternalFeatures,
            Self::Iterations { .. } => Usage::Iterations,
            Self::Replicas { .. } => Usage::Replicas,
            Self::Seed { .. } => Usage::Seed,
            Self::RandomSamples => Usage::RandomSamples,
            Self::OutputSelection => Usage::OutputSelection,
            Self::FinalOnly { .. } => Usage::FinalOnly,
        }
    }
    pub fn count(&self, name: &str, value: Option<usize>) -> Result<usize, String> {
        let (Self::Iterations {
            default,
            minimum,
            maximum,
        }
        | Self::Replicas {
            default,
            minimum,
            maximum,
        }) = self
        else {
            return Err(format!("{name} is not a count"));
        };
        let n = value.unwrap_or(*default);
        if *minimum == 0 || n < *minimum || maximum.is_some_and(|max| n > max) {
            let range = maximum.map_or_else(
                || format!(">= {minimum}"),
                |max| format!("in {minimum}..={max}"),
            );
            return Err(format!(
                "input {name:?} requires a positive count {range}, got {n}"
            ));
        }
        Ok(n)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ApplicationIo {
    pub inputs: BTreeMap<String, Input>,
    pub outputs: BTreeMap<String, Port>,
    pub exactly_one: Vec<Vec<String>>,
    pub at_most_one: Vec<Vec<String>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Port {
    pub dtype: String,
    pub shape: Vec<TensorDimension>,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ScalarKind {
    Bool,
    Uint64,
    #[serde(rename = "string[]")]
    Names,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Input {
    Tensor {
        #[serde(flatten)]
        port: Port,
        /// The declared source. An exposed artifact is a request-local
        /// override, so its bytes stay with the package when omitted.
        source: WorkflowInputSource,
        required: bool,
        default: Option<LiteralValue>,
        role: SemanticInputRole,
        minimum: Option<i64>,
    },
    Fields {
        required: bool,
        fields: BTreeMap<String, Port>,
        #[serde(flatten)]
        binding: Binding,
    },
    Array {
        required: bool,
        #[serde(flatten)]
        port: Port,
        #[serde(flatten)]
        binding: Binding,
    },
    Scalar {
        required: bool,
        dtype: ScalarKind,
        #[serde(flatten)]
        binding: Binding,
    },
}

// Initial binding accepts both package keys and application names. Validate
// the shared namespace before either binding or updating a prepared request.
// Identity mappings need no storage.
pub(crate) fn input_aliases(w: &WorkflowSpec) -> Result<BTreeMap<String, String>, String> {
    let mut aliases = BTreeMap::new();
    for (key, input) in &w.inputs {
        let WorkflowInputSource::Application { name } = &input.source else {
            continue;
        };
        if name == key {
            continue;
        }
        if w.inputs.contains_key(name) {
            return Err(format!(
                "application input {name:?} for {key:?} shadows another workflow input, choose a distinct source.name"
            ));
        }
        if let Some(other) = aliases.insert(name.clone(), key.clone()) {
            return Err(format!(
                "duplicate application input {name:?} for {other:?} and {key:?}, choose distinct source names"
            ));
        }
    }
    Ok(aliases)
}

impl ApplicationIo {
    /// Ordinary workflows already have input contracts, including controls
    /// read inside Loop. Keep these declarations authoritative.
    pub fn workflow(w: &WorkflowSpec) -> Result<Self, String> {
        let port = |c: &crate::TensorContract| Port {
            dtype: c.dtype.clone(),
            shape: c.shape.clone(),
        };
        let mut inputs = BTreeMap::new();
        input_aliases(w)?;
        for (key, i) in &w.inputs {
            let (name, required) = match &i.source {
                WorkflowInputSource::Application { name } => {
                    (name, i.required && i.default.is_none())
                }
                WorkflowInputSource::Artifact { .. } if i.externally_suppliable => (key, false),
                _ => continue,
            };
            let minimum = matches!(
                i.role,
                SemanticInputRole::Runtime {
                    role: RuntimeInputRole::MaxIterations,
                    ..
                }
            )
            .then_some(1);
            let input = Input::Tensor {
                port: port(&i.contract),
                source: i.source.clone(),
                required,
                default: i.default.clone(),
                role: i.role.clone(),
                minimum,
            };
            inputs.insert(name.clone(), input);
        }
        Ok(Self {
            inputs,
            outputs: w
                .outputs
                .iter()
                .map(|(k, o)| (k.clone(), port(&o.contract)))
                .collect(),
            exactly_one: vec![],
            at_most_one: vec![],
        })
    }
}

impl ApplicationProgram {
    pub fn validate_workflow(&self, w: &WorkflowSpec) -> Result<(), String> {
        self.io()?;
        match &self.transform {
            Transform::RegularGrid(g) => g.validate_workflow(w),
        }
    }
    pub fn io(&self) -> Result<ApplicationIo, String> {
        use TensorDimension::{Fixed, Symbol};
        let Transform::RegularGrid(g) = &self.transform;
        let mut by_use = BTreeMap::new();
        for (name, b) in &self.inputs {
            if name.trim().is_empty() || by_use.insert(b.usage(), name.clone()).is_some() {
                return Err(format!("empty or duplicate application binding {name:?}"));
            }
            if matches!(b, Binding::Iterations { .. } | Binding::Replicas { .. }) {
                b.count(name, None)?;
            }
        }
        let key = |role| {
            by_use
                .get(&role)
                .cloned()
                .ok_or_else(|| format!("missing application binding for {role:?}"))
        };
        let iterations = Symbol(key(Usage::Iterations)?);
        let replicas = Symbol(key(Usage::Replicas)?);
        let batch = || Symbol("batch".into());
        let fixed = |n: usize| {
            i64::try_from(n)
                .map(Fixed)
                .map_err(|_| "grid axis exceeds int64".to_owned())
        };
        let (height, width, history) = (fixed(g.height)?, fixed(g.width)?, fixed(g.history)?);
        let fp = |shape| Port {
            dtype: "float32".into(),
            shape,
        };
        let grid = |mut shape: Vec<TensorDimension>, n: usize| {
            if n > 1 {
                shape.push(Fixed(n as i64))
            }
            shape.extend([height.clone(), width.clone()]);
            fp(shape)
        };
        let mut state = BTreeMap::new();
        let mut features = BTreeMap::new();
        for field in &g.inputs {
            if field.source.forcing() {
                let mut shape = vec![
                    batch(),
                    Symbol(format!("{}+{}", g.history, key(Usage::Iterations)?)),
                ];
                if !field.source.global() {
                    shape.push(width.clone())
                }
                features.insert(field.name.clone(), fp(shape));
            } else {
                let axes = if field.source == FieldSource::History {
                    vec![batch(), history.clone()]
                } else {
                    vec![]
                };
                state.insert(field.name.clone(), grid(axes, field.scale.len()));
            }
        }
        let outputs = g
            .targets
            .iter()
            .map(|t| {
                (
                    t.name.clone(),
                    grid(
                        vec![Symbol("published_steps".into()), batch(), replicas.clone()],
                        t.scale.len(),
                    ),
                )
            })
            .collect();
        let mut inputs = BTreeMap::new();
        for (name, b) in &self.inputs {
            let binding = b.clone();
            let input = match b {
                Binding::Fields => Input::Fields {
                    required: true,
                    fields: std::mem::take(&mut state),
                    binding,
                },
                Binding::ExternalFeatures => Input::Fields {
                    required: false,
                    fields: std::mem::take(&mut features),
                    binding,
                },
                Binding::FirstTimestamp => Input::Array {
                    required: false,
                    port: Port {
                        dtype: "int64".into(),
                        shape: vec![batch()],
                    },
                    binding,
                },
                Binding::RandomSamples => Input::Array {
                    required: false,
                    port: fp(vec![
                        iterations.clone(),
                        batch(),
                        replicas.clone(),
                        fixed(g.noise_channels)?,
                    ]),
                    binding,
                },
                _ => Input::Scalar {
                    required: false,
                    dtype: match b {
                        Binding::FinalOnly { .. } => ScalarKind::Bool,
                        Binding::OutputSelection => ScalarKind::Names,
                        _ => ScalarKind::Uint64,
                    },
                    binding,
                },
            };
            inputs.insert(name.clone(), input);
        }
        for role in [Usage::Fields, Usage::FinalOnly, Usage::OutputSelection] {
            key(role)?;
        }
        Ok(ApplicationIo {
            inputs,
            outputs,
            exactly_one: vec![vec![
                key(Usage::FirstTimestamp)?,
                key(Usage::ExternalFeatures)?,
            ]],
            at_most_one: vec![vec![key(Usage::Seed)?, key(Usage::RandomSamples)?]],
        })
    }
}
