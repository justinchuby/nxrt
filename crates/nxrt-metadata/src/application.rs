//! Application-facing views derived from validated package programs. They are
//! not a second wire description that could drift from the step contract.
use crate::schema::{FieldSource, GridForecast};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
pub struct ApplicationIo<'a> {
    pub inputs: BTreeMap<&'a str, ApplicationInput<'a>>,
    pub outputs: BTreeMap<&'a str, ApplicationTensor>,
    pub parameters: BTreeMap<&'a str, Parameter>,
    pub exactly_one: Vec<Vec<&'a str>>,
    pub at_most_one: Vec<Vec<&'a str>>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub enum ApplicationInput<'a> {
    Tensor(ApplicationTensor),
    Fields(BTreeMap<&'a str, ApplicationTensor>),
}

#[derive(Serialize)]
pub struct ApplicationTensor {
    pub dtype: &'static str,
    pub axes: Vec<&'static str>,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Parameter {
    Count { default: usize },
    Seed { default: u64 },
    Flag { default: bool },
    OutputSelection,
}

impl GridForecast {
    /// Axes are logical. The leading graph dimension flattens batch × members.
    pub fn application_io(&self) -> ApplicationIo<'_> {
        use ApplicationInput::{Fields, Tensor};
        let fp = |axes| ApplicationTensor {
            dtype: "float32",
            axes,
        };
        let grid = |mut axes: Vec<&'static str>, levels: usize| {
            if levels > 1 {
                axes.push("pressure_levels_hpa");
            }
            axes.extend(["height", "width"]);
            fp(axes)
        };
        let mut state = BTreeMap::new();
        let mut forcings = BTreeMap::new();
        for field in &self.inputs {
            let name = field.name.as_str();
            if field.source.forcing() {
                let mut axes = vec!["batch", "history_plus_steps"];
                if !field.source.global() {
                    axes.push("width");
                }
                forcings.insert(name, fp(axes));
            } else {
                let axes = if field.source == FieldSource::History {
                    vec!["batch", "history"]
                } else {
                    vec![]
                };
                state.insert(name, grid(axes, field.scale.len()));
            }
        }
        ApplicationIo {
            inputs: [
                ("state", Fields(state)),
                ("forcings", Fields(forcings)),
                (
                    "seconds_since_epoch",
                    Tensor(ApplicationTensor {
                        dtype: "int64",
                        axes: vec!["batch"],
                    }),
                ),
                (
                    "noise",
                    Tensor(fp(vec!["steps", "batch", "members", "noise_channels"])),
                ),
            ]
            .into(),
            outputs: self
                .targets
                .iter()
                .map(|f| {
                    (
                        f.name.as_str(),
                        grid(vec!["published_steps", "batch", "members"], f.scale.len()),
                    )
                })
                .collect(),
            parameters: [
                (
                    "steps",
                    Parameter::Count {
                        default: self.default_steps,
                    },
                ),
                (
                    "members",
                    Parameter::Count {
                        default: self.default_members,
                    },
                ),
                ("seed", Parameter::Seed { default: 0 }),
                ("last_only", Parameter::Flag { default: false }),
                ("outputs", Parameter::OutputSelection),
            ]
            .into(),
            exactly_one: vec![vec!["seconds_since_epoch", "forcings"]],
            at_most_one: vec![vec!["seed", "noise"]],
        }
    }
}
