//! A regular global grid with chronological history and independent ensemble rows.
use super::*;
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridForecast {
    pub height: usize,
    pub width: usize,
    pub pressure_levels_hpa: Vec<u32>,
    pub history: usize,
    pub step_seconds: u32,
    pub noise_channels: usize,
    pub default_steps: usize,
    pub default_members: usize,
    pub inputs: Vec<GridField>,
    pub targets: Vec<GridTarget>,
    pub grid_port: String,
    pub global_port: String,
    pub noise_port: String,
    pub prediction_port: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldSource {
    History,
    Static,
    YearSin,
    YearCos,
    LocalDaySin,
    LocalDayCos,
}

impl FieldSource {
    pub fn global(self) -> bool {
        matches!(self, Self::YearSin | Self::YearCos)
    }
    pub fn forcing(self) -> bool {
        !matches!(self, Self::History | Self::Static)
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridField {
    pub name: String,
    pub source: FieldSource,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub fill: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridTarget {
    pub name: String,
    /// Per-level affine scale. The origin is the latest matching physical
    /// field for a residual and the declared mean otherwise.
    pub scale: Vec<f32>,
    pub origin: GridOrigin,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GridOrigin {
    Latest,
    Mean(Vec<f32>),
}

impl GridForecast {
    /// Validate feedback and channel geometry before allocating any grids.
    pub fn channels(&self) -> Result<(usize, usize, usize), String> {
        let mut fields = BTreeSet::new();
        let mut feedback = BTreeSet::new();
        let mut targets = BTreeSet::new();
        let mut grid = 0usize;
        let mut global = 0usize;
        let mut output = 0usize;
        let bad = "invalid forecast dimensions, cadence, defaults or channel count";
        if [
            self.height,
            self.width,
            self.history,
            self.step_seconds as usize,
            self.default_members,
            self.default_steps,
            self.noise_channels,
        ]
        .contains(&0)
            || self.height.checked_mul(self.width).is_none()
            || self.pressure_levels_hpa.contains(&0)
            || self
                .pressure_levels_hpa
                .iter()
                .collect::<BTreeSet<_>>()
                .len()
                != self.pressure_levels_hpa.len()
        {
            return Err(bad.into());
        }
        let valid = |v: &[f32]| {
            (v.len() == 1 || (v.len() > 1 && v.len() == self.pressure_levels_hpa.len()))
                && v.iter().all(|x| x.is_finite() && *x > 0.)
        };
        for f in &self.inputs {
            let n = f.scale.len();
            if f.name.is_empty()
                || !fields.insert(&f.name)
                || !valid(&f.scale)
                || f.mean.len() != n
                || f.mean.iter().any(|x| !x.is_finite())
                || f.fill.is_some_and(|x| !x.is_finite())
                || (f.source != FieldSource::History && n != 1)
            {
                return Err(format!("invalid or duplicate forecast input {:?}", f.name));
            }
            if f.source == FieldSource::History {
                feedback.insert((&f.name, n));
            }
            let frames = if f.source == FieldSource::Static {
                1
            } else {
                self.history
                    .checked_add(usize::from(f.source.forcing()))
                    .ok_or(bad)?
            };
            grid = grid
                .checked_add(n.checked_mul(frames).ok_or(bad)?)
                .ok_or(bad)?;
            if f.source.global() {
                global = global.checked_add(frames).ok_or(bad)?;
            }
        }
        for t in &self.targets {
            let n = t.scale.len();
            let ok = match &t.origin {
                GridOrigin::Mean(m) => {
                    !fields.contains(&t.name) && m.len() == n && m.iter().all(|x| x.is_finite())
                }
                GridOrigin::Latest => feedback.remove(&(&t.name, n)),
            };
            if !ok || !valid(&t.scale) || t.name.is_empty() || !targets.insert(&t.name) {
                return Err(format!("invalid forecast target or feedback {:?}", t.name));
            }
            output = output.checked_add(n).ok_or(bad)?;
        }
        if !feedback.is_empty()
            || global == 0
            || output == 0
            || !self.inputs.iter().any(|f| f.source == FieldSource::History)
        {
            return Err(
                "forecast needs global features, targets and complete history feedback".into(),
            );
        }
        Ok((grid, global, output))
    }

    pub fn validate_workflow(&self, w: &WorkflowSpec) -> Result<(), String> {
        let (g, s, o) = self.channels()?;
        // The physical iteration driver calls a single stateless step. Never
        // silently bypass an additional branch, adapter or conditional emit.
        let [
            WorkflowStep::Invoke {
                component,
                inputs,
                outputs,
                state_groups,
            },
            WorkflowStep::Emit {
                value,
                output,
                mode: WorkflowEmitMode::Replace,
                when: None,
                valid_length: None,
                stream: None,
                axis: None,
            },
        ] = w.steps.as_slice()
        else {
            return Err(
                "forecast needs a direct step invocation and an unconditional prediction".into(),
            );
        };
        if !state_groups.is_empty()
            || !matches!(
                w.components.get(component).map(|c| &c.implementation),
                Some(ComponentImplementation::Onnx { .. })
            )
            || inputs.len() != 3
            || w.inputs.keys().any(|k| inputs.get(k) != Some(k))
            || outputs.len() != 1
            || outputs.get(output) != Some(value)
            || output != &self.prediction_port
        {
            return Err(
                "forecast step ports must directly bind the declared ONNX inputs and prediction"
                    .into(),
            );
        }
        let batch = w
            .inputs
            .get(&self.grid_port)
            .and_then(|v| v.contract.shape.first());
        if !matches!(batch, Some(TensorDimension::Symbol(_)))
            || w.inputs.len() != 3
            || w.outputs.len() != 1
            || self.grid_port == self.global_port
            || self.global_port == self.noise_port
            || self.grid_port == self.noise_port
        {
            return Err(
                "forecast requires three distinct inputs and one prediction with a symbolic batch"
                    .into(),
            );
        }
        let check = |name: &str, c: &TensorContract, dims: &[usize]| {
            let geometry = c.shape.len() == dims.len() + 1 && c.shape.first() == batch
                && c.shape[1..].iter().zip(dims).all(|(actual, &n)| {
                    matches!(actual, TensorDimension::Fixed(v) if usize::try_from(*v) == Ok(n))
                });
            if c.dtype != "float32"
                || c.optional
                || c.batch_layout != (BatchLayout::RequestAligned { axis: 0 })
                || !geometry
            {
                return Err(format!(
                    "forecast port {name:?} requires float32 batch rows with dimensions {dims:?}"
                ));
            }
            Ok(())
        };
        for (name, dims) in [
            (&self.grid_port, vec![g, self.height, self.width]),
            (&self.global_port, vec![s]),
            (&self.noise_port, vec![self.noise_channels]),
        ] {
            let input = w
                .inputs
                .get(name)
                .ok_or_else(|| format!("missing forecast input {name:?}"))?;
            if !input.required
                || !matches!(&input.source, WorkflowInputSource::Application{name:n} if n == name)
            {
                return Err(format!("expected application input {name:?}"));
            }
            check(name, &input.contract, &dims)?;
        }
        let out = w
            .outputs
            .get(&self.prediction_port)
            .ok_or("missing forecast prediction")?;
        check(
            &self.prediction_port,
            &out.contract,
            &[o, self.height, self.width],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn forecast_checks_channel_geometry_and_feedback() {
        let mut p = GridForecast {
            height: 3,
            width: 4,
            pressure_levels_hpa: vec![500, 850],
            history: 2,
            step_seconds: 21600,
            noise_channels: 4,
            default_steps: 3,
            default_members: 2,
            inputs: vec![
                GridField {
                    name: "x".into(),
                    source: FieldSource::History,
                    mean: vec![0.; 2],
                    scale: vec![1.; 2],
                    fill: None,
                },
                GridField {
                    name: "clock".into(),
                    source: FieldSource::YearCos,
                    mean: vec![0.],
                    scale: vec![1.],
                    fill: None,
                },
            ],
            targets: vec![GridTarget {
                name: "x".into(),
                scale: vec![1.; 2],
                origin: GridOrigin::Latest,
            }],
            grid_port: "grid".into(),
            global_port: "context".into(),
            noise_port: "noise".into(),
            prediction_port: "y".into(),
        };
        assert_eq!(p.channels(), Ok((7, 3, 2)));
        let io = p.application_io();
        assert_eq!(
            io.outputs["x"].axes,
            [
                "published_steps",
                "batch",
                "members",
                "pressure_levels_hpa",
                "height",
                "width"
            ]
        );
        p.history = usize::MAX;
        assert!(p.channels().is_err());
        p.history = 2;
        p.inputs[0].scale[0] = 0.;
        assert!(p.channels().is_err());
        p.inputs[0].scale[0] = 1.;
        p.targets[0].origin = GridOrigin::Mean(vec![0.; 2]);
        assert!(p.channels().is_err());
        p.targets.clear();
        assert!(p.channels().is_err());
    }
}
