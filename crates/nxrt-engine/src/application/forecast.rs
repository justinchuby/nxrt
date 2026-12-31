//! Physical grid requests over a checked, stateless public step program.
use super::{BoundInputs, Fields, Inputs, Iteration, grid, validate_args};
use crate::pipeline::program::{Budget, ProgramRuntime};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::application::{ApplicationIo, ApplicationProgram, Transform, Usage};

/// Caller admission for a whole forecast and its individual program calls.
#[derive(Clone, Copy, Debug)]
pub struct ForecastLimits {
    pub steps: usize,
    pub rows: usize,
    pub output_bytes: usize,
    pub step: Budget,
}

/// A driver borrows a prepared runtime. Each request owns its clocks, random
/// generator and physical fields. Only a complete forecast is returned.
pub struct GridForecast<'a> {
    runtime: &'a mut ProgramRuntime,
    plan: ForecastPlan,
}

pub(super) struct ForecastPlan {
    entry: String,
    program: ApplicationProgram,
    io: ApplicationIo,
}
impl<'a> GridForecast<'a> {
    pub fn bind(runtime: &'a mut ProgramRuntime, key: &str) -> Result<Self> {
        let plan = ForecastPlan::bind(runtime, key)?;
        Ok(Self { runtime, plan })
    }
    pub fn io(&self) -> &ApplicationIo {
        &self.plan.io
    }
    pub fn run(
        &mut self,
        args: Inputs,
        limits: ForecastLimits,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Fields> {
        self.plan.run(self.runtime, args, limits, cancelled)
    }
}

impl ForecastPlan {
    pub(super) fn bind(runtime: &ProgramRuntime, key: &str) -> Result<Self> {
        let package = runtime.package();
        package
            .interfaces()
            .get(key)
            .with_context(|| format!("interfaces.{key}: select a declared grid interface"))?
            .as_ref()
            .map_err(Clone::clone)?;
        let doc = package.declaration().document();
        let view = &doc.interfaces[key];
        let program =
            ApplicationProgram::from_interface(view, &doc.programs).map_err(anyhow::Error::msg)?;
        let entry = view.program.clone().context("supply a public grid step")?;
        let io = program.io().map_err(anyhow::Error::msg)?;
        Ok(Self { entry, program, io })
    }
    pub(super) fn transform(&self) -> &Transform {
        &self.program.transform
    }
    pub(super) fn io(&self) -> &ApplicationIo {
        &self.io
    }
    pub(super) fn run(
        &self,
        runtime: &mut ProgramRuntime,
        args: Inputs,
        limits: ForecastLimits,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Fields> {
        validate_args(&self.io, &args)?;
        let bound = BoundInputs::new(&self.program, &args)?;
        let steps = bound.count(Usage::Iterations)?;
        ensure!(
            steps <= limits.steps,
            "forecast requests {steps} steps, reduce the horizon or raise the {} step limit",
            limits.steps
        );
        ensure!(!cancelled(), "forecast cancelled before grid allocation");
        let Transform::RegularGrid(spec) = &self.program.transform;
        let allocator = runtime.allocator();
        let mut grid = grid::bind(spec, &bound, steps, Some((limits, allocator.clone())))?;
        for i in 0..steps {
            ensure!(!cancelled(), "forecast cancelled before step {}", i + 1);
            let feeds = grid
                .prepare(i)?
                .into_iter()
                .map(|(name, b)| {
                    Ok((
                        name.to_owned(),
                        allocator.from_raw(
                            nxrt_ir::DataType::Float32,
                            b.shape.clone(),
                            &b.bytes,
                        )?,
                    ))
                })
                .collect::<Result<_>>()?;
            let results = runtime
                .run(&self.entry, feeds, limits.step, cancelled)
                .with_context(|| format!("grid step {}", i + 1))?;
            grid.consume_tensor(
                i,
                results
                    .values
                    .get(&spec.prediction_port)
                    .context("missing committed prediction")?,
            )?;
        }
        ensure!(!cancelled(), "forecast cancelled before result publication");
        Ok(grid.finish())
    }
}

#[test]
#[ignore = "set NXRT_GRID_PACKAGE to a physical forecast package with state and seconds_since_epoch inputs"]
fn physical_checkpoint() -> Result<()> {
    use super::{ApplicationModel, Argument};
    use nxrt_metadata::schema::FieldSource;
    use nxrt_session::Tensor;
    use std::path::Path;

    fn predict(path: &Path) -> Result<Fields> {
        let mut model = ApplicationModel::open(path, Default::default())?;
        let description: serde_json::Value = serde_json::from_str(&model.describe_json()?)?;
        let Transform::RegularGrid(g) = serde_json::from_value(description["transform"].clone())?;
        let mut state = Fields::new();
        for field in g.inputs.iter().filter(|f| !f.source.forcing()) {
            let mut shape = if field.source == FieldSource::History {
                vec![1, g.history]
            } else {
                vec![]
            };
            if field.scale.len() > 1 {
                shape.push(field.scale.len());
            }
            shape.extend([g.height, g.width]);
            let data: Vec<_> = field
                .mean
                .iter()
                .flat_map(|&x| std::iter::repeat_n(x, g.height * g.width))
                .cycle()
                .take(shape.iter().product())
                .collect();
            state.insert(field.name.clone(), Tensor::from_f32(&shape, &data)?);
        }
        let values = model.run(
            [
                ("state".into(), Argument::Fields(state)),
                (
                    "seconds_since_epoch".into(),
                    Argument::Tensor(Tensor::from_i64(&[1], &[1728280800])?),
                ),
            ]
            .into(),
        )?;
        assert_eq!(values.len(), g.targets.len());
        for target in &g.targets {
            let value = &values[&target.name];
            let mut shape = vec![1, 1, 1];
            if target.scale.len() > 1 {
                shape.push(target.scale.len());
            }
            shape.extend([g.height, g.width]);
            assert_eq!(value.shape, shape);
            assert!(
                value.to_vec_f32().iter().all(|v| v.is_finite()),
                "{}",
                target.name
            );
        }
        eprintln!("{} fields from {}", values.len(), path.display());
        Ok(values)
    }
    let actual = predict(Path::new(
        &std::env::var_os("NXRT_GRID_PACKAGE").context("supply NXRT_GRID_PACKAGE")?,
    ))?;
    if let Some(reference) = std::env::var_os("NXRT_GRID_REFERENCE") {
        let expected = predict(Path::new(&reference))?;
        assert_eq!(actual.len(), expected.len());
        for (name, value) in actual {
            assert_eq!(value.shape, expected[&name].shape);
            assert!(value.to_vec_f32() == expected[&name].to_vec_f32(), "{name}");
        }
    }
    Ok(())
}
