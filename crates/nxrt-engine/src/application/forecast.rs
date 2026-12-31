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
    entry: String,
    program: ApplicationProgram,
    io: ApplicationIo,
}
impl<'a> GridForecast<'a> {
    pub fn bind(runtime: &'a mut ProgramRuntime, key: &str) -> Result<Self> {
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
        Ok(Self {
            runtime,
            entry,
            program,
            io,
        })
    }
    pub fn io(&self) -> &ApplicationIo {
        &self.io
    }
    pub fn run(
        &mut self,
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
        let allocator = self.runtime.allocator();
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
            let results = self
                .runtime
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
