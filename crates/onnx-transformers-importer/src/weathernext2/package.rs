//! Lower the checkpoint feature extractor into a portable physical grid contract.
use super::*;
use crate::read_checkpoint_metadata;
use nxrt_metadata::application::{ApplicationProgram, Binding, Transform};
use nxrt_metadata::schema::{FieldSource, GridField, GridOrigin, GridTarget, GridTransform};

#[derive(Deserialize)]
#[serde(untagged)]
enum Statistic {
    Scalar(f32),
    Levels(Vec<f32>),
}
type Table = BTreeMap<String, Statistic>;

#[derive(Deserialize)]
struct Processor {
    input_variables: Vec<String>,
    forcing_variables: Vec<String>,
    global_variables: Vec<String>,
    static_variables: Vec<String>,
    target_variables: Vec<String>,
    atmospheric_variables: Vec<String>,
    pressure_levels: Vec<u32>,
    grid_latitudes: usize,
    grid_longitudes: usize,
    noise_channels: usize,
    num_input_timesteps: usize,
    time_step_hours: u32,
    mean_by_level: Table,
    stddev_by_level: Table,
    diffs_stddev_by_level: Table,
    nan_fill_values: BTreeMap<String, f32>,
}

#[derive(Deserialize)]
struct Defaults {
    num_steps: usize,
    num_members: usize,
}

pub(super) fn program(dir: &Path, c: &Config) -> Result<ApplicationProgram> {
    let p: Processor = serde_json::from_slice(&read_checkpoint_metadata(
        dir,
        "preprocessor_config.json",
        1024 * 1024,
    ).context("supply preprocessor_config.json from the same checkpoint for a physical forecast package")?)
    .context("supply the matching feature extractor for a physical forecast package")?;
    let defaults: Defaults = serde_json::from_slice(&read_checkpoint_metadata(
        dir,
        "generation_config.json",
        1024 * 1024,
    ).context("supply generation_config.json from the same checkpoint for a physical forecast package")?)
    .context("supply num_steps and num_members in generation_config.json")?;
    ensure!(
        p.input_variables == c.input_variables
            && p.target_variables == c.target_variables
            && p.atmospheric_variables == c.atmospheric_variables
            && p.pressure_levels == c.pressure_levels
            && p.static_variables == c.static_variables
            && p.global_variables == c.global_variables
            && p.forcing_variables == c.forcing_variables
            && p.num_input_timesteps == c.num_input_timesteps
            && p.grid_latitudes == c.grid_latitudes
            && p.grid_longitudes == c.grid_longitudes
            && p.noise_channels == c.noise_channels
            && Some(p.time_step_hours) == c.time_step_hours,
        "preprocessor_config.json and config.json disagree on grid, inputs or targets"
    );
    let stats = |table: &Table, name: &String, default: f32| -> Result<Vec<f32>> {
        let n = if p.atmospheric_variables.contains(name) {
            p.pressure_levels.len()
        } else {
            1
        };
        let values = match table.get(name) {
            Some(Statistic::Scalar(x)) => vec![*x],
            Some(Statistic::Levels(v)) => v.clone(),
            None => vec![default; n],
        };
        ensure!(values.len() == n, "{name} requires {n} statistics");
        Ok(values)
    };
    let mut inputs = Vec::new();
    for name in &p.input_variables {
        let source = if p.static_variables.contains(name) {
            FieldSource::Static
        } else if p.forcing_variables.contains(name) {
            match name.as_str() {
                "year_progress_sin" => FieldSource::YearSin,
                "year_progress_cos" => FieldSource::YearCos,
                "day_progress_sin" => FieldSource::LocalDaySin,
                "day_progress_cos" => FieldSource::LocalDayCos,
                _ => anyhow::bail!("unsupported clock forcing {name:?}, export a raw step instead"),
            }
        } else {
            FieldSource::History
        };
        ensure!(
            source.global() == p.global_variables.contains(name),
            "unexpected global field {name}"
        );
        inputs.push(GridField {
            name: name.clone(),
            source,
            mean: stats(&p.mean_by_level, name, 0.)?,
            scale: stats(&p.stddev_by_level, name, 1.)?,
            fill: p.nan_fill_values.get(name).copied(),
        });
    }
    ensure!(
        inputs
            .iter()
            .filter(|f| f.source.forcing())
            .map(|f| &f.name)
            .eq(p.forcing_variables.iter()),
        "forecast forcing order differs between history and target"
    );
    let mut targets = Vec::new();
    for name in &p.target_variables {
        let (origin, scale) = if p.input_variables.contains(name) {
            (
                GridOrigin::Latest,
                stats(&p.diffs_stddev_by_level, name, 1.)?,
            )
        } else {
            (
                GridOrigin::Mean(stats(&p.mean_by_level, name, 0.)?),
                stats(&p.stddev_by_level, name, 1.)?,
            )
        };
        targets.push(GridTarget {
            name: name.clone(),
            origin,
            scale,
        });
    }
    let grid = GridTransform {
        height: p.grid_latitudes,
        width: p.grid_longitudes,
        pressure_levels_hpa: p.pressure_levels,
        history: p.num_input_timesteps,
        step_seconds: p
            .time_step_hours
            .checked_mul(3600)
            .context("forecast cadence exceeds u32 seconds")?,
        noise_channels: p.noise_channels,

        inputs,
        targets,
        grid_port: "grid_features".into(),
        global_port: "global_features".into(),
        noise_port: "noise".into(),
        prediction_port: "prediction".into(),
    };
    Ok(ApplicationProgram {
        inputs: [
            ("state".into(), Binding::Fields),
            ("seconds_since_epoch".into(), Binding::FirstTimestamp),
            ("forcings".into(), Binding::ExternalFeatures),
            ("noise".into(), Binding::RandomSamples),
            (
                "steps".into(),
                Binding::Iterations {
                    default: defaults.num_steps,
                    minimum: 1,
                    maximum: None,
                },
            ),
            (
                "members".into(),
                Binding::Replicas {
                    default: defaults.num_members,
                    minimum: 1,
                    maximum: None,
                },
            ),
            ("seed".into(), Binding::Seed { default: 0 }),
            ("outputs".into(), Binding::OutputSelection),
            ("last_only".into(), Binding::FinalOnly { default: false }),
        ]
        .into(),
        transform: Transform::RegularGrid(grid),
    })
}
