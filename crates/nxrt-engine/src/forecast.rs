//! Stateful physical forecasts over a package's stateless grid step.
//! One graph row per (initial condition, member), member varying fastest.
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::schema::{FieldSource, GridForecast, GridOrigin};
use nxrt_preprocess::forecast::{clock, pack};
use nxrt_session::{InferenceSession, SessionBuilder, Tensor};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha12Rng;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub type Fields = BTreeMap<String, Tensor>;

pub enum Forcings<'a> {
    /// First target UTC second per initial condition.
    Time(&'a [i64]),
    /// [batch, history + steps, (longitude)] physical clock fields.
    Values(&'a Fields),
}
pub enum Noise<'a> {
    Seed(u64),
    /// [steps, batch, members, channels], independent of the random generator.
    Values(&'a Tensor),
}
pub struct ForecastRequest<'a> {
    pub state: &'a Fields,
    pub forcings: Forcings<'a>,
    pub noise: Noise<'a>,
    pub steps: Option<usize>,
    pub members: Option<usize>,
    pub outputs: Option<&'a [String]>,
    pub last_only: bool,
}

pub struct ForecastSession {
    spec: GridForecast,
    session: InferenceSession,
}

fn floats<'a>(name: &str, t: &'a Tensor, shape: &[usize]) -> Result<&'a [f32]> {
    ensure!(
        t.dtype == DataType::Float32 && t.shape == shape,
        "{name} requires float32 {shape:?}, got {:?} {:?}",
        t.dtype,
        t.shape
    );
    t.try_as_host_bytes()?;
    let data = t
        .try_as_slice_f32()
        .context("expected aligned FP32 host storage")?;
    ensure!(
        shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(data.len()),
        "invalid storage for {name}"
    );
    Ok(data)
}

fn field_shape(p: &GridForecast, mut axes: Vec<usize>, levels: usize) -> Vec<usize> {
    if levels > 1 {
        axes.push(levels)
    }
    axes.extend([p.height, p.width]);
    axes
}

impl ForecastSession {
    pub fn open(path: &Path, builder: SessionBuilder) -> Result<Self> {
        let (graph, weights) = nxrt_model_io::open_package_graph(
            path,
            None,
            &Default::default(),
            &Default::default(),
            None,
        )?;
        let mut props = graph
            .model_metadata_props
            .iter()
            .filter(|p| p.key == "nxrt.inference_metadata");
        let json = &props
            .next()
            .context("missing embedded package workflow, import with --package-dir")?
            .value;
        ensure!(props.next().is_none(), "duplicate inference metadata");
        let metadata = nxrt_metadata::parse_metadata(json, Some("json"))?;
        nxrt_metadata::validate_metadata(&metadata)
            .map_err(|e| anyhow::anyhow!("{}", e.join(", ")))?;
        let spec = metadata
            .preprocessing
            .and_then(|p| p.forecast)
            .context("package lacks a grid forecast program, import the complete checkpoint")?;
        let session = builder.model_graph(graph, weights).build()?;
        ensure!(
            session.inputs().len() == 3
                && session.outputs().len() == 1
                && session.outputs()[0].name == spec.prediction_port,
            "forecast requires a single three-input step graph"
        );
        Ok(Self { spec, session })
    }

    pub fn spec(&self) -> &GridForecast {
        &self.spec
    }
    pub fn describe_json(&self) -> Result<String> {
        #[derive(serde::Serialize)]
        struct Description<'a> {
            #[serde(flatten)]
            program: &'a GridForecast,
            application: nxrt_metadata::application::ApplicationIo<'a>,
        }
        Ok(serde_json::to_string(&Description {
            program: &self.spec,
            application: self.spec.application_io(),
        })?)
    }

    /// Return only selected physical fields with [time, batch, member, ...]
    /// axes. No per-request state survives an error or a subsequent call.
    pub fn run(&mut self, q: ForecastRequest<'_>) -> Result<Fields> {
        let p = &self.spec;
        let (plan, mut draws) = Plan::resolve(p, &q)?;
        let mut buffers = Buffers::new(p, &plan, q.state)?;
        for step in 0..plan.steps {
            prepare_clocks(
                p,
                &q.forcings,
                step,
                plan.frames,
                plan.members,
                &mut buffers.grid,
                &mut buffers.global,
            )?;
            draws.fill(step, &mut buffers.noise)?;
            let result = self
                .session
                .run(&[
                    (&p.grid_port, &buffers.grid),
                    (&p.global_port, &buffers.global),
                    (&p.noise_port, &buffers.noise),
                ])
                .with_context(|| format!("forecast step {}", step + 1))?;
            let prediction = floats(
                &p.prediction_port,
                result.first().context("missing grid output")?,
                &[plan.rows, plan.targets, p.height, p.width],
            )?;
            buffers.consume(p, &plan, step, prediction)?;
        }
        Ok(buffers.published)
    }
}

struct Plan<'a> {
    batch: usize,
    steps: usize,
    members: usize,
    rows: usize,
    channels: usize,
    globals: usize,
    targets: usize,
    frames: usize,
    names: BTreeSet<&'a String>,
    last_only: bool,
}
impl<'a> Plan<'a> {
    fn resolve(p: &'a GridForecast, q: &ForecastRequest<'a>) -> Result<(Self, Draws<'a>)> {
        let steps = q.steps.unwrap_or(p.default_steps);
        let members = q.members.unwrap_or(p.default_members);
        let batch = p
            .inputs
            .iter()
            .find(|f| f.source == FieldSource::History)
            .and_then(|f| q.state.get(&f.name))
            .and_then(|t| t.shape.first())
            .copied()
            .context("supply batched physical history fields")?;
        ensure!(
            steps > 0 && batch > 0 && members > 0,
            "steps, batch and members must be positive"
        );
        let rows = batch
            .checked_mul(members)
            .context("ensemble size overflow")?;
        let (channels, globals, targets) = p.channels().map_err(anyhow::Error::msg)?;
        let frames = steps
            .checked_add(p.history)
            .context("forecast horizon overflow")?;

        let mut fields = 0;
        for f in &p.inputs {
            let n = f.scale.len();
            if f.source.forcing() {
                if let Forcings::Values(map) = &q.forcings {
                    let mut shape = vec![batch, frames];
                    if !f.source.global() {
                        shape.push(p.width)
                    }
                    let v = floats(
                        &f.name,
                        map.get(&f.name)
                            .with_context(|| format!("missing forcing {}", f.name))?,
                        &shape,
                    )?;
                    ensure!(
                        v.iter().all(|x| x.is_finite()),
                        "nonfinite forcing {}",
                        f.name
                    );
                }
            } else {
                fields += 1;
                let axes = if f.source == FieldSource::Static {
                    vec![]
                } else {
                    vec![batch, p.history]
                };
                let data = floats(
                    &f.name,
                    q.state
                        .get(&f.name)
                        .with_context(|| format!("missing field {}", f.name))?,
                    &field_shape(p, axes, n),
                )?;
                ensure!(
                    data.iter()
                        .all(|x| x.is_finite() || (f.fill.is_some() && x.is_nan())),
                    "unexpected nonfinite values in {}",
                    f.name
                );
            }
        }
        ensure!(
            fields == q.state.len(),
            "unexpected weather fields, supply only declared history and static inputs"
        );
        match &q.forcings {
            Forcings::Time(times) => {
                ensure!(times.len() == batch, "expected {batch} UTC target times");
                for &time in *times {
                    timestamp(p, time, 0)?;
                    timestamp(p, time, frames - 1)?;
                }
            }
            Forcings::Values(map) => ensure!(
                map.len() == p.inputs.len() - fields,
                "unexpected external forcing"
            ),
        }
        let noise = match q.noise {
            Noise::Values(t) => {
                let data = floats("noise", t, &[steps, batch, members, p.noise_channels])?;
                ensure!(data.iter().all(|x| x.is_finite()), "noise must be finite");
                Draws::Explicit(data)
            }
            Noise::Seed(seed) => Draws::Random(Box::new(ChaCha12Rng::seed_from_u64(seed))),
        };
        let names: BTreeSet<_> = q.outputs.map_or_else(
            || p.targets.iter().map(|t| &t.name).collect(),
            |v| v.iter().collect(),
        );
        ensure!(
            !names.is_empty()
                && q.outputs.is_none_or(|v| v.len() == names.len())
                && names
                    .iter()
                    .all(|name| p.targets.iter().any(|t| &t.name == *name)),
            "select unique declared forecast outputs"
        );
        Ok((
            Self {
                batch,
                steps,
                members,
                rows,
                channels,
                globals,
                targets,
                frames,
                names,
                last_only: q.last_only,
            },
            noise,
        ))
    }
}

enum Draws<'a> {
    Explicit(&'a [f32]),
    Random(Box<ChaCha12Rng>),
}
impl Draws<'_> {
    fn fill(&mut self, step: usize, noise: &mut Tensor) -> Result<()> {
        let len = noise.shape[0] * noise.shape[1];
        let dst = noise.unique_host_bytes_mut()?;
        match self {
            Self::Explicit(values) => {
                for (bytes, x) in dst.chunks_exact_mut(4).zip(&values[step * len..][..len]) {
                    bytes.copy_from_slice(&x.to_le_bytes());
                }
            }
            Self::Random(rng) => {
                for pair in dst.chunks_mut(8) {
                    let radius = (-2. * (1. - rng.random::<f32>()).ln()).sqrt();
                    let (a, b) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
                    for (bytes, x) in pair.chunks_exact_mut(4).zip([a, b]) {
                        bytes.copy_from_slice(&(radius * x).to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }
}

struct Feedback<'a> {
    field: &'a nxrt_metadata::schema::GridField,
    offset: usize,
    previous: Vec<f32>,
}

struct Buffers<'a> {
    grid: Tensor,
    global: Tensor,
    noise: Tensor,
    latest: BTreeMap<&'a String, Feedback<'a>>,
    published: Fields,
}

impl<'a> Buffers<'a> {
    fn new(p: &'a GridForecast, plan: &Plan<'_>, state: &Fields) -> Result<Self> {
        let Plan {
            batch,
            steps,
            members,
            rows,
            channels,
            globals,
            ref names,
            last_only,
            ..
        } = *plan;
        let plane = p.height * p.width;
        let mut published = Fields::new();
        for target in &p.targets {
            if names.contains(&target.name) {
                let shape = field_shape(
                    p,
                    vec![if last_only { 1 } else { steps }, batch, members],
                    target.scale.len(),
                );
                published.insert(
                    target.name.clone(),
                    Tensor::zeros(DataType::Float32, shape)?,
                );
            }
        }
        let mut grid = Tensor::zeros(DataType::Float32, vec![rows, channels, p.height, p.width])?;
        let global = Tensor::zeros(DataType::Float32, vec![rows, globals])?;
        let noise = Tensor::zeros(DataType::Float32, vec![rows, p.noise_channels])?;
        let mut latest = BTreeMap::new();
        let stride = channels * plane * 4;
        let mut offset = 0;
        for f in &p.inputs {
            let size = f.scale.len() * plane;
            let count = if f.source == FieldSource::Static {
                1
            } else {
                p.history
            };
            if !f.source.forcing() {
                let input = &state[&f.name];
                let data = floats(&f.name, input, &input.shape)?;
                let keep =
                    f.source == FieldSource::History && (steps > 1 || names.contains(&f.name));
                let mut previous = Vec::new();
                if keep {
                    previous.try_reserve_exact(rows * size)?;
                }
                let dst = grid.unique_host_bytes_mut()?;
                for b in 0..batch {
                    let start = if f.source == FieldSource::Static {
                        0
                    } else {
                        b * count * size
                    };
                    let history = &data[start..start + count * size];
                    let base = b * members * stride + offset;
                    for (i, frame) in history.chunks_exact(size).enumerate() {
                        let j = base + i * size * 4;
                        pack(f, frame, &mut dst[j..j + size * 4])?;
                    }
                    for m in 1..members {
                        dst.copy_within(base..base + count * size * 4, base + m * stride);
                    }
                    if keep {
                        let begin = previous.len();
                        previous.extend_from_slice(&history[(count - 1) * size..]);
                        if f.fill.is_some() {
                            let last = &mut previous[begin..];
                            for frame in history.chunks_exact(size).take(count - 1) {
                                for (x, y) in last.iter_mut().zip(frame) {
                                    if y.is_nan() {
                                        *x = f32::NAN;
                                    }
                                }
                            }
                        }
                        for _ in 1..members {
                            previous.extend_from_within(begin..begin + size);
                        }
                    }
                }
                if !previous.is_empty() {
                    latest.insert(
                        &f.name,
                        Feedback {
                            field: f,
                            offset,
                            previous,
                        },
                    );
                }
            }
            offset += count * size * 4;
        }
        Ok(Self {
            grid,
            global,
            noise,
            latest,
            published,
        })
    }

    fn consume(
        &mut self,
        p: &GridForecast,
        plan: &Plan<'_>,
        step: usize,
        prediction: &[f32],
    ) -> Result<()> {
        let Plan {
            steps,
            rows,
            targets,
            last_only,
            channels,
            ..
        } = *plan;
        let plane = p.height * p.width;
        let stride = channels * plane * 4;
        let advance = step + 1 < steps;
        let mut channel = 0;
        for target in &p.targets {
            let n = target.scale.len();
            let size = n * plane;
            let start = channel;
            channel += n;
            let mut out = if advance && last_only {
                None
            } else {
                self.published
                    .get_mut(&target.name)
                    .map(Tensor::unique_host_bytes_mut)
                    .transpose()?
            };
            let feedback = advance && matches!(target.origin, GridOrigin::Latest);
            if !feedback && out.is_none() {
                continue;
            }
            let mut state = self.latest.get_mut(&target.name);
            for row in 0..rows {
                let at = (row * targets + start) * plane;
                let src = &prediction[at..at + size];
                let pos = ((if last_only { 0 } else { step }) * rows + row) * size * 4;
                let mut dest = out.as_deref_mut().map(|o| &mut o[pos..pos + size * 4]);
                match &target.origin {
                    GridOrigin::Latest => {
                        let Feedback {
                            field,
                            offset,
                            previous,
                        } = state.as_deref_mut().context("missing feedback state")?;
                        let last = &mut previous[row * size..][..size];
                        for ((level, values), scale) in last
                            .chunks_exact_mut(plane)
                            .zip(src.chunks_exact(plane))
                            .zip(&target.scale)
                        {
                            for (x, y) in level.iter_mut().zip(values) {
                                *x += y * scale;
                            }
                        }
                        if let Some(d) = dest.take() {
                            for (bytes, x) in d.chunks_exact_mut(4).zip(last.iter()) {
                                bytes.copy_from_slice(&x.to_le_bytes());
                            }
                        }
                        if feedback {
                            let base = row * stride + *offset;
                            let history = &mut self.grid.unique_host_bytes_mut()?[base..]
                                [..size * 4 * p.history];
                            history.copy_within(size * 4.., 0);
                            pack(field, last, &mut history[(p.history - 1) * size * 4..])?;
                        }
                    }
                    GridOrigin::Mean(mean) => {
                        if let Some(d) = dest {
                            for (((dst, values), scale), origin) in d
                                .chunks_exact_mut(plane * 4)
                                .zip(src.chunks_exact(plane))
                                .zip(&target.scale)
                                .zip(mean)
                            {
                                for (bytes, x) in dst.chunks_exact_mut(4).zip(values) {
                                    bytes.copy_from_slice(&(x * scale + origin).to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn timestamp(p: &GridForecast, first: i64, index: usize) -> Result<i64> {
    let offset = (index as i128 - p.history as i128) * i128::from(p.step_seconds);
    i64::try_from(i128::from(first) + offset).context("UTC clock outside i64 seconds")
}

fn prepare_clocks(
    p: &GridForecast,
    source: &Forcings<'_>,
    step: usize,
    frames: usize,
    members: usize,
    grid: &mut Tensor,
    global: &mut Tensor,
) -> Result<()> {
    let plane = p.height * p.width * 4;
    let stride = grid.shape[1] * plane;
    let rows = grid.shape[0];
    let globals = global.shape[1] * 4;
    let grid = grid.unique_host_bytes_mut()?;
    let global = global.unique_host_bytes_mut()?;
    let mut base = 0;
    let mut scalar = 0;
    let mut future = stride - p.inputs.iter().filter(|f| f.source.forcing()).count() * plane;
    let mut future_scalar = globals - p.inputs.iter().filter(|f| f.source.global()).count() * 4;
    for f in &p.inputs {
        if !f.source.forcing() {
            base += plane
                * f.scale.len()
                * if f.source == FieldSource::Static {
                    1
                } else {
                    p.history
                };
            continue;
        }
        let width = if f.source.global() { 1 } else { p.width };
        for b in 0..rows / members {
            let row = b * members;
            if step > 0 {
                let pos = row * stride + base;
                grid.copy_within(pos + plane..pos + p.history * plane, pos);
                let src = row * stride + future;
                grid.copy_within(src..src + plane, pos + (p.history - 1) * plane);
                if f.source.global() {
                    let pos = row * globals + scalar;
                    global.copy_within(pos + 4..pos + p.history * 4, pos);
                    let src = row * globals + future_scalar;
                    global.copy_within(src..src + 4, pos + (p.history - 1) * 4);
                }
            }
            for t in (if step == 0 { 0 } else { p.history })..=p.history {
                let generated;
                let values = match source {
                    Forcings::Time(times) => {
                        generated = clock(f.source, timestamp(p, times[b], step + t)?, p.width)?;
                        &generated[..]
                    }
                    Forcings::Values(fields) => {
                        let input = &fields[&f.name];
                        let i = (b * frames + step + t) * width;
                        &floats(&f.name, input, &input.shape)?[i..i + width]
                    }
                };
                let pos = row * stride
                    + if t == p.history {
                        future
                    } else {
                        base + t * plane
                    };
                pack(f, values, &mut grid[pos..pos + plane])?;
                if f.source.global() {
                    let dest = row * globals
                        + if t == p.history {
                            future_scalar
                        } else {
                            scalar + t * 4
                        };
                    global[dest..dest + 4].copy_from_slice(&grid[pos..pos + 4]);
                }
            }
            for m in 1..members {
                for (offset, size) in [(base, p.history * plane), (future, plane)] {
                    let src = row * stride + offset;
                    grid.copy_within(src..src + size, src + m * stride);
                }
            }
        }
        base += p.history * plane;
        future += plane;
        if f.source.global() {
            scalar += p.history * 4;
            future_scalar += 4;
        }
    }
    for row in (0..rows).step_by(members) {
        for m in 1..members {
            global.copy_within(row * globals..(row + 1) * globals, (row + m) * globals);
        }
    }
    Ok(())
}
