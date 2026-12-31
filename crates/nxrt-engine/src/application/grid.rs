//! Stateful physical forecasts over a package's stateless grid step.
//! One graph row per (initial condition, member), member varying fastest.
use super::{Fields, InputBuffer, Iteration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_metadata::schema::{FieldSource, GridOrigin, GridTransform};
use nxrt_preprocess::forecast::{clock, pack};
use nxrt_session::{HostTensorAllocator, Tensor};
type Admission = Option<(super::ForecastLimits, HostTensorAllocator)>;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha12Rng;
use std::collections::{BTreeMap, BTreeSet};

enum Forcings<'a> {
    /// First target UTC second per initial condition.
    Time(Vec<i64>),
    /// [batch, history + steps, (longitude)] physical clock fields.
    Values(&'a Fields),
}
enum Noise<'a> {
    Seed(u64),
    /// [steps, batch, members, channels], independent of the random generator.
    Values(&'a Tensor),
}
struct GridRequest<'a> {
    state: &'a Fields,
    forcings: Forcings<'a>,
    noise: Noise<'a>,
    steps: usize,
    members: usize,
    outputs: Option<&'a [String]>,
    last_only: bool,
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

fn field_shape(p: &GridTransform, mut axes: Vec<usize>, levels: usize) -> Vec<usize> {
    if levels > 1 {
        axes.push(levels)
    }
    axes.extend([p.height, p.width]);
    axes
}

pub(super) struct Grid<'a> {
    p: &'a GridTransform,
    plan: Plan<'a>,
    draws: Draws<'a>,
    buffers: Buffers<'a>,
    clocks: Forcings<'a>,
}

impl<'a> Grid<'a> {
    pub(super) fn consume_tensor(&mut self, step: usize, t: &Tensor) -> Result<()> {
        let p = self.p;
        let data = floats(
            &p.prediction_port,
            t,
            &[self.plan.rows, self.plan.targets, p.height, p.width],
        )?;
        self.buffers.consume(p, &self.plan, step, data)
    }
    fn new(p: &'a GridTransform, q: GridRequest<'a>, admission: Admission) -> Result<Self> {
        let (plan, draws) = Plan::resolve(p, &q)?;
        if let Some((limits, _)) = &admission {
            ensure!(
                plan.rows <= limits.rows,
                "forecast requests {} rows, reduce members or increase the {} row limit",
                plan.rows,
                limits.rows
            );
            let bytes = |dims: &[usize]| {
                dims.iter()
                    .try_fold(4usize, |n, &d| n.checked_mul(d))
                    .context("forecast tensor size overflow")
            };
            let published = p
                .targets
                .iter()
                .filter(|t| plan.names.contains(&t.name))
                .try_fold(0usize, |total, t| {
                    total
                        .checked_add(bytes(&[
                            if plan.last_only { 1 } else { plan.steps },
                            plan.rows,
                            t.scale.len(),
                            p.height,
                            p.width,
                        ])?)
                        .context("forecast publication size overflow")
                })?;
            ensure!(
                published <= limits.output_bytes,
                "forecast needs {published} output bytes, select fewer fields or raise the {} byte limit",
                limits.output_bytes
            );
            let packed = bytes(&[plan.rows, plan.channels, p.height, p.width])?;
            let global = bytes(&[plan.rows, plan.globals])?;
            let noise = bytes(&[plan.rows, p.noise_channels])?;
            let prediction = bytes(&[plan.rows, plan.targets, p.height, p.width])?;
            ensure!(
                packed
                    .checked_add(global)
                    .and_then(|n| n.checked_add(noise))
                    .and_then(|n| n.checked_add(prediction))
                    .is_some_and(|n| n <= limits.step.bytes),
                "forecast inputs and prediction exceed {} step bytes, reduce members or raise the limit",
                limits.step.bytes
            );
        }
        let buffers = Buffers::new(p, &plan, q.state, admission)?;
        Ok(Self {
            p,
            plan,
            draws,
            buffers,
            clocks: q.forcings,
        })
    }
}

impl Iteration for Grid<'_> {
    fn prepare(&mut self, step: usize) -> Result<Vec<(&str, &mut InputBuffer)>> {
        let b = &mut self.buffers;
        prepare_clocks(
            self.p,
            &self.clocks,
            step,
            self.plan.frames,
            self.plan.members,
            &mut b.grid,
            &mut b.global,
        )?;
        self.draws.fill(step, &mut b.noise)?;
        Ok(vec![
            (&self.p.grid_port, &mut b.grid),
            (&self.p.global_port, &mut b.global),
            (&self.p.noise_port, &mut b.noise),
        ])
    }
    fn consume(&mut self, step: usize, outputs: crate::pipeline::PipelineTensors) -> Result<()> {
        let p = self.p;
        let prediction = outputs
            .get(&p.prediction_port)
            .context("missing grid prediction")?;
        let expected = [self.plan.rows, self.plan.targets, p.height, p.width].map(|x| x as i64);
        ensure!(
            prediction.shape() == expected,
            "expected prediction shape {expected:?}, got {:?}",
            prediction.shape()
        );
        self.buffers
            .consume(p, &self.plan, step, prediction.as_slice_f32()?)
    }
    fn finish(self) -> Fields {
        self.buffers.published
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
    fn resolve(p: &'a GridTransform, q: &GridRequest<'a>) -> Result<(Self, Draws<'a>)> {
        let steps = q.steps;
        let members = q.members;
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
            "iteration count, batch and replica count must be positive"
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
                for &time in times {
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
                let data = floats(
                    "random samples",
                    t,
                    &[steps, batch, members, p.noise_channels],
                )?;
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
    fn fill(&mut self, step: usize, noise: &mut InputBuffer) -> Result<()> {
        let len = noise.shape[0] * noise.shape[1];
        let dst = noise.bytes.as_mut_slice();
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
    grid: InputBuffer,
    global: InputBuffer,
    noise: InputBuffer,
    latest: BTreeMap<&'a String, Feedback<'a>>,
    published: Fields,
}

impl<'a> Buffers<'a> {
    fn new(
        p: &'a GridTransform,
        plan: &Plan<'_>,
        state: &Fields,
        admission: Admission,
    ) -> Result<Self> {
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
                    match &admission {
                        Some((_, a)) => a.zeros(DataType::Float32, shape)?,
                        None => Tensor::zeros(DataType::Float32, shape)?,
                    },
                );
            }
        }
        let mut grid = InputBuffer::new(vec![rows, channels, p.height, p.width])?;
        let global = InputBuffer::new(vec![rows, globals])?;
        let noise = InputBuffer::new(vec![rows, p.noise_channels])?;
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
                let dst = grid.bytes.as_mut_slice();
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
        p: &GridTransform,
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
                            let history =
                                &mut self.grid.bytes.as_mut_slice()[base..][..size * 4 * p.history];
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

fn timestamp(p: &GridTransform, first: i64, index: usize) -> Result<i64> {
    let offset = (index as i128 - p.history as i128) * i128::from(p.step_seconds);
    i64::try_from(i128::from(first) + offset).context("UTC clock outside i64 seconds")
}

fn prepare_clocks(
    p: &GridTransform,
    source: &Forcings<'_>,
    step: usize,
    frames: usize,
    members: usize,
    grid: &mut InputBuffer,
    global: &mut InputBuffer,
) -> Result<()> {
    let plane = p.height * p.width * 4;
    let stride = grid.shape[1] * plane;
    let rows = grid.shape[0];
    let globals = global.shape[1] * 4;
    let grid = grid.bytes.as_mut_slice();
    let global = global.bytes.as_mut_slice();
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

pub(super) fn bind<'a>(
    p: &'a GridTransform,
    inputs: &super::BoundInputs<'a>,
    steps: usize,
    admission: Admission,
) -> Result<Grid<'a>> {
    use super::{Argument, Binding, Usage};
    let get = |role| inputs.0[&role].2;
    let Some(Argument::Fields(state)) = get(Usage::Fields) else {
        anyhow::bail!("missing input fields")
    };

    let forcings = match get(Usage::FirstTimestamp) {
        Some(Argument::Tensor(t)) => {
            ensure!(
                t.dtype == DataType::Int64 && t.shape.len() == 1,
                "{} expects int64 [batch]",
                inputs.0[&Usage::FirstTimestamp].0
            );
            Forcings::Time(t.to_vec_i64())
        }
        _ => {
            let Some(Argument::Fields(values)) = get(Usage::ExternalFeatures) else {
                anyhow::bail!("missing external fields")
            };
            Forcings::Values(values)
        }
    };
    let noise = match get(Usage::RandomSamples) {
        Some(Argument::Tensor(t)) => Noise::Values(t),
        _ => match inputs.0[&Usage::Seed] {
            (_, _, Some(Argument::Count(n))) => Noise::Seed(*n),
            (_, Binding::Seed { default }, _) => Noise::Seed(*default),
            _ => anyhow::bail!("invalid seed binding"),
        },
    };
    let outputs = match get(Usage::OutputSelection) {
        Some(Argument::Names(names)) => Some(names.as_slice()),
        _ => None,
    };
    let last_only = match inputs.0[&Usage::FinalOnly] {
        (_, _, Some(Argument::Flag(flag))) => *flag,
        (_, Binding::FinalOnly { default }, _) => *default,
        _ => anyhow::bail!("invalid publication binding"),
    };
    Grid::new(
        p,
        GridRequest {
            state,
            forcings,
            noise,
            steps,
            members: inputs.count(Usage::Replicas)?,
            outputs,
            last_only,
        },
        admission,
    )
}
