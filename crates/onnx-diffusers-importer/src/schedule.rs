//! Interpret scheduler configuration once. Export consumes the training grid.
//! The numerical inspection API materializes rows only when explicitly requested.
use super::*;
use nxrt_mobius::models::diffusion::policy::schedule::{
    FlowShift, Grid, Prediction, Solver, Spacing,
};

pub struct Schedule {
    pub linear_multistep: bool,
    pub initial_noise_sigma: f32,
    /// Model time, input scale, current state gain and prediction gain.
    pub rows: Vec<[f32; 4]>,
    /// Forward-process gains at each solver coordinate, before model input scaling.
    pub source_noise: Vec<[f32; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Discrete {
    _class_name: String,
    _diffusers_version: Option<String>,
    num_train_timesteps: usize,
    beta_start: f64,
    beta_end: f64,
    beta_schedule: String,
    trained_betas: Option<Vec<f32>>,
    steps_offset: Option<usize>,
    timestep_spacing: Option<String>,
    timestep_type: Option<String>,
    sigma_min: Option<f64>,
    sigma_max: Option<f64>,
    prediction_type: Option<String>,
    set_alpha_to_one: Option<bool>,
    clip_sample: Option<bool>,
    #[serde(rename = "clip_sample_range")]
    _clip_sample_range: Option<f64>,
    #[serde(rename = "dynamic_thresholding_ratio")]
    _threshold_ratio: Option<f64>,
    thresholding: Option<bool>,
    rescale_betas_zero_snr: Option<bool>,
    snr_shift_scale: Option<f64>,
    interpolation_type: Option<String>,
    use_karras_sigmas: Option<bool>,
    use_exponential_sigmas: Option<bool>,
    use_beta_sigmas: Option<bool>,
    final_sigmas_type: Option<String>,
    // Inherited inert fields in the stock SDXL Euler config.
    #[serde(rename = "sample_max_value")]
    _sample_max_value: Option<f32>,
    skip_prk_steps: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Flow {
    _class_name: String,
    _diffusers_version: Option<String>,
    num_train_timesteps: usize,
    shift: f64,
    use_dynamic_shifting: bool,
    #[serde(default)]
    invert_sigmas: bool,
    shift_terminal: Option<f64>,
    #[serde(default)]
    use_karras_sigmas: bool,
    #[serde(default)]
    use_exponential_sigmas: bool,
    #[serde(default)]
    use_beta_sigmas: bool,
    time_shift_type: Option<String>,
    #[serde(default)]
    stochastic_sampling: bool,
    base_image_seq_len: Option<usize>,
    max_image_seq_len: Option<usize>,
    base_shift: Option<f64>,
    max_shift: Option<f64>,
}

impl Schedule {
    #[cfg(test)]
    pub(super) fn start_from_source(&mut self, strength: f64, flow: bool) -> Result<[f32; 2]> {
        // Skipped-PRK PNDM adds one startup evaluation to the requested steps.
        let steps = self.rows.len() - usize::from(self.linear_multistep);
        let keep = if flow {
            let start = (steps as f64 - strength * steps as f64).floor() as usize;
            steps.saturating_sub(start)
        } else {
            (strength * steps as f64).floor() as usize
        };
        ensure!(
            strength <= 1. && keep > 0,
            "edit strength {strength} must be positive, at most 1 and retain at least one of {steps} steps"
        );
        let skip = steps - keep;
        let mix = self.source_noise[skip];
        ensure!(
            mix.iter().all(|v| v.is_finite()),
            "nonfinite edit gains at row {skip}"
        );
        if self.linear_multistep && skip > 0 {
            // At counter 0 the model advances from the actual retained coordinate.
            // Counter 1 always retries from one training stride above its coordinate.
            // When skipping exactly one row both coordinates are the duplicated t1.
            let mut retry = if skip == 1 {
                self.rows[skip] = self.rows[skip + 1];
                self.rows[0]
            } else {
                self.rows[skip]
            };
            retry[0] = self.rows[skip + 1][0];
            self.rows[skip + 1] = retry;
        }
        self.rows.drain(..skip);
        self.source_noise.drain(..skip);
        Ok(mix)
    }
}

impl Inventory {
    /// Deterministic DDIM, discrete Euler, PNDM with skipped PRK, or FLUX flow matching.
    /// For dynamic FLUX shifting pass the packed image sequence length.
    pub fn schedule(&self, steps: usize, packed_tokens: Option<usize>) -> Result<Schedule> {
        Schedule::inspect(self.sampling_grid(steps)?, steps, packed_tokens)
    }

    pub(super) fn sampling_grid(&self, steps: usize) -> Result<Grid> {
        self.components
            .get(&Role::Scheduler)
            .context("missing scheduler")?
            .sampling_grid(steps)
    }
}

pub(super) const DPM: &str = "DPMSolverMultistepScheduler";

/// Python writes the default unbounded lambda cutoff as a bare -Infinity.
/// Accept just that field of the selected built-in scheduler. Never modify
/// the snapshot or relax JSON parsing for other components.
pub(super) fn read_midpoint_config(path: &Path, limits: Limits) -> Result<Value> {
    let bytes = read_bytes(path, limits)?;
    if let Ok(config) = serde_json::from_slice(&bytes) {
        return Ok(config);
    }
    let text = std::str::from_utf8(&bytes)?;
    let (prefix, suffix) = text
        .split_once("-Infinity")
        .context("invalid DPM scheduler JSON")?;
    ensure!(
        prefix
            .trim_end()
            .strip_suffix(':')
            .is_some_and(|s| s.trim_end().ends_with(r#""lambda_min_clipped""#)),
        "only lambda_min_clipped may be -Infinity"
    );
    let mut config: Value = serde_json::from_str(&format!("{prefix}null{suffix}"))?;
    ensure!(
        config.get("lambda_min_clipped") == Some(&Value::Null),
        "invalid lambda_min_clipped"
    );
    config
        .as_object_mut()
        .context("expected scheduler object")?
        .remove("lambda_min_clipped");
    Ok(config)
}

impl Component {
    pub(super) fn midpoint_grid(&self, steps: usize) -> Result<Grid> {
        let mut config = self.config.clone();
        let fields = config
            .as_object_mut()
            .context("expected scheduler object")?;
        for (name, expected) in [
            ("algorithm_type", Value::from("dpmsolver++")),
            ("solver_order", Value::from(2)),
            ("solver_type", Value::from("midpoint")),
            ("euler_at_final", Value::from(false)),
            ("lower_order_final", Value::from(true)),
            ("use_lu_lambdas", Value::from(false)),
            ("use_flow_sigmas", Value::from(false)),
            ("variance_type", Value::Null),
        ] {
            ensure!(
                fields.remove(name).is_none_or(|value| value == expected),
                "unsupported DPM {name}, expected {expected}"
            );
        }
        let mut cfg: Discrete =
            serde_json::from_value(config).context("DPM scheduler_config.json")?;
        ensure!(
            (1..cfg.num_train_timesteps).contains(&steps)
                && steps <= 10000
                && cfg.steps_offset.unwrap_or(0) == 0
                && cfg.timestep_spacing.as_deref().unwrap_or("linspace") == "linspace"
                && cfg.prediction_type.as_deref().unwrap_or("epsilon") == "epsilon",
            "DPM midpoint requires epsilon, linspace and fewer steps than training coordinates"
        );
        cfg.clip_sample.get_or_insert(false);
        cfg.grid(steps, false, false)
    }

    pub(super) fn sampling_grid(&self, steps: usize) -> Result<Grid> {
        ensure!(
            (1..=10000).contains(&steps),
            "expected 1 to 10000 inference steps, got {steps}"
        );
        match self.class.as_str() {
            "PNDMScheduler"
            | "DDIMScheduler"
            | "CogVideoXDDIMScheduler"
            | "EulerDiscreteScheduler" => {
                let mut cfg: Discrete = serde_json::from_value(self.config.clone())
                    .context("scheduler/scheduler_config.json")?;
                let retry = self.class == "PNDMScheduler";
                if retry {
                    ensure!(
                        cfg.skip_prk_steps == Some(true) && steps >= 2,
                        "PNDM requires skip_prk_steps and at least two steps"
                    );
                    cfg.set_alpha_to_one.get_or_insert(false);
                    cfg.clip_sample.get_or_insert(false);
                }
                cfg.grid(steps, self.class == "EulerDiscreteScheduler", retry)
            }
            "FlowMatchEulerDiscreteScheduler" => {
                let cfg: Flow = serde_json::from_value(self.config.clone())
                    .context("scheduler/scheduler_config.json")?;
                cfg.grid()
            }
            other => {
                bail!("{other} is not a supported first-order schedule; select a matching solver")
            }
        }
    }
}

impl Discrete {
    fn grid(&self, steps: usize, euler: bool, retry: bool) -> Result<Grid> {
        let n = self.num_train_timesteps;
        ensure!(
            (steps..=100000).contains(&n)
                && self.beta_start > 0.
                && self.beta_start <= self.beta_end
                && self.beta_end < 1.,
            "invalid beta interval or training length {n}"
        );
        let spacing = match self.timestep_spacing.as_deref().unwrap_or(if euler {
            "linspace"
        } else {
            "leading"
        }) {
            "leading" => Spacing::Leading {
                offset: self.steps_offset.unwrap_or(0),
            },
            "linspace" if !retry => Spacing::Linspace,
            "trailing" if !retry => Spacing::Trailing,
            other => bail!(
                "unsupported timestep spacing {other} for {}",
                self._class_name
            ),
        };
        ensure!(
            self.timestep_type.as_deref().unwrap_or("discrete") == "discrete",
            "expected discrete timesteps"
        );
        let prediction = match self.prediction_type.as_deref().unwrap_or("epsilon") {
            "epsilon" => Prediction::Epsilon,
            "v_prediction" if !retry => Prediction::Velocity,
            other => bail!(
                "unsupported prediction type {other} for {}",
                self._class_name
            ),
        };
        ensure!(
            self.trained_betas.is_none()
                && !self.thresholding.unwrap_or(false)
                && !self.clip_sample.unwrap_or(!euler),
            "expected unclipped schedule without trained betas or thresholding"
        );
        ensure!(
            self.sigma_min.is_none()
                && self.sigma_max.is_none()
                && !self.use_karras_sigmas.unwrap_or(false)
                && !self.use_exponential_sigmas.unwrap_or(false)
                && !self.use_beta_sigmas.unwrap_or(false)
                && self.interpolation_type.as_deref().unwrap_or("linear") == "linear"
                && self.final_sigmas_type.as_deref().unwrap_or("zero") == "zero",
            "unsupported Euler interpolation or sigma schedule"
        );
        let offset = spacing.offset();
        let stride = n / steps;
        ensure!(
            offset < n - (steps - 1) * stride,
            "steps_offset {offset} exceeds the training table"
        );
        let scaled = match self.beta_schedule.as_str() {
            "linear" => false,
            "scaled_linear" => true,
            other => bail!("unsupported beta_schedule {other}"),
        };
        let endpoint = |x: f64| if scaled { x.sqrt() } else { x };
        let a = endpoint(self.beta_start);
        let b = endpoint(self.beta_end);
        let mut product = 1f64;
        let mut alpha: Vec<f64> = (0..n)
            .map(|i| {
                let v = a + (b - a) * i as f64 / (n - 1).max(1) as f64;
                let beta = if scaled { v * v } else { v };
                product *= 1. - beta;
                product
            })
            .collect();
        let shift = if self._class_name == "CogVideoXDDIMScheduler" {
            self.snr_shift_scale.unwrap_or(3.)
        } else {
            ensure!(
                self.snr_shift_scale.is_none(),
                "remove snr_shift_scale from {}",
                self._class_name
            );
            1.
        };
        ensure!(
            shift.is_finite() && shift > 0.,
            "expected positive finite snr_shift_scale, got {shift}"
        );
        if shift != 1. {
            for a in &mut alpha {
                *a /= *a + shift * (1. - *a);
            }
        }
        ensure!(
            alpha
                .iter()
                .all(|&a| a > 0. && (a.sqrt().recip() as f32).is_finite()),
            "nonfinite training coefficients, check scheduler_config.json"
        );
        if self.rescale_betas_zero_snr.unwrap_or(false) {
            ensure!(
                !euler && !retry && prediction == Prediction::Velocity,
                "zero terminal SNR requires DDIM with v_prediction; disable rescale_betas_zero_snr for {}",
                self._class_name
            );
            // Preserve the first signal amplitude and map the last to zero.
            // The grid consumes cumulative alphas directly, so no beta round trip.
            let first = alpha[0].sqrt();
            let last = alpha[n - 1].sqrt();
            ensure!(
                first > last,
                "zero terminal SNR needs distinct signal endpoints; check num_train_timesteps and beta interval"
            );
            let scale = first / (first - last);
            for a in &mut alpha[1..] {
                *a = ((a.sqrt() - last) * scale).powi(2);
            }
            ensure!(
                alpha[n - 2] > 0.,
                "zero terminal SNR collapsed multiple timesteps; check beta interval and shift"
            );
        }
        if self._class_name == DPM {
            return Ok(Grid::DpmMidpoint { alpha });
        }
        let terminal_one = self.set_alpha_to_one.unwrap_or(true);
        let solver = if euler {
            Solver::Euler { prediction }
        } else if retry {
            Solver::Pndm { terminal_one }
        } else {
            Solver::Ddim {
                prediction,
                terminal_one,
            }
        };
        Ok(Grid::Discrete {
            alpha,
            spacing,
            solver,
        })
    }
}

impl Component {
    // Explicit sigmas already include the shift. The scheduler must
    // consume them unchanged and use normalized time for the transformer.
    pub(super) fn explicit_flow(&self, shift: f64) -> Result<Grid> {
        let cfg: Flow = serde_json::from_value(self.config.clone())
            .context("scheduler/scheduler_config.json")?;
        cfg.validate(1)?;
        ensure!(
            cfg.shift == 1. && !cfg.use_dynamic_shifting,
            "explicit sigmas require a neutral scheduler, use shift=1 and disable dynamic shifting"
        );
        let shift = FlowShift::Fixed(shift);
        shift.at(None)?;
        Ok(Grid::Flow { shift })
    }

    pub(super) fn training_flow(&self, normalized: bool) -> Result<Grid> {
        let cfg: Flow = serde_json::from_value(self.config.clone())
            .context("scheduler/scheduler_config.json")?;
        cfg.validate(1000)?;
        ensure!(
            !cfg.use_dynamic_shifting,
            "training-endpoint flow requires a fixed shift"
        );
        FlowShift::Fixed(cfg.shift).at(None)?;
        Ok(Grid::FlowLinspace {
            shift: cfg.shift,
            training_steps: cfg.num_train_timesteps,
            time_scale: if normalized {
                1.
            } else {
                cfg.num_train_timesteps as f32
            },
        })
    }
}

impl Flow {
    fn validate(&self, training: usize) -> Result<()> {
        ensure!(
            !self.invert_sigmas
                && self.shift_terminal.is_none()
                && !self.use_karras_sigmas
                && !self.use_exponential_sigmas
                && !self.use_beta_sigmas
                && !self.stochastic_sampling
                && matches!(self.time_shift_type.as_deref(), None | Some("exponential")),
            "unsupported flow shift, sigma conversion or stochastic sampling"
        );
        ensure!(
            self.num_train_timesteps == training,
            "expected {training} flow training timesteps"
        );
        Ok(())
    }

    fn grid(&self) -> Result<Grid> {
        self.validate(1000)?;

        let shift = if self.use_dynamic_shifting {
            let lo = self
                .base_image_seq_len
                .context("missing base_image_seq_len")?;
            let hi = self
                .max_image_seq_len
                .context("missing max_image_seq_len")?;
            ensure!(hi > lo, "expected increasing image sequence bounds");
            let start = self.base_shift.context("missing base_shift")?;
            let end = self.max_shift.context("missing max_shift")?;
            FlowShift::Exponential {
                base_tokens: lo,
                base: start,
                slope: (end - start) / (hi - lo) as f64,
            }
        } else {
            FlowShift::Fixed(self.shift)
        };
        Ok(Grid::Flow { shift })
    }
}

impl Schedule {
    fn inspect(grid: Grid, steps: usize, packed: Option<usize>) -> Result<Self> {
        let result = match grid {
            Grid::DpmMidpoint { .. } => bail!(
                "midpoint requires the workflow history and cannot be inspected as four gains"
            ),
            Grid::Flow { shift } => Self::flow(shift.at(packed)?, steps, None, 1.),
            Grid::FlowLinspace {
                shift,
                training_steps,
                time_scale,
            } => Self::flow(shift, steps, Some(training_steps), time_scale),
            Grid::Discrete {
                alpha,
                spacing,
                solver,
            } => {
                let mut schedule = Self::discrete(&alpha, spacing, solver, steps);
                if matches!(solver, Solver::Pndm { .. }) {
                    let mut correction = schedule.rows[0];
                    correction[0] = schedule.rows[1][0];
                    schedule.rows.insert(1, correction);
                    schedule.source_noise.insert(1, schedule.source_noise[1]);
                    schedule.linear_multistep = true;
                }
                schedule
            }
        };
        ensure!(
            result.initial_noise_sigma.is_finite()
                && result.rows.iter().flatten().all(|v| v.is_finite()),
            "nonfinite schedule, check scheduler_config.json"
        );
        Ok(result)
    }

    fn discrete(alpha: &[f64], spacing: Spacing, solver: Solver, steps: usize) -> Self {
        let offset = spacing.offset();
        let stride = alpha.len() / steps;
        let time = |i: usize| match spacing {
            Spacing::Linspace => ((i * (alpha.len() - 1)) as f64 / (steps - 1).max(1) as f64)
                .round_ties_even() as usize,
            Spacing::Trailing => {
                (((i + 1) * alpha.len()) as f64 / steps as f64).round_ties_even() as usize - 1
            }
            _ => i * stride + offset,
        };
        let sigma = |t: usize| ((1. - alpha[t]) / alpha[t]).sqrt();
        let euler_point = |i: usize| {
            if spacing == Spacing::Linspace {
                let t = ((i * (alpha.len() - 1)) as f64 / (steps - 1).max(1) as f64) as f32;
                let a = sigma(t.floor() as usize);
                let b = sigma(t.ceil() as usize);
                (t, a + f64::from(t.fract()) * (b - a))
            } else {
                (time(i) as f32, sigma(time(i)))
            }
        };
        let initial_noise_sigma = match solver {
            Solver::Euler { .. } if matches!(spacing, Spacing::Leading { .. }) => {
                sigma(time(steps - 1)).hypot(1.) as f32
            }
            Solver::Euler { .. } => euler_point(steps - 1).1 as f32,
            _ => 1.,
        };
        let mut rows = Vec::with_capacity(steps);
        let mut source_noise = Vec::with_capacity(steps);
        for i in (0..steps).rev() {
            let row = if let Solver::Euler { prediction } = solver {
                let (t, s) = euler_point(i);
                source_noise.push([1., s as f32]);
                let next = if i == 0 { 0. } else { euler_point(i - 1).1 };
                let scale = s.hypot(1.).recip();
                let (gain, delta) = match prediction {
                    Prediction::Velocity => ((1. + s * next) / (1. + s * s), (next - s) * scale),
                    Prediction::Epsilon => (1., next - s),
                };
                [t, scale as f32, gain as f32, delta as f32]
            } else {
                let t = time(i);
                let (a, s) = (alpha[t].sqrt(), (1. - alpha[t]).sqrt());
                source_noise.push([a as f32, s as f32]);
                let prev = if t >= stride {
                    alpha[t - stride]
                } else if solver.terminal_one() {
                    1.
                } else {
                    alpha[0]
                };
                let (p, q) = (prev.sqrt(), (1. - prev).sqrt());
                let (gain, delta) = match solver.prediction() {
                    Prediction::Velocity => (a * p + s * q, a * q - s * p),
                    Prediction::Epsilon => (p / a, q - (p / a) * s),
                };
                [t as f32, 1., gain as f32, delta as f32]
            };
            rows.push(row);
        }
        Schedule {
            linear_multistep: false,
            initial_noise_sigma,
            source_noise,
            rows,
        }
    }

    fn flow(shift: f64, steps: usize, training: Option<usize>, time_scale: f32) -> Self {
        // FluxPipeline passes linspace(1, 1 / steps, steps) explicitly and
        // divides scheduler timesteps by 1000 before calling the transformer.
        let sigma = |k: usize| {
            if k == 0 {
                return 0.;
            }
            let u = match training {
                Some(n) if steps > 1 => {
                    let end = shift / (n as f64 - 1. + shift);
                    end + (1. - end) * (k - 1) as f64 / (steps - 1) as f64
                }
                _ => k as f64 / steps as f64,
            };
            (shift * u / (1. - u + shift * u)) as f32
        };
        let rows = (1..=steps)
            .rev()
            .map(|k| [sigma(k) * time_scale, 1., 1., sigma(k - 1) - sigma(k)])
            .collect();
        Schedule {
            linear_multistep: false,
            initial_noise_sigma: 1.,
            source_noise: (1..=steps)
                .rev()
                .map(|k| {
                    let s = sigma(k);
                    [1. - s, s]
                })
                .collect(),
            rows,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn leading_schedules_match_diffusers() {
        // Diffusers 0.35.2, step on state [1,0] with prediction [0,1].
        // The output gives the two gains independently.
        for (euler, initial, expected) in [
            (
                false,
                1.,
                [
                    [751., 1., 2.2215898, -1.3073404],
                    [501., 1., 1.5633925, -0.758601],
                    [251., 1., 1.2186983, -0.6565241],
                    [1., 1., 1.0004276, -0.0121418],
                ],
            ),
            (
                true,
                4.236414,
                [
                    [751., 0.2360487, 1., -2.4930053],
                    [501., 0.5244033, 1., -0.9252944],
                    [251., 0.8198483, 1., -0.6570841],
                    [1., 0.9991477, 1., -0.0413145],
                ],
            ),
        ] {
            let mut cfg:Discrete=serde_json::from_value(json!({"_class_name":if euler{"EulerDiscreteScheduler"}else{"DDIMScheduler"},"num_train_timesteps":1000,"beta_start":0.00085,"beta_end":0.012,"beta_schedule":"scaled_linear","steps_offset":1,"set_alpha_to_one":false,"clip_sample":false,"timestep_spacing":"leading"})).unwrap();
            let schedule = Schedule::inspect(cfg.grid(4, euler, false).unwrap(), 4, None).unwrap();
            assert!((schedule.initial_noise_sigma - initial).abs() < 1e-5);
            assert_eq!(schedule.rows.len(), 4);
            for (a, b) in schedule
                .rows
                .into_iter()
                .flatten()
                .zip(expected.into_iter().flatten())
            {
                assert!((a - b).abs() < 1e-5, "euler={euler}: {a} vs {b}");
            }
            assert!(cfg.grid(1000, euler, false).is_err());
            cfg.prediction_type = Some("unknown".into());
            assert!(cfg.grid(4, euler, false).is_err());
        }
    }

    // Diffusers 0.35.2 DDIMScheduler.step on state and prediction basis vectors.
    fn check_ddim_spacing(
        spacing: &str,
        terminal_one: bool,
        expected: [(f32, f32, f32); 7],
    ) -> Result<()> {
        let cfg: Discrete = serde_json::from_value(json!({
            "_class_name":"DDIMScheduler","num_train_timesteps":1000,
            "beta_start":0.00085,"beta_end":0.012,"beta_schedule":"linear",
            "steps_offset":1,"clip_sample":false,"set_alpha_to_one":terminal_one,
            "timestep_spacing":spacing
        }))?;
        assert!(cfg.grid(7, false, true).is_err());
        let result = Schedule::inspect(cfg.grid(7, false, false)?, 7, None)?;
        assert_eq!(result.rows.len(), expected.len());
        for (row, (t, state, estimate)) in result.rows.iter().zip(expected) {
            assert_eq!(row[..2], [t, 1.]);
            assert!((row[2] - state).abs() < 2e-6);
            assert!((row[3] - estimate).abs() < 2e-6);
        }
        Ok(())
    }

    #[test]
    fn ddim_linspace_uses_rounded_times_and_fixed_previous_stride() -> Result<()> {
        check_ddim_spacing(
            "linspace",
            false,
            [
                (999., 2.2269604, -1.2291245),
                (832., 1.9482371, -0.9577662),
                (666., 1.7061887, -0.73663765),
                (500., 1.494582, -0.5686328),
                (333., 1.3085009, -0.45503932),
                (166., 1.1458724, -0.42488724),
                (0., 1., 0.),
            ],
        )
    }

    #[test]
    fn ddim_trailing_uses_fixed_stride_even_when_the_last_prior_is_zero() -> Result<()> {
        // The last point is 142, so its prior is alpha[0], not final_alpha_cumprod.
        check_ddim_spacing(
            "trailing",
            true,
            [
                (999., 2.2269604, -1.2291245),
                (856., 1.9860063, -0.9938622),
                (713., 1.7714494, -0.79402685),
                (570., 1.5803626, -0.6328112),
                (428., 1.4112699, -0.5127854),
                (285., 1.2594949, -0.43336064),
                (142., 1.1242472, -0.4854144),
            ],
        )
    }

    #[test]
    fn default_euler_interpolates_sigmas() -> Result<()> {
        // Diffusers 0.35.2 EulerDiscreteScheduler.set_timesteps(6).
        let cfg: Discrete = serde_json::from_value(json!({
            "_class_name":"EulerDiscreteScheduler","num_train_timesteps":1000,
            "beta_start":0.00085,"beta_end":0.012,"beta_schedule":"linear",
            "steps_offset":1
        }))?;
        let schedule = Schedule::inspect(cfg.grid(6, true, false)?, 6, None)?;
        let sigmas = [
            25.146116_f32,
            8.368282,
            3.390031,
            1.5627313,
            0.6959802,
            0.029167533,
            0.,
        ];
        for (i, t) in [999., 799.2, 599.4, 399.6, 199.8, 0.]
            .into_iter()
            .enumerate()
        {
            let row = schedule.rows[i];
            assert_eq!(row[0], t);
            assert!((row[1] - sigmas[i].hypot(1.).recip()).abs() < 2e-6);
            assert!((row[3] - (sigmas[i + 1] - sigmas[i])).abs() < 2e-5);
        }
        let single = Schedule::inspect(cfg.grid(1, true, false)?, 1, None)?;
        assert!((single.initial_noise_sigma - sigmas[5]).abs() < 2e-6);
        Ok(())
    }

    #[test]
    fn trailing_euler_matches_diffusers() -> Result<()> {
        // Diffusers 0.35.2 EulerDiscreteScheduler.from_pretrained on SD 1.5.
        let cfg: Discrete = serde_json::from_value(json!({
            "_class_name":"EulerDiscreteScheduler","num_train_timesteps":1000,
            "beta_start":0.00085,"beta_end":0.012,"beta_schedule":"linear",
            "steps_offset":1,"timestep_spacing":"trailing","timestep_type":"discrete",
            "sigma_min":null,"sigma_max":null,"clip_sample":false
        }))?;
        let ddim = Schedule::inspect(cfg.grid(4, false, false)?, 4, None)?;
        let schedule = Schedule::inspect(cfg.grid(4, true, false)?, 4, None)?;
        assert_eq!(ddim.initial_noise_sigma, 1.);
        for (a, b) in ddim.rows.iter().zip(&schedule.rows) {
            assert_eq!(a[0], b[0]);
            assert_ne!(a[1..], b[1..]);
        }
        let sigmas = [25.146116_f32, 6.5572124, 2.2759624, 0.86702025, 0.];
        assert!((schedule.initial_noise_sigma - sigmas[0]).abs() < 2e-5);
        for (i, row) in schedule.rows.iter().enumerate() {
            assert_eq!(row[0], (999 - 250 * i) as f32);
            assert!((row[1] - sigmas[i].hypot(1.).recip()).abs() < 2e-6);
            assert!((row[3] - (sigmas[i + 1] - sigmas[i])).abs() < 2e-5);
        }
        let ties = Schedule::inspect(cfg.grid(16, true, false)?, 16, None)?;
        assert_eq!(ties.rows[1][0], 937.);
        assert_eq!(ties.rows[3][0], 811.);
        Ok(())
    }

    #[test]
    fn flux_uses_explicit_pipeline_sigmas_and_model_time() {
        let mut cfg:Flow=serde_json::from_value(json!({"_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1000,"shift":3.0,"use_dynamic_shifting":false,"base_image_seq_len":256,"max_image_seq_len":4096,"base_shift":0.5,"max_shift":1.15})).unwrap();
        let schedule = Schedule::inspect(cfg.grid().unwrap(), 4, None).unwrap();
        for (row, (sigma, delta)) in
            schedule
                .rows
                .iter()
                .zip([(1., -0.1), (0.9, -0.15), (0.75, -0.25), (0.5, -0.5)])
        {
            assert_eq!(row[..3], [sigma, 1., 1.]);
            assert!((row[3] - delta).abs() < 1e-6);
        }
        cfg.use_dynamic_shifting = true;
        assert!(Schedule::inspect(cfg.grid().unwrap(), 2, None).is_err());
        let rows = Schedule::inspect(cfg.grid().unwrap(), 2, Some(256))
            .unwrap()
            .rows;
        assert!((rows[1][0] - 0.62245935).abs() < 1e-6);
        assert_eq!(rows[1][0], -rows[1][3]);
    }
}

#[cfg(test)]
mod request_tests {
    use super::*;
    use nxrt_session::{InferenceSession, Tensor};
    use std::sync::Arc;

    #[test]
    fn edit_validates_the_full_grid_across_stride_changes() -> Result<()> {
        // With 12 training entries and offset 2, six steps reach index
        // 12 while both five and seven steps fit. Editing hides the top.
        let source = Component {
            class: "DDIMScheduler".into(),
            config_path: Default::default(),
            config: serde_json::json!({
                "_class_name":"DDIMScheduler", "num_train_timesteps":12,
                "beta_start":0.00085, "beta_end":0.012, "beta_schedule":"linear",
                "steps_offset":2, "clip_sample":false
            }),
        };
        let graph = source.sampling_grid(5)?.build(
            nxrt_mobius::builder::Limits {
                max_nodes: 256,
                max_inline_bytes: 65536,
            },
            Some(0.5),
        )?;
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
            .build()?;
        for n in (2..=12).chain([5, 6, 7]) {
            let steps = Tensor::from_i64(&[], &[n])?;
            let result = session.run(&[("steps", &steps)]);
            let valid = source.sampling_grid(n as usize).is_ok();
            assert_eq!(result.is_ok(), valid, "{n} steps");
            if valid {
                assert_eq!(result?[1].to_vec_i64(), [n / 2]);
            }
        }
        Ok(())
    }

    #[test]
    fn flow_training_endpoints_match_diffusers() -> Result<()> {
        let grid = || Grid::FlowLinspace {
            shift: 3.,
            training_steps: 1000,
            time_scale: 1000.,
        };
        let graph = grid().build(
            nxrt_mobius::builder::Limits {
                max_nodes: 256,
                max_inline_bytes: 65536,
            },
            None,
        )?;
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
            .build()?;
        // Diffusers 0.35.2 FlowMatchEulerDiscreteScheduler.set_timesteps without explicit sigmas.
        for expected in [
            vec![1000., 900.3591, 751.1211, 502.98505, 8.928572],
            vec![1000.],
            vec![1000., 8.928572],
        ] {
            let n = expected.len();
            let steps = Tensor::from_i64(&[], &[n as i64])?;
            let output = session.run(&[("steps", &steps)])?;
            let reference = Schedule::inspect(grid(), n, None)?;
            let rows = output[0].to_vec_f32();
            assert_eq!(rows.len(), n * 4);
            for (i, row) in rows.chunks_exact(4).enumerate() {
                assert!((row[0] - expected[i]).abs() < 0.0002);
                assert_eq!(row[1..3], [1., 1.]);
                let next = expected.get(i + 1).copied().unwrap_or(0.);
                assert!((row[3] - (next - expected[i]) / 1000.).abs() < 2e-7);
                assert!((row[3] - reference.rows[i][3]).abs() < 2e-7);
            }
        }
        // SD3 truncates the skipped prefix. Five steps at 0.5 retain
        // three coordinates, with source mixing at the first retained sigma.
        let mut edited = InferenceSession::builder()
            .model_graph(
                grid().build_with_geometry(
                    nxrt_mobius::builder::Limits {
                        max_nodes: 256,
                        max_inline_bytes: 65536,
                    },
                    Some(
                        nxrt_mobius::models::diffusion::policy::schedule::EditStrength::Request {
                            default: 0.25,
                        },
                    ),
                    None,
                )?,
                Arc::new(nxrt_loader::WeightStore::new()),
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
            .build()?;
        let steps = Tensor::from_i64(&[], &[5])?;
        let strength = Tensor::from_f32(&[], &[0.5])?;
        let output = edited.run(&[("steps", &steps), ("strength", &strength)])?;
        let rows = output[0].to_vec_f32();
        assert_eq!(rows.len(), 12);
        for (row, t) in rows.chunks_exact(4).zip([751.1211, 502.98505, 8.928572]) {
            assert!((row[0] - t).abs() < 0.0002);
        }
        assert!((output[3].to_vec_f32()[0] - 0.2488789).abs() < 2e-7);
        assert!((output[4].to_vec_f32()[0] - 0.7511211).abs() < 2e-7);
        Ok(())
    }

    #[test]
    fn velocity_coefficients_match_diffusers() -> Result<()> {
        // Diffusers 0.35.2 scale_model_input and step on the two basis vectors.
        // Interior points distinguish the model grid from the update stride.
        for (name, spacing, expected) in [
            (
                "DDIMScheduler",
                "leading",
                [499., 1., 0.96499074, -0.262284],
            ),
            (
                "DDIMScheduler",
                "trailing",
                [666., 1., 0.9751539, -0.22152856],
            ),
            (
                "DDIMScheduler",
                "linspace",
                [599., 1., 0.9706694, -0.24041834],
            ),
            (
                "EulerDiscreteScheduler",
                "leading",
                [499., 0.5269435, 0.6952256, -0.35860017],
            ),
            (
                "EulerDiscreteScheduler",
                "trailing",
                [666., 0.32416102, 0.5996834, -0.42316675],
            ),
            (
                "EulerDiscreteScheduler",
                "linspace",
                [599.4, 0.4017007, 0.5891423, -0.44864675],
            ),
        ] {
            let source = discrete_source(name, spacing, "v_prediction");
            let rows = Schedule::inspect(source.sampling_grid(6)?, 6, None)?.rows;
            for (a, b) in rows[2].iter().zip(expected) {
                assert!((a - b).abs() < 2e-6, "{name} {spacing}: {a} vs {b}");
            }
        }
        assert!(
            discrete_source("PNDMScheduler", "leading", "v_prediction")
                .sampling_grid(6)
                .is_err()
        );
        Ok(())
    }

    fn discrete_source(name: &str, spacing: &str, prediction: &str) -> Component {
        Component {
            class: name.into(),
            config_path: Default::default(),
            config: serde_json::json!({
                "_class_name":name,"num_train_timesteps":1000,"beta_start":0.00085,"beta_end":0.012,
                "beta_schedule":"scaled_linear","steps_offset":1,"set_alpha_to_one":false,
                "clip_sample":false,"skip_prk_steps":true,"timestep_spacing":spacing,"prediction_type":prediction
            }),
        }
    }

    fn zero_snr(name: &str) -> Component {
        let mut source = discrete_source(name, "trailing", "v_prediction");
        source.config["rescale_betas_zero_snr"] = true.into();
        source.config["set_alpha_to_one"] = true.into();
        source.config["steps_offset"] = 0.into();
        source
    }

    #[test]
    fn velocity_ddim_preserves_shift_before_zero_terminal_snr() -> Result<()> {
        // Diffusers 0.44.0 step on the sample and velocity basis vectors.
        for (name, expected) in [
            (
                "CogVideoXDDIMScheduler",
                [
                    [0.9988345, -0.048266366],
                    [0.9879282, -0.1549124],
                    [0.81836605, -0.5746973],
                ],
            ),
            (
                "DDIMScheduler",
                [
                    [0.9963696, -0.08513255],
                    [0.97550255, -0.21998778],
                    [0.92155117, -0.38825694],
                ],
            ),
        ] {
            let mut src = zero_snr(name);
            if name == "CogVideoXDDIMScheduler" {
                src.config["snr_shift_scale"] = 3.into();
            }
            let schedule = Schedule::inspect(src.sampling_grid(7)?, 7, None)?;
            assert_eq!(schedule.source_noise[0], [0., 1.]);
            for (i, pair) in [0, 3, 6].into_iter().zip(expected) {
                for (actual, want) in schedule.rows[i][2..].iter().zip(pair) {
                    assert!(
                        (actual - want).abs() < 2e-6,
                        "{name} row {i}: {actual} vs {want}"
                    );
                }
            }
            src.config["prediction_type"] = "epsilon".into();
            assert!(src.sampling_grid(7).is_err());
        }
        let mut src = zero_snr("CogVideoXDDIMScheduler");
        src.config["snr_shift_scale"] = 1.into();
        assert_eq!(
            Schedule::inspect(src.sampling_grid(7)?, 7, None)?.rows,
            Schedule::inspect(zero_snr("DDIMScheduler").sampling_grid(7)?, 7, None)?.rows
        );
        src.config["snr_shift_scale"] = 0.into();
        assert!(src.sampling_grid(7).is_err());
        assert!(zero_snr("EulerDiscreteScheduler").sampling_grid(7).is_err());
        Ok(())
    }

    #[test]
    fn dynamic_rows_match_each_complete_schedule() -> Result<()> {
        let mut sources = vec![
            zero_snr("DDIMScheduler"),
            zero_snr("CogVideoXDDIMScheduler"),
            discrete_source("PNDMScheduler", "leading", "epsilon"),
            Component {
                class: "FlowMatchEulerDiscreteScheduler".into(),
                config_path: Default::default(),
                config: serde_json::json!({"_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1000,"shift":1.0,"use_dynamic_shifting":true,"base_shift":0.5,"max_shift":1.15,"base_image_seq_len":256,"max_image_seq_len":4096}),
            },
        ];
        for name in ["DDIMScheduler", "EulerDiscreteScheduler"] {
            for spacing in ["leading", "linspace", "trailing"] {
                for prediction in ["epsilon", "v_prediction"] {
                    sources.push(discrete_source(name, spacing, prediction));
                }
            }
        }
        for source in sources {
            let name = source.class.as_str();
            let flow = name.starts_with("Flow");
            let spacing = source.config["timestep_spacing"]
                .as_str()
                .unwrap_or("leading");
            let profile = |n| source.sampling_grid(n);
            let limits = nxrt_mobius::builder::Limits {
                max_nodes: 256,
                max_inline_bytes: 65536,
            };
            let overrides = profile(7)?.build_with_geometry(
                limits,
                Some(
                    nxrt_mobius::models::diffusion::policy::schedule::EditStrength::Request {
                        default: 0.29,
                    },
                ),
                None,
            )?;
            let mut edited = InferenceSession::builder()
                .model_graph(overrides, Arc::new(nxrt_loader::WeightStore::new()))
                .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
                .build()?;
            let mut run = |steps: i64, value: f32, h: usize, w: usize| -> Result<_> {
                let n = Tensor::from_i64(&[], &[steps])?;
                let strength = Tensor::from_f32(&[], &[value])?;
                Ok(if flow {
                    let latent = Tensor::from_f32(&[1, 1, h, w], &vec![0.; h * w])?;
                    edited.run(&[("steps", &n), ("strength", &strength), ("latent", &latent)])
                } else {
                    edited.run(&[("steps", &n), ("strength", &strength)])
                }?)
            };
            if spacing != "leading" {
                run(1000, 0.5, 32, 32)?;
                let first = if spacing == "linspace" { 0. } else { 999. };
                assert_eq!(run(1, 1., 32, 32)?[0].to_vec_f32()[0], first);
                assert!(run(1001, 0.5, 32, 32).is_err());
            } else if !flow {
                // The retained suffix fits, but the full schedule starts
                // beyond the training table. Reject before slicing.
                assert!(profile(1000).is_err());
                assert!(run(1000, 0.5, 32, 32).is_err(), "{name}");
                assert!(profile(999).is_ok());
                run(999, 0.5, 32, 32)?;
            }
            // Diffusers 0.35.2 get_timesteps, SD/SDXL vs FLUX. Include the
            // f64 default boundary (0.29f32 * 100 rounds up to exactly 29).
            for (steps, value, discrete_keep, flow_keep) in [
                (100, 0.29, 28, 29),
                (5, 0.8, 4, 4),
                (2, 1., 2, 2),
                (7, 0.2, 1, 2),
                (7, 0.6, 4, 5),
                (5, 0.1, 0, 1),
                (100, 0.29, 28, 29),
            ] {
                let keep = if flow { flow_keep } else { discrete_keep };
                let result = run(steps, value, 32, 32);
                if keep == 0 {
                    assert!(result.is_err());
                    continue;
                }
                let result = result?;
                let expected = keep + usize::from(name == "PNDMScheduler");
                assert_eq!(result[0].shape, [expected, 4], "{name}");
                assert_eq!(result[1].to_vec_i64(), [expected as i64]);
            }
            if flow {
                // Diffusers 0.35.2 FlowMatchEulerDiscreteScheduler.scale_noise
                // after get_timesteps, mu=0.5, source=0.25 and noise=-0.5.
                for (steps, strength, first_time, initial) in [
                    (7, 0.2, 0.39740473, -0.048053548),
                    (7, 0.6, 0.8047562, -0.35356718),
                    (5, 0.1, 0.29187512, 0.031093657),
                    (100, 0.29, 0.40242186, -0.05181639),
                ] {
                    let result = run(steps, strength, 32, 32)?;
                    let mixed = 0.25 * result[3].to_vec_f32()[0] - 0.5 * result[4].to_vec_f32()[0];
                    assert!((result[0].to_vec_f32()[0] - first_time).abs() < 2e-6);
                    assert!((mixed - initial).abs() < 2e-6);
                }
            }
            for value in [0., -1., 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(run(5, value, 32, 32).is_err(), "{name} {value}");
            }
            for strength in [None, Some(0.8), Some(0.6), Some(0.2)] {
                let graph = profile(7)?.build(limits, strength)?;
                let mut session = InferenceSession::builder()
                    .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
                    .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
                    .build()?;
                if flow {
                    let steps = Tensor::from_i64(&[], &[7])?;
                    for (h, w) in [(31, 32), (32, 33)] {
                        let invalid = Tensor::from_f32(&[1, 1, h, w], &vec![0.; h * w])?;
                        assert!(
                            session
                                .run(&[("steps", &steps), ("latent", &invalid)])
                                .is_err()
                        );
                    }
                }
                for (steps, h, w) in [
                    (6, 32, 32),
                    (5, 32, 32),
                    (7, 48, 64),
                    (16, 64, 64),
                    (20, 128, 128),
                    (5, 32, 32),
                ] {
                    let mut reference = Schedule::inspect(profile(steps)?, steps, Some(h * w / 4))?;
                    let mix = strength
                        .map(|s| reference.start_from_source(s, flow))
                        .transpose()?;
                    let n = Tensor::from_i64(&[], &[steps as i64])?;
                    let result = if flow {
                        let latent = Tensor::from_f32(&[2, 3, h, w], &vec![0.; 6 * h * w])?;
                        session.run(&[("steps", &n), ("latent", &latent)])?
                    } else {
                        session.run(&[("steps", &n)])?
                    };
                    if let Some(value) = strength {
                        let actual = run(steps as i64, value as f32, h, w)?;
                        for index in [0, 2, 3, 4] {
                            assert_eq!(
                                actual[index].to_vec_f32(),
                                result[index].to_vec_f32(),
                                "{name} at {value} and {steps} steps"
                            );
                        }
                    }
                    if flow && strength.is_none() {
                        // Independent Diffusers sigma formula with the two source anchors.
                        let mu = 0.5 + ((h * w / 4) as f64 - 256.) * (1.15 - 0.5) / (4096. - 256.);
                        for (i, row) in result[0].to_vec_f32().chunks_exact(4).enumerate() {
                            let sigma = 1. - i as f64 / steps as f64;
                            let expected = mu.exp() / (mu.exp() + (1. / sigma - 1.));
                            assert!((f64::from(row[0]) - expected).abs() < 2e-6);
                        }
                    }
                    let rows = &reference.rows;
                    assert_eq!(result[0].shape, [rows.len(), 4]);
                    assert_eq!(result[1].to_vec_i64(), [rows.len() as i64]);
                    let check = |x: f32, y: f32| {
                        assert!(
                            (x - y).abs() < 2e-6 * (1. + y.abs()),
                            "{name} {steps} {strength:?}: {x} vs {y}"
                        )
                    };
                    for (x, &y) in result[0]
                        .to_vec_f32()
                        .into_iter()
                        .zip(rows.iter().flatten())
                    {
                        check(x, y);
                    }
                    if let Some([a, b]) = mix {
                        check(result[3].to_vec_f32()[0], a);
                        check(result[4].to_vec_f32()[0], b);
                    } else {
                        check(result[2].to_vec_f32()[0], reference.initial_noise_sigma);
                    }
                }
            }
        }
        Ok(())
    }
}
