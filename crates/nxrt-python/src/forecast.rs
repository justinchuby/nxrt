//! Python transport for the engine's grid forecast request.
use super::*;
use nxrt_engine::forecast::{Fields, Forcings, ForecastRequest, ForecastSession as Native, Noise};

/// Load a physical grid forecast from a model package directory or archive.
#[pyclass(module = "nxrt", frozen)]
pub(super) struct ForecastSession {
    inner: std::sync::Mutex<Native>,
}

fn fields(
    py: Python<'_>,
    np: &Bound<'_, PyModule>,
    values: &Bound<'_, PyDict>,
) -> PyResult<Fields> {
    values
        .iter()
        .map(|(k, v)| {
            let name = k.extract::<String>()?;
            let t = numpy_to_tensor(py, np, &name, &v)?;
            Ok((name, t))
        })
        .collect()
}

#[pymethods]
impl ForecastSession {
    #[new]
    fn new(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let session = py
            .detach(|| Native::open(&path, RtSession::builder()))
            .map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
        Ok(Self {
            inner: std::sync::Mutex::new(session),
        })
    }

    /// Ordered physical fields, pressure levels, cadence, transform and defaults.
    fn describe(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let json = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("forecast lock poisoned"))?
            .describe_json()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(py.import("json")?.call_method1("loads", (json,))?.unbind())
    }

    /// Supply first target UTC seconds per batch or all external forcings.
    /// Explicit noise uses [steps, batch, members, channels]. Output axes
    /// are [time, batch, member, (pressure), latitude, longitude].
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(state, *, seconds_since_epoch=None, forcings=None, steps=None, members=None, seed=None, noise=None, outputs=None, last_only=false))]
    fn run(
        &self,
        py: Python<'_>,
        state: &Bound<'_, PyDict>,
        seconds_since_epoch: Option<Vec<i64>>,
        forcings: Option<&Bound<'_, PyDict>>,
        steps: Option<usize>,
        members: Option<usize>,
        seed: Option<u64>,
        noise: Option<&Bound<'_, PyAny>>,
        outputs: Option<Vec<String>>,
        last_only: bool,
    ) -> PyResult<Py<PyDict>> {
        let np = py.import("numpy")?;
        let forcing_values = forcings.map(|v| fields(py, &np, v)).transpose()?;
        let forcings = match (seconds_since_epoch.as_deref(), forcing_values.as_ref()) {
            (Some(t), None) => Forcings::Time(t),
            (None, Some(f)) => Forcings::Values(f),
            _ => {
                return Err(PyValueError::new_err(
                    "supply either seconds_since_epoch or forcings",
                ));
            }
        };
        let values = noise
            .map(|v| numpy_to_tensor(py, &np, "noise", v))
            .transpose()?;
        let noise = match (seed, values.as_ref()) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err("choose seed or explicit noise"));
            }
            (None, Some(v)) => Noise::Values(v),
            (s, None) => Noise::Seed(s.unwrap_or(0)),
        };
        let state = fields(py, &np, state)?;
        let request = ForecastRequest {
            state: &state,
            forcings,
            noise,
            steps,
            members,
            outputs: outputs.as_deref(),
            last_only,
        };
        let result = py.detach(|| {
            self.inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("forecast lock poisoned"))?
                .run(request)
                .map_err(|e| PyValueError::new_err(format!("{e:#}")))
        })?;
        let output = PyDict::new(py);
        for (name, t) in result {
            output.set_item(&name, tensor_to_numpy(py, &np, &name, &t)?)?;
        }
        Ok(output.unbind())
    }
}
