//! Package transport. Input names and bindings come from the admitted metadata.
use super::*;
use crate::thread_owned::{CallError, SpawnError, ThreadOwned};
use nxrt_engine::application::{
    ApplicationIo, ApplicationModel, Argument, Input, Inputs, ScalarKind, TensorEntry,
};
use pyo3::types::PyBool;

/// A model package loaded with nxrt.load(path).
#[pyclass(module = "nxrt", frozen)]
pub(super) struct ModelPackage {
    inner: ThreadOwned<ApplicationModel>,
    io: ApplicationIo,
    description: String,
}

fn worker_error(error: CallError) -> PyErr {
    match error {
        CallError::InUse => PyRuntimeError::new_err(
            "model package is busy, serialize calls or load a second instance",
        ),
        CallError::WorkerLost { panic } => PyRuntimeError::new_err(format!(
            "reload the model package, its worker stopped: {}",
            panic.as_deref().unwrap_or("worker unavailable")
        )),
    }
}

impl ModelPackage {
    pub(super) fn open(
        py: Python<'_>,
        path: std::path::PathBuf,
        limit: Option<&Bound<'_, PyAny>>,
        entry: Option<TensorEntry>,
    ) -> PyResult<Self> {
        let context_limit = limit
            .map(|value| {
                let invalid =
                    || PyValueError::new_err("context_limit must be a positive integer in KV rows");
                if value.is_instance_of::<PyBool>() {
                    return Err(invalid());
                }
                value
                    .extract::<std::num::NonZeroUsize>()
                    .map_err(|_| invalid())
            })
            .transpose()?;
        py.detach(|| {
            let inner = ThreadOwned::new("nxrt-application", move || {
                let config = nxrt_engine::EngineConfig {
                    context_limit,
                    ..Default::default()
                };
                match entry {
                    Some(target) => ApplicationModel::open_tensors(&path, config, target),
                    None => ApplicationModel::open(&path, config),
                }
            })
            .map_err(|e| match e {
                SpawnError::Build(e) => PyValueError::new_err(format!("open model package: {e:#}")),
                other => PyRuntimeError::new_err(format!("application worker failed: {other:?}")),
            })?;
            let (io, doc) = inner
                .with(|s| (s.io().clone(), s.describe_json()))
                .map_err(worker_error)?;
            Ok(Self {
                inner,
                io,
                description: doc.map_err(|e| PyValueError::new_err(e.to_string()))?,
            })
        })
    }
}

fn argument(
    py: Python<'_>,
    np: &Bound<'_, PyModule>,
    name: &str,
    spec: &Input,
    value: &Bound<'_, PyAny>,
) -> PyResult<Argument> {
    let err = |expected: &str| {
        PyValueError::new_err(format!(
            "input {name:?} expects {expected}, inspect model.inputs"
        ))
    };
    Ok(match spec {
        Input::Fields { .. } => {
            let fields = value
                .cast::<PyDict>()
                .map_err(|_| err("a field dictionary"))?;
            Argument::Fields(
                fields
                    .iter()
                    .map(|(k, v)| {
                        let field = k.extract::<String>()?;
                        let tensor = numpy_to_tensor(py, np, &field, &v)?;
                        Ok((field, tensor))
                    })
                    .collect::<PyResult<_>>()?,
            )
        }
        Input::Scalar { dtype, .. } => match *dtype {
            ScalarKind::Bool => Argument::Flag(value.extract().map_err(|_| err("bool"))?),
            ScalarKind::Uint64 if !value.is_instance_of::<PyBool>() => {
                Argument::Count(value.extract().map_err(|_| err("uint64"))?)
            }
            ScalarKind::Names => {
                Argument::Names(value.extract().map_err(|_| err("a list of output names"))?)
            }
            ScalarKind::Uint64 => return Err(err("uint64")),
        },
        Input::Tensor { port, .. } if port.shape.is_empty() => {
            let dtype = numpy_name_to_dtype(&port.dtype).ok_or_else(|| err(&port.dtype))?;
            let array = np.call_method1("asarray", (value,))?;
            if array.getattr("ndim")?.extract::<usize>()? != 0 {
                return Err(err("a scalar"));
            }
            let kind = array
                .getattr("dtype")?
                .getattr("kind")?
                .extract::<String>()?;
            let target = np
                .call_method1("dtype", (&port.dtype,))?
                .getattr("kind")?
                .extract::<String>()?;
            if kind != target
                && !(matches!(kind.as_str(), "i" | "u")
                    && matches!(target.as_str(), "i" | "u" | "f"))
            {
                return Err(err(&port.dtype));
            }
            let scalar = np.call_method1("asarray", (array.call_method0("item")?, &port.dtype))?;
            let bytes = scalar.call_method0("tobytes")?;
            Argument::Tensor(
                Tensor::from_raw(dtype, vec![], bytes.cast::<PyBytes>()?.as_bytes())
                    .map_err(|_| err(&port.dtype))?,
            )
        }
        Input::Array { .. } | Input::Tensor { .. } => {
            Argument::Tensor(numpy_to_tensor(py, np, name, value)?)
        }
    })
}

#[pymethods]
impl ModelPackage {
    /// Inspect logical inputs, defaults, constraints, uses and output geometry.
    fn describe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("json")?
            .call_method1("loads", (&self.description,))
    }
    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.describe(py)?.get_item("inputs")
    }
    #[getter]
    fn outputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.describe(py)?.get_item("outputs")
    }

    /// Run one request using the package's logical input dictionary.
    fn run(&self, py: Python<'_>, inputs: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
        let np = py.import("numpy")?;
        let mut args = Inputs::new();
        for (k, v) in inputs.iter() {
            let name = k.extract::<String>()?;
            let spec = self.io.inputs.get(&name).ok_or_else(|| {
                PyValueError::new_err(format!("unknown input {name:?}, inspect model.inputs"))
            })?;
            args.insert(name.clone(), argument(py, &np, &name, spec, &v)?);
        }
        let results = py
            .detach(|| self.inner.with(move |model| model.run(args)))
            .map_err(worker_error)?
            .map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
        let output = PyDict::new(py);
        for (name, t) in results {
            output.set_item(&name, tensor_to_numpy(py, &np, &name, &t)?)?;
        }
        Ok(output.unbind())
    }
}
