//! Run the published program by name and inspect actual component invocation counts.
use super::*;
use nxrt_engine::application::{ApplicationModel, Argument, TensorEntry};
use nxrt_metadata::program::Names;
use nxrt_model_io::program::Product;
use nxrt_session::Tensor as CpuTensor;
#[derive(Default)]
pub(super) struct Request {
    pub(super) text: Option<String>,
    negative: Option<String>,
    pub(super) inputs: Names<Tensor>,
}
impl Request {
    pub(super) fn text(text: String) -> Self {
        Self {
            text: Some(text),
            ..Default::default()
        }
    }
    pub(super) fn with_input(mut self, key: &str, value: Tensor) -> Self {
        self.inputs.insert(key.into(), value);
        self
    }
    pub(super) fn with_negative_prompt(mut self, text: &str) -> Self {
        self.negative = Some(text.into());
        self
    }
}
pub(super) fn tokens(root: &Path, options: TokenPipelineOptions) -> Result<Product> {
    let DiffusersExport::Program(model) =
        crate::import_token_pipeline(root, Arc::new(Admission), options)?
    else {
        panic!("expected token programs")
    };
    Ok(*model)
}

pub(super) struct Sampler {
    path: std::path::PathBuf,
    apps: Names<ApplicationModel>,
    prompts: Names<Vec<String>>,
    calls: Names<u64>,
    reachable: Names<std::collections::BTreeSet<String>>,
}
pub(super) fn sampler(dir: &Path, model: Product) -> Result<Sampler> {
    check_components(&model);
    let path = dir.join("bundle");
    nxrt_model_io::program::write(&model, &path, ModelFormat::Binary, WeightExport::External)?;
    let meta = model.metadata().unwrap();
    let mut prompts: Names<Vec<String>> = Names::new();
    for (name, view) in &meta.declaration().document().interfaces {
        if view.contract.as_deref() == Some(nxrt_metadata::program::prompts::CONTRACT) {
            prompts
                .entry(view.program.clone().unwrap())
                .or_default()
                .push(name.clone());
        }
    }
    let mut reachable = Names::new();
    for name in meta.declaration().document().programs.keys() {
        let ids = &meta.program(name)?.components;
        reachable.insert(
            name.clone(),
            ids.iter()
                .map(|id| meta.components()[id.0].0.clone())
                .collect(),
        );
    }
    Ok(Sampler {
        reachable,
        path,
        apps: Names::new(),
        prompts,
        calls: meta
            .components()
            .iter()
            .map(|(k, _)| (k.clone(), 0))
            .collect(),
    })
}
impl Sampler {
    pub(super) fn component_invocations(&self) -> &Names<u64> {
        &self.calls
    }
    pub(super) fn run(&mut self, r: Request) -> Result<Tensor> {
        self.named(None, r)
    }
    pub(super) fn named(&mut self, prefix: Option<&str>, r: Request) -> Result<Tensor> {
        let result = self.call(prefix, r)?;
        let image = &result.values["image"];
        Ok(Tensor::from_slice_f32(
            &image.to_vec_f32(),
            &image.shape.iter().map(|&n| n as i64).collect::<Vec<_>>(),
        )?)
    }
    pub(super) fn call(
        &mut self,
        prefix: Option<&str>,
        r: Request,
    ) -> Result<nxrt_engine::pipeline::program::Committed> {
        let source = if r.inputs.contains_key("seed") {
            "seeded"
        } else {
            "supplied"
        };
        let key = prefix.map_or_else(|| source.into(), |name| format!("{name}_{source}"));
        self.invoke(key, r)
    }

    pub(super) fn graph(&mut self, request: Request) -> Result<Names<Tensor>> {
        self.invoke("main".into(), request)?
            .values
            .into_iter()
            .map(|(name, t)| {
                let shape = t
                    .shape
                    .iter()
                    .map(|&n| i64::try_from(n))
                    .collect::<Result<Vec<_>, _>>()?;
                let value =
                    Tensor::from_raw_bytes(t.try_as_host_bytes()?.to_vec(), &shape, t.dtype)?;
                Ok((name, value))
            })
            .collect()
    }

    fn invoke(
        &mut self,
        key: String,
        r: Request,
    ) -> Result<nxrt_engine::pipeline::program::Committed> {
        let target = TensorEntry::Program(key.clone());
        if !self.apps.contains_key(&key) {
            let mut config = EngineConfig::default();
            let requested = if let Some(file) = std::env::var_os("NXRT_DIFFUSERS_TEST_ROUTES") {
                let mut routes =
                    nxrt_engine::native_decode::WorkflowPlugins::from_file(Path::new(&file))?;
                ensure!(routes.default.is_none(), "use named inventory test routes");
                routes
                    .components
                    .retain(|id, _| self.reachable[&key].contains(id));
                let names = routes.components.keys().cloned().collect::<Vec<_>>();
                ensure!(
                    names.iter().any(|id| id == "unet" || id == "transformer"),
                    "select a denoiser route for {key}"
                );
                config.host_placement = Some(Arc::new(routes));
                Some(names)
            } else {
                None
            };
            let app = ApplicationModel::open_tensors(
                &self.path,
                config,
                TensorEntry::Program(key.clone()),
            )?;
            if let Some(names) = requested {
                let assigned = app.program_providers()?;
                ensure!(
                    assigned.keys().eq(names.iter()),
                    "expected active graph providers for {names:?}, got {assigned:?}"
                );
                let pairs = assigned
                    .into_iter()
                    .map(|(name, provider)| format!("{name}={provider}"))
                    .collect::<Vec<_>>();
                println!("inventory placement: V3 [{}]", pairs.join(", "));
            }
            self.apps.insert(key.clone(), app);
        }
        let app = self.apps.get_mut(&key).unwrap();
        let mut args = Names::new();
        for (name, t) in r.inputs {
            args.insert(
                name,
                Argument::Tensor(CpuTensor::from_raw(
                    t.dtype(),
                    t.shape().iter().map(|&n| n as usize).collect(),
                    t.as_raw_bytes()?,
                )?),
            );
        }
        if let Some(text) = r.text {
            args = app.encode_prompts(&self.prompts[&key], &text, r.negative.as_deref(), args)?;
        } else {
            ensure!(
                r.negative.is_none(),
                "negative text requires a text request"
            );
        }
        let args = args
            .into_iter()
            .map(|(k, v)| {
                let Argument::Tensor(value) = v else {
                    panic!("expected tensor inputs")
                };
                (k, value)
            })
            .collect();
        let result = app.call(
            &target,
            args,
            nxrt_engine::pipeline::program::Budget {
                instructions: 4096,
                events: 0,
                bytes: 64 << 20,
            },
            &|| false,
        )?;
        assert_eq!(self.calls.len(), result.invocations.len());
        for (dst, count) in self.calls.values_mut().zip(&result.invocations) {
            *dst = *count as u64;
        }
        Ok(result)
    }
}
