//! Run the published program by name and inspect actual component invocation counts.
use super::*;
use nxrt_engine::application::{ApplicationModel, Argument, TensorEntry};
use nxrt_metadata::program::Names;
use nxrt_model_io::program::Product;
use nxrt_session::Tensor as CpuTensor;
#[derive(Default)]
pub(super) struct Request {
    text: Option<String>,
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
pub(super) struct Sampler {
    path: std::path::PathBuf,
    apps: Names<ApplicationModel>,
    prompts: Names<Vec<String>>,
    calls: Names<u64>,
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
    Ok(Sampler {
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
        let source = if r.inputs.contains_key("seed") {
            "seeded"
        } else {
            "supplied"
        };
        let key = prefix.map_or_else(|| source.into(), |name| format!("{name}_{source}"));
        let target = TensorEntry::Program(key.clone());
        if !self.apps.contains_key(&key) {
            let app = ApplicationModel::open_tensors(
                &self.path,
                Default::default(),
                TensorEntry::Program(key.clone()),
            )?;
            self.apps.insert(key.clone(), app);
        }
        let app = self.apps.get_mut(&key).unwrap();
        let mut args = Names::new();
        if let Some(text) = r.text {
            for adapter in &self.prompts[&key] {
                for (name, arg) in app.prompts(adapter)?.encode(&text, r.negative.as_deref())? {
                    let Argument::Tensor(value) = arg else {
                        panic!("expected token inputs")
                    };
                    args.insert(name, value);
                }
            }
        }
        for (name, t) in r.inputs {
            args.insert(
                name,
                CpuTensor::from_raw(
                    t.dtype(),
                    t.shape().iter().map(|&n| n as usize).collect(),
                    t.as_raw_bytes()?,
                )?,
            );
        }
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
        for (dst, count) in self.calls.values_mut().zip(result.invocations) {
            *dst = count as u64;
        }
        let image = &result.values["image"];
        Ok(Tensor::from_slice_f32(
            &image.to_vec_f32(),
            &image.shape.iter().map(|&n| n as i64).collect::<Vec<_>>(),
        )?)
    }
}
