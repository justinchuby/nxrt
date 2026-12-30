use super::*;
use nxrt_ep_api::ExecutionProvider;

fn cpu(policy: Ablation) -> Result<Arc<dyn ExecutionProvider>> {
    Ok(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_ablation(policy),
    ))
}

impl Args {
    pub(super) fn provider(
        &self,
        policy: Ablation,
        catalog: &Catalog,
        id: u64,
    ) -> Result<Arc<dyn ExecutionProvider>> {
        let library = || {
            self.library
                .as_deref()
                .context("this EP needs --library pointing to its trusted local backend")
        };
        if catalog.dynamic() {
            use nxrt_ep_api::abi::{
                NativePluginSpec, PluginPlacement, PluginSessionOptions,
                extensions::FUSION_OPTIONS_V1,
            };
            let disabled: Vec<_> = catalog
                .rules
                .iter()
                .filter(|r| !policy.allows(r))
                .map(Fusion::key)
                .collect();
            let request = json!({"id":id,"disabled":disabled}).to_string();
            let options =
                PluginSessionOptions::default().with_entry(FUSION_OPTIONS_V1, &request)?;
            let spec = NativePluginSpec::host(
                library()?.to_owned(),
                None,
                self.ep.clone(),
                self.ep.clone(),
                options,
                PluginPlacement::Exclusive,
            )?;
            return Ok(Arc::new(nxrt_session::PluginExecutionProvider::new(
                spec,
                cpu(Ablation::default())?,
            )?));
        }
        match self.ep.as_str() {
            "cpu" => cpu(policy),
            #[cfg(feature = "ablate-cuda")]
            "cuda" => Ok(Arc::new(
                nxrt_ep_cuda::CudaExecutionProvider::initialized(self.device)?
                    .with_ablation(policy),
            )),
            #[cfg(all(feature = "ablate-amdgpu", target_os = "linux"))]
            "amdgpu" => Ok(Arc::new(
                nxrt_ep_amdgpu::AmdGpuExecutionProvider::load(library()?, self.device)?
                    .with_ablation(policy),
            )),
            #[cfg(feature = "ablate-drift")]
            "drift" => {
                // SAFETY: --library is an explicit trusted native backend supplied by the benchmark operator.
                Ok(Arc::from(unsafe {
                    nxrt_ep_drift::open_provider_with_ablation(library()?, &self.backend, policy)?
                }))
            }
            #[cfg(all(feature = "ablate-ane", target_os = "macos", target_arch = "aarch64"))]
            "ane" => {
                let mut profile = nxrt_apple_placement::provider::profile(false);
                profile.linear_prefill = true;
                Ok(Arc::new(
                    nxrt_ep_ane::prefill::MixedPrecisionProvider::new(
                        cpu(Ablation::default())?,
                        profile,
                    )?
                    .with_ablation(policy),
                ))
            }
            "qnn" => {
                let mut config = match self.backend.as_str() {
                    "gpu" => nxrt_ep_qnn::QnnConfig::gpu(),
                    "htp" => nxrt_ep_qnn::QnnConfig::htp(),
                    _ => bail!("QNN requires --backend htp or gpu"),
                };
                config.ablation = policy;
                let mut ep =
                    nxrt_ep_qnn::QnnExecutionProvider::new(config.with_library_dir(library()?));
                ep.initialize(&Default::default())?;
                Ok(Arc::new(ep))
            }
            ep => {
                bail!("EP {ep} unavailable, check its build feature or supply --plugin --library")
            }
        }
    }
}
