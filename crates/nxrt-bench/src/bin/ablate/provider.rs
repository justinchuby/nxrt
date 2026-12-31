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
            let spec = if self.ep == "amdgpu" {
                use nxrt_ep_api::abi::{
                    PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
                    StrictDevicePluginSpec,
                };
                use nxrt_session::plugin_interop::amdgpu::AMDGPU_PROVIDER_NAME;
                let options = amd_options(self.device, self.amdgpu_profile.as_deref(), &request)?;
                // SAFETY: --plugin --ep amdgpu explicitly selects the trusted
                // first-party HIP image. Native strict Device owns invocation
                // storage and quarantines it on unconfirmed completion. Never
                // route the configured recording profile through Host execution.
                let strict = unsafe {
                    StrictDevicePluginSpec::new(
                        library()?.to_owned(),
                        None,
                        AMDGPU_PROVIDER_NAME,
                        nxrt_ir::DeviceType::Rocm,
                        options,
                        PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                        PluginDeviceGeometry::Static,
                    )?
                };
                NativePluginSpec::from(strict)
            } else {
                let options =
                    PluginSessionOptions::default().with_entry(FUSION_OPTIONS_V1, &request)?;
                NativePluginSpec::host(
                    library()?.to_owned(),
                    None,
                    self.ep.clone(),
                    self.ep.clone(),
                    options,
                    PluginPlacement::Exclusive,
                )?
            };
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

fn amd_options(
    device: u32,
    profile: Option<&str>,
    request: &str,
) -> Result<nxrt_ep_api::abi::PluginSessionOptions> {
    use nxrt_ep_api::abi::{PluginSessionOptions, extensions::FUSION_OPTIONS_V1};
    use nxrt_session::plugin_interop::amdgpu::AMDGPU_ORDINAL_OPTION;
    let mut entries = vec![(
        format!("nxrt.pre_factory.{AMDGPU_ORDINAL_OPTION}"),
        device.to_string(),
    )];
    if let Some(profile) = profile {
        let mode = match profile {
            "masked" => "1",
            "aggregate" => "aggregate",
            _ => bail!("unknown AMDGPU profile"),
        };
        entries.push((
            "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
            mode.into(),
        ));
    }
    Ok(PluginSessionOptions::new(entries)?.with_entry(FUSION_OPTIONS_V1, request)?)
}

#[test]
fn amd_session_controls_do_not_enter_the_shared_factory() {
    for (profile, mode) in [
        (None, None),
        (Some("masked"), Some("1")),
        (Some("aggregate"), Some("aggregate")),
    ] {
        let options = amd_options(3, profile, "session").unwrap();
        assert_eq!(
            options.iter().collect::<Vec<_>>(),
            [(nxrt_ep_api::abi::extensions::FUSION_OPTIONS_V1, "session")]
        );
        let mut factory = vec![("amdgpu.device_ordinal", "3")];
        if let Some(mode) = mode {
            factory.push(("amdgpu.masked_flash_graph", mode));
        }
        assert_eq!(options.pre_factory_iter().collect::<Vec<_>>(), factory);
    }
}
