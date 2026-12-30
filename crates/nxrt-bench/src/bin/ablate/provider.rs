use super::*;
use nxrt_ep_api::ExecutionProvider;

fn cpu(policy: Ablation) -> Result<Arc<dyn ExecutionProvider>> {
    Ok(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_ablation(policy),
    ))
}

impl Args {
    pub(super) fn provider(&self, policy: Ablation) -> Result<Arc<dyn ExecutionProvider>> {
        let library = || {
            self.library
                .as_deref()
                .context("this EP needs --library pointing to its trusted local backend")
        };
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
            "mlx" => {
                use nxrt_ep_api::abi::{NativePluginSpec, PluginPlacement, PluginSessionOptions};
                let disabled = Fusion::RULES
                    .iter()
                    .filter(|r| matches!(r.descriptor().0, "mlx" | "shared") && !policy.allows(**r))
                    .map(|r| r.descriptor().1)
                    .collect::<Vec<_>>()
                    .join(",");
                let options = PluginSessionOptions::default().with_entry(
                    "ep.mlx.ablation",
                    if disabled.is_empty() {
                        "none"
                    } else {
                        &disabled
                    },
                )?;
                let spec = NativePluginSpec::host(
                    library()?.to_owned(),
                    None,
                    "mlx",
                    "mlx",
                    options,
                    PluginPlacement::Exclusive,
                )?;
                Ok(Arc::new(nxrt_session::PluginExecutionProvider::new(
                    spec,
                    cpu(Ablation::default())?,
                )?))
            }
            ep => {
                bail!("EP {ep} unavailable in this build. Enable ablate-{ep} on a supported host")
            }
        }
    }
}

impl Args {
    // A plugin built without diagnostics must never produce a fictitious A/B.
    pub(super) fn plugin_counts(&self, policy: &Ablation) -> Result<()> {
        if self.ep != "mlx" {
            return Ok(());
        }
        // SAFETY: the operator has explicitly loaded this trusted library for
        // the live session. The symbol and its CString arguments stay in scope.
        unsafe {
            let lib =
                libloading::Library::new(self.library.as_ref().context("missing --library")?)?;
            let query = lib
                .get::<unsafe extern "C" fn(*const std::ffi::c_char, u32) -> usize>(
                    b"nxrt_mlx_ablation_v1",
                )
                .context("rebuild nxrt-ep-mlx with fusion-ablation")?;
            for &r in Fusion::RULES
                .iter()
                .filter(|r| matches!(r.descriptor().0, "mlx" | "shared") && r.optional())
            {
                let name = std::ffi::CString::new(r.descriptor().1)?;
                let get = |field| -> Result<usize> {
                    let n = query(name.as_ptr(), field);
                    ensure!(
                        n != usize::MAX,
                        "missing MLX compilation receipt for {name:?}"
                    );
                    Ok(n)
                };
                policy.import_counts(
                    r,
                    nxrt_optimizer::ablation::Counts {
                        attempts: get(0)?,
                        proposals: get(1)?,
                        changed: get(2)?,
                        skipped: get(3)?,
                    },
                );
            }
        }
        Ok(())
    }
}
