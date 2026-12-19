//! Explicit experimental rates shared by the decoder and checkpoint probes.
use nxrt_ep_ane::prefill::{MixedPrecisionProvider, Profile};
use nxrt_ep_api::ExecutionProvider;
use std::{num::NonZeroUsize, path::Path, sync::Arc};
pub fn profile(decode: bool) -> Profile {
    Profile {
        tile_rows: NonZeroUsize::new(128).unwrap(),
        exact_prefill: None,
        min_rows: if decode {
            NonZeroUsize::MIN
        } else {
            NonZeroUsize::new(2).unwrap()
        },
        linear_prefill: false,
        host_gflops: 500.,
        // M5 Ultra, eight host workers. See the ANE EP prefill measurements.
        host_multi_gflops: 1000.,
        ane_gflops: 5000.,
        dispatch_us: 160.,
        host_gemv_gflops: 60.,
        ane_gemv_gflops: 250.,
        staging_gb_s: 20.,
        max_program_bytes: 128 << 20,
    }
}
pub fn provider(
    fallback: Arc<dyn ExecutionProvider>,
    profile: Profile,
    drift_projection: Option<&Path>,
) -> anyhow::Result<MixedPrecisionProvider> {
    let mut ep = MixedPrecisionProvider::new(fallback.clone(), profile)?;
    if let Some(path) = drift_projection {
        ep = ep.with_packed_target(packed(fallback, path)?)?;
    }
    Ok(ep)
}

/// Host-owned prefill with packed projection fallback after ANE admission.
pub fn packed_prefill(
    fallback: Arc<dyn ExecutionProvider>,
    profile: Profile,
    library: &Path,
) -> anyhow::Result<MixedPrecisionProvider> {
    use nxrt_ir::dequantize_packed::Format;
    let ep = MixedPrecisionProvider::new(fallback.clone(), profile)?;
    Ok(ep.with_packed_prefill(
        packed(fallback, library)?,
        5000.,
        &[Format::Q4_0, Format::Q8_0, Format::Q4K],
    )?)
}

fn packed(
    fallback: Arc<dyn ExecutionProvider>,
    path: &Path,
) -> anyhow::Result<nxrt_ep_ane::prefill::PackedTarget> {
    use nxrt_session::plugin_interop::{HostPluginPlacement, NativePluginSpec};
    let spec = NativePluginSpec::host(
        path.to_owned(),
        Some("ml_drift:metal".into()),
        "ml_drift",
        "metal",
        Default::default(),
        HostPluginPlacement::Exclusive,
    )?;
    let provider = Arc::new(nxrt_session::PluginExecutionProvider::new(spec, fallback)?);
    Ok(nxrt_ep_ane::prefill::PackedTarget {
        provider,
        host_gb_s: 40.,
        device_gb_s: 200.,
        dispatch_us: 200.,
        staging_gb_s: 20.,
    })
}
