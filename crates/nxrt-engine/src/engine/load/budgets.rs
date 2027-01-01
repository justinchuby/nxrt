use super::*;

pub(crate) fn validate_shared_authority_limit(
    provider: Option<&SharedDomains>,
    domain: &DeviceCompatibilityDomain,
    limit: ResourceLimit,
) -> anyhow::Result<()> {
    if let Some(provider) = provider {
        provider.validate_limit(domain, limit)?;
    }
    Ok(())
}

pub(crate) fn session_device_domain(
    session_options: &LoadOptions,
) -> anyhow::Result<DeviceCompatibilityDomain> {
    let Some(provider) = session_options
        .execution_providers
        .iter()
        .find(|provider| !provider.caps.is_host())
    else {
        return Ok(DeviceCompatibilityDomain::Host);
    };
    let index = provider.caps.device_id().unwrap_or(0);
    let index = u32::try_from(index).map_err(|_| {
        anyhow::anyhow!(
            "execution provider {} has negative device id {index}",
            provider.caps.name
        )
    })?;
    if provider.caps.is_nvidia() {
        Ok(DeviceCompatibilityDomain::Cuda(index))
    } else {
        Ok(DeviceCompatibilityDomain::Accelerator {
            backend: provider.caps.name.to_ascii_lowercase(),
            index,
        })
    }
}

pub(super) fn native_device_domain(
    device: &crate::native_decode::NativeDecodeDevice,
) -> DeviceCompatibilityDomain {
    match device {
        crate::native_decode::NativeDecodeDevice::Cpu
        | crate::native_decode::NativeDecodeDevice::TrustedDevicePlugin(_)
        | crate::native_decode::NativeDecodeDevice::HybridExperts { .. }
        | crate::native_decode::NativeDecodeDevice::Plugin {
            plugin_host_resources: Some(_),
            ..
        } => {
            // Scoped plugin inputs and fallback tensors retain original Host
            // backing. The plugin's native scopes govern its device work;
            // source admission must keep the actual Host authority/domain.
            DeviceCompatibilityDomain::Host
        }
        crate::native_decode::NativeDecodeDevice::Cuda { index } => {
            DeviceCompatibilityDomain::Cuda(index.unwrap_or(0))
        }
        crate::native_decode::NativeDecodeDevice::Plugin { provider_name, .. } => {
            DeviceCompatibilityDomain::Accelerator {
                backend: provider_name.to_ascii_lowercase(),
                index: 0,
            }
        }
    }
}

pub(super) fn imported_native_device_domain(
    device: &crate::native_decode::NativeDecodeDevice,
) -> DeviceCompatibilityDomain {
    match device {
        crate::native_decode::NativeDecodeDevice::Plugin {
            plugin_host_resources: None,
            ..
        } => DeviceCompatibilityDomain::Host,
        _ => native_device_domain(device),
    }
}

pub(super) fn required_bytes_per_token_from_kv_config(
    kv_config: ModelKvConfig,
) -> anyhow::Result<Option<u64>> {
    kv_config.bytes_per_token().map(Some).with_context(|| {
        format!(
            "cannot derive scheduler bytes_per_token because KV page byte geometry is unknown \
             for {} token(s) per page; fix by declaring kv_inputs and \
             kv_outputs so admission uses real KV memory costs",
            kv_config.tokens_per_page
        )
    })
}

pub(super) fn populate_scheduler_bytes_per_token(
    scheduler: &mut nxrt_scheduler::SchedulerConfig,
    kv_config: ModelKvConfig,
) -> anyhow::Result<()> {
    if scheduler.bytes_per_token.is_none() {
        scheduler.bytes_per_token = match kv_config.bytes_per_token() {
            Some(bytes_per_token) => Some(bytes_per_token),
            None if kv_config.page_geometry_required => {
                required_bytes_per_token_from_kv_config(kv_config)?
            }
            None => None,
        };
    }
    Ok(())
}

/// Pages retained by a pool that holds no KV data.
///
/// Without per-layer geometry a page carries no storage, so this bounds only
/// the page-table bookkeeping. It still needs a bound: the table pre-creates
/// one `Page` per slot, so a count derived from a memory budget would build
/// hundreds of millions of empty structs and exhaust the machine before any KV
/// existed.
pub(super) const BOOKKEEPING_POOL_PAGES: usize = 1024;

/// How many pages of real KV storage fit in the governor's KV budget.
///
/// Deliberately **not** `derived_budget.total_pages`. That figure divides the
/// budget by an unavailable or stale page-size estimate — on a machine with 8
/// GiB of device memory, a token-count placeholder would resolve to hundreds of
/// millions of pages, and the pool would try to allocate a `Page` for every one
/// of them. The page count has to come from the geometry the pages will
/// actually have.
#[cfg(test)]
pub(crate) fn kv_pages_for_budget(
    kv_budget_bytes: u64,
    host_ram_bytes: u64,
    working_set_tokens: usize,
    page_size: usize,
    dtype: nxrt_kv::KvDType,
    layer_configs: &[nxrt_kv::LayerTensorConfig],
) -> usize {
    let quant = nxrt_kv::KvQuantConfig::homogeneous(dtype, layer_configs.len());
    let per_page =
        nxrt_kv::PageTable::planned_pool_bytes(page_size, 1, layer_configs, Some(&quant));
    if per_page == 0 {
        return BOOKKEEPING_POOL_PAGES;
    }
    // Two ceilings, both binding: the KV budget is policy, host RAM is physics.
    // A page is a `Vec<f32>`, so a pool that fits the KV budget but not host
    // memory still cannot be allocated.
    let ceiling =
        usize::try_from(kv_budget_bytes.min(host_ram_bytes) / per_page).unwrap_or(usize::MAX);
    let wanted = working_set_tokens.div_ceil(page_size.max(1));
    // At least one page, or the pool cannot hold a single token and the failure
    // surfaces later as a decode that mysteriously caches nothing.
    //
    // Note what this does *not* promise: when a ceiling is the binding term the
    // pool still eagerly allocates up to it. The working set bounds the pool
    // only while it is the smallest of the three.
    wanted.min(ceiling).max(1)
}

/// Build the KV page pool, sized and granted by the governor.
///
/// The page count comes from `derived_budget.total_pages`, which the governor
/// already computes from the device ceiling minus the fixed reservation. It
/// used to come from `EngineConfig::num_gpu_pages` as well, and two sources of
/// truth for one quantity is how a budget ends up describing memory nobody
/// allocated.
///
/// Only the configured path holds storage worth leasing. Without per-layer
/// geometry a pool is pure bookkeeping and occupies nothing, so it is built
/// ungoverned rather than taking a lease of zero that implies otherwise.
/// Device bytes to reserve for model weights.
///
/// The whole package, normally: with every weight resident, that is what the
/// device holds.
///
/// **Not** the whole package when weight offload is on. Offload exists because
/// the weights do not fit, and it keeps only a bounded residency cache on the
/// device while the rest stays on the host. Reserving the full package *and*
/// letting that cache hold a slice of it counts the same bytes twice: on an
/// 8 GiB card a 6 GiB model reserves 6 GiB, leaving 2 GiB for KV, while the
/// residency cache separately holds up to its own budget of the same weights.
///
/// So with offload on, the reservation is what the device will actually hold --
/// the residency budget -- capped at the package size, because a budget larger
/// than the model cannot be filled.
///
/// For native CUDA, an explicit VRAM limit can derive the offload budget before
/// the provider exists; other paths still reserve the whole package.
pub(super) fn device_weight_package_bytes(
    model_path: &std::path::Path,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> anyhow::Result<u64> {
    Ok(nxrt_model_io::model_weight_bytes(model_path, limits)?)
}

pub(super) fn native_kv_reservation_max_context(
    native_capacity: Option<(usize, String)>,
    metadata_max_len: Option<usize>,
) -> Option<(usize, String)> {
    native_capacity
        .filter(|(max_len, _)| *max_len != usize::MAX)
        .or_else(|| {
            metadata_max_len.map(|max_len| (max_len, "model.max_sequence_length".to_owned()))
        })
}

/// The temporary startup reservation, given the package size and offload budget.
///
/// Native CUDA offload replaces this placeholder with the provider-owned
/// residency lease after session load. Leaving one KV page unreserved prevents
/// the governor from taking the "reservation does not fit; drop it" warning path
/// that hid #712 while preserving the later ledger-enforced admission point.
pub(super) fn device_weight_reservation_for(
    package_bytes: u64,
    offload_budget: Option<u64>,
    kv_page_size_bytes: Option<u64>,
) -> u64 {
    match offload_budget {
        // A budget larger than the model cannot be filled, so the device still
        // holds at most the package.
        Some(budget) => {
            let reservation = budget.min(package_bytes);
            reservation.saturating_sub(kv_page_size_bytes.unwrap_or(0).min(reservation))
        }
        None => package_bytes,
    }
}
