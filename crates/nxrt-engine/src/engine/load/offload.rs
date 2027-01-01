use super::*;

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy, Debug)]
pub(super) struct CudaOffloadResolution {
    pub(super) policy: nxrt_ep_api::offload::DeviceOffloadPolicy,
    pub(super) device_budget_is_override: bool,
    pub(super) auto_enabled_from_vram_limit: bool,
}

#[cfg(feature = "native-cuda")]
pub(super) fn dynamic_lending_enabled() -> bool {
    nxrt_runtime_config::runtime_config().dynamic_kv_weight_lending
}

/// Whether `NXRT_MANAGED_WEIGHT_STREAMING` forces the managed
/// weight-streaming path even where the WDDM shared-memory fallback would
/// otherwise be auto-preferred (#864). Unconditional: read on every native load
/// (any backend) so the operator override is honored regardless of features.
pub(crate) fn force_managed_weight_streaming_enabled() -> bool {
    force_managed_weight_streaming_from_env_value(
        std::env::var(MANAGED_WEIGHT_STREAMING_ENV).ok().as_deref(),
    )
}

#[cfg(feature = "native-cuda")]
pub(super) fn uses_governed_physical_pool(
    resolution: Option<CudaOffloadResolution>,
    lending_enabled: bool,
    configured_pool_enabled: bool,
) -> bool {
    resolution.is_some_and(|resolution| {
        (resolution.policy.enabled && configured_pool_enabled)
            || (resolution.policy.managed_no_spill && lending_enabled)
    })
}

#[cfg(feature = "native-cuda")]
pub(super) fn cuda_weight_startup_reservation(
    model_weight_bytes: u64,
    resolution: Option<CudaOffloadResolution>,
    governed_physical_pool: bool,
    kv_page_size_bytes: Option<u64>,
) -> u64 {
    if governed_physical_pool {
        // The physical pool charges each handle to this authority, including
        // resident weights when managed VMM does not need weight offload.
        // Reserving package bytes here would charge the same weights twice.
        return 0;
    }
    device_weight_reservation_for(
        model_weight_bytes,
        resolution.and_then(|resolution| {
            resolution.policy.enabled.then(|| {
                resolution
                    .policy
                    .device_budget_bytes
                    .unwrap_or(nxrt_ep_api::offload::DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES)
            })
        }),
        kv_page_size_bytes,
    )
}

#[cfg(feature = "native-cuda")]
pub(super) fn cuda_offload_resolution_from_plan(
    native_device: &crate::native_decode::NativeDecodeDevice,
    plan: &MemoryStrategyPlan,
) -> Option<CudaOffloadResolution> {
    if !matches!(
        native_device,
        crate::native_decode::NativeDecodeDevice::Cuda { .. }
    ) {
        return None;
    }
    let application = plan.runtime_application();
    if !application.weight_offload_enabled
        && !application.managed_no_spill
        && application.device_budget_bytes.is_none()
    {
        return None;
    }
    Some(CudaOffloadResolution {
        policy: cuda_policy_from_memory_strategy_plan(plan),
        device_budget_is_override: application.device_budget_is_override,
        auto_enabled_from_vram_limit: application.auto_enabled_from_vram_limit,
    })
}

/// The device-tier KV bytes to withhold from the elastic weight budget: the
/// KV context length to keep statically reserved under the elastic weight
/// budget: the initial KV bucket the engine commits at load, capped at the
/// declared max context.
///
/// This is the KV a sequence can always commit without reclaiming a weight page
/// (prefill and the first decode step), so it is the safe floor to reserve
/// while everything above it is lent to weights and reclaimed on demand as the
/// sequence grows (issue #857).
#[cfg(feature = "native-cuda")]
pub(super) fn elastic_kv_floor_context(max_context: usize) -> usize {
    // The engine commits KV in power-of-two buckets whose smallest value is the
    // configured minimum bucket; `kv_capacity_bucket(1, ..)` is that first
    // bucket, which is what load commits before any decode step runs.
    nxrt_kv::kv_capacity_bucket(1, max_context).min(max_context)
}

/// The elastic weight-offload budget: the elastic device availability (resolved
/// VRAM minus the KV floor and recurrent state) less a headroom margin, but
/// never below what the static full-context reservation would have granted, so
/// elastic lending is never a regression versus baseline (issue #857).
#[cfg(feature = "native-cuda")]
pub(super) fn elastic_weight_budget_bytes(
    elastic_available_bytes: u64,
    static_baseline_budget_bytes: u64,
    headroom_bytes: u64,
) -> u64 {
    elastic_available_bytes
        .saturating_sub(headroom_bytes)
        .max(static_baseline_budget_bytes)
}

/// Environment override for the elastic-lending device headroom (issue #857).
#[cfg(feature = "native-cuda")]
pub(super) const ELASTIC_LENDING_HEADROOM_BYTES_ENV: &str = "NXRT_ELASTIC_LENDING_HEADROOM_BYTES";

/// Default device bytes kept *unlent* below the managed no-spill limit under
/// elastic weight lending (issue #857).
///
/// The memory governor's ledger guarantees no oversubscription of the resolved
/// device budget, but on WDDM a device pushed close to full can have its
/// physical granules paged out to host RAM by the OS under demand — a spill
/// that is invisible to our ledger, so `oversubscribed_bytes` would read 0
/// while the device is in fact spilling. It is not yet established whether our
/// VMM-mapped granules (`cuMemCreate`/`cuMemMap`) are subject to that eviction
/// or only ordinary `cuMemAlloc` allocations. Until that is settled, elastic
/// lending deliberately leaves a headroom margin rather than lending to the
/// last byte, so the OS has slack before it must evict anything of ours.
///
/// This is a conservative default, tunable via
/// [`ELASTIC_LENDING_HEADROOM_BYTES_ENV`]: once the WDDM question is answered in
/// our favour it is a cheap follow-up to lower it (or set it to 0) and lend more
/// aggressively; the reverse mistake — a hidden host-spill regression that only
/// shows up as wall-clock variance — is not cheap.
#[cfg(feature = "native-cuda")]
pub(super) const DEFAULT_ELASTIC_LENDING_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// The device headroom to keep unlent below the managed no-spill limit under
/// elastic weight lending (issue #857), honouring the environment override.
#[cfg(feature = "native-cuda")]
pub(super) fn elastic_lending_headroom_bytes() -> u64 {
    std::env::var(ELASTIC_LENDING_HEADROOM_BYTES_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_ELASTIC_LENDING_HEADROOM_BYTES)
}

/// Whether the weight budget may lend the unused full-context KV reservation to
/// weights (issue #857).
///
/// True only when the dynamic KV/weight reclaim path is guaranteed active: the
/// same three conditions that register the weight-residency cache as a
/// reclaimable mapped holder in `CudaExecutionProvider::adopt_memory_governor`.
/// Without that path the static full-context reservation is the only thing that
/// guarantees a sequence can reach its declared max context, so lending is
/// refused.
#[cfg(feature = "native-cuda")]
pub(super) fn elastic_weight_lending_active(
    managed_no_spill: bool,
    commits_on_demand: bool,
    lending_enabled: bool,
) -> bool {
    managed_no_spill && commits_on_demand && lending_enabled
}

/// The device-tier KV bytes to withhold from the elastic weight budget.
///
/// Host-tier KV (a host-accessible EP) contributes nothing to the device weight
/// budget and returns zero.
#[cfg(feature = "native-cuda")]
pub(super) fn elastic_kv_floor_device_bytes(
    native_session: &crate::native_decode::NativeDecodeSession,
    max_context: Option<usize>,
) -> anyhow::Result<u64> {
    let Some(max_context) = max_context else {
        return Ok(0);
    };
    let floor_context = elastic_kv_floor_context(max_context);
    let (bytes, tier) = native_session
        .kv_reservation(floor_context)
        .context("sizing the elastic native CUDA KV floor")?;
    Ok(if tier == nxrt_memory_api::Tier::Device {
        bytes
    } else {
        0
    })
}

#[cfg(feature = "native-cuda")]
pub(super) fn reconcile_cuda_offload_budget_after_native_load(
    native_session: &crate::native_decode::NativeDecodeSession,
    max_context: Option<usize>,
    resolved_vram_bytes: u64,
    model_weight_bytes: u64,
    resolution: Option<CudaOffloadResolution>,
) -> anyhow::Result<Option<nxrt_ep_api::offload::DeviceOffloadPolicy>> {
    let Some(mut resolution) = resolution else {
        return Ok(None);
    };
    if !resolution.policy.enabled {
        return Ok(Some(resolution.policy));
    }

    let (native_kv_bytes, native_kv_tier) = match max_context {
        Some(max_context) => native_session
            .kv_reservation(max_context)
            .context("sizing native CUDA KV before deriving the weight-offload budget")?,
        None => (0, nxrt_memory_api::Tier::Device),
    };
    let native_kv_full_context_device_bytes = if native_kv_tier == nxrt_memory_api::Tier::Device {
        native_kv_bytes
    } else {
        0
    };
    // Elastic weight budget (#857). The weight residency budget was historically
    // derived by subtracting the *full declared-max-context* KV reservation from
    // the device budget, once, at load, and never revisited. On a not-fit model
    // that permanently withholds `kv_bytes_per_token × max_context` from weights
    // (1.611 GB on qwen14b-zp) even for a short request that commits a fraction
    // of it, so weights stream bytes that would have fit in the idle reservation.
    //
    // When the dynamic KV/weight reclaim path is guaranteed active — managed
    // no-spill, an on-demand-committing arena, and lending enabled, which is
    // exactly the condition that registers the weight cache as a reclaimable
    // mapped holder in `CudaExecutionProvider::adopt_memory_governor` — hold back
    // only an initial KV *floor* instead. The bytes above the floor are lent to
    // the weight cache; the registered holder gives them back to KV as the
    // sequence grows, one bucket at a time, through the transactional
    // `MappedGrowthAuthority` reclaim (KV growth reclaims from the weight zone).
    // A sequence can therefore still reach its declared max context: KV reclaims
    // the lent budget rather than finding it statically reserved.
    //
    // Without that reclaim path the static full-context reservation is the only
    // thing that guarantees max context, so keep it unchanged.
    let elastic_lending = elastic_weight_lending_active(
        resolution.policy.managed_no_spill,
        native_session.commits_on_demand(),
        resolution.policy.dynamic_kv_weight_lending,
    );
    let native_kv_device_bytes = if elastic_lending {
        let floor = elastic_kv_floor_device_bytes(native_session, max_context)?
            .min(native_kv_full_context_device_bytes);
        tracing::info!(
            native_kv_full_context_device_bytes,
            native_kv_floor_device_bytes = floor,
            lent_to_weights_bytes = native_kv_full_context_device_bytes.saturating_sub(floor),
            "elastic weight budget: lending the unused full-context KV reservation to weights; \
             KV reclaims it on demand as the sequence grows (issue #857)"
        );
        floor
    } else {
        native_kv_full_context_device_bytes
    };
    let (recurrent_state_bytes, recurrent_tier) = native_session
        .recurrent_state_reservation()
        .context("sizing native CUDA recurrent state before deriving the weight-offload budget")?;
    let recurrent_device_bytes = if recurrent_tier == nxrt_memory_api::Tier::Device {
        recurrent_state_bytes
    } else {
        0
    };
    let required_device_non_weight_bytes =
        native_kv_device_bytes.saturating_add(recurrent_device_bytes);
    let available_weight_offload_budget_bytes =
        resolved_vram_bytes.saturating_sub(required_device_non_weight_bytes);
    let minimum_useful_weight_budget_bytes = native_session.max_lazy_weight_working_set_bytes();
    let requested_weight_offload_budget_bytes = resolution
        .policy
        .device_budget_bytes
        .unwrap_or(nxrt_ep_api::offload::DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES);

    if available_weight_offload_budget_bytes == 0
        || available_weight_offload_budget_bytes < minimum_useful_weight_budget_bytes
        || requested_weight_offload_budget_bytes < minimum_useful_weight_budget_bytes
        || (resolution.device_budget_is_override
            && requested_weight_offload_budget_bytes > available_weight_offload_budget_bytes)
    {
        anyhow::bail!(
            "explicit VRAM limit cannot fit native CUDA weights plus required device state: \
             model_weight_bytes={model_weight_bytes} resolved_vram_bytes={resolved_vram_bytes} \
             required_device_non_weight_bytes={required_device_non_weight_bytes} \
             native_kv_bytes={native_kv_device_bytes} recurrent_state_bytes={recurrent_device_bytes} \
             activations_bytes=unknown runtime_overhead_bytes=unknown \
             minimum_useful_weight_budget_bytes={minimum_useful_weight_budget_bytes} \
             available_weight_offload_budget_bytes={available_weight_offload_budget_bytes} \
             requested_weight_offload_budget_bytes={requested_weight_offload_budget_bytes}"
        );
    }

    let offload_device_budget_bytes = if resolution.device_budget_is_override {
        requested_weight_offload_budget_bytes
    } else if elastic_lending {
        // The auto budget in `resolution.policy.device_budget_bytes` was derived
        // by `build_memory_strategy_plan` by subtracting the *full declared-max-
        // context* KV reservation from the resolved VRAM. Under elastic lending
        // we withhold only the KV floor, so that plan-time `requested` value is a
        // stale, too-low cap: `requested.min(available)` would clamp the budget
        // straight back to the non-elastic value and lend nothing. The correct
        // auto budget is the elastic `available` (resolved VRAM minus the floor
        // and recurrent state); the bytes above the floor are lent to weights and
        // reclaimed by KV growth on demand (issue #857).
        //
        // But do not lend to the last byte: keep a device headroom margin unlent
        // as a high-water mark below the managed no-spill limit, because on WDDM
        // a device pushed near full may have physical granules paged to host RAM
        // by the OS — a spill our ledger cannot see. The margin never drops the
        // budget below what the static full-context reservation would have
        // granted, so elastic lending is never a regression versus baseline.
        let headroom = elastic_lending_headroom_bytes();
        let static_baseline_budget_bytes = resolved_vram_bytes.saturating_sub(
            native_kv_full_context_device_bytes.saturating_add(recurrent_device_bytes),
        );
        elastic_weight_budget_bytes(
            available_weight_offload_budget_bytes,
            static_baseline_budget_bytes,
            headroom,
        )
    } else {
        requested_weight_offload_budget_bytes.min(available_weight_offload_budget_bytes)
    };
    let adopted = native_session
        .set_weight_residency_budget(offload_device_budget_bytes)
        .context("setting native CUDA weight-offload budget after reserving room for KV")?
        .unwrap_or(offload_device_budget_bytes);
    resolution.policy.device_budget_bytes = Some(adopted);

    if resolution.auto_enabled_from_vram_limit {
        tracing::info!(
            model_weight_bytes,
            resolved_vram_bytes,
            required_device_non_weight_bytes,
            native_kv_bytes = native_kv_device_bytes,
            recurrent_state_bytes = recurrent_device_bytes,
            minimum_useful_weight_budget_bytes,
            elastic_lending,
            elastic_lending_headroom_bytes = if elastic_lending {
                elastic_lending_headroom_bytes()
            } else {
                0
            },
            offload_device_budget_bytes = adopted,
            "enabled CUDA weight offload because model weights exceed the resolved device budget"
        );
    }

    Ok(Some(resolution.policy))
}

#[cfg(test)]
pub(super) fn fail_explicit_vram_limit_without_offload(
    plan: &MemoryStrategyPlan,
    device_weights_are_selected: bool,
) -> anyhow::Result<()> {
    if !device_weights_are_selected {
        return Ok(());
    }
    if !plan.runtime_application().weight_offload_enabled {
        return Ok(());
    }
    let resolved_vram_bytes = plan.resolved_device_budget_bytes.unwrap_or(0);
    let package_bytes = plan.total_weight_bytes;
    anyhow::bail!(
        "model weights require {package_bytes} bytes of device memory, but --vram-limit / \
         serving.memory.limits.vram_limit allows {resolved_vram_bytes} bytes and this backend \
         cannot automatically offload weights; select the native CUDA backend for automatic \
         weight offload or raise the VRAM limit"
    );
}
