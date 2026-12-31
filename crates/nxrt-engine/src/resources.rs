//! One resource scope shared by direct loads and independent hosts.
use crate::{
    AllocationRegistry, DeviceCompatibilityDomain, DeviceMemoryAuthority, MappedGrowthMetrics,
    ResourceLimit,
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

/// The last policy inherited by this configuration. A second bind may refresh
/// inherited limits, but cannot turn a caller edit into a larger grant.
#[derive(Debug, Clone)]
pub struct ResourceBinding {
    manager: Arc<ResourceManager>,
    host: ResourceLimit,
    device: ResourceLimit,
}
impl ResourceBinding {
    pub fn manager(&self) -> Arc<ResourceManager> {
        self.manager.clone()
    }
}

#[derive(Debug)]
pub struct ResourceManager {
    backing: Option<(
        nxrt_memory_governor::BackingPool,
        std::collections::HashSet<DeviceCompatibilityDomain>,
    )>,
    effective_limit: Mutex<ResourceLimit>,
    host_authority: Mutex<Option<crate::HostMemoryAuthority>>,
    authorities: Mutex<HashMap<DeviceCompatibilityDomain, DeviceMemoryAuthority>>,
    process_memory_manager: AllocationRegistry,
}

impl ResourceManager {
    pub fn new(configured_limit: ResourceLimit) -> Self {
        Self::with_registry(
            configured_limit,
            AllocationRegistry::new().expect("resource scope identity available"),
        )
    }
    pub fn with_registry(configured_limit: ResourceLimit, registry: AllocationRegistry) -> Self {
        Self {
            backing: None,
            effective_limit: Mutex::new(configured_limit),
            host_authority: Mutex::new(None),
            authorities: Mutex::new(HashMap::new()),
            process_memory_manager: registry,
        }
    }

    pub fn configured_limit(&self) -> anyhow::Result<ResourceLimit> {
        self.effective_limit
            .lock()
            .map(|limit| *limit)
            .map_err(|_| anyhow::anyhow!("device limit lock poisoned, rebuild this resource scope"))
    }

    pub fn aggregate_vram(&self) -> anyhow::Result<Option<(u64, u64, u64)>> {
        let authorities = self.authorities.lock().map_err(|_| {
            anyhow::anyhow!("device authority lock poisoned, rebuild this resource scope")
        })?;
        if authorities.is_empty() {
            return Ok(None);
        }
        let used = authorities.values().fold(0_u64, |total, authority| {
            total.saturating_add(authority.used_bytes())
        });
        let limit = authorities.values().fold(0_u64, |total, authority| {
            total.saturating_add(authority.limit_bytes())
        });
        // Independent devices contribute their own headroom. Devices backed by
        // one physical pool compete for the remaining bytes in that pool.
        let mut shared = 0u64;
        let mut free = 0u64;
        for (domain, authority) in authorities.iter() {
            if self
                .backing
                .as_ref()
                .is_some_and(|(_, devices)| devices.contains(domain))
            {
                shared = shared.saturating_add(authority.headroom_bytes());
            } else {
                free = free.saturating_add(authority.headroom_bytes());
            }
        }
        if let Some((pool, _)) = &self.backing {
            free = free.saturating_add(shared.min(pool.limit().saturating_sub(pool.used())));
        }
        Ok(Some((used, limit, free)))
    }

    pub fn aggregate_growth_metrics(&self) -> anyhow::Result<Option<MappedGrowthMetrics>> {
        let authorities = self.authorities.lock().map_err(|_| {
            anyhow::anyhow!("device authority lock poisoned, rebuild this resource scope")
        })?;
        if authorities.is_empty() {
            return Ok(None);
        }
        let mut total = MappedGrowthMetrics::default();
        for authority in authorities.values() {
            let metrics = authority.growth_metrics();
            total.attempts = total.attempts.saturating_add(metrics.attempts);
            total.bytes_transferred = total
                .bytes_transferred
                .saturating_add(metrics.bytes_transferred);
            total.failures = total.failures.saturating_add(metrics.failures);
            total.rollbacks = total.rollbacks.saturating_add(metrics.rollbacks);
            total.weight_mapped = total.weight_mapped.saturating_add(metrics.weight_mapped);
            total.kv_mapped = total.kv_mapped.saturating_add(metrics.kv_mapped);
            total.workspace_mapped = total
                .workspace_mapped
                .saturating_add(metrics.workspace_mapped);
            total.total_owned = total.total_owned.saturating_add(metrics.total_owned);
            total.live_holders = total.live_holders.saturating_add(metrics.live_holders);
            total.mapped_bytes = total.mapped_bytes.saturating_add(metrics.mapped_bytes);
            total.total_allowance_bytes = total
                .total_allowance_bytes
                .saturating_add(metrics.total_allowance_bytes);
        }
        Ok(Some(total))
    }

    /// Atomically apply one operator policy to every device authority.
    ///
    /// The policy covers all
    /// devices. Validation completes for every ledger before any mutation.
    pub fn reconfigure_limit(&self, limit: ResourceLimit) -> anyhow::Result<()> {
        let mut effective = self.effective_limit.lock().map_err(|_| {
            anyhow::anyhow!("device limit lock poisoned, rebuild this resource scope")
        })?;
        let authorities = self.authorities.lock().map_err(|_| {
            anyhow::anyhow!("device authority lock poisoned, rebuild this resource scope")
        })?;
        DeviceMemoryAuthority::reconfigure_all(authorities.values(), limit)?;
        *effective = limit;
        Ok(())
    }
}

impl ResourceManager {
    pub fn host_authority(
        &self,
        host_bytes: u64,
        disk_bytes: u64,
    ) -> anyhow::Result<crate::HostMemoryAuthority> {
        let mut authority = self
            .host_authority
            .lock()
            .map_err(|_| HostBindingError::Poisoned)?;
        if let Some(existing) = authority.as_ref() {
            if (existing.host_limit(), existing.disk_limit()) != (host_bytes, disk_bytes) {
                return Err(HostBindingError::Conflict {
                    host_bytes,
                    disk_bytes,
                    host: existing.host_limit(),
                    disk: existing.disk_limit(),
                }
                .into());
            }
            return Ok(existing.clone());
        }
        let resolved = crate::HostMemoryAuthority::with_pool(
            host_bytes,
            disk_bytes,
            self.backing.as_ref().map(|(pool, _)| pool.clone()),
        );
        *authority = Some(resolved.clone());
        Ok(resolved)
    }

    pub fn allocation_registry(&self) -> AllocationRegistry {
        self.process_memory_manager.clone()
    }

    pub fn validate_limit(
        &self,
        domain: &DeviceCompatibilityDomain,
        requested: ResourceLimit,
    ) -> anyhow::Result<()> {
        let effective = self.effective_limit.lock().map_err(|_| {
            anyhow::anyhow!("device limit lock poisoned, rebuild this resource scope")
        })?;
        if requested != *effective {
            anyhow::bail!(
                "model device limit {} conflicts with shared device-authority limit {} for {}; \
                 set a common device limit before preparing models",
                describe_limit(requested),
                describe_limit(*effective),
                domain
            );
        }
        Ok(())
    }

    pub fn authority(
        &self,
        domain: &DeviceCompatibilityDomain,
        resolved_limit_bytes: u64,
    ) -> anyhow::Result<DeviceMemoryAuthority> {
        let limit = self
            .effective_limit
            .lock()
            .map_err(|_| anyhow::anyhow!("device limit lock poisoned"))?;
        if let ResourceLimit::Bytes(expected) = *limit {
            anyhow::ensure!(
                expected == resolved_limit_bytes,
                "resolved device limit {resolved_limit_bytes} conflicts with configured {expected} bytes for {domain}"
            );
        }
        let mut authorities = self.authorities.lock().map_err(|_| {
            anyhow::anyhow!("device authority lock poisoned, rebuild this resource scope")
        })?;
        if let Some(authority) = authorities.get(domain) {
            if authority.limit_bytes() != resolved_limit_bytes {
                anyhow::bail!(
                    "resolved model device limit {resolved_limit_bytes} bytes conflicts with \
                     existing shared device-authority limit {} bytes for {}",
                    authority.limit_bytes(),
                    domain
                );
            }
            return Ok(authority.clone());
        }
        let authority = DeviceMemoryAuthority::with_pool(
            domain.clone(),
            resolved_limit_bytes,
            self.backing
                .as_ref()
                .filter(|(_, devices)| devices.contains(domain))
                .map(|(pool, _)| pool.clone()),
        );
        authorities.insert(domain.clone(), authority.clone());
        Ok(authority)
    }
}

fn describe_limit(limit: ResourceLimit) -> String {
    match limit {
        ResourceLimit::Auto => "auto".to_string(),
        ResourceLimit::Bytes(bytes) => format!("{bytes} bytes"),
        ResourceLimit::Fraction(fraction) => format!("{fraction} of detected capacity"),
    }
}

impl ResourceManager {
    /// Share a physical pool only with explicitly selected devices. Separate
    /// placement, access checks and local limits still apply to each domain.
    pub fn shared_backing(
        host_bytes: u64,
        device_limit: ResourceLimit,
        pool: nxrt_memory_governor::BackingPool,
        devices: impl IntoIterator<Item = DeviceCompatibilityDomain>,
    ) -> anyhow::Result<Arc<Self>> {
        let mut manager = Self::new(device_limit);
        manager.backing = Some((pool, devices.into_iter().collect()));
        manager.host_authority(host_bytes, 0)?;
        Ok(Arc::new(manager))
    }
    /// Establish the host budget before any worker opens weights.
    pub fn host_memory(bytes: u64) -> anyhow::Result<Arc<Self>> {
        let manager = Self::new(crate::ResourceLimits::default().vram_limit);
        manager.host_authority(bytes, 0)?;
        Ok(Arc::new(manager))
    }

    /// Allocate physical CPU scratch against the same host/domain limits as
    /// model loads. Idle buffers remain charged until trimmed or reclaimed.
    pub fn host_workspace_pool(&self) -> anyhow::Result<nxrt_memory_governor::HostWorkspacePool> {
        Ok(nxrt_memory_governor::HostWorkspacePool::governed(
            &self.allocation_registry(),
            Arc::new(self.host_ledger()?.ledger()),
        )?)
    }

    pub fn host_ledger(&self) -> anyhow::Result<crate::HostMemoryAuthority> {
        self.host_authority
            .lock()
            .map_err(|_| {
                anyhow::anyhow!("Host resource lock poisoned, rebuild the resource scope")
            })?
            .as_ref()
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Host capacity is unknown, configure host_memory before requesting a lease"
                )
            })
    }

    /// Lowering the host limit preserves live grants and prevents new growth
    /// until usage has fallen inside the new budget.
    pub fn set_host_limit(&self, bytes: u64) -> anyhow::Result<()> {
        self.host_ledger()?
            .ledger()
            .ledger()
            .set_limit(nxrt_memory_api::Tier::Host, bytes);
        Ok(())
    }

    /// Bind all subsequent preparation, including nested package programs.
    /// A shared domain has one ceiling. Refuse incompatible local limits
    /// before modifying the configuration or opening any payloads.
    pub fn bind(self: &Arc<Self>, config: &mut crate::EngineConfig) -> anyhow::Result<()> {
        let previous = config.resources.as_ref();
        anyhow::ensure!(
            previous.is_none_or(|r| Arc::ptr_eq(self, &r.manager)),
            "engine already belongs to another resource scope, supply a fresh configuration"
        );
        let device = self.configured_limit()?;
        let requested = config.limits.vram_limit;
        if requested != ResourceLimit::Auto
            && !previous.map_or_else(
                || requested == crate::ResourceLimits::default().vram_limit,
                |r| requested == r.device,
            )
        {
            self.validate_limit(&DeviceCompatibilityDomain::Host, requested)?;
        }
        let requested = config.limits.host_ram_limit;
        let mut host = requested;
        if let Some(authority) = self
            .host_authority
            .lock()
            .map_err(|_| {
                anyhow::anyhow!("Host resource lock poisoned, rebuild the resource scope")
            })?
            .as_ref()
        {
            host = ResourceLimit::Bytes(authority.host_limit());
            anyhow::ensure!(
                requested == ResourceLimit::Auto
                    || requested == host
                    || previous.is_some_and(|r| r.host == requested),
                "host_ram_limit {requested:?} conflicts with shared Host limit {host:?}, inherit with Auto or configure a separate resource scope"
            );
        }
        config.limits.host_ram_limit = host;
        config.limits.vram_limit = device;
        config.resources = Some(ResourceBinding {
            manager: self.clone(),
            host,
            device,
        });
        Ok(())
    }
}

pub(crate) fn resolve(
    config: &crate::EngineConfig,
    supplied: Option<crate::memory_authority::SharedDomains>,
) -> anyhow::Result<Option<crate::memory_authority::SharedDomains>> {
    let Some(bound) = config.resources.as_ref() else {
        return Ok(supplied);
    };
    let bound: crate::memory_authority::SharedDomains = bound.manager();
    anyhow::ensure!(
        supplied
            .as_ref()
            .is_none_or(|other| Arc::ptr_eq(other, &bound)),
        "resource scope changed before model load, use the original manager"
    );
    Ok(Some(bound))
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum HostBindingError {
    #[error("Host authority publication lock is poisoned, create a new resource scope")]
    Poisoned,
    #[error(
        "model Host/Disk limits ({host_bytes}/{disk_bytes} bytes) conflict with the canonical server limits ({host}/{disk} bytes), configure the same Host/Disk limits for every load"
    )]
    Conflict {
        host_bytes: u64,
        disk_bytes: u64,
        host: u64,
        disk: u64,
    },
}
#[cfg(test)]
impl ResourceManager {
    pub(crate) fn poison_host_for_test(&self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = self.host_authority.lock().unwrap();
            panic!("simulate Host initialization failure")
        }));
    }
}

#[test]
fn common_pool_enforces_both_limits_without_aliasing_devices() -> anyhow::Result<()> {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{BackingPool, HolderId, MemoryAuthority};
    use std::time::{Duration, Instant};
    const M: u64 = 1 << 20;
    let pool = BackingPool::new(600 * M);
    let gpu = DeviceCompatibilityDomain::Cuda(0);
    let manager = ResourceManager::shared_backing(
        500 * M,
        ResourceLimit::Bytes(450 * M),
        pool.clone(),
        [gpu.clone()],
    )?;
    let host = manager.host_ledger()?;
    let mut bound = crate::EngineConfig::default();
    manager.bind(&mut bound)?;
    assert_eq!(bound.limits.host_ram_limit, ResourceLimit::Bytes(500 * M));
    let separate = ResourceManager::host_memory(500 * M)?;
    assert!(separate.bind(&mut bound).is_err());
    assert!(resolve(&bound, Some(separate)).is_err());
    manager.set_host_limit(480 * M)?;
    manager.bind(&mut bound)?;
    assert_eq!(bound.limits.host_ram_limit, ResourceLimit::Bytes(480 * M));
    let device = manager.authority(&gpu, 450 * M)?;
    let other = manager.authority(&DeviceCompatibilityDomain::Cuda(1), 450 * M)?;
    let holder = HolderId::new(42);
    let role = MemoryRole::Weights;
    let unrelated = other.reserve(Tier::Device, 400 * M, role, holder)?;
    let mut weight = device.reserve(Tier::Device, 400 * M, role, holder)?;
    let child = weight.split_off(200 * M)?;
    assert_eq!(pool.used(), 400 * M);
    assert_eq!(host.available(Tier::Host), 200 * M);
    let reporting = crate::memory_authority::EngineMemoryAccounting::new(
        crate::memory_authority::DomainBindings::with_local(device.clone(), host.ledger()),
    );
    assert_eq!(reporting.host_snapshot().headroom, 200 * M);
    assert_eq!(reporting.device_snapshot().headroom, 50 * M);
    assert_eq!(device.available(Tier::Device), 50 * M);
    assert!(host.try_acquire(Tier::Host, 400 * M, role, holder).is_err());
    pool.set_limit(100 * M);
    assert_eq!(reporting.host_snapshot().headroom, 0);
    assert_eq!(reporting.device_snapshot().headroom, 0);
    drop(weight);
    assert_eq!(pool.used(), 200 * M);
    assert!(host.try_acquire(Tier::Host, 1, role, holder).is_err());
    pool.set_limit(500 * M);
    let ticket = host.request(Tier::Host, 400 * M, role, holder);
    let grant = std::thread::scope(|s| {
        let waiter = s.spawn(|| ticket.acquire(Instant::now() + Duration::from_secs(3)));
        drop(child);
        waiter.join().unwrap()
    })?;
    assert_eq!(pool.used(), 400 * M);
    drop((grant, unrelated));
    assert_eq!(
        (pool.used(), pool.peak(), pool.returned()),
        (0, 400 * M, 800 * M)
    );
    #[cfg(feature = "host-pressure")]
    {
        let weights = device.reserve(Tier::Device, 400 * M, role, holder)?;
        let scratch = host.workspace_queue().request(400 * M, 1)?;
        assert_eq!(host.used(Tier::Host), 0);
        let live = std::thread::scope(|scope| {
            let waiting = scope.spawn(|| scratch.acquire(Instant::now() + Duration::from_secs(5)));
            drop(weights);
            waiting.join().unwrap()
        })?;
        assert_eq!((pool.used(), host.used(Tier::Host)), (400 * M, 400 * M));
        manager.set_host_limit(300 * M)?;
        assert!(host.try_acquire(Tier::Host, 1, role, holder).is_err());
        assert!(device.reserve(Tier::Device, 101 * M, role, holder).is_err());
        drop(live);
        assert_eq!((pool.used(), pool.returned()), (0, 1600 * M));
    }
    Ok(())
}

#[test]
fn conflicting_binding_never_widens_a_callers_budget() -> anyhow::Result<()> {
    let manager = ResourceManager::host_memory(600)?;
    let mut cfg = crate::EngineConfig::default();
    cfg.limits.host_ram_limit = ResourceLimit::Bytes(300);
    for _ in 0..2 {
        assert!(manager.bind(&mut cfg).is_err());
        assert_eq!(cfg.limits.host_ram_limit, ResourceLimit::Bytes(300));
        assert!(cfg.resources.is_none());
    }
    cfg.limits.host_ram_limit = ResourceLimit::Auto;
    manager.bind(&mut cfg)?;
    cfg.limits.host_ram_limit = ResourceLimit::Bytes(300);
    assert!(manager.bind(&mut cfg).is_err());
    assert_eq!(cfg.limits.host_ram_limit, ResourceLimit::Bytes(300));
    Ok(())
}

#[test]
fn shared_device_limit_changes_only_through_the_manager() -> anyhow::Result<()> {
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let manager = ResourceManager::new(ResourceLimit::Bytes(600));
    let domain = DeviceCompatibilityDomain::Host;
    let device = manager.authority(&domain, 600)?;
    let claim = || device.reserve(Tier::Device, 800, MemoryRole::Weights, HolderId::new(1));
    assert!(claim().is_err());
    manager.reconfigure_limit(ResourceLimit::Bytes(900))?;
    let lease = claim()?;
    assert!(
        manager
            .reconfigure_limit(ResourceLimit::Bytes(600))
            .is_err()
    );
    assert_eq!(manager.configured_limit()?, ResourceLimit::Bytes(900));
    assert_eq!(device.limit_bytes(), 900);
    drop(lease);
    manager.reconfigure_limit(ResourceLimit::Bytes(600))?;
    assert!(claim().is_err());
    assert_eq!(
        manager.authority(&domain, 600)?.authority_id(),
        device.authority_id()
    );
    Ok(())
}
