//! One shared funding domain for independently built test workers.
use nxrt_engine::{
    DeviceCompatibilityDomain, DeviceMemoryAuthority, HostMemoryAuthority, MemoryAuthorityProvider,
    ResourceLimit,
};
use nxrt_memory_governor::ProcessMemoryManager;
use std::sync::{Arc, Mutex};
// This uses the public serving-policy seam: both workflow components and
// outer Engine must retain the same actual Host books and process manager.
struct SharedComponentHostPolicy {
    manager: ProcessMemoryManager,
    host: Mutex<Option<HostMemoryAuthority>>,
}
impl MemoryAuthorityProvider for SharedComponentHostPolicy {
    fn process_memory_manager(&self) -> ProcessMemoryManager {
        self.manager.clone()
    }
    fn host_authority(
        &self,
        host_bytes: u64,
        disk_bytes: u64,
    ) -> anyhow::Result<HostMemoryAuthority> {
        let mut owner = self.host.lock().unwrap();
        let host = owner.get_or_insert_with(|| HostMemoryAuthority::new(host_bytes, disk_bytes));
        anyhow::ensure!(
            host.host_limit() == host_bytes && host.disk_limit() == disk_bytes,
            "the test serving policy must retain one canonical requested Host/Disk authority"
        );
        Ok(host.clone())
    }
    fn validate_limit(
        &self,
        _: &DeviceCompatibilityDomain,
        _: ResourceLimit,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn authority(
        &self,
        domain: &DeviceCompatibilityDomain,
        bytes: u64,
    ) -> anyhow::Result<DeviceMemoryAuthority> {
        Ok(DeviceMemoryAuthority::new(domain.clone(), bytes))
    }
}

pub fn shared_host_policy() -> anyhow::Result<Arc<dyn MemoryAuthorityProvider>> {
    Ok(Arc::new(SharedComponentHostPolicy {
        manager: ProcessMemoryManager::new()?,
        host: Mutex::new(None),
    }))
}
