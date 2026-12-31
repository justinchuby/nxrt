//! One shared funding domain for independently built test workers.
use nxrt_engine::{ResourceLimits, ResourceManager};
use std::sync::Arc;
pub fn shared_host_policy() -> anyhow::Result<Arc<ResourceManager>> {
    Ok(Arc::new(ResourceManager::new(
        ResourceLimits::default().vram_limit,
    )))
}
