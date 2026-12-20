//! Kernel conformance tests inspect provider-owned tensors, unfused source
//! nodes and device counters. Install the kernel implementation explicitly
//! here. Public device selection is exercised by trusted_cuda_plugin.rs.

use nxrt_session::{DevicePreference, SessionBuilder};

pub trait KernelFixture {
    fn kernel_device(self, preference: DevicePreference) -> Self;
}

impl KernelFixture for SessionBuilder {
    fn kernel_device(self, preference: DevicePreference) -> Self {
        #[cfg(feature = "cuda")]
        if let DevicePreference::Gpu { index } = preference {
            let provider = nxrt_ep_cuda::CudaExecutionProvider::initialized(index.unwrap_or(0))
                .expect("initialize CUDA kernel fixture");
            return self.execution_provider(std::sync::Arc::new(provider));
        }
        self.device(preference)
    }
}
