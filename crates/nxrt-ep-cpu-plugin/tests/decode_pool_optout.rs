//! A linked ORT CPU factory cannot change Native's worker policy.

use nxrt_ep_api::abi::host_ort_api_base;
use nxrt_ep_cpu::decode_spmd::{PERSISTENT_POOL_ENV, build_from_env, counters};
use nxrt_ep_cpu_plugin::{CreateEpFactories, ReleaseEpFactory};
use std::ptr;

#[test]
fn linked_factory_does_not_change_native_worker_default() {
    assert!(
        std::env::var_os(PERSISTENT_POOL_ENV).is_none(),
        "this test describes the unset default; the environment overrides it"
    );
    let native_available = build_from_env(Some(2)).is_some();
    assert!(counters().is_none());

    let mut factory = ptr::null_mut();
    let mut count = 0;
    // SAFETY: the Native API base is static and the output slots are writable
    // for the one requested factory. This export ignores registration and logger.
    let status = unsafe {
        CreateEpFactories(
            ptr::null(),
            host_ort_api_base(),
            ptr::null(),
            &mut factory,
            1,
            &mut count,
        )
    };
    assert!(status.is_null() && count == 1 && !factory.is_null());
    // SAFETY: factory is the unique live factory just returned by this export.
    assert!(unsafe { ReleaseEpFactory(factory) }.is_null());

    assert!(
        counters().is_none(),
        "creating a factory started persistent workers"
    );
    assert_eq!(
        build_from_env(Some(2)).is_some(),
        native_available,
        "creating a foreign CPU factory must not change the Native worker default"
    );
}
