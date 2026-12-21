//! Raw mlx-c and MLX primitive bridge. The caller owns handle lifetimes.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
#![allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    clippy::all
)]
include!(concat!(env!("OUT_DIR"), "/mlx.rs"));

#[cfg(feature = "completion-test-probe")]
pub mod probe {
    use super::{mlx_array, mlx_stream};
    use std::ffi::{c_char, c_void};
    unsafe extern "C" {
        pub fn nxrt_mlx_probe_storage_contract(error: *mut c_char, capacity: usize) -> i32;
        pub fn nxrt_mlx_probe_create(mode: i32) -> *mut c_void;
        pub fn nxrt_mlx_probe_destroy(raw: *mut c_void);
        pub fn nxrt_mlx_probe_open(raw: *mut c_void);
        pub fn nxrt_mlx_probe_encoded(raw: *mut c_void) -> i32;
        pub fn nxrt_mlx_probe_output_donatable(raw: *mut c_void) -> i32;
        pub fn nxrt_mlx_probe_donation_reused(raw: *mut c_void) -> i32;
        pub fn nxrt_mlx_probe_result(raw: *mut c_void, value: *mut f32) -> i32;
        pub fn nxrt_mlx_probe_submit(
            raw: *mut c_void,
            input: mlx_array,
            stream: mlx_stream,
            error: *mut c_char,
            capacity: usize,
        ) -> i32;
    }
}
