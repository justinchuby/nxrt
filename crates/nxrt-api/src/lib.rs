//! NXRT-owned wire types shared by plugin hosts, providers and the reference adapter.
//! Keep ABI 32 slot order stable. See the crate README for the conformance check.

/// Release whose plugin ABI this host advertises.
pub const ORT_VERSION: &str = "1.32.0";

// Paths are UTF-16 on Windows. Other character pointers remain narrow everywhere.
#[cfg(windows)]
pub type NxrtPathChar = u16;
#[cfg(not(windows))]
pub type NxrtPathChar = std::ffi::c_char;

// MSVC uses signed int even for C enums with only non-negative discriminants.
#[cfg(target_env = "msvc")]
pub type NxrtUnsignedEnum = std::ffi::c_int;
#[cfg(not(target_env = "msvc"))]
pub type NxrtUnsignedEnum = std::ffi::c_uint;

#[allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    clippy::type_complexity
)]
mod wire;
pub use wire::*;
