//! Shared NXRT plugin types and bindings to the Metal resource bridge and mlx-c.

#[allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code,
    clippy::all
)]
pub mod ort {
    pub use nxrt_api::*;
    include!(concat!(env!("OUT_DIR"), "/resources.rs"));
}

#[allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code,
    clippy::all
)]
pub mod mlx {
    include!(concat!(env!("OUT_DIR"), "/mlx.rs"));
}
