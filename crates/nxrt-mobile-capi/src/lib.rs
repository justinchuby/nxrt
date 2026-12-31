//! Link the selected mobile surfaces in one dependency graph. Packaging uses
//! cargo rustc --crate-type staticlib to include the selected C exports once.
pub use nxrt_capi as native;
#[cfg(feature = "genai")]
pub use nxrt_genai_capi as generation;

#[cfg(test)]
mod tests {
    #[test]
    fn linked_surfaces_are_callable() {
        assert!(!super::native::nxrt_get_version_string().is_null());
        #[cfg(feature = "workflow")]
        let _ = super::native::workflow::nxrt_inspect_workflow_model;
        #[cfg(feature = "genai")]
        assert!(super::generation::oge_last_error().is_null());
    }
}
