use crate::{DataType, NSQualityOfService};

#[derive(Clone, Debug)]
pub struct CompilationDescriptor {
    /// Storage types of the target tensors: one for all targets or one per target. `None` stores
    /// Float16 results as Float32 and keeps every other type.
    pub output_types: Option<Vec<DataType>>,
    /// Require a successful load from the system compiler cache. Never
    /// compile, invalidate or stage source files in this mode.
    pub require_cached_model: bool,
    /// Reuse a live stateless model with the same native identifier and QoS.
    /// Strict compiler cache checks always bypass the live index.
    pub share_loaded_program: bool,
    pub quality_of_service: NSQualityOfService,
}

impl Default for CompilationDescriptor {
    fn default() -> Self {
        Self {
            output_types: None,
            require_cached_model: false,
            share_loaded_program: false,
            quality_of_service: NSQualityOfService::Default,
        }
    }
}
