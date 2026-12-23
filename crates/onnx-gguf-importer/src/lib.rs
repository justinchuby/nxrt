//! Lower admitted GGUF groups into typed ONNX graphs and keyed weight bindings.
//! Header inspection reports outstanding payload checks; it does not admit a model.
#![forbid(unsafe_code)]

mod gguf;
pub use gguf::*;

use nxrt_mobius::{MobiusError, Result, builder, component, models, nn};
