//! # `onnx-std`
//!
//! A pure-Rust ONNX **standard library** — model I/O, textual format, and an
//! extensible validator — built on the shared runtime IR. This is the first
//! wave of the design.
//!
//! ## Relationship to the rest of the workspace
//!
//! `onnx-std` does **not** define its own IR. The
//! `Graph` / `Node` / `Value` / `Tensor` / `WeightRef` types are reused verbatim
//! from [`nxrt_ir`], and the protobuf parse/encode stack is
//! reused from [`nxrt_loader`]. `onnx-std` is the *standard-library*
//! layer on top: ergonomic model I/O, a human-readable text format, and a
//! checker — the concerns the design assigns to the ONNX library rather than the
//! inference runtime.
//!
//! ```text
//! onnx-std  ──(standard lib: load/save/print/check)
//!    │
//!    └─ depends on ─▶ nxrt-ir      (shared Graph/Node/Value IR)
//!    └─ depends on ─▶ nxrt-loader  (protobuf serde + weight mmap)
//! ```
//!
//! ## What this wave covers
//!
//! | Area       | Feature | Status |
//! |------------|---------|--------|
//! | Model I/O  | [`load_model`] / [`save_model`] round-trip | ✅ |
//! | Text DSL   | [`Model::to_text`] / [`Model::from_text`] | ✅ |
//! | Schemas    | [`schema`] op schemas and opset-aware registry | ✅ |
//! | Checker    | [`check::OnnxChecker`] extensible validator | ✅ (schema-aware) |
//! | Shapes     | [`shape::infer_shapes`] symbolic shape inference | ✅ |
//! | Versioning | [`version::VersionConverter`] opset conversion | ✅ |
//! | TextFormat | [`textproto`] protobuf TextFormat I/O | ✅ |
//!
//! JSON and protobuf TextFormat are descriptor-driven from the exact vendored
//! ONNX proto, so every bound message, field, oneof, and enum is covered. The
//! readable text DSL appends a protobuf-TextFormat extension containing only
//! fields outside the graph syntax. The parsed DSL is authoritative for every
//! field it represents, while the explicit extension preserves the remainder.
//!
//! Deferred to later waves (see `// FOLLOW-UP` markers): the complete operator
//! catalog, remaining function/IR-gate checker rules, custom-op registration
//! and Python bindings. Training semantics are out of scope.
//!
//! ## Example
//!
//! ```no_run
//! let model = onnx_std::load_model("model.onnx")?;
//! println!("{}", model.to_text());
//! let report = model.validate();
//! assert!(report.is_valid());
//! onnx_std::save_model(&model, "roundtrip.onnx")?;
//! # Ok::<(), onnx_std::Error>(())
//! ```

#![forbid(unsafe_code)]

pub mod canonical;
pub mod check;
mod codec;
mod error;
pub mod json;
pub mod metadata_hints;
mod model;
pub mod pipeline;
mod proto_serde;
pub mod schema;
pub mod shape;
pub mod text;
pub mod textproto;
pub mod version;

pub use error::{Error, Result};
pub use metadata_hints::{
    HintEntry, HintScope, HintSource, HintValue, MetadataHints, MetadataWarning, ModelHints,
    NodeHintMap, NodeHints, NodePath, NodePathSegment, PlacementStrength,
};
pub use model::{
    DeviceConfigurationProto, IntIntListEntryProto, Model, NodeDeviceConfigurationProto,
    OpaqueProto, ShardedDimProto, ShardingSpecProto, SimpleShardedDimProto, load_model, save_model,
    simple_sharded_dim_proto,
};

// Re-export the shared IR and the metadata/weight types so downstream users can
// build and inspect models without depending on the runtime crates directly
// (the IR is shared, not re-defined here).
pub use nxrt_ir as ir;
pub use nxrt_loader::{ModelMetadata, WeightStore};

pub use check::{OnnxChecker, Severity, ValidationResult, ValidationRule, Violation};
pub use codec::{Json, Text, TextCodec, TextProto};
pub use schema::{
    AttributeDefault, AttributeSpec, AttributeType, InputSpec, OpSchema, OutputSpec, SchemaError,
    SchemaRegistry, TypeConstraint,
};
pub use shape::{ShapeError, ShapeInferenceResult, infer_shapes};
pub use text::{PrintOptions, from_text, to_text, to_text_with};
pub use version::{
    AdaptResult, ChangedNode, ConvertError, ConvertReport, IncompatibleOp, OpAdapter, OpsetDomain,
    TARGET_OPSET, VersionConverter,
};
