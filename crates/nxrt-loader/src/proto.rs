//! ONNX protobuf decoding.
//!
//! The `onnx` submodule contains the `prost`-generated types compiled from the
//! vendored `nxrt-ir/proto/onnx.proto3` by that crate's build script.
//! [`decode_model`] parses a
//! serialized `ModelProto` from bytes.

use prost::Message;

use crate::LoaderError;

/// The `prost`-generated ONNX protobuf types (package `onnx`).
pub use nxrt_ir::onnx;

pub use onnx::ModelProto;

/// Encoded `FileDescriptorSet` for the exact vendored ONNX schema used to
/// generate [`onnx`]. Textual codecs use this descriptor so every present and
/// future field in the bound proto is handled from one source of truth.
pub const FILE_DESCRIPTOR_SET: &[u8] = nxrt_ir::ONNX_FILE_DESCRIPTOR_SET;

/// Admit serialized ONNX structure without allocating its decoded messages.
/// Inspection/projection readers must call this before their own protobuf decode.
pub fn admit_model(bytes: &[u8], limits: &crate::OnnxLoadLimits) -> Result<(), LoaderError> {
    crate::limits::admit_wire(bytes, limits, crate::limits::TensorStorage::AllowExternal)
}

/// Decode a [`ModelProto`] from serialized protobuf bytes after admission.
pub fn decode_model(
    bytes: &[u8],
    limits: &crate::OnnxLoadLimits,
) -> Result<ModelProto, LoaderError> {
    decode_with_policy(bytes, limits, crate::limits::TensorStorage::AllowExternal)
}

pub(crate) fn decode_with_policy(
    bytes: &[u8],
    limits: &crate::OnnxLoadLimits,
    storage: crate::limits::TensorStorage,
) -> Result<ModelProto, LoaderError> {
    crate::limits::admit_wire(bytes, limits, storage)?;
    ModelProto::decode(bytes).map_err(|e| LoaderError::ProtobufParse(e.to_string()))
}

/// Convert an ONNX protobuf **TextFormat** (`.textproto`) document into the
/// binary protobuf wire encoding of a `ModelProto`.
///
/// Parsing is descriptor-driven from the exact vendored ONNX schema (via
/// [`FILE_DESCRIPTOR_SET`]), so every bound message, field, oneof, and enum is
/// covered — the same source of truth used to generate the prost types. The
/// returned bytes are byte-for-byte loadable by [`decode_model`] and the
/// weight/graph build path, so a textproto fixture flows through the identical
/// binary-decode pipeline as a real `.onnx` model.
///
/// This conversion preserves external-data descriptors. Path-based loader
/// entry points resolve them relative to the TextFormat file's directory.
pub fn textproto_to_binary(
    text: &str,
    limits: &crate::OnnxLoadLimits,
) -> Result<Vec<u8>, LoaderError> {
    crate::limits::admit_text(text, limits)?;
    let dynamic = prost_reflect::DynamicMessage::parse_text_format(model_descriptor(), text)
        .map_err(|e| LoaderError::TextProtoParse(e.to_string()))?;
    admitted_binary(dynamic, limits)
}

/// The single ONNX ModelProto descriptor for wire admission and textual codecs.
pub fn model_descriptor() -> prost_reflect::MessageDescriptor {
    use prost_reflect::DescriptorPool;
    use std::sync::OnceLock;
    static POOL: OnceLock<DescriptorPool> = OnceLock::new();
    POOL.get_or_init(|| {
        DescriptorPool::decode(FILE_DESCRIPTOR_SET).expect("valid ONNX descriptors")
    })
    .get_message_by_name("onnx.ModelProto")
    .expect("ONNX ModelProto descriptor")
}

/// Reflect an ONNX message using the vendored schema.
pub fn to_dynamic(proto: &ModelProto) -> Result<prost_reflect::DynamicMessage, LoaderError> {
    prost_reflect::DynamicMessage::decode(model_descriptor(), proto.encode_to_vec().as_slice())
        .map_err(|err| LoaderError::ProtobufParse(err.to_string()))
}

/// Render standard protobuf TextFormat, preserving external-data descriptors.
pub fn to_textproto(proto: &ModelProto) -> Result<String, LoaderError> {
    let options = prost_reflect::text_format::FormatOptions::new().pretty(true);
    Ok(to_dynamic(proto)?.to_text_format_with_options(&options))
}

/// Render standard protobuf JSON using the same mapping as the reader.
#[cfg(feature = "protojson")]
pub fn to_json(proto: &ModelProto) -> Result<String, LoaderError> {
    serde_json::to_string_pretty(&to_dynamic(proto)?)
        .map_err(|err| LoaderError::ProtoJson(err.to_string()))
}

/// Parse a single ProtoJSON document with the standard descriptor mapping.
/// File readers also apply source and model admission around this codec.
#[cfg(feature = "protojson")]
pub fn parse_json(source: &str) -> Result<prost_reflect::DynamicMessage, serde_json::Error> {
    let mut de = serde_json::Deserializer::from_str(source);
    let message = prost_reflect::DynamicMessage::deserialize(model_descriptor(), &mut de)?;
    de.end()?;
    Ok(message)
}

#[cfg(feature = "protojson")]
pub(crate) fn json_to_binary(
    source: &str,
    limits: &crate::OnnxLoadLimits,
) -> Result<Vec<u8>, LoaderError> {
    crate::limits::admit_json(source, limits)?;
    let dynamic = parse_json(source).map_err(|e| LoaderError::ProtoJson(e.to_string()))?;
    admitted_binary(dynamic, limits)
}

fn admitted_binary(
    dynamic: prost_reflect::DynamicMessage,
    limits: &crate::OnnxLoadLimits,
) -> Result<Vec<u8>, LoaderError> {
    crate::limits::check(
        "binary_bytes",
        dynamic.encoded_len(),
        limits.binary_bytes.get(),
    )?;
    let binary = dynamic.encode_to_vec();
    admit_model(&binary, limits)?;
    Ok(binary)
}
