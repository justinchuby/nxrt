//! Descriptor-driven protobuf textual serialization.

use crate::{Error, Result};
use nxrt_loader::proto::ModelProto;
pub(crate) use nxrt_loader::proto::model_descriptor as descriptor;
use prost::Message;
use prost_reflect::DynamicMessage;

pub(crate) fn to_dynamic(proto: &ModelProto) -> Result<DynamicMessage> {
    DynamicMessage::decode(descriptor(), proto.encode_to_vec().as_slice())
        .map_err(|error| Error::Json(error.to_string()))
}

pub(crate) fn from_dynamic(message: &DynamicMessage) -> Result<ModelProto> {
    ModelProto::decode(message.encode_to_vec().as_slice())
        .map_err(|error| Error::Json(error.to_string()))
}
