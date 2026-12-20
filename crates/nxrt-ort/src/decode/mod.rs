//! Low-level incremental model execution built on ORT IoBinding.
//!
//! This module owns one forward pass at a time: raw tensor I/O, IoBinding, and
//! runtime-owned KV buffer state including cursors and rewind. It deliberately
//! does not select tokens, apply sampling or constraints, enforce stop
//! conditions, or drive a multi-step generation loop. Those policies belong to
//! `nxrt-engine`, behind its `DecodeBackend` adapter seam.

#![allow(clippy::arc_with_non_send_sync)]
// ORT Values are session-owned handles. These Arcs provide shared ownership inside
// one decode session; they are not used to move Values across threads.

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(feature = "cuda")]
#[cfg(feature = "cuda")]
use crate::device_sampler::{CudaSampler, DeviceSampler};
use crate::{
    DataType, IoBinding, MemoryInfo, OrtError, Result, RunPhaseError, Session, TensorInfo, Value,
};

use nxrt_ir::sample_logits::DeviceSampleParams;

/// KV binding strategy selected for a decode session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeKvMode {
    /// ORT allocates `present.*` outputs; those OrtValues are rebound as next
    /// step's `past_key_values.*` inputs. No Rust-side KV copy is performed.
    ZeroCopyRebind,
    /// Explicit caller-selected `past_present_share_buffer` mode. One max-length
    /// OrtValue per KV tensor is bound as both past input and present output.
    SharedBuffer,
}

/// Static-cache output binding strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticCacheBindingMode {
    /// Bind `updated_key_cache.N` / `updated_value_cache.N` to the same
    /// runtime-owned OrtValue as the corresponding input cache.
    InPlaceAlias,
    /// Bind outputs to a second runtime-owned buffer and swap handles after a
    /// run. This is the fallback if an ORT build rejects input/output aliasing.
    HandleSwap,
}

/// Introspected static-cache model signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticCacheSignature {
    pub layers: usize,
    pub max_len: usize,
    pub kv_dim: usize,
    pub dtype: DataType,
    pub has_position_ids: bool,
}

/// Snapshot of a runtime-owned static-cache KV buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticCacheBufferInfo {
    pub input_name: String,
    pub output_name: String,
    pub shape: Vec<i64>,
    pub dtype: DataType,
    pub data_ptr: usize,
    pub numel: usize,
}

/// Options for [`StaticCacheDecodeSession`].
#[derive(Debug, Clone)]
pub struct StaticCacheDecodeOptions {
    pub batch_size: i64,
}

impl Default for StaticCacheDecodeOptions {
    fn default() -> Self {
        Self { batch_size: 1 }
    }
}

/// Options for [`DecodeSession`].
#[derive(Debug, Clone)]
pub struct DecodeSessionOptions {
    /// Batch size for empty/shared KV buffers. Generation currently uses 1.
    pub batch_size: i64,
    /// Maximum logical context length. Required for shared-buffer mode.
    pub max_length: Option<usize>,
    /// Explicitly enable or disable the low-level shared-buffer ABI.
    ///
    /// `None` defaults to functional past/present rebinding; artifact custom
    /// metadata never changes execution mode.
    pub past_present_share_buffer: Option<bool>,
}

impl Default for DecodeSessionOptions {
    fn default() -> Self {
        Self {
            batch_size: 1,
            max_length: None,
            past_present_share_buffer: None,
        }
    }
}

mod io;
use io::{KvPair, StaticCacheAbi, StaticCacheInputRole, detect_static_cache, infer_kv_pairs};

mod static_cache;
pub use static_cache::{BatchedStaticCacheDecodeSession, StaticCacheDecodeSession};
use static_cache::{StaticCacheBuffer, StaticCachePair};

mod dynamic;
pub use dynamic::DecodeSession;

mod kv_growth;
use kv_growth::{GrowDevice, grow_kv_value, kv_capacity_bucket};

use nxrt_decode::batch::BatchedDecodeSession;

fn batch_error(error: OrtError) -> nxrt_model_io::ModelIoError {
    match error {
        OrtError::ModelIo(source) => source,
        source => nxrt_model_io::ModelIoError::BackendExecution {
            backend: "ORT",
            operation: "batched decode".into(),
            source: Box::new(source),
        },
    }
}

mod shared_batch;
pub use shared_batch::{BatchedSharedBufferDecodeSession, SharedBufferBatchOptions};

/// Convert a logits `Value` to a contiguous Float32 `[B, S, vocab]` tensor.
mod tensor;
#[cfg(feature = "cuda")]
use tensor::device_logits_to_host_value;
use tensor::{
    allocate_static_cache_buffers, clone_value_to_owned, empty_past_value, gather_logits_rows,
    to_f32_logits, zeroed_value,
};
