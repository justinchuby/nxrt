//! Compact active-trimmed KV + exact-boundary recurrent sidecar codec for
//! `NativeDecodeSession` tiered RAM+SSD prefix caching.
//!
//! Fixed-capacity attention KV tensors (e.g., `[1, H, 32768, D]`) are trimmed
//! along axis 2 to `[0..current_len]` on export and zero-padded back to
//! `[0..capacity]` on import, shrinking 32K-context prefix checkpoints on SSD
//! by ~10x while keeping recurrent GDN/Conv/PLE states in an exact-boundary
//! paired sidecar (`_recurrent_sidecars/<sig>/<hash>.nxrec`).

use std::collections::HashSet;

use anyhow::{Context, bail};
use nxrt_ir::DataType;
use nxrt_kv::{TieredPrefixBlock, compute_prefix_block_chain};
use sha2::{Digest, Sha256};

use super::{HostPastCheckpointState, NativeDecodeSession, NativeHostPastCheckpoint};

/// Content covers the complete decoder for durable storage. An engine-local
/// RAM cache can skip the scan. Prepared execution binds packed arithmetic
/// and both physical cache types independently of the logical source.
#[derive(Clone, Copy, Default)]
pub(crate) struct TieredPrefixIdentity {
    pub(crate) content: Option<[u8; 32]>,
    pub(crate) execution: Option<[u8; 32]>,
}

pub(crate) struct StagedPrefixBlock {
    store: std::sync::Arc<nxrt_kv::TieredPrefixStore>,
    hash: nxrt_kv::PrefixBlockHash,
    block: nxrt_kv::TieredPrefixBlock,
    // The same lease follows the payload through publication and the final pin.
    lease: nxrt_memory_governor::MemoryLease,
}

impl StagedPrefixBlock {
    /// Export an exact physical boundary after prefill. The owning turn
    /// decides when to publish. Dropping it before commit queues no writes.
    pub(crate) fn capture(
        native: &mut NativeDecodeSession,
        store: std::sync::Arc<nxrt_kv::TieredPrefixStore>,
        scope: Option<crate::PrefixCacheScope>,
        hash: nxrt_kv::PrefixBlockHash,
        sidecar_sig: Option<&str>,
        memory: &dyn nxrt_memory_governor::MemoryGovernor,
    ) -> Option<Self> {
        let staged = native
            .export_tiered_prefix_block(scope, sidecar_sig, memory)
            .map(|(block, lease)| Self {
                store,
                hash,
                block,
                lease,
            });
        match staged {
            Ok(entry) => Some(entry),
            Err(error) => {
                tracing::warn!(boundary_tokens = native.current_len(), %error, "tiered prefix staging failed after prefill, continuing without caching");
                None
            }
        }
    }

    pub(crate) fn publish(self) {
        tracing::info!(
            boundary_tokens = self.block.token_len,
            block_bytes = self.block.total_bytes(),
            has_recurrent_sidecar = self.block.recurrent_sidecar.is_some(),
            "publishing committed tiered RAM+SSD prefix checkpoint"
        );
        if let Err(error) = self.store.put(self.hash, self.block, self.lease) {
            tracing::warn!(%error, "skipping tiered cache publication after committing the turn");
        }
    }
}

const KV_CODEC_MAGIC: &[u8; 4] = b"NKV1";
const REC_CODEC_MAGIC: &[u8; 4] = b"NRC1";
const CONDITIONED_MAGIC: &[u8; 4] = b"NXC1";
const MAX_CODEC_TENSORS: usize = 8_192;
const MAX_CODEC_RANK: usize = 16;
const MAX_CODEC_NAME_BYTES: usize = 4_096;
/// Minimum serialized bytes per tensor entry: name_len(4) + dtype(1) + rank(1) + trimmed(8) + payload_len(8) = 22.
const MIN_TENSOR_ENTRY_BYTES: usize = 22;

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, len: usize) -> anyhow::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("tiered prefix codec offset overflow")?;
        anyhow::ensure!(
            end <= self.bytes.len(),
            "truncated tiered prefix payload: needed {len} bytes at {}, only {} total",
            self.pos,
            self.bytes.len()
        );
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> anyhow::Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> anyhow::Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> anyhow::Result<String> {
        let len =
            usize::try_from(self.read_u32()?).context("tensor name length overflows usize")?;
        anyhow::ensure!(
            len <= MAX_CODEC_NAME_BYTES,
            "tiered prefix tensor name length {len} exceeds ceiling {MAX_CODEC_NAME_BYTES}"
        );
        let raw = self.read_exact(len)?;
        std::str::from_utf8(raw)
            .map(ToOwned::to_owned)
            .context("invalid UTF-8 tensor name in tiered prefix payload")
    }

    fn finish(self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.pos == self.bytes.len(),
            "trailing {} bytes in tiered prefix payload",
            self.bytes.len() - self.pos
        );
        Ok(())
    }
}

#[cfg(test)]
thread_local! {
    static FRAME_ENCODINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Plan the exact wire size from borrowed state. No tensor payload is
/// allocated or copied until the combined Host reservation succeeds.
struct FramePlan<'a> {
    magic: &'static [u8; 4],
    binding: Option<[u8; 32]>,
    bytes: usize,
    entries: Vec<ExportEntry<'a>>,
}

struct ExportEntry<'a> {
    name: &'a str,
    tensor: Source<'a>,
    active: Option<usize>,
    payload_len: usize,
}

enum Source<'a> {
    Tensor(&'a nxrt_session::Tensor),
    Bound(&'a mut super::DeviceIoBinding),
}

impl Source<'_> {
    fn layout(&self) -> (DataType, &[usize]) {
        match self {
            Self::Tensor(tensor) => (tensor.dtype, &tensor.shape),
            Self::Bound(binding) => (binding.dtype, binding.logical_shape()),
        }
    }
}

impl<'a> FramePlan<'a> {
    fn new(magic: &'static [u8; 4], binding: Option<[u8; 32]>) -> Self {
        Self {
            magic,
            binding,
            bytes: magic.len()
                + size_of::<u32>()
                + binding.map_or(0, |id| CONDITIONED_MAGIC.len() + id.len()),
            entries: Vec::new(),
        }
    }

    fn push(
        &mut self,
        name: &'a str,
        tensor: Source<'a>,
        active: Option<usize>,
    ) -> anyhow::Result<()> {
        let (dtype, shape) = tensor.layout();
        anyhow::ensure!(
            self.entries.len() < MAX_CODEC_TENSORS
                && name.len() <= MAX_CODEC_NAME_BYTES
                && shape.len() <= MAX_CODEC_RANK,
            "tiered prefix tensor '{name}' exceeds codec limits for count, name or rank. Reduce the checkpoint inventory"
        );
        if let Source::Tensor(t) = &tensor {
            anyhow::ensure!(
                t.layout.is_contiguous(shape),
                "tiered prefix tensor '{name}' must be contiguous for export"
            );
        }
        anyhow::ensure!(
            dtype.bit_size() > 0,
            "tiered prefix tensor '{name}' has unsupported dtype {dtype:?}"
        );
        let full = nxrt_ir::checked_expected_bytes(dtype, shape).with_context(|| {
            format!("tiered prefix tensor '{name}' shape overflows the host address space")
        })?;
        let payload_len = if let Some(rows) = active {
            let &[b, h, cap, d] = shape else {
                bail!("trimmed KV tensor '{name}' must be rank-4, got {shape:?}");
            };
            anyhow::ensure!(
                rows > 0 && rows <= cap && !dtype.is_sub_byte(),
                "tiered prefix tensor '{name}' needs byte-aligned rows within capacity {cap}, got {rows} rows at {dtype:?}"
            );
            nxrt_ir::checked_expected_bytes(dtype, &[b, h, rows, d])
                .with_context(|| format!("trimmed KV tensor '{name}' payload size overflow"))?
        } else {
            full
        };
        let header = MIN_TENSOR_ENTRY_BYTES + name.len() + shape.len() * size_of::<u64>();
        self.bytes = self
            .bytes
            .checked_add(header)
            .and_then(|n| n.checked_add(payload_len))
            .with_context(|| format!("tiered prefix frame size overflow at tensor '{name}'"))?;
        self.entries.push(ExportEntry {
            name,
            tensor,
            active,
            payload_len,
        });
        Ok(())
    }

    fn encode(self) -> anyhow::Result<Vec<u8>> {
        #[cfg(test)]
        FRAME_ENCODINGS.set(FRAME_ENCODINGS.get() + 1);
        let mut out = Vec::new();
        out.try_reserve_exact(self.bytes)
            .context("allocate admitted tiered prefix frame")?;
        if let Some(id) = self.binding {
            out.extend_from_slice(CONDITIONED_MAGIC);
            out.extend_from_slice(&id);
        }
        out.extend_from_slice(self.magic);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for ExportEntry {
            name,
            tensor,
            active,
            payload_len,
        } in self.entries
        {
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            let (dtype, shape) = tensor.layout();
            out.push(dtype as u8);
            out.push(shape.len() as u8);
            for &d in shape {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(active.unwrap_or(0) as u64).to_le_bytes());
            out.extend_from_slice(&(payload_len as u64).to_le_bytes());
            let tensor = match tensor {
                Source::Tensor(tensor) => tensor,
                Source::Bound(binding) => {
                    let len = binding.logical_shape()[2];
                    let (blocks, capacity, width) = super::cpu::live_kv_geometry(binding, len)?;
                    let span = len * width;
                    anyhow::ensure!(
                        span > 0 && blocks * span == payload_len,
                        "CPU prefix shape changed for '{name}'. Recompute the prefix"
                    );
                    for head in 0..blocks {
                        let start = out.len();
                        out.resize(start + span, 0);
                        binding
                            .read_bytes_range_into(head * capacity * width, &mut out[start..])?;
                    }
                    continue;
                }
            };
            let raw = tensor.as_bytes();
            if let Some(rows) = active {
                if payload_len == 0 {
                    continue;
                }
                let [b, h, cap, d] = tensor.shape[..] else {
                    unreachable!("validated rank")
                };
                // A nonempty, checked full shape bounds each product.
                let stride = cap * d * tensor.dtype.byte_size();
                let take = rows * d * tensor.dtype.byte_size();
                anyhow::ensure!(
                    raw.len() == b * h * stride,
                    "trimmed KV tensor '{name}' storage differs from its declared shape"
                );
                for slab in raw.chunks_exact(stride) {
                    out.extend_from_slice(&slab[..take]);
                }
            } else {
                anyhow::ensure!(
                    raw.len() == payload_len,
                    "tiered prefix tensor '{name}' storage differs from its declared shape"
                );
                out.extend_from_slice(raw);
            }
        }
        debug_assert_eq!(out.len(), self.bytes);
        Ok(out)
    }
}

struct DecodedTensorEntry<'a> {
    name: String,
    dtype: DataType,
    full_shape: Vec<usize>,
    active_axis2: Option<usize>,
    payload: &'a [u8],
}

fn read_tensor_entries<'a>(
    bytes: &'a [u8],
    expected_magic: &[u8; 4],
    binding: Option<[u8; 32]>,
) -> anyhow::Result<Vec<DecodedTensorEntry<'a>>> {
    let mut cur = Cursor::new(bytes);
    let actual = if bytes.starts_with(CONDITIONED_MAGIC) {
        cur.read_exact(CONDITIONED_MAGIC.len())?;
        Some(cur.read_exact(32)?)
    } else {
        None
    };
    anyhow::ensure!(
        actual == binding.as_ref().map(|id| id.as_slice()),
        "tiered prefix conditioning or scope differs from the active request. Recompute the prefix with matching inputs"
    );
    let magic = cur.read_exact(4)?;
    anyhow::ensure!(
        magic == expected_magic,
        "tiered prefix codec magic mismatch"
    );
    let count =
        usize::try_from(cur.read_u32()?).context("tiered prefix tensor count overflows usize")?;
    anyhow::ensure!(
        count <= MAX_CODEC_TENSORS,
        "tiered prefix tensor count {count} exceeds ceiling {MAX_CODEC_TENSORS}"
    );
    let max_plausible = bytes.len() / MIN_TENSOR_ENTRY_BYTES;
    anyhow::ensure!(
        count <= max_plausible,
        "tiered prefix tensor count {count} impossible for {}-byte payload",
        bytes.len()
    );
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let name = cur.read_string()?;
        let raw_dtype = cur.read_u8()?;
        let dtype = DataType::from_onnx(i32::from(raw_dtype))
            .filter(|d| d.bit_size() > 0)
            .with_context(|| format!("invalid dtype {raw_dtype} for '{name}'"))?;
        let rank = cur.read_u8()? as usize;
        anyhow::ensure!(
            rank <= MAX_CODEC_RANK,
            "tiered prefix tensor '{name}' rank {rank} exceeds ceiling {MAX_CODEC_RANK}"
        );
        let mut full_shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            full_shape.push(usize::try_from(cur.read_u64()?)?);
        }
        let trimmed = usize::try_from(cur.read_u64()?)?;
        let active_axis2 = (trimmed > 0).then_some(trimmed);
        let payload_len = usize::try_from(cur.read_u64()?)?;
        let payload = cur.read_exact(payload_len)?;
        entries.push(DecodedTensorEntry {
            name,
            dtype,
            full_shape,
            active_axis2,
            payload,
        });
    }
    cur.finish()?;
    Ok(entries)
}

impl NativeDecodeSession {
    #[cfg(test)]
    pub(crate) fn tiered_frames_encoded_on_thread() -> usize {
        FRAME_ENCODINGS.get()
    }

    /// Whether this decoder can safely export and import tiered RAM+SSD prefix
    /// blocks (host-accessible past map and live CPU binding rows, and
    /// no opaque node states). Hybrid recurrent (GDN/Conv/PLE) and compressed
    /// attention (QSA pooled indexer records + carries) live in `self.past`
    /// and are stored verbatim in the exact-boundary recurrent sidecar.
    pub(crate) fn supports_tiered_prefix_blocks(
        &mut self,
        scope: Option<crate::PrefixCacheScope>,
    ) -> bool {
        let ok = self.supports_past_snapshots()
            && self.has_semantic_node_state().is_ok_and(|has| !has)
            && self.request_conditioning_matches_materialized()
            && (self.conditioning_identity.is_none() || scope.is_some());
        if !ok {
            tracing::debug!(
                supports_past_snapshots = self.supports_past_snapshots(),
                has_cpu_kv = self.cpu_kv.is_some(),
                has_conditioning_identity = self.conditioning_identity.is_some(),
                "tiered prefix block cache declined by decoder capability check"
            );
        }
        ok
    }

    // A frozen input can be private even if two requests have equal tokens.
    // Bind the same scoped identity to the index and both physical frames.
    fn tiered_binding(&self, scope: Option<crate::PrefixCacheScope>) -> Option<[u8; 32]> {
        let identity = self.conditioning_identity?;
        let mut hash = Sha256::new();
        hash.update(b"nxrt.native.scoped-conditioning.v1");
        hash.update(scope?.as_bytes());
        hash.update(identity.bytes());
        Some(hash.finalize().into())
    }

    /// Whether `name` is structurally proven to be a fixed-capacity attention
    /// KV tensor whose axis 2 is the token sequence axis (`[B, H, cap, D]`),
    /// safe to active-row trim to `[0..current_len]` on export and zero-pad
    /// back to `[0..cap]` on import. Recurrent matrices (even if named
    /// `past_key_values.*.recurrent_state`) and compressed QSA records fail
    /// this check and are preserved verbatim in the paired `.nxrec` sidecar.
    fn is_trimmable_fixed_kv(&self, name: &str, shape: &[usize]) -> bool {
        let Some(fixed_ctx) = self.fixed_attention_context else {
            return false;
        };
        if shape.len() != 4 || shape[2] != fixed_ctx || self.compressed_state.contains_past(name) {
            return false;
        }
        self.state_bindings.get(name).is_some_and(|b| {
            b.single_slot_alias
                || b.multi_slot_alias.is_some()
                || (matches!(b.update, nxrt_metadata::StateUpdate::Append)
                    && b.sequence_axis == Some(2))
        })
    }

    fn sidecar_state_names(&self) -> HashSet<String> {
        // Put every non-KV replacement state (GDN recurrent, GDN conv, PLE,
        // `past_key_values.*.recurrent_state`) and every compressed-attention
        // record/carry verbatim into the paired `.nxrec` sidecar. Only proven
        // attention KV tensors (Append or fixed-slot ScatterElements KV) live
        // in the primary `.nxkv` block.
        self.state_bindings
            .replacements()
            .filter(|name| {
                self.state_bindings
                    .get(name)
                    .is_none_or(|b| !(b.single_slot_alias || b.multi_slot_alias.is_some()))
            })
            .chain(self.compressed_state.state_past_names())
            .cloned()
            .collect()
    }

    /// Compute the deterministic model+schema namespace and optional recurrent
    /// sidecar signature (`Some(<16-hex>)` for hybrid GDN/Conv/PLE models,
    /// `None` for pure KV models).
    fn tiered_prefix_identity(
        &self,
        model: TieredPrefixIdentity,
        scope: Option<crate::PrefixCacheScope>,
    ) -> (Vec<u8>, Option<String>) {
        let mut ns = Sha256::new();
        if let Some(binding) = self.tiered_binding(scope) {
            ns.update(b"nxrt-native-conditioned-prefix-v1");
            ns.update(binding);
        } else {
            ns.update(b"nxrt-native-tiered-prefix-v2");
        }
        for identity in [
            scope.as_ref().map(crate::PrefixCacheScope::as_bytes),
            model.content.as_ref(),
            model.execution.as_ref(),
        ] {
            ns.update([u8::from(identity.is_some())]);
            if let Some(bytes) = identity {
                ns.update(bytes);
            }
        }
        ns.update((self.fixed_attention_context.unwrap_or(0) as u64).to_le_bytes());
        let mut sorted_inputs: Vec<&str> = self.kv_inputs.iter().map(String::as_str).collect();
        sorted_inputs.sort_unstable();
        let recurrent = self.sidecar_state_names();
        let mut rec_hasher = Sha256::new();
        rec_hasher.update(b"nxrt-recurrent-sidecar-sig-v1");
        let mut has_recurrent_entry = false;
        for name in sorted_inputs {
            ns.update((name.len() as u32).to_le_bytes());
            ns.update(name.as_bytes());
            if let Some(info) = self.session.inputs().iter().find(|i| i.name == name) {
                ns.update([info.dtype as u8]);
                if recurrent.contains(name) {
                    has_recurrent_entry = true;
                    rec_hasher.update((name.len() as u32).to_le_bytes());
                    rec_hasher.update(name.as_bytes());
                    rec_hasher.update([info.dtype as u8]);
                    if let Some(binding) = self.state_bindings.get(name) {
                        for &d in binding.seed_shape() {
                            rec_hasher.update((d as u64).to_le_bytes());
                        }
                    }
                }
            }
        }
        let namespace = ns.finalize().to_vec();
        let sidecar_sig = has_recurrent_entry.then(|| {
            let digest: [u8; 32] = rec_hasher.finalize().into();
            let mut hex = String::with_capacity(16);
            for b in &digest[..8] {
                use std::fmt::Write as _;
                let _ = write!(&mut hex, "{b:02x}");
            }
            hex
        });
        (namespace, sidecar_sig)
    }

    /// Compute the SHA-256 block chain for `tokens` scoped to this decoder.
    pub(crate) fn tiered_prefix_block_chain(
        &mut self,
        model: TieredPrefixIdentity,
        scope: Option<crate::PrefixCacheScope>,
        tokens: &[u32],
        block_tokens: usize,
    ) -> (Vec<(usize, nxrt_kv::PrefixBlockHash)>, Option<String>) {
        if !self.supports_tiered_prefix_blocks(scope) {
            return (Vec::new(), None);
        }
        let (ns, sig) = self.tiered_prefix_identity(model, scope);
        (compute_prefix_block_chain(&ns, tokens, block_tokens), sig)
    }

    /// Export the live decoder state at `self.current_len` as a compact
    /// active-trimmed KV block + optional exact-boundary recurrent sidecar.
    pub(crate) fn export_tiered_prefix_block(
        &mut self,
        scope: Option<crate::PrefixCacheScope>,
        sidecar_sig: Option<&str>,
        memory: &dyn nxrt_memory_governor::MemoryGovernor,
    ) -> anyhow::Result<(TieredPrefixBlock, nxrt_memory_governor::MemoryLease)> {
        use crate::engine::Holder;
        anyhow::ensure!(
            self.supports_tiered_prefix_blocks(scope),
            "tiered prefix export requires complete Host state and matching inputs. Use an explicit reuse scope for conditioned requests or skip caching"
        );
        anyhow::ensure!(
            self.current_len > 0,
            "cannot export an empty tiered prefix block (current_len == 0)"
        );
        self.past.require_host_completion()?;
        let recurrent = self.sidecar_state_names();
        let mut names: Vec<_> = self.past.keys().collect();
        names.sort_unstable();
        let binding = self.tiered_binding(scope);
        let mut kv = FramePlan::new(KV_CODEC_MAGIC, binding);
        let mut rec = FramePlan::new(REC_CODEC_MAGIC, binding);
        for name in names {
            let tensor = &self.past[name];
            if recurrent.contains(name) {
                rec.push(name, Source::Tensor(tensor), None)?;
            } else {
                let active = (self.is_trimmable_fixed_kv(name, &tensor.shape)
                    && tensor.shape[2] > self.current_len)
                    .then_some(self.current_len);
                kv.push(name, Source::Tensor(tensor), active)?;
            }
        }
        if let Some(cpu) = &mut self.cpu_kv {
            for (name, binding) in cpu.prefix_bindings() {
                anyhow::ensure!(
                    binding.logical_shape().get(2) == Some(&self.current_len)
                        && !self.past.contains_key(name),
                    "CPU prefix binding '{name}' is stale or duplicated. Recompute the prefix"
                );
                kv.push(name, Source::Bound(binding), None)?;
            }
        }
        let rec = (!rec.entries.is_empty()).then_some(rec);
        let bytes = kv
            .bytes
            .checked_add(rec.as_ref().map_or(0, |frame| frame.bytes))
            .context("combined tiered prefix size overflow")?;
        let lease = memory
            .reserve(
                nxrt_memory_api::Tier::Host,
                bytes as u64,
                Holder::RecurrentPrefixSnapshot.role(),
                Holder::RecurrentPrefixSnapshot.id(),
            )
            .context("reserve Host bytes for a provisional tiered checkpoint")?;
        let block = TieredPrefixBlock {
            token_len: self.current_len,
            kv_bytes: kv.encode()?,
            recurrent_sidecar: rec.map(FramePlan::encode).transpose()?,
            sidecar_sig: sidecar_sig.unwrap_or_default().to_owned(),
        };
        debug_assert_eq!(lease.bytes(), block.total_bytes());
        Ok((block, lease))
    }

    /// Validate and atomically install a cached [`TieredPrefixBlock`] into
    /// live decoder state. Reuses existing uniquely-owned UMA shared buffers in
    /// place when shapes match and the committed rows need no protection.
    /// Pass the admitted Host append checkpoint when a turn relies on it
    /// for rollback. Empty slots and turns with independent undo pass None.
    pub(crate) fn import_tiered_prefix_block(
        &mut self,
        block: &TieredPrefixBlock,
        scope: Option<crate::PrefixCacheScope>,
        append_undo: Option<&mut NativeHostPastCheckpoint>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.supports_tiered_prefix_blocks(scope),
            "tiered prefix import requires complete Host state and matching inputs. Use an explicit reuse scope for conditioned requests or recompute the prefix"
        );
        anyhow::ensure!(
            block.token_len > 0,
            "cannot restore a zero-length tiered prefix, rebuild it from the prompt"
        );
        if let Some(ctx) = self.fixed_attention_context {
            anyhow::ensure!(
                block.token_len <= ctx,
                "tiered prefix block len {} exceeds fixed context ceiling {ctx}",
                block.token_len
            );
        }
        let binding = self.tiered_binding(scope);
        let mut kv_entries = read_tensor_entries(&block.kv_bytes, KV_CODEC_MAGIC, binding)?;
        let rec_entries = match &block.recurrent_sidecar {
            Some(bytes) => read_tensor_entries(bytes, REC_CODEC_MAGIC, binding)?,
            None => Vec::new(),
        };

        // Strict pre-validation of complete port inventory, dtypes, ranks,
        // fixed extents, and trimming bounds BEFORE allocating or mutating any
        // live decoder state.
        let expected_names: HashSet<&str> = self.kv_inputs.iter().map(String::as_str).collect();
        let recurrent = self.sidecar_state_names();
        let mut seen = HashSet::with_capacity(kv_entries.len() + rec_entries.len());
        for (entry, in_sidecar) in kv_entries
            .iter()
            .map(|e| (e, false))
            .chain(rec_entries.iter().map(|e| (e, true)))
        {
            anyhow::ensure!(
                recurrent.contains(&entry.name) == in_sidecar,
                "tiered prefix tensor '{}' is in the wrong KV or recurrent sidecar frame, rebuild the checkpoint",
                entry.name
            );
            anyhow::ensure!(
                expected_names.contains(entry.name.as_str()),
                "tiered prefix block contains unexpected state tensor '{}'",
                entry.name
            );
            anyhow::ensure!(
                seen.insert(entry.name.as_str()),
                "tiered prefix block contains duplicate state tensor '{}'",
                entry.name
            );
            if let Some(info) = self.session.inputs().iter().find(|i| i.name == entry.name) {
                anyhow::ensure!(
                    info.dtype == entry.dtype,
                    "tiered prefix tensor '{}' dtype {:?} != session dtype {:?}",
                    entry.name,
                    entry.dtype,
                    info.dtype
                );
                anyhow::ensure!(
                    info.shape.len() == entry.full_shape.len(),
                    "tiered prefix tensor '{}' rank {} != session rank {}",
                    entry.name,
                    entry.full_shape.len(),
                    info.shape.len()
                );
                for (axis, (dim, &actual)) in
                    info.shape.iter().zip(entry.full_shape.iter()).enumerate()
                {
                    if let nxrt_ir::Dim::Static(expected_dim) = dim {
                        anyhow::ensure!(
                            actual == *expected_dim,
                            "tiered prefix tensor '{}' axis {axis} extent {actual} != fixed {expected_dim}",
                            entry.name
                        );
                    }
                }
            }
            if let Some(binding) = self.state_bindings.get(&entry.name) {
                binding.validate_shape(
                    &entry.name,
                    entry.dtype,
                    &entry.full_shape,
                    block.token_len,
                )?;
                let seed = binding.seed_shape();
                anyhow::ensure!(
                    seed.len() == entry.full_shape.len(),
                    "tiered prefix tensor '{}' rank {} != binding rank {}",
                    entry.name,
                    entry.full_shape.len(),
                    seed.len()
                );
                for (axis, (&seed_dim, &actual)) in
                    seed.iter().zip(entry.full_shape.iter()).enumerate()
                {
                    if binding.sequence_axis == Some(axis) {
                        if matches!(binding.update, nxrt_metadata::StateUpdate::Append) {
                            anyhow::ensure!(
                                actual == block.token_len,
                                "append state '{}' seq axis {actual} != block len {}",
                                entry.name,
                                block.token_len
                            );
                        }
                    } else if seed_dim > 0 {
                        anyhow::ensure!(
                            actual == seed_dim,
                            "tiered prefix tensor '{}' axis {axis} extent {actual} != binding {seed_dim}",
                            entry.name
                        );
                    }
                }
            }
            let expected_full = nxrt_ir::checked_expected_bytes(entry.dtype, &entry.full_shape)
                .with_context(|| format!("shape overflow for '{}'", entry.name))?;
            if let Some(active) = entry.active_axis2 {
                anyhow::ensure!(
                    !entry.dtype.is_sub_byte()
                        && self.is_trimmable_fixed_kv(&entry.name, &entry.full_shape),
                    "tiered prefix tensor '{}' requires a byte-aligned fixed-capacity attention KV port for active-row trimming",
                    entry.name
                );
                let &[b, h, cap, d] = entry.full_shape.as_slice() else {
                    bail!("trimmed KV tensor '{}' must be rank-4", entry.name);
                };
                anyhow::ensure!(
                    active == block.token_len && active <= cap,
                    "trimmed KV tensor '{}' active len {active} inconsistent with block len {} / cap {cap}",
                    entry.name,
                    block.token_len
                );
                let expected_trimmed = b
                    .checked_mul(h)
                    .and_then(|n| n.checked_mul(active))
                    .and_then(|n| n.checked_mul(d))
                    .and_then(|n| n.checked_mul(entry.dtype.byte_size()))
                    .context("trimmed KV expected byte size overflow")?;
                anyhow::ensure!(
                    entry.payload.len() == expected_trimmed,
                    "trimmed KV tensor '{}' payload len {} != expected {expected_trimmed}",
                    entry.name,
                    entry.payload.len()
                );
            } else {
                anyhow::ensure!(
                    entry.payload.len() == expected_full,
                    "state tensor '{}' payload len {} != expected {expected_full}",
                    entry.name,
                    entry.payload.len()
                );
            }
        }
        anyhow::ensure!(
            seen.len() == expected_names.len(),
            "tiered prefix block has {} state tensors, expected complete inventory of {}",
            seen.len(),
            expected_names.len()
        );
        for rec_name in &recurrent {
            anyhow::ensure!(
                seen.contains(rec_name.as_str()),
                "tiered prefix block is missing required recurrent state '{rec_name}'"
            );
        }

        // An append checkpoint may retain only the addresses of writable
        // KV rows. A block replaces those rows, so keep the original map
        // intact and transfer it to the checkpoint only on successful import.
        let upgrade =
            append_undo.filter(|undo| self.cpu_kv.is_some() || undo.full_past().is_none());
        if let Some(undo) = &upgrade {
            anyhow::ensure!(
                std::sync::Arc::ptr_eq(&undo.origin, &self.physical_output_origin)
                    && undo.len == self.current_len
                    && undo.replaced_cpu.is_none()
                    && undo.len <= block.token_len,
                "tiered prefix replacement requires the original append boundary and a covering block; retry from the committed decoder state"
            );
        }

        // CPU bindings and ordinary tensors use the same wire layout. A worker
        // can choose either representation independently of the publisher.
        let staged_cpu = if let Some(cpu) = &mut self.cpu_kv {
            let ports: std::collections::HashMap<_, _> = kv_entries
                .iter()
                .map(|entry| (entry.name.as_str(), entry))
                .collect();
            let next = cpu.stage_prefix(&self.session, block.token_len, |name, dtype, shape| {
                let entry = ports.get(name).with_context(|| {
                    format!("missing CPU prefix port '{name}'. Recompute the prefix")
                })?;
                anyhow::ensure!(
                    entry.dtype == dtype
                        && entry.full_shape == shape
                        && entry.active_axis2.is_none(),
                    "CPU prefix port '{name}' differs from its binding. Recompute the prefix"
                );
                Ok(entry.payload)
            })?;
            let bound: HashSet<_> = next
                .state_layout()
                .map(|(pair, _, _)| pair.1.as_str())
                .collect();
            kv_entries.retain(|entry| !bound.contains(entry.name.as_str()));
            Some(next)
        } else {
            None
        };

        // Preflight in-place writability across ALL existing tensors before
        // touching a single byte so a failure can never leave mixed state.
        let mut can_overwrite_in_place = staged_cpu.is_none()
            && upgrade.is_none()
            && self.past.has_exclusive_entries()
            && self.past.len() == kv_entries.len() + rec_entries.len()
            && kv_entries.iter().chain(rec_entries.iter()).all(|entry| {
                self.past.get(&entry.name).is_some_and(|t| {
                    t.dtype == entry.dtype
                        && t.shape == entry.full_shape
                        && t.layout.is_contiguous(&t.shape)
                        && std::sync::Arc::strong_count(t) == 1
                })
            });
        if can_overwrite_in_place && let Some(entries_mut) = self.past.exclusive_entries() {
            can_overwrite_in_place = kv_entries.iter().chain(rec_entries.iter()).all(|entry| {
                entries_mut
                    .get_mut(&entry.name)
                    .and_then(|slot| std::sync::Arc::get_mut(slot))
                    .and_then(|t| t.ready_mut())
                    .is_some_and(|tensor| tensor.unique_host_bytes_mut().is_ok())
            });
        }

        let write_entry_into = |entry: &DecodedTensorEntry<'_>, dst: &mut [u8]| {
            if let Some(active) = entry.active_axis2 {
                let &[b, h, cap, d] = entry.full_shape.as_slice() else {
                    unreachable!("validated rank-4 above");
                };
                let elem = entry.dtype.byte_size();
                let row_stride = cap * d * elem;
                let active_stride = active * d * elem;
                let slabs = b * h;
                dst.fill(0);
                for slab in 0..slabs {
                    let dst_off = slab * row_stride;
                    let src_off = slab * active_stride;
                    dst[dst_off..dst_off + active_stride]
                        .copy_from_slice(&entry.payload[src_off..src_off + active_stride]);
                }
            } else {
                dst.copy_from_slice(entry.payload);
            }
        };

        if can_overwrite_in_place {
            self.release_step_transient_buffers();
            let entries_mut = self
                .past
                .exclusive_entries()
                .expect("verified exclusive past map");
            for entry in kv_entries.iter().chain(rec_entries.iter()) {
                let slot = entries_mut
                    .get_mut(&entry.name)
                    .expect("verified tensor presence");
                let tensor = std::sync::Arc::get_mut(slot)
                    .and_then(|t| t.ready_mut())
                    .expect("preflight verified ready_mut");
                let dst = tensor
                    .unique_host_bytes_mut()
                    .expect("preflight verified unique_host_bytes_mut");
                write_entry_into(entry, dst);
            }
            self.current_len = block.token_len;
            self.kv_dirty_rows = usize::MAX;
            self.last_conditioning = None;
            return Ok(());
        }

        // Admit the map before materializing any replacement payload. Keep
        // each tensor private until the entire block is ready to publish.
        let mut pending = super::past_state::PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            kv_entries
                .iter()
                .chain(&rec_entries)
                .map(|entry| Ok((entry.name.as_str(), entry.full_shape.len(), true))),
        )?;
        let host = super::host_tensors_for_session(&self.session)?;
        for entry in kv_entries.into_iter().chain(rec_entries) {
            let mut tensor = host
                .zeros(entry.dtype, entry.full_shape.clone())
                .context("allocate tensor for tiered prefix restore")?;
            let dst = tensor
                .unique_host_bytes_mut()
                .context("restored tiered prefix tensor must be uniquely writable")?;
            write_entry_into(&entry, dst);
            pending.insert_owned(&entry.name, tensor, entry.full_shape.len())?;
        }
        let next_past = pending.finish()?;
        self.release_step_transient_buffers();
        let previous = std::mem::replace(&mut self.past, next_past);
        let previous_cpu = std::mem::replace(&mut self.cpu_kv, staged_cpu);
        if let Some(undo) = upgrade {
            undo.state = HostPastCheckpointState::Full(previous);
            undo.replaced_cpu = previous_cpu.map(Box::new);
        }
        self.current_len = block.token_len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_crafted_huge_tensor_count_and_name_len_without_oom() {
        let mut crafted = Vec::new();
        crafted.extend_from_slice(KV_CODEC_MAGIC);
        crafted.extend_from_slice(&u32::MAX.to_le_bytes());
        let err = read_tensor_entries(&crafted, KV_CODEC_MAGIC, None)
            .err()
            .expect("crafted u32::MAX count must be rejected before allocation");
        assert!(
            err.to_string().contains("exceeds ceiling"),
            "unexpected error: {err:#}"
        );

        let mut huge_name = Vec::new();
        huge_name.extend_from_slice(KV_CODEC_MAGIC);
        huge_name.extend_from_slice(&1u32.to_le_bytes());
        huge_name.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_name.resize(64, 0u8);
        let err = read_tensor_entries(&huge_name, KV_CODEC_MAGIC, None)
            .err()
            .expect("crafted u32::MAX tensor name length must be rejected");
        assert!(
            err.to_string().contains("exceeds ceiling"),
            "unexpected error: {err:#}"
        );
    }
}
