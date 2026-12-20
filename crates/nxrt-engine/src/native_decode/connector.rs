//! Local connector payloads carry attention rows only. Prove the complete
//! decoder state fits that representation before accepting a connector.
use super::{NativeDecodeSession, past_state::PendingPastMap};
use crate::connector_bridge::ConnectorFetchOutcome;
use crate::kv_bridge::KvModelInfo;
use crate::kv_sizing::{KvDimension as Dim, KvStorageType};
use anyhow::{Context, ensure};
use nxrt_kv::{KvLayerPayload, KvPayload, KvPayloadDtype};
use nxrt_session::Tensor;

impl NativeDecodeSession {
    pub(crate) fn admits_connector(&mut self, model: &KvModelInfo) -> bool {
        let cfg = model.tensor_config;
        let ports = model
            .layers
            .iter()
            .flat_map(|l| [&l.key_past, &l.value_past])
            .collect::<std::collections::HashSet<_>>();
        let compatible = |name: &String| {
            ports.contains(name) && model.native_kv_tensors.iter().any(|spec|{
                spec.name==*name && spec.dtype==KvStorageType::Float32 &&
                    matches!(spec.shape.as_slice(),
                        [Dim::PerSequenceBatch|Dim::Fixed(1), Dim::Fixed(h), Dim::Context, Dim::Fixed(d)]
                        if *h==cfg.num_kv_heads as u64 && *d==cfg.head_dim as u64)
            })
        };
        !ports.is_empty()
            && ports.len() == 2 * model.layers.len()
            && ports.len() == self.kv_inputs.len()
            && self.kv_inputs.iter().all(compatible)
            && self.fixed_attention_context.is_none()
            && !self.has_recurrent_state()
            && self.connector_available()
    }

    pub(crate) fn connector_available(&mut self) -> bool {
        self.supports_past_snapshots()
            && self.conditioning_identity.is_none()
            && self.has_semantic_node_state().is_ok_and(|has| !has)
    }

    pub(crate) fn connector_chunk(
        &mut self,
        model: &KvModelInfo,
        start: usize,
        count: usize,
    ) -> anyhow::Result<KvPayload> {
        self.past.require_host_completion()?;
        let cfg = model.tensor_config;
        let (h, d) = (cfg.num_kv_heads, cfg.head_dim);
        let end = start
            .checked_add(count)
            .context("connector range overflow")?;
        ensure!(
            end <= self.current_len && count > 0,
            "connector chunk outside evaluated history"
        );
        let mut extract = |name: &str| -> anyhow::Result<Vec<f32>> {
            if let Some(cpu) = &mut self.cpu_kv {
                let (binding, capacity) = cpu.connector_binding(name, h, d, end)?;
                let mut data = Vec::with_capacity(h * count * d);
                let mut bytes = vec![0u8; count * d * 4];
                for head in 0..h {
                    binding.read_bytes_range_into((head * capacity + start) * d * 4, &mut bytes)?;
                    data.extend(
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(f32::from_ne_bytes),
                    );
                }
                return Ok(data);
            }
            let tensor = self
                .past
                .get(name)
                .context("missing connector past tensor")?;
            ensure!(
                tensor.shape == [1, h, self.current_len, d]
                    && tensor.layout.is_contiguous(&tensor.shape),
                "unexpected connector layout for {name}"
            );
            let data = tensor
                .try_as_slice_f32()
                .context("connector requires host FP32")?;
            let mut rows = Vec::with_capacity(h * count * d);
            for head in data.chunks_exact(self.current_len * d) {
                rows.extend_from_slice(&head[start * d..end * d]);
            }
            Ok(rows)
        };
        let layers = model
            .layers
            .iter()
            .map(|l| {
                Ok(KvLayerPayload {
                    key: extract(&l.key_past)?,
                    value: extract(&l.value_past)?,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(KvPayload {
            num_tokens: count,
            num_layers: layers.len(),
            num_kv_heads: h,
            head_dim: d,
            dtype: KvPayloadDtype::F32,
            layers,
        })
    }

    pub(crate) fn restore_connector(
        &mut self,
        model: &KvModelInfo,
        fetch: ConnectorFetchOutcome,
    ) -> anyhow::Result<usize> {
        let len = fetch.fetched_tokens;
        if len == 0 {
            return Ok(0);
        }
        let cfg = model.tensor_config;
        let (h, d) = (cfg.num_kv_heads, cfg.head_dim);
        let size = h
            .checked_mul(len)
            .and_then(|v| v.checked_mul(d))
            .context("connector tensor overflow")?;
        let mut cursor = 0;
        for chunk in &fetch.chunks {
            let p = &chunk.payload;
            ensure!(
                chunk.start == cursor
                    && chunk.num_tokens > 0
                    && chunk.num_tokens <= len - cursor
                    && p.num_tokens == chunk.num_tokens
                    && p.num_kv_heads == h
                    && p.head_dim == d
                    && p.num_layers == model.layers.len()
                    && p.is_well_formed(),
                "invalid connector payload"
            );
            cursor += chunk.num_tokens;
        }
        ensure!(cursor == len, "incomplete connector prefix");
        if let Some(cpu) = &mut self.cpu_kv {
            // The enclosing turn already owns undo for overwritten rows.
            // Validate every port before writing, then advance all cursors once.
            cpu.grow_to(&self.session, len, self.current_len)?;
            cpu.validate_logical_len(len)?;
            for l in &model.layers {
                for name in [&l.key_past, &l.value_past] {
                    cpu.connector_binding(name, h, d, len)?;
                }
            }
            let mut bytes = Vec::new();
            for (i, l) in model.layers.iter().enumerate() {
                for (name, key) in [(&l.key_past, true), (&l.value_past, false)] {
                    let (binding, capacity) = cpu.connector_binding(name, h, d, len)?;
                    for chunk in &fetch.chunks {
                        let layer = &chunk.payload.layers[i];
                        let data = if key { &layer.key } else { &layer.value };
                        for (head, rows) in data.chunks_exact(chunk.num_tokens * d).enumerate() {
                            bytes.clear();
                            bytes.extend(rows.iter().flat_map(|v| v.to_ne_bytes()));
                            binding.write_bytes((head * capacity + chunk.start) * d * 4, &bytes)?;
                        }
                    }
                }
            }
            cpu.set_logical_len(len)?;
            self.release_step_transient_buffers();
            self.current_len = len;
            self.last_conditioning = None;
            self.kv_dirty_rows = usize::MAX;
            return Ok(len);
        }
        // Stage every port before changing the physical cursor. A failed
        // allocation must leave the existing logical owner untouched.
        let mut pending = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            self.kv_inputs
                .iter()
                .map(|name| Ok((name.as_str(), 4, true))),
        )?;
        let mut rows = Vec::with_capacity(size);
        for (i, l) in model.layers.iter().enumerate() {
            for (name, key) in [(&l.key_past, true), (&l.value_past, false)] {
                rows.clear();
                for head in 0..h {
                    for chunk in &fetch.chunks {
                        let layer = &chunk.payload.layers[i];
                        let data = if key { &layer.key } else { &layer.value };
                        let width = chunk.num_tokens * d;
                        rows.extend_from_slice(&data[head * width..(head + 1) * width]);
                    }
                }
                pending.insert_owned(name, Tensor::from_f32(&[1, h, len, d], &rows)?, 4)?;
            }
        }
        let next = pending.finish()?;
        self.release_step_transient_buffers();
        self.past = next;
        self.current_len = len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = None;
        Ok(len)
    }
}
