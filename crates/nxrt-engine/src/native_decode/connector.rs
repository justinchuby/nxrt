//! Local connector payloads carry attention rows only. Prove the complete
//! decoder state fits that representation before accepting a connector.
use super::{NativeDecodeSession, past_state::PendingPastMap};
use crate::connector_bridge::ConnectorFetchOutcome;
use crate::kv_bridge::KvModelInfo;
use crate::kv_sizing::{KvDimension as Dim, KvStorageType};
use anyhow::{Context, ensure};
use nxrt_ir::DataType;
use nxrt_kv::KvElement;
use nxrt_kv::{KvLayerPayload, KvPayload, KvPayloadDtype};
use nxrt_session::Tensor;

fn data_type(component: KvElement) -> DataType {
    match component {
        KvElement::F32 => DataType::Float32,
        KvElement::F16 => DataType::Float16,
        KvElement::BF16 => DataType::BFloat16,
        KvElement::Fp8E4M3Fn => DataType::Float8E4M3FN,
    }
}

// A chunk has one pair of encodings. Never reinterpret a heterogeneous
// layer as layer zero, even when two encodings have the same byte width.
// Connector payloads carry scalar elements, so packed block rows have none.
fn encoding(model: &KvModelInfo) -> Option<KvPayloadDtype> {
    let component = |name: &str| {
        Some(
            match model
                .native_kv_tensors
                .iter()
                .find(|t| t.name == name)?
                .dtype
            {
                KvStorageType::Float32 => KvElement::F32,
                KvStorageType::Float16 => KvElement::F16,
                KvStorageType::BFloat16 => KvElement::BF16,
                KvStorageType::Float8E4M3Fn => KvElement::Fp8E4M3Fn,
                KvStorageType::PackedRows => return None,
            },
        )
    };
    let first = model.layers.first()?;
    let dtype = KvPayloadDtype {
        key: component(&first.key_past)?,
        value: component(&first.value_past)?,
    };
    model
        .layers
        .iter()
        .all(|l| {
            component(&l.key_past) == Some(dtype.key)
                && component(&l.value_past) == Some(dtype.value)
        })
        .then_some(dtype)
}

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
                spec.name==*name &&
                    matches!(spec.shape.as_slice(),
                        [Dim::PerSequenceBatch|Dim::Fixed(1), Dim::Fixed(h), Dim::Context, Dim::Fixed(d)]
                        if *h==cfg.num_kv_heads as u64 && *d==cfg.head_dim as u64)
            })
        };
        encoding(model).is_some()
            && !ports.is_empty()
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
        let dtype = encoding(model).context("unsupported connector KV types")?;
        let mut extract = |name: &str, component: KvElement| -> anyhow::Result<Vec<u8>> {
            let stride = d
                .checked_mul(component.bytes())
                .context("connector row overflow")?;
            let span = count
                .checked_mul(stride)
                .context("connector span overflow")?;
            let mut rows = vec![0; h.checked_mul(span).context("connector size overflow")?];
            if let Some(cpu) = &mut self.cpu_kv {
                let (binding, capacity) =
                    cpu.connector_binding(name, h, d, end, data_type(component))?;
                for (head, dst) in rows.chunks_exact_mut(span).enumerate() {
                    binding.read_bytes_range_into((head * capacity + start) * stride, dst)?;
                }
            } else {
                let tensor = self
                    .past
                    .get(name)
                    .context("missing connector past tensor")?;
                ensure!(
                    tensor.dtype == data_type(component)
                        && tensor.shape == [1, h, self.current_len, d]
                        && tensor.layout.is_contiguous(&tensor.shape),
                    "unexpected connector layout for {name}"
                );
                let data = tensor.try_as_host_bytes()?;
                for (head, dst) in rows.chunks_exact_mut(span).enumerate() {
                    let offset = (head * self.current_len + start) * stride;
                    dst.copy_from_slice(&data[offset..offset + span]);
                }
            }
            Ok(rows)
        };
        let layers = model
            .layers
            .iter()
            .map(|l| {
                Ok(KvLayerPayload {
                    key: extract(&l.key_past, dtype.key)?,
                    value: extract(&l.value_past, dtype.value)?,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(KvPayload {
            num_tokens: count,
            num_layers: layers.len(),
            num_kv_heads: h,
            head_dim: d,
            dtype,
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
        let dtype = encoding(model).context("unsupported connector KV types")?;
        size.checked_mul(dtype.key.bytes().max(dtype.value.bytes()))
            .context("connector byte size overflow")?;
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
                    && p.dtype == dtype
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
                for (name, component) in [(&l.key_past, dtype.key), (&l.value_past, dtype.value)] {
                    cpu.connector_binding(name, h, d, len, data_type(component))?;
                }
            }

            for (i, l) in model.layers.iter().enumerate() {
                for (name, key, component) in [
                    (&l.key_past, true, dtype.key),
                    (&l.value_past, false, dtype.value),
                ] {
                    let stride = d * component.bytes();
                    let (binding, capacity) =
                        cpu.connector_binding(name, h, d, len, data_type(component))?;
                    for chunk in &fetch.chunks {
                        let layer = &chunk.payload.layers[i];
                        let data = if key { &layer.key } else { &layer.value };
                        for (head, rows) in data.chunks_exact(chunk.num_tokens * stride).enumerate()
                        {
                            binding.write_bytes((head * capacity + chunk.start) * stride, rows)?;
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
            for (name, key, component) in [
                (&l.key_past, true, dtype.key),
                (&l.value_past, false, dtype.value),
            ] {
                let stride = d * component.bytes();
                rows.clear();
                for head in 0..h {
                    for chunk in &fetch.chunks {
                        let layer = &chunk.payload.layers[i];
                        let data = if key { &layer.key } else { &layer.value };
                        let width = chunk.num_tokens * stride;
                        rows.extend_from_slice(&data[head * width..(head + 1) * width]);
                    }
                }
                pending.insert_owned(
                    name,
                    Tensor::from_raw(data_type(component), vec![1, h, len, d], &rows)?,
                    4,
                )?;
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
