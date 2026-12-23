//! Single-layer bridge from immutable raw results to the existing page pool.
use super::super::{Candidate, LayerWriter, geometry};
use super::{PagedHistory, PagedKvStore};
use nxrt_ir::{DataType, state::KvHistory};
use nxrt_kv::{LayerKv, PagedKvCache};
use nxrt_session::{
    SessionError, Tensor,
    state::{KvRowStore, RowAppend, StoredKv},
};

type Result<T> = std::result::Result<T, SessionError>;

fn failure(error: impl Into<anyhow::Error>) -> SessionError {
    SessionError::Ep(nxrt_ep_api::EpError::Backend {
        operation: "accessing paged KV history for a raw invocation",
        source: error.into().into_boxed_dyn_error(),
    })
}

fn check(cache: &PagedKvCache, h: KvHistory) -> anyhow::Result<()> {
    let layer = geometry(cache)?;
    anyhow::ensure!(
        h.batch == 1
            && h.heads == layer.num_kv_heads
            && h.key_width == layer.key_width
            && h.value_width == layer.value_width,
        "paged KV history {h:?} requires one lane and exact pool geometry {layer:?}, choose a compatible store"
    );
    Ok(())
}

impl KvRowStore for PagedKvStore {
    fn import(&self, history: KvHistory, tensors: &[Tensor; 2]) -> Result<Box<dyn StoredKv>> {
        let mut loan = self.borrow().map_err(failure)?;
        let cache = loan.cache();
        check(cache, history).map_err(failure)?;
        let h = history;
        let component = |index: usize, width: usize| -> anyhow::Result<&[f32]> {
            let t = &tensors[index];
            let expected = [1, h.heads, h.length, width];
            anyhow::ensure!(
                t.dtype == DataType::Float32 && t.shape == expected,
                "paged KV import component {index} requires FP32 {expected:?}, got {:?} {:?}",
                t.dtype,
                t.shape
            );
            t.try_as_host_bytes()?;
            if h.length == 0 {
                return Ok(&[]);
            }
            t.try_as_slice_f32().ok_or_else(|| {
                anyhow::anyhow!(
                    "paged KV import component {index} requires aligned Host FP32 storage"
                )
            })
        };
        let k = component(0, h.key_width).map_err(failure)?;
        let v = component(1, h.value_width).map_err(failure)?;
        // Dropping a partial import retires the sequence, even on pressure.
        let mut child = PagedHistory {
            store: self.clone(),
            sequence: cache.create_sequence(),
            length: 0,
        };
        if h.length > 0 {
            let mut key = vec![0.; h.heads * h.key_width];
            let mut value = vec![0.; h.heads * h.value_width];
            for position in 0..h.length {
                for (source, target, width) in
                    [(k, &mut key, h.key_width), (v, &mut value, h.value_width)]
                {
                    for (head, row) in target.chunks_exact_mut(width).enumerate() {
                        let offset = (head * h.length + position) * width;
                        row.copy_from_slice(&source[offset..offset + width]);
                    }
                }
                cache
                    .append_token_kv(
                        child.sequence,
                        &[LayerKv {
                            key: &key,
                            value: &value,
                        }],
                    )
                    .map_err(failure)?;
                child.length += 1;
            }
        }
        Ok(Box::new(child))
    }
}

impl StoredKv for PagedHistory {
    fn export(&self) -> Result<[Tensor; 2]> {
        let snapshot = PagedHistory::export(self).map_err(failure)?;
        let [layer] = snapshot.layers.as_slice() else {
            return Err(SessionError::UnsupportedExecutionState {
                reason: "raw KV export requires a single-layer pool".into(),
            });
        };
        if snapshot.sequence_len != self.length
            || snapshot.start_position != 0
            || snapshot.sink_len != 0
        {
            return Err(SessionError::UnsupportedExecutionState {
                reason:
                    "KV export requires a complete untrimmed prefix, restore it before projection"
                        .into(),
            });
        }
        let g = &layer.geometry;
        let shape = |width| [1, g.num_kv_heads, self.length, width];
        Ok([
            Tensor::from_f32(&shape(g.key_width), &layer.key)?,
            Tensor::from_f32(&shape(g.value_width), &layer.value)?,
        ])
    }

    fn append(&self, request: RowAppend<'_>) -> Result<Box<dyn StoredKv>> {
        let mut loan = self.store.borrow().map_err(failure)?;
        let cache = loan.cache();
        let h = request.history();
        check(cache, h).map_err(failure)?;
        cache
            .validate_attention_cut(self.sequence, h.length, 0, 0)
            .map_err(failure)?;
        let child = Candidate::fork(cache, self.sequence, h.length).map_err(failure)?;
        let seq = child.sequence();
        let mut token = child.cache.begin_token(seq).map_err(failure)?;
        request.dispatch(&mut LayerWriter {
            token: &mut token,
            bytes_read: &child.bytes_read,
        })?;
        token.finish().map_err(failure)?;
        Ok(Box::new(PagedHistory {
            store: self.store.clone(),
            sequence: child.commit(),
            length: h.length + 1,
        }))
    }
}
