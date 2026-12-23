//! A private tensor bridge from a proven row transition to an ordinary
//! execution provider. Only the store stages writes. One read program runs
//! once per reader, against the same frozen batch of tentative successors.
use super::super::super::{Candidate, geometry};
use super::super::PendingPagedStep;
use super::{PagedHistory, PagedKvStore, PagedReplica, ReplicaLayout, ReplicaWrites};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef,
    state::{BoundKvRows, KvRowInputs, KvRowRegion},
    static_shape,
};
use nxrt_kv::{LayerKv, LayerTensorConfig};
use nxrt_session::{
    InferenceSession, SessionBuilder, Tensor,
    state::{StateConflict, WriteTicket},
};
use std::{num::NonZeroUsize, sync::Arc};

/// Explicit synchronous placement for one KV pair and one step per lineage.
/// The reader owns reusable scratch and replica slots, never a committed head.
pub struct ReplicaRowSession {
    region: KvRowRegion,
    replica: PagedReplica,
    session: InferenceSession,
    query: Tensor,
    mask: Tensor,
}

impl PagedReplica {
    /// Compile the bounded read geometry once. Placement and tensor fallback
    /// are controlled by the supplied session builder. The private graph
    /// describes the replica only and never changes the model's state ABI.
    pub fn compile_rows(
        self,
        region: KvRowRegion,
        builder: SessionBuilder,
    ) -> Result<ReplicaRowSession> {
        let layout = self.layout;
        ensure!(
            layout.queries == layout.batch,
            "paged row dispatch needs one query position per member, set queries equal to batch"
        );
        let store = PagedKvStore(self.store.upgrade().ok_or(StateConflict::Foreign)?);
        let (layer, size) = {
            let mut loan = store.borrow()?;
            let cache = loan.cache();
            (geometry(cache)?, cache.page_table.page_size)
        };
        let heads = region.query_heads();
        ensure!(
            heads > 0 && heads.is_multiple_of(layer.num_kv_heads),
            "cannot group {heads} query heads over {} KV heads, select a compatible replica",
            layer.num_kv_heads
        );
        let capacity = size * layout.blocks_per_sequence;
        let query_shape = [layout.batch, heads, 1, layer.key_width];
        let mask_shape = [layout.batch, 1, 1, capacity];
        for shape in [
            query_shape,
            [layout.batch, layer.num_kv_heads, capacity, layer.key_width],
            [
                layout.batch,
                layer.num_kv_heads,
                capacity,
                layer.value_width,
            ],
            [layout.batch, heads, 1, layer.value_width],
            [layout.batch, heads, 1, capacity],
        ] {
            ensure!(
                nxrt_ir::checked_expected_bytes(DataType::Float32, &shape)
                    .is_some_and(|n| n <= isize::MAX as usize),
                "paged Attention shape {shape:?} exceeds addressable memory, reduce batch, heads or page capacity"
            );
        }
        let graph = reader_graph(layout, layer, size, heads);
        let session = builder
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .build()
            .context("compile the paged KV reader with the requested session placement")?;
        let host = session.host_tensor_allocator()?;
        Ok(ReplicaRowSession {
            region,
            replica: self,
            session,
            query: host.zeros(DataType::Float32, query_shape.to_vec())?,
            mask: host.zeros(DataType::Bool, mask_shape.to_vec())?,
        })
    }
}

impl ReplicaRowSession {
    /// Inspect placement without exposing the mutable executor or its buffers.
    pub fn graph(&self) -> &Graph {
        self.session.graph()
    }

    /// A failed batch returns no publication rights. After successful
    /// completion, each independent lineage can accept or discard its result.
    /// Replica writes are shared across the batch and all attention readers.
    pub fn stage(
        &mut self,
        batch: Vec<(WriteTicket<PagedHistory>, KvRowInputs<'_>)>,
    ) -> Result<(Vec<PendingPagedStep>, ReplicaWrites)> {
        let layout = self.replica.layout;
        ensure!(
            batch.len() == layout.batch,
            "paged row batch has {} members, supply exactly {}",
            batch.len(),
            layout.batch
        );
        let store = PagedKvStore(self.replica.store.upgrade().ok_or(StateConflict::Foreign)?);
        let mut loan = store.borrow()?;
        let cache = loan.cache();
        let layer = geometry(cache)?;
        let capacity = self.mask.shape[3];
        let mut rows = Vec::with_capacity(batch.len());
        // Check all bindings before reserving even the first private page.
        for (index, (ticket, inputs)) in batch.iter().enumerate() {
            ticket.ensure_active()?;
            let base = ticket.base().get();
            if !Arc::ptr_eq(&store.0, &base.store.0) {
                return Err(StateConflict::Foreign.into());
            }
            ensure!(
                base.length < capacity,
                "paged row {index} would exceed {capacity} slots, increase blocks_per_sequence before appending"
            );
            cache.validate_attention_cut(base.sequence, base.length, 0, 0)?;
            rows.push(
                self.region
                    .bind(
                        base.length,
                        layer.num_kv_heads,
                        layer.key_width,
                        layer.value_width,
                        *inputs,
                    )
                    .map_err(anyhow::Error::msg)
                    .with_context(|| {
                        format!("bind paged row {index} at position {}", base.length)
                    })?,
            );
        }
        let mut pending = Vec::with_capacity(batch.len());
        for ((ticket, _), row) in batch.into_iter().zip(&rows) {
            ticket.ensure_active()?;
            let fork = Candidate::fork(cache, ticket.base().get().sequence, row.prefix())?;
            let [key, value] = row.step();
            let child = fork.sequence();
            fork.cache
                .append_token_kv(child, &[LayerKv { key, value }])?;
            let next = PagedHistory {
                store: store.clone(),
                sequence: fork.commit(),
                length: row.prefix() + 1,
            };
            pending.push(PendingPagedStep {
                ticket,
                next,
                contexts: Vec::with_capacity(self.region.readers()),
                bytes_read: 0,
            });
        }
        drop(loan);
        let writes = dispatch(
            &mut self.replica,
            &mut self.session,
            &mut self.query,
            &mut self.mask,
            &rows,
            &mut pending,
        )?;
        for step in &pending {
            step.ticket.ensure_active()?;
            ensure!(
                step.contexts.len() == self.region.readers(),
                "incomplete paged KV outputs, check provider completion before retrying"
            );
        }
        Ok((pending, writes))
    }
}

// No cache loan or mutable page access survives into provider execution.
// Reuse both scratch tensors across readers and successive batches.
fn dispatch(
    replica: &mut PagedReplica,
    session: &mut InferenceSession,
    query_buffer: &mut Tensor,
    mask_buffer: &mut Tensor,
    rows: &[BoundKvRows<'_>],
    pending: &mut [PendingPagedStep],
) -> Result<ReplicaWrites> {
    let capacity = mask_buffer.shape[3];
    let heads = rows[0].region().query_heads();
    let inputs = pending
        .iter()
        .map(|p| p.next.replica_input(NonZeroUsize::MIN))
        .collect::<Vec<_>>();
    let view = replica.bind(&inputs)?;
    let [keys, values] = &view.layers[0];
    for reader in 0..rows[0].queries().len() {
        let q = query_buffer.unique_host_bytes_mut()?;
        let mask = mask_buffer.unique_host_bytes_mut()?;
        for (i, (step, row)) in pending.iter().zip(rows).enumerate() {
            step.ticket.ensure_active()?;
            let query = row.queries()[reader];
            let stride = std::mem::size_of_val(query.values);
            for (dst, x) in q[i * stride..(i + 1) * stride]
                .chunks_exact_mut(4)
                .zip(query.values)
            {
                dst.copy_from_slice(&x.to_le_bytes());
            }
            let (live, padding) =
                mask[i * capacity..(i + 1) * capacity].split_at_mut(step.next.length);
            if let Some(visible) = query.visibility {
                live.copy_from_slice(visible);
            } else {
                live.fill(1);
            }
            padding.fill(0);
        }
        let result = session
            .run(&[
                ("q", &*query_buffer),
                ("mask", &*mask_buffer),
                ("blocks", view.block_table),
                ("keys", keys),
                ("values", values),
            ])
            .with_context(|| {
                format!("execute paged KV reader {reader}, discard tentative rows on failure")
            })?;
        let expected = [rows.len(), heads, 1, rows[0].value_width()];
        let [context] = result.as_slice() else {
            anyhow::bail!(
                "paged KV reader {reader} returned {} tensors, check placement for one context",
                result.len()
            );
        };
        ensure!(
            context.dtype == DataType::Float32 && context.shape == expected,
            "paged KV reader {reader} produced {:?} {:?}, check provider for FP32 {expected:?}",
            context.dtype,
            context.shape
        );
        let bytes = context.try_as_host_bytes()?;
        let stride = rows[0].context_len() * size_of::<f32>();
        for (step, part) in pending.iter_mut().zip(bytes.chunks_exact(stride)) {
            step.contexts.push(nxrt_ir::read_vec_le::<f32>(part)?);
        }
    }
    Ok(view.writes)
}

// Standard ONNX expresses the storage adapter. Both dense fallback and
// provider-private indexed attention receive the same logical mask and Q.
fn reader_graph(
    layout: ReplicaLayout,
    layer: LayerTensorConfig,
    size: usize,
    heads: usize,
) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let ReplicaLayout {
        batch,
        blocks,
        blocks_per_sequence: cols,
        ..
    } = layout;
    let time = cols * size;
    let kv = layer.num_kv_heads;
    let q = g.create_named_value(
        "q",
        DataType::Float32,
        static_shape([batch, heads, 1, layer.key_width]),
    );
    let mask = g.create_named_value("mask", DataType::Bool, static_shape([batch, 1, 1, time]));
    let table = g.create_named_value("blocks", DataType::Int32, static_shape([batch, cols]));
    for port in [q, mask, table] {
        g.add_input(port);
    }
    let [key, value] =
        [("keys", layer.key_width), ("values", layer.value_width)].map(|(name, width)| {
            let pool = g.create_named_value(
                name,
                DataType::Float32,
                static_shape([blocks, size, kv, width]),
            );
            g.add_input(pool);
            let gathered = g.create_value(
                DataType::Float32,
                static_shape([batch, cols, size, kv, width]),
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Gather",
                vec![Some(pool), Some(table)],
                vec![gathered],
            ));
            let shape = [batch, time, kv, width];
            let dims = g.create_value(DataType::Int64, static_shape([4]));
            g.set_initializer(
                dims,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![4],
                    shape
                        .into_iter()
                        .flat_map(|v| (v as i64).to_le_bytes())
                        .collect(),
                ))),
            );
            let flat = g.create_value(DataType::Float32, static_shape(shape));
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(gathered), Some(dims)],
                vec![flat],
            ));
            let out = g.create_value(DataType::Float32, static_shape([batch, kv, time, width]));
            let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(flat)], vec![out]);
            transpose
                .attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
            g.insert_node(transpose);
            out
        });
    let out = g.create_named_value(
        "context",
        DataType::Float32,
        static_shape([batch, heads, 1, layer.value_width]),
    );
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(key), Some(value), Some(mask)],
        vec![out],
    ));
    g.add_output(out);
    g
}
