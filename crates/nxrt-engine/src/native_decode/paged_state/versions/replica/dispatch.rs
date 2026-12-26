//! A private tensor bridge from a proven row transition to an ordinary
//! execution provider. Only the store stages writes. One read program runs
//! once per reader, against the same frozen batch of tentative successors.
use super::super::super::{Candidate, geometry};
use super::super::{PendingPagedChunk, PendingPagedStep};
use super::bound::BoundPools;
use super::{PagedHistory, PagedKvStore, PagedReplica, ReplicaLayout, ReplicaWrites};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef,
    state::{
        BoundKvRows, KvAttentionOptions, KvRowInputs, KvRowMask, KvRowRegion, KvScore, KvScoreKind,
        KvVisibility,
    },
    static_shape,
};
use nxrt_kv::{LayerKv, LayerTensorConfig};
use nxrt_session::{
    InferenceSession, SessionBuilder, Tensor,
    state::{StateConflict, WriteTicket},
};
use std::{num::NonZeroUsize, sync::Arc};

/// Explicit synchronous placement for one KV pair and a fixed total query count.
/// The reader owns reusable scratch and replica slots, never a committed head.
pub struct ReplicaRowSession {
    region: KvRowRegion,
    reader: RowReader,
}

struct RowReader {
    session: InferenceSession,
    storage: Storage,
    layout: ReplicaLayout,
    store: std::sync::Weak<std::sync::Mutex<super::super::Pool>>,
    query: Tensor,
    capacity: usize,
    visibility: Visibility,
    visibility_buffer: Tensor,
}

/// Each replica query is the last token in its own live prefix. A single
/// length describes all unmasked readers with the same left extent. A
/// shared fixed graph still needs explicit rows for holes or different windows.
#[derive(Clone, Copy)]
enum Visibility {
    Lengths,
    Mask,
}

impl Visibility {
    fn resolve(region: &KvRowRegion) -> Result<(Self, KvAttentionOptions)> {
        let mut options = region
            .reader_options()
            .next()
            .context("paged replica requires a reader, use a direct append for write-only state")?
            .attention;
        let mut compact = true;
        for rule in region.reader_options() {
            let reader = rule.attention;
            let score = rule.score;
            ensure!(
                !rule.log_normalizer,
                "the compiled replica cannot return log normalizers, use InvocationSession"
            );
            ensure!(
                matches!(score, None | Some(KvScoreKind::SharedVisibility)),
                "the compiled replica supports only head-shared Boolean masks, use InvocationSession for other score operands"
            );
            ensure!(
                reader.scale == options.scale && reader.softcap == options.softcap,
                "paged replica readers must agree on scale and softcap for one compiled Attention, use InvocationSession for different score options"
            );
            compact &= score.is_none() && reader.visibility.left == options.visibility.left;
        }
        // Q has one row. The live length already excludes future rows.
        // The explicit mask path intersects each reader's rule on the host.
        options.visibility = if compact {
            KvVisibility {
                causal: true,
                left: options.visibility.left,
                right: None,
            }
        } else {
            KvVisibility::default()
        };
        Ok((if compact { Self::Lengths } else { Self::Mask }, options))
    }

    fn name(self) -> &'static str {
        match self {
            Self::Lengths => "lengths",
            Self::Mask => "mask",
        }
    }
}

enum Storage {
    Tensors(Box<PagedReplica>),
    Bindings(Box<BoundPools>),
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
        let store = PagedKvStore(self.store.upgrade().ok_or(StateConflict::Foreign)?);
        store.compile_reader(self.layout, region, builder, move |_, _| {
            Ok(Storage::Tensors(Box::new(self)))
        })
    }
}

impl PagedKvStore {
    /// Allocate persistent inputs and context on one selected executor.
    /// The limit covers all six binding payloads, excluding workspace and
    /// Host staging. Optional capture runs after a successful eager warmup.
    pub fn compile_bound_rows(
        &self,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
        binding_byte_limit: usize,
        try_capture: bool,
    ) -> Result<ReplicaRowSession> {
        self.compile_reader(layout, region, builder, |session, ports| {
            Ok(Storage::Bindings(Box::new(BoundPools::new(
                session,
                layout,
                ports,
                binding_byte_limit,
                try_capture,
            )?)))
        })
    }

    fn compile_reader(
        &self,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
        storage: impl FnOnce(&InferenceSession, &ReaderPorts) -> Result<Storage>,
    ) -> Result<ReplicaRowSession> {
        ensure!(
            region.appends(),
            "paged replica steps require an append, use InvocationSession for read-only attention"
        );
        let (visibility, options) = Visibility::resolve(&region)?;
        ensure!(
            layout.queries == layout.batch,
            "paged row dispatch needs one table row per query, set batch and queries to the total token count"
        );
        let (layer, size) = {
            let loan = self.read()?;
            let cache = loan.cache();
            (geometry(cache)?, cache.page_table.page_size)
        };
        layout.validate(size)?;
        let heads = region.query_heads();
        ensure!(
            heads > 0 && heads.is_multiple_of(layer.num_kv_heads),
            "cannot group {heads} query heads over {} KV heads, select a compatible replica",
            layer.num_kv_heads
        );
        let capacity = size * layout.blocks_per_sequence;
        let query_shape = [layout.batch, heads, 1, layer.key_width];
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
        let (graph, ports) = reader_graph(layout, layer, size, heads, visibility, options)?;
        let session = builder
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .build()
            .context("compile the paged KV reader with the requested session placement")?;
        let host = session.host_tensor_allocator()?;
        Ok(ReplicaRowSession {
            region,
            reader: RowReader {
                storage: storage(&session, &ports)?,
                store: Arc::downgrade(&self.0),
                layout,
                session,
                query: host.zeros(DataType::Float32, query_shape.to_vec())?,
                capacity,
                visibility,
                visibility_buffer: host.zeros(ports[1].1, ports[1].2.clone())?,
            },
        })
    }
}

impl ReplicaRowSession {
    /// Inspect placement without exposing the mutable executor or its buffers.
    pub fn graph(&self) -> &Graph {
        self.reader.session.graph()
    }

    /// Cumulative successful binding transfers, by graph port. These exclude
    /// provider-private copies. Empty for the ordinary tensor bridge.
    pub fn binding_transfers(
        &self,
    ) -> impl Iterator<Item = (&str, nxrt_session::DeviceBindingTransferStats)> {
        let ports = match &self.reader.storage {
            Storage::Bindings(pools) => &pools.ports[..],
            Storage::Tensors(_) => &[],
        };
        ports.iter().map(|p| {
            (
                p.output_name().unwrap_or_else(|| p.input_name()),
                p.transfer_stats(),
            )
        })
    }

    /// If the executor declined recording, retain its reason for inspection.
    pub fn capture_decline(&self) -> Option<&str> {
        match &self.reader.storage {
            Storage::Bindings(pools) => pools.decline.as_deref(),
            Storage::Tensors(_) => None,
        }
    }

    pub fn captured_segments(&self) -> usize {
        self.reader.session.captured_graph_segment_count()
    }

    /// A failed batch returns no publication rights. After successful
    /// completion, each independent lineage can accept or discard its result.
    /// Replica writes are shared across the batch and all attention readers.
    pub fn stage(
        &mut self,
        batch: Vec<(WriteTicket<PagedHistory>, KvRowInputs<'_>)>,
    ) -> Result<(Vec<PendingPagedStep>, ReplicaWrites)> {
        let (chunks, writes) =
            self.stage_chunks(batch.into_iter().map(|(ticket, row)| (ticket, [row])))?;
        let steps = chunks
            .into_iter()
            .map(|mut chunk| PendingPagedStep {
                ticket: chunk.ticket,
                next: chunk.next,
                contexts: chunk.contexts.pop().expect("one row per step"),
                bytes_read: chunk.bytes_read,
            })
            .collect();
        Ok((steps, writes))
    }

    /// Stage independent, nonempty chunks in input order. The total number
    /// of ready query rows must equal the compiled batch size. Each lineage
    /// gets one private fork and can publish a different leading cut.
    pub fn stage_chunks<'a, T: AsRef<[KvRowInputs<'a>]>>(
        &mut self,
        batch: impl IntoIterator<Item = (WriteTicket<PagedHistory>, T)>,
    ) -> Result<(Vec<PendingPagedChunk>, ReplicaWrites)> {
        let total = self.reader.layout.queries;
        let store = PagedKvStore(self.reader.store.upgrade().ok_or(StateConflict::Foreign)?);
        let mut loan = store.write()?;
        let cache = loan.cache();
        let capacity = self.reader.capacity;
        let mut rows = Vec::new();
        let mut members = Vec::new();
        // Validate the entire workload before the first fork. Every accepted
        // member consumes at least one of the compiled query rows.
        for (index, (ticket, chunk)) in batch.into_iter().enumerate() {
            ticket.ensure_active()?;
            let base = ticket.base().get();
            let chunk = chunk.as_ref();
            ensure!(
                chunk.len() <= total - rows.len(),
                "paged chunk {index} exceeds the {total} compiled query rows, reduce the batch"
            );
            ensure!(
                chunk.len() <= capacity.saturating_sub(base.length),
                "paged row {index} would exceed {capacity} slots, increase blocks_per_sequence before appending"
            );
            let start = rows.len();
            store.bind_chunk_rows(cache, &self.region, index, base, chunk, &mut rows)?;
            // Dense fallback can multiply a hidden future value by zero.
            // A nonfinite suffix would then corrupt an earlier context.
            for (offset, row) in rows[start..].iter().enumerate().skip(1) {
                ensure!(
                    row.step()
                        .expect("validated chunk append")
                        .into_iter()
                        .flatten()
                        .all(|v| v.is_finite()),
                    "paged row {index} token {offset} contains nonfinite future KV, use sequential dispatch"
                );
            }
            members.push((ticket, chunk.len()));
        }
        ensure!(
            rows.len() == total,
            "paged batch has {} queries, supply exactly {total}",
            rows.len()
        );
        let mut pending = Vec::with_capacity(members.len());
        let mut start = 0;
        for (ticket, count) in members {
            let base = ticket.base().get();
            let fork = Candidate::fork(cache, base.sequence, base.length)?;
            let child = fork.sequence();
            for row in &rows[start..start + count] {
                ticket.ensure_active()?;
                let [key, value] = row.step().expect("validated chunk append");
                fork.cache
                    .append_token_kv(child, &[LayerKv { key, value }])?;
            }
            start += count;
            let next = PagedHistory {
                store: store.clone(),
                sequence: fork.commit(),
                length: base.length + count,
            };
            pending.push(PendingPagedChunk {
                ticket,
                next,
                contexts: (0..count)
                    .map(|_| Vec::with_capacity(self.region.readers()))
                    .collect(),
                bytes_read: 0,
            });
        }
        drop(loan);
        let writes = self.reader.dispatch(&store, &rows, &mut pending)?;
        for step in &pending {
            step.ticket.ensure_active()?;
            ensure!(
                step.contexts
                    .iter()
                    .all(|c| c.len() == self.region.readers()),
                "incomplete paged KV outputs, check provider completion before retrying"
            );
        }
        Ok((pending, writes))
    }
}

impl RowReader {
    // No cache loan or mutable page access survives into reader execution.
    fn dispatch(
        &mut self,
        store: &PagedKvStore,
        rows: &[BoundKvRows<'_>],
        pending: &mut [PendingPagedChunk],
    ) -> Result<ReplicaWrites> {
        let query_buffer = &mut self.query;
        let visibility_buffer = &mut self.visibility_buffer;
        let session = &mut self.session;
        let capacity = self.capacity;
        let heads = rows[0].region().query_heads();
        // Flatten queries onto the graph batch axis. Repeat only the table
        // references. Replica placement deduplicates the physical pages.
        // The read graph never consumes write slots or sequence cursors.
        let inputs = pending
            .iter()
            .flat_map(|p| {
                std::iter::repeat_n(p.next.replica_input(NonZeroUsize::MIN), p.contexts.len())
            })
            .collect::<Vec<_>>();
        enum Reader<'a> {
            Tensors(super::ReplicaView<'a>),
            Bindings(&'a mut BoundPools),
        }
        let (mut program, writes) = match &mut self.storage {
            Storage::Tensors(replica) => {
                let view = replica.bind(&inputs)?;
                let writes = view.writes;
                (Reader::Tensors(view), writes)
            }
            Storage::Bindings(pools) => {
                let writes = pools.upload(store, self.layout, &inputs)?;
                (Reader::Bindings(pools), writes)
            }
        };
        drop(inputs);
        // One length vector serves every reader of this frozen batch. Always
        // refresh it on a new batch, including the first call after rollback.
        if let Visibility::Lengths = self.visibility {
            let lengths = visibility_buffer.unique_host_bytes_mut()?;
            for (dst, row) in lengths.chunks_exact_mut(8).zip(rows) {
                // ReplicaLayout bounds each live prefix by i32::MAX.
                dst.copy_from_slice(&((row.prefix() + 1) as i64).to_le_bytes());
            }
            if let Reader::Bindings(pools) = &mut program {
                pools.upload_visibility(visibility_buffer)?;
            }
        }
        for reader in 0..rows[0].queries().len() {
            let q = query_buffer.unique_host_bytes_mut()?;
            for chunk in pending.iter() {
                chunk.ticket.ensure_active()?;
            }
            for (i, row) in rows.iter().enumerate() {
                let query = row.queries()[reader];
                let stride = std::mem::size_of_val(query.values);
                for (dst, x) in q[i * stride..(i + 1) * stride]
                    .chunks_exact_mut(4)
                    .zip(query.values)
                {
                    dst.copy_from_slice(&x.to_le_bytes());
                }
            }
            if let Visibility::Mask = self.visibility {
                let mask = visibility_buffer.unique_host_bytes_mut()?;
                for (dst, row) in mask.chunks_exact_mut(capacity).zip(rows) {
                    let query = row.queries()[reader];
                    let length = row.prefix() + 1;
                    let (lo, hi) = nxrt_ep_api::attention_window::AttentionWindow::kv_range(
                        query.options.visibility,
                        length,
                        1,
                    );
                    dst[..lo].fill(0);
                    match query.score {
                        KvScore::Mask(KvRowMask::Boolean(_, visible)) => {
                            dst[lo..hi].copy_from_slice(&visible[lo..hi])
                        }
                        KvScore::Plain => dst[lo..hi].fill(1),
                        _ => anyhow::bail!(
                            "unexpected score bias in Boolean replica, rebuild the row program"
                        ),
                    }
                    dst[hi..].fill(0);
                }
                if let Reader::Bindings(pools) = &mut program {
                    pools.upload_visibility(visibility_buffer)?;
                }
            }
            let result;
            let failure =
                || format!("execute paged KV reader {reader}, discard tentative rows on failure");
            let context = match &mut program {
                Reader::Bindings(pools) => {
                    pools.read(session, query_buffer).with_context(failure)?
                }
                Reader::Tensors(view) => {
                    let [keys, values] = &view.layers[0];
                    result = session
                        .run(&[
                            ("q", &*query_buffer),
                            (self.visibility.name(), &*visibility_buffer),
                            ("blocks", view.block_table),
                            ("keys", keys),
                            ("values", values),
                        ])
                        .with_context(failure)?;
                    let [context] = result.as_slice() else {
                        anyhow::bail!(
                            "paged KV reader {reader} returned {} tensors, check placement for one context",
                            result.len()
                        );
                    };
                    context
                }
            };
            let expected = [rows.len(), heads, 1, rows[0].value_width()];
            ensure!(
                context.dtype == DataType::Float32 && context.shape == expected,
                "paged KV reader {reader} produced {:?} {:?}, check provider for FP32 {expected:?}",
                context.dtype,
                context.shape
            );
            let bytes = context.try_as_host_bytes()?;
            let stride = rows[0].context_len() * size_of::<f32>();
            let outputs = pending.iter_mut().flat_map(|chunk| &mut chunk.contexts);
            for (contexts, part) in outputs.zip(bytes.chunks_exact(stride)) {
                contexts.push(nxrt_ir::read_vec_le::<f32>(part)?);
            }
        }
        Ok(writes)
    }
}

pub(super) type ReaderPorts = [(&'static str, DataType, Vec<usize>); 6];

// Standard ONNX expresses the storage adapter. Both dense fallback and
// provider-private indexed attention receive the same visibility and Q.
fn reader_graph(
    layout: ReplicaLayout,
    layer: LayerTensorConfig,
    size: usize,
    heads: usize,
    visibility: Visibility,
    options: KvAttentionOptions,
) -> Result<(Graph, ReaderPorts)> {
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
    let shapes = [
        (
            "q",
            DataType::Float32,
            vec![batch, heads, 1, layer.key_width],
        ),
        match visibility {
            Visibility::Lengths => (visibility.name(), DataType::Int64, vec![batch]),
            Visibility::Mask => (visibility.name(), DataType::Bool, vec![batch, 1, 1, time]),
        },
        ("blocks", DataType::Int32, vec![batch, cols]),
        (
            "keys",
            DataType::Float32,
            vec![blocks, size, kv, layer.key_width],
        ),
        (
            "values",
            DataType::Float32,
            vec![blocks, size, kv, layer.value_width],
        ),
        (
            "context",
            DataType::Float32,
            vec![batch, heads, 1, layer.value_width],
        ),
    ];
    let [q, control, table, keys, values, out] = shapes.each_ref().map(|(name, dtype, shape)| {
        g.create_named_value(*name, *dtype, static_shape(shape.iter().copied()))
    });
    for port in [q, control, table, keys, values] {
        g.add_input(port);
    }
    let [key, value] =
        [(keys, layer.key_width), (values, layer.value_width)].map(|(pool, width)| {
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
    let mut inputs = vec![Some(q), Some(key), Some(value)];
    match visibility {
        Visibility::Lengths => inputs.extend([None, None, None, Some(control)]),
        Visibility::Mask => inputs.push(Some(control)),
    }
    let mut attention = Node::new(NodeId(0), "Attention", inputs, vec![out]);
    attention.attributes = options.attributes().map_err(anyhow::Error::msg)?;
    g.insert_node(attention);
    g.add_output(out);
    Ok((g, shapes))
}
