use super::*;
use nxrt_engine::native_decode::{
    PagedHistory, PagedKvSession, PagedKvStore, PagedReplica, ReplicaLayout, ReplicaView,
    ReplicaWrites,
};
use nxrt_ir::{Attribute, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape};
use nxrt_session::{
    HostTensorAllocator, PluginExecutionProvider,
    plugin_interop::{NativePluginSpec, PluginPlacement, is_plugin_fused_node},
    state::{StateConflict, StateHandle, VersionPin},
};

fn setup() -> anyhow::Result<(PagedKvStore, PagedKvSession)> {
    let cache = PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 16,
            dtype: KvDType::F32,
        },
        12,
    );
    bind(cache, fixture_with_geometry(64, 2)?)
}

fn bind(cache: PagedKvCache, graph: Graph) -> anyhow::Result<(PagedKvStore, PagedKvSession)> {
    let store = PagedKvStore::new(cache)?;
    let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 64)).unwrap();
    let program = StateProgram::select(proof, &[&CpuExecutionProvider::new()?])?
        .program
        .unwrap();
    let session = store.bind(program);
    Ok((store, session))
}

fn append(
    session: &PagedKvSession,
    head: &StateHandle<PagedHistory>,
    x: f32,
) -> anyhow::Result<VersionPin<PagedHistory>> {
    let rows = [
        ("q", &[0.; 4][..]),
        ("q2", &[0.; 4]),
        ("k", &[x, 1.]),
        ("v", &[x, -x]),
    ];
    Ok(session
        .stage(
            head.reserve(&head.version()?)?,
            KvRowInputs::unmasked(&rows),
        )?
        .publish()?
        .state)
}

const LAYOUT: ReplicaLayout = ReplicaLayout {
    blocks: 3,
    batch: 2,
    blocks_per_sequence: 2,
    queries: 2,
};
fn indices(value: &Tensor) -> Vec<i32> {
    value
        .as_bytes()
        .chunks_exact(4)
        .map(|x| i32::from_ne_bytes(x.try_into().unwrap()))
        .collect()
}

fn reshape(g: &mut Graph, x: ValueId, shape: &[usize]) -> ValueId {
    let dims = g.create_value(DataType::Int64, static_shape([shape.len()]));
    let bytes = shape
        .iter()
        .flat_map(|&d| (d as i64).to_le_bytes())
        .collect();
    g.set_initializer(
        dims,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![shape.len()],
            bytes,
        ))),
    );
    let y = g.create_value(DataType::Float32, static_shape(shape.iter().copied()));
    g.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(x), Some(dims)],
        vec![y],
    ));
    y
}

// Standard ops only. Read the last query from its physical slot and use
// block-table order for the two logical histories consumed by Attention.
fn gather() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [keys, values] = ["keys", "values"]
        .map(|n| g.create_named_value(n, DataType::Float32, static_shape([3, 16, 1, 2])));
    let blocks = g.create_named_value("blocks", DataType::Int32, static_shape([2, 2]));
    let slots = g.create_named_value("slots", DataType::Int32, static_shape([2]));
    let mask = g.create_named_value("mask", DataType::Float32, static_shape([2, 1, 1, 32]));
    for id in [keys, values, blocks, slots, mask] {
        g.add_input(id);
    }
    let [k, v] = [keys, values].map(|id| {
        let gathered = g.create_value(DataType::Float32, static_shape([2, 2, 16, 1, 2]));
        g.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(id), Some(blocks)],
            vec![gathered],
        ));
        reshape(&mut g, gathered, &[2, 1, 32, 2])
    });
    let rows = reshape(&mut g, keys, &[48, 2]);
    let last = g.create_value(DataType::Float32, static_shape([2, 2]));
    g.insert_node(Node::new(
        NodeId(0),
        "Gather",
        vec![Some(rows), Some(slots)],
        vec![last],
    ));
    let q = reshape(&mut g, last, &[2, 1, 1, 2]);
    let y = g.create_named_value("context", DataType::Float32, static_shape([2, 1, 1, 2]));
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![y],
    );
    node.attributes
        .insert("scale".into(), Attribute::Float(0.001));
    g.insert_node(node);
    g.add_output(y);
    g
}

fn check_graph(
    session: &mut InferenceSession,
    view: &ReplicaView<'_>,
    tails: [&[f32]; 2],
) -> anyhow::Result<()> {
    let mut mask = vec![f32::NEG_INFINITY; 64];
    let mut expected = Vec::new();
    for (i, (&past, tail)) in indices(view.past_seqlens).iter().zip(tails).enumerate() {
        let n = past as usize + 1;
        assert_eq!(n, 16 + tail.len());
        mask[32 * i..32 * i + n].fill(0.);
        let q = *tail.last().unwrap() as f64;
        let mut sum = 0.;
        let mut denom = 0.;
        for x in (1..=16)
            .map(f64::from)
            .chain(tail.iter().map(|&v| v as f64))
        {
            let w = (q * x * 0.001).exp();
            sum += x * w;
            denom += w;
        }
        let mean = (sum / denom) as f32;
        expected.extend([mean, -mean]);
    }
    let mask = Tensor::from_f32(&[2, 1, 1, 32], &mask)?;
    let outputs = session.run(&[
        ("keys", &view.layers[0][0]),
        ("values", &view.layers[0][1]),
        ("blocks", view.block_table),
        ("slots", view.slot_mapping),
        ("mask", &mask),
    ])?;
    let actual = outputs[0].to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(&expected) {
        assert!((a - b).abs() < 3e-5, "{actual:?} vs {expected:?}");
    }
    Ok(())
}

fn exercise(
    store: &PagedKvStore,
    cpu: &PagedKvSession,
    replica: &mut PagedReplica,
    session: &mut InferenceSession,
) -> anyhow::Result<()> {
    let head = store.start()?;
    for i in 1..=16 {
        append(cpu, &head, i as f32)?;
    }
    let fork = head.pin()?.fork();
    let a = append(cpu, &head, 17.)?;
    let b = append(cpu, &fork, 100.)?;
    assert_eq!(a.get().rows(), 17);
    let a = a.get().replica_input(NonZeroUsize::MIN);
    let b = b.get().replica_input(NonZeroUsize::MIN);
    let first = replica.bind(&[a, b])?;
    assert_eq!(indices(first.block_table), [0, 1, 0, 2]);
    assert_eq!(indices(first.slot_mapping), [16, 32]);
    assert_eq!(indices(first.past_seqlens), [16, 16]);
    assert_eq!(indices(first.cumulative_sequence_length), [0, 1, 2]);
    assert_eq!(first.writes.pages, 3);
    assert_eq!(first.writes.kv_bytes, 18 * 4 * 4);
    // Both Host and shared allocations supplied zero padding before binding.
    assert_eq!(first.writes.cleared_bytes, 0);
    for tensor in &first.layers[0] {
        for tail in tensor.as_bytes().chunks_exact(16 * 8).skip(1) {
            assert!(tail[8..].iter().all(|&byte| byte == 0));
        }
    }
    let addr = first.layers[0][1].as_bytes().as_ptr();
    let table_addr = first.block_table.as_bytes().as_ptr();
    check_graph(session, &first, [&[17.], &[100.]])?;
    let same = replica.bind(&[a, b])?;
    assert_eq!(same.writes, ReplicaWrites::default());
    check_graph(session, &same, [&[17.], &[100.]])?;
    let reversed = replica.bind(&[b, a])?;
    assert_eq!(
        reversed.writes,
        ReplicaWrites {
            index_bytes: 16,
            ..Default::default()
        }
    );
    assert_eq!(indices(reversed.slot_mapping), [32, 16]);
    assert_eq!(addr, reversed.layers[0][1].as_bytes().as_ptr());
    assert_eq!(table_addr, reversed.block_table.as_bytes().as_ptr());
    check_graph(session, &reversed, [&[100.], &[17.]])?;
    let next = append(cpu, &head, 18.)?;
    let new = replica.bind(&[next.get().replica_input(NonZeroUsize::MIN), b])?;
    assert_eq!(new.writes.pages, 1);
    assert_eq!(new.writes.cleared_bytes, 0);
    assert_eq!(new.writes.kv_bytes, 2 * 4 * 4);
    assert_eq!(indices(new.past_seqlens), [17, 16]);
    assert_eq!(indices(new.slot_mapping), [17, 32]);
    check_graph(session, &new, [&[17., 18.], &[100.]])?;
    let restored = replica.bind(&[a, b])?;
    assert_eq!(restored.writes.pages, 1);
    assert_eq!(restored.writes.cleared_bytes, 16);
    check_graph(session, &restored, [&[17.], &[100.]])?;
    Ok(())
}

#[test]
fn token_major_gather_and_reordered_index_reuse() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let mut session = InferenceSession::builder()
        .device(nxrt_session::DevicePreference::Cpu)
        .model_graph(gather(), Arc::new(nxrt_loader::WeightStore::new()))
        .build()?;
    let mut replica = store.host_replica(LAYOUT, &session.host_tensor_allocator()?)?;
    assert_eq!(replica.payload_bytes(), 812);
    exercise(&store, &cpu, &mut replica, &mut session)?;
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

pub(crate) fn metal() -> anyhow::Result<Arc<PluginExecutionProvider>> {
    let path = std::env::var_os("NXRT_TEST_PLUGIN_PATH").expect("set NXRT_TEST_PLUGIN_PATH");
    let spec = NativePluginSpec::host(
        path.into(),
        Some("ml_drift:metal".into()),
        "ml_drift",
        "metal",
        Default::default(),
        PluginPlacement::Exclusive,
    )?;
    let ep = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(CpuExecutionProvider::new()?),
    )?);
    Ok(ep)
}

#[test]
#[ignore = "requires a trusted Host-accessible plugin with FP32 and INT32 shared storage"]
fn shared_page_gather() -> anyhow::Result<()> {
    let ep = metal()?;
    let shared = ep
        .shared_tensor_allocator()?
        .expect("requires shared storage");
    let mut session = InferenceSession::builder()
        .execution_provider(ep)
        .model_graph(gather(), Arc::new(nxrt_loader::WeightStore::new()))
        .build()?;
    assert!(
        session.graph().num_nodes() > 0
            && session.graph().nodes().values().all(is_plugin_fused_node)
    );
    let host = session.host_tensor_allocator()?;
    let (store, cpu) = setup()?;
    assert_eq!(store.replica_payload_bytes(LAYOUT)?, 812);
    let tight = nxrt_engine::ProcessorAllocationScope::standalone(811);
    let refusal = store
        .shared_replica(LAYOUT, &host, &shared, &tight)
        .err()
        .expect("the last index byte exceeds the shared payload budget");
    assert!(format!("{refusal:#}").contains("812 bytes"), "{refusal:#}");
    let role = nxrt_engine::ProcessorAllocationRole::SemanticState;
    tight.reserve_external(811, role)?;
    eprintln!("paged replica explicit Host fallback after shared budget rejection");
    let mut control = store.host_replica(LAYOUT, &host)?;
    exercise(&store, &cpu, &mut control, &mut session)?;
    drop(control);
    // Admission must fail on the entire payload. Retry a smaller layout
    // under the same authority without disturbing the source.
    let small = ReplicaLayout {
        blocks: 2,
        ..LAYOUT
    };
    drop(store.shared_replica(small, &host, &shared, &tight)?);
    eprintln!("paged replica candidate, plugin shared storage");
    let budget = nxrt_engine::ProcessorAllocationScope::standalone(812);
    let mut replica = store.shared_replica(LAYOUT, &host, &shared, &budget)?;
    assert!(
        store
            .shared_replica(LAYOUT, &host, &shared, &budget)
            .is_err()
    );
    exercise(&store, &cpu, &mut replica, &mut session)?;
    drop(replica);
    budget.reserve_external(812, role)?;
    let _retry = store.shared_replica(LAYOUT, &host, &shared, &budget)?;
    Ok(())
}

#[test]
fn recycled_ids_and_shorter_forks_cannot_expose_previous_data() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let layout = ReplicaLayout {
        blocks: 2,
        batch: 1,
        blocks_per_sequence: 2,
        queries: 1,
    };
    let host = HostTensorAllocator::standalone();
    let mut replica = store.host_replica(layout, &host)?;
    // The last freed page is immediately reused for the same logical extent.
    for x in [11., 12., 13.] {
        let head = store.start()?;
        let first = append(&cpu, &head, x)?;
        let view = replica.bind(&[first.get().replica_input(NonZeroUsize::MIN)])?;
        assert_eq!(view.writes.pages, 1);
        assert_eq!(view.layers[0][1].to_vec_f32()[..2], [x, -x]);
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    let head = store.start()?;
    for i in 1..=19 {
        append(&cpu, &head, i as f32)?;
    }
    let full = head.pin()?;
    let cut = full.get().fork_at(7)?.pin()?;
    let full_input = full.get().replica_input(NonZeroUsize::MIN);
    let short_input = cut.get().replica_input(NonZeroUsize::MIN);
    let long = replica.bind(&[full_input])?;
    assert_eq!(long.writes.pages, 2);
    let full_slot = indices(long.block_table)[0];
    let short = replica.bind(&[short_input])?;
    assert_eq!(indices(short.block_table)[0], full_slot);
    assert_eq!(short.writes.kv_bytes, 0);
    assert_eq!(short.writes.cleared_bytes, (19 - 7) * 16);
    // Physical slots are intentionally independent of logical page order.
    let start = indices(short.block_table)[0] as usize * 32;
    for tensor in &short.layers[0] {
        let data = tensor.to_vec_f32();
        assert!(
            data[..start]
                .iter()
                .chain(&data[start + 14..])
                .all(|&x| x == 0.)
        );
    }
    let restored = replica.bind(&[full_input])?;
    assert_eq!(restored.writes.pages, 2);
    assert_eq!(restored.writes.kv_bytes, (19 - 7) * 16);
    assert_eq!(restored.writes.cleared_bytes, 0);
    let data = restored.layers[0][1].to_vec_f32();
    let expected = full.get().export()?;
    for (block, reference) in indices(restored.block_table)
        .iter()
        .zip(expected.layers[0].value.chunks(32))
    {
        let offset = *block as usize * 32;
        assert_eq!(&data[offset..offset + reference.len()], reference);
    }
    Ok(())
}

#[test]
fn invalid_authority_or_capacity_is_rejected_before_refilling() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let host = HostTensorAllocator::standalone();
    let layout = ReplicaLayout {
        blocks: 2,
        ..LAYOUT
    };
    let invalid = ReplicaLayout {
        blocks: usize::MAX,
        ..layout
    };
    let refused = store.replica_payload_bytes(invalid).unwrap_err();
    assert!(
        refused.to_string().contains("invalid replica shape"),
        "{refused:#}"
    );
    assert_eq!(
        store
            .host_replica(invalid, &host)
            .err()
            .unwrap()
            .to_string(),
        refused.to_string()
    );
    let mut replica = store.host_replica(layout, &host)?;
    let a = store.start()?;
    for i in 1..=16 {
        append(&cpu, &a, i as f32)?;
    }
    let b = a.pin()?.fork();
    let x = append(&cpu, &a, 17.)?;
    let y = append(&cpu, &b, 18.)?;
    let first = x.get().replica_input(NonZeroUsize::MIN);
    let second = y.get().replica_input(NonZeroUsize::MIN);
    replica.bind(&[first, first])?;
    assert!(replica.bind(&[first]).is_err());
    let error = replica.bind(&[first, second]).err().unwrap();
    assert!(format!("{error:#}").contains("3 distinct pages"));
    assert!(
        replica
            .bind(&[first, x.get().replica_input(2.try_into()?)])
            .is_err()
    );
    let (other, other_cpu) = setup()?;
    let alien = append(&other_cpu, &other.start()?, 99.)?;
    let error = replica
        .bind(&[first, alien.get().replica_input(NonZeroUsize::MIN)])
        .err()
        .unwrap();
    assert_eq!(
        error.downcast_ref::<StateConflict>(),
        Some(&StateConflict::Foreign)
    );
    assert_eq!(
        replica.bind(&[first, first])?.writes,
        ReplicaWrites::default()
    );
    Ok(())
}

#[test]
fn hybrid_replica_projects_each_layer_and_ragged_suffix() -> anyhow::Result<()> {
    use nxrt_kv::LayerTensorConfig;
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        16,
        KvDType::F32,
        vec![
            LayerTensorConfig::new(1, 2),
            LayerTensorConfig::with_widths(1, 2, 3),
        ],
        6,
    ))?;
    let stack = super::layers::stack_with_capacity(&store, 64)?;
    let head = stack.start(0u32)?;
    let values: Vec<_> = (1..=19).map(|x| x as f32).collect();
    let pin = stack
        .stage(
            head.reserve(&head.version()?)?,
            &values,
            |step, carry, &x| {
                super::layers::read(step, 0, &[x, -x])?;
                super::layers::read(step, 1, &[x, x + 1., x + 2.])?;
                Ok((carry + 1, ()))
            },
        )?
        .publish_prefix(19.try_into()?)?;
    let layout = ReplicaLayout {
        queries: 5,
        ..LAYOUT
    };
    let price = store.replica_payload_bytes(layout)?;
    // Distinct layer widths and four independent INT32 index tensors.
    assert_eq!(price, 3 * 16 * (4 + 5) * 4 + (4 + 5 + 2 + 3) * 4);
    let mut replica = store.host_replica(layout, &HostTensorAllocator::standalone())?;
    assert_eq!(replica.payload_bytes(), price);
    let view = replica.bind(&[
        pin.get().replica_input(4.try_into()?),
        pin.get().replica_input(NonZeroUsize::MIN),
    ])?;
    assert_eq!(view.writes.pages, 2);
    assert_eq!(view.writes.kv_bytes, 19 * (4 + 5) * 4);
    assert_eq!(indices(view.slot_mapping), [15, 16, 17, 18, 18]);
    assert_eq!(indices(view.cumulative_sequence_length), [0, 4, 5]);
    assert_eq!(indices(view.past_seqlens), [15, 18]);
    assert_eq!(indices(view.block_table), [0, 1, 0, 1]);
    let expected = pin.get().export()?;
    for (layer, reference) in view.layers.iter().zip(&expected.layers) {
        for (tensor, rows) in layer.iter().zip([&reference.key, &reference.value]) {
            assert_eq!(&tensor.to_vec_f32()[..rows.len()], rows);
        }
    }
    assert_eq!(*pin.get().carry(), 19);
    Ok(())
}

#[test]
fn completed_replica_outlives_the_source_without_holding_its_grant() -> anyhow::Result<()> {
    use nxrt_kv::{KvQuantConfig, LayerTensorConfig, PageTable};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
    let layers = vec![LayerTensorConfig::new(1, 2)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let bytes = PageTable::planned_pool_bytes(16, 1, &layers, Some(&quant));
    let governor = LedgerGovernor::new(LeaseLedger::new(0, bytes, 0));
    let store = PagedKvStore::new(PagedKvCache::new_leased(
        16,
        KvDType::F32,
        layers,
        1,
        &governor,
        Tier::Host,
        HolderId::new(1),
    )?)?;
    let program = store.bind(super::versions::program()?);
    let head = store.start()?;
    let saved = append(&program, &head, 73.)?;
    let layout = ReplicaLayout {
        blocks: 1,
        batch: 1,
        blocks_per_sequence: 1,
        queries: 1,
    };
    let mut replica = store.host_replica(layout, &HostTensorAllocator::standalone())?;
    drop((program, head, store));
    let view = replica.bind(&[saved.get().replica_input(NonZeroUsize::MIN)])?;
    assert_eq!(governor.used(Tier::Host), bytes);
    drop(saved);
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(view.layers[0][1].to_vec_f32()[..2], [73., -73.]);
    let (other, cpu) = setup()?;
    let pin = append(&cpu, &other.start()?, 1.)?;
    assert_eq!(
        replica
            .bind(&[pin.get().replica_input(NonZeroUsize::MIN)])
            .err()
            .unwrap()
            .downcast_ref::<StateConflict>(),
        Some(&StateConflict::Foreign)
    );
    Ok(())
}

// Read two ragged histories as a standard ONNX graph. An independent
// CPU state program appends each row and computes the reference contexts.
fn grouped_graph(query_heads: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let q = g.create_named_value("q", DataType::Float32, static_shape([2, query_heads, 1, 2]));
    let mask = g.create_named_value("mask", DataType::Float32, static_shape([2, 1, 1, 32]));
    let blocks = g.create_named_value("blocks", DataType::Int32, static_shape([2, 2]));
    for id in [q, mask, blocks] {
        g.add_input(id);
    }
    let [k, v] = [("keys", 2), ("values", 3)].map(|(name, width)| {
        let pool = g.create_named_value(name, DataType::Float32, static_shape([3, 16, 2, width]));
        g.add_input(pool);
        let rows = g.create_value(DataType::Float32, static_shape([2, 2, 16, 2, width]));
        g.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(pool), Some(blocks)],
            vec![rows],
        ));
        let flat = reshape(&mut g, rows, &[2, 32, 2, width]);
        let x = g.create_value(DataType::Float32, static_shape([2, 2, 32, width]));
        let mut t = Node::new(NodeId(0), "Transpose", vec![Some(flat)], vec![x]);
        t.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
        g.insert_node(t);
        x
    });
    let y = g.create_named_value(
        "context",
        DataType::Float32,
        static_shape([2, query_heads, 1, 3]),
    );
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), Some(mask)],
        vec![y],
    ));
    g.add_output(y);
    g
}

fn grouped(query_heads: usize, plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    use nxrt_engine::native_decode::PagedStepResult;
    use nxrt_kv::LayerTensorConfig;
    let cache = PagedKvCache::new_with_layer_tensor_configs(
        16,
        KvDType::F32,
        vec![LayerTensorConfig::with_widths(2, 2, 3)],
        12,
    );
    let (store, cpu) = bind(
        cache,
        fixture_with_heads(64, 3, [None, None], 2, query_heads)?,
    )?;
    let builder = InferenceSession::builder();
    let builder = match &plugin {
        Some(ep) => builder.execution_provider(ep.clone()),
        None => builder.device(nxrt_session::DevicePreference::Cpu),
    };
    let mut reader = builder
        .model_graph(
            grouped_graph(query_heads),
            Arc::new(nxrt_loader::WeightStore::new()),
        )
        .build()?;
    let host = reader.host_tensor_allocator()?;
    let mut replica = if let Some(ep) = plugin {
        assert!(
            reader.graph().num_nodes() > 0
                && reader.graph().nodes().values().all(is_plugin_fused_node)
        );
        let shared = ep.shared_tensor_allocator()?.expect("shared storage");
        store.shared_replica(
            LAYOUT,
            &host,
            &shared,
            &nxrt_engine::ProcessorAllocationScope::standalone(1964),
        )?
    } else {
        store.host_replica(LAYOUT, &host)?
    };
    assert_eq!(replica.payload_bytes(), 1964);
    let query = |base: f32| {
        (0..query_heads)
            .flat_map(|h| [base + h as f32 / 4., 1. - h as f32 / 2.])
            .collect::<Vec<_>>()
    };
    let [qa, qb] = [query(0.75), query(-1.25)];
    let append =
        |head: &StateHandle<PagedHistory>, x: f32, q: &[f32]| -> anyhow::Result<PagedStepResult> {
            let k = [x, 1. - x, -0.5 * x, x + 0.5];
            let v = [x, 1. + x, 0.25 * x, -2. * x, x - 1., 2. + x];
            let rows = [("q", q), ("q2", q), ("k", &k), ("v", &v)];
            Ok(cpu
                .stage(
                    head.reserve(&head.version()?)?,
                    KvRowInputs::unmasked(&rows),
                )?
                .publish()?)
        };
    let a = store.start()?;
    for i in 0..16 {
        append(&a, i as f32 / 8., &qa)?;
    }
    let b = a.pin()?.fork();
    let first = append(&a, 3., &qa)?;
    let mut short = append(&b, -1., &qb)?;
    append(&b, -2., &qb)?;
    let second = append(&b, -3., &qb)?;
    let mut check =
        |pair: [(&PagedStepResult, &[f32]); 2], pages: usize, rows: usize| -> anyhow::Result<()> {
            let view = replica
                .bind(&pair.map(|(step, _)| step.state.get().replica_input(NonZeroUsize::MIN)))?;
            assert_eq!(view.writes.pages, pages);
            // Two heads with K width two and V width three per row.
            assert_eq!(view.writes.kv_bytes, rows * 2 * (2 + 3) * size_of::<f32>());
            let mut mask = [f32::NEG_INFINITY; 64];
            for (row, (step, _)) in mask.chunks_exact_mut(32).zip(pair) {
                row[..step.state.get().rows()].fill(0.);
            }
            let q = Tensor::from_f32(&[2, query_heads, 1, 2], &pair.map(|(_, q)| q).concat())?;
            let mask = Tensor::from_f32(&[2, 1, 1, 32], &mask)?;
            let got = reader.run(&[
                ("q", &q),
                ("blocks", view.block_table),
                ("mask", &mask),
                ("keys", &view.layers[0][0]),
                ("values", &view.layers[0][1]),
            ])?[0]
                .to_vec_f32();
            let expected = pair.map(|(step, _)| step.contexts[0].as_slice()).concat();
            assert_eq!(got.len(), 2 * query_heads * 3);
            assert_eq!(expected.len(), got.len());
            for (i, (&x, &y)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (x - y).abs() < 3e-5,
                    "element {i} with {query_heads} heads: {x} vs {y}"
                );
            }
            Ok(())
        };
    check([(&first, &qa), (&second, &qb)], 3, 16 + 1 + 3)?;
    check([(&second, &qb), (&first, &qa)], 0, 0)?;
    // Use the serial context at row 17 with a cut of the 19-row version.
    // Its tail now shares the allocation while K and V have unequal strides.
    short.state = second.state.get().fork_at(17)?.pin()?;
    check([(&first, &qa), (&short, &qb)], 1, 0)?;
    check([(&first, &qa), (&second, &qb)], 1, 2)?;
    let next = append(&a, 4., &qa)?;
    check([(&next, &qa), (&second, &qb)], 1, 2)?;
    check([(&first, &qa), (&second, &qb)], 1, 1)
}

#[test]
fn grouped_page_reads_match_committed_cpu_contexts() -> anyhow::Result<()> {
    for heads in [2, 4] {
        grouped(heads, None)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the Drift Metal plugin and shared FP32 and INT32 storage"]
fn shared_grouped_page_reads() -> anyhow::Result<()> {
    let ep = metal()?;
    for heads in [2, 4] {
        grouped(heads, Some(ep.clone()))?;
    }
    Ok(())
}

#[path = "replica/dispatch.rs"]
mod dispatch;
