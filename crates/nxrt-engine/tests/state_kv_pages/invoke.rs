//! Execute a Mobius-authored artifact solely through public named ports.
use super::*;
use nxrt_engine::native_decode::{ContiguousKvStore, PagedKvStore};
use nxrt_ir::{Graph, state::KvEmptyError};
use nxrt_memory_api::{DeviceKey, Tier};
use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
use nxrt_session::{
    ExecutionProviderOrder,
    state::{InvocationOutputs, InvocationSession, InvocationType, KvOwner, StateValue},
};

fn cpu() -> anyhow::Result<ExecutionProviderOrder> {
    Ok(ExecutionProviderOrder::new(Arc::new(
        CpuExecutionProvider::new()?,
    )))
}

/// Spell a rank-two broadcast as two separate negative-axis operations,
/// as an exporter of sequential tensor indexing would do.
fn split_broadcasts(g: &mut Graph) -> usize {
    use nxrt_ir::{Node, NodeId, TensorData, WeightRef, static_shape};
    let nodes = g
        .nodes()
        .values()
        .filter(|n| n.op_type == "Unsqueeze")
        .filter_map(|n| {
            let input = n.inputs()[0]?;
            let control = n.inputs()[1]?;
            let WeightRef::Inline(t) = g.initializer(control)? else {
                return None;
            };
            let [a, b] = nxrt_ir::read_vec_le::<i64>(&t.data).unwrap()[..] else {
                return None;
            };
            Some((n.id(), input, a, b))
        })
        .collect::<Vec<_>>();
    for &(id, input, a, b) in &nodes {
        assert!(0 <= a && a < b && b < 4);
        let mut axis = |x: i64| {
            let value = g.create_value(DataType::Int64, static_shape([1]));
            g.set_initializer(
                value,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    x.to_le_bytes().to_vec(),
                ))),
            );
            value
        };
        let first = axis(b - 4);
        let second = axis(a - 4);
        // Exporters can omit value_info for these private intermediates.
        let mid = g.create_value(DataType::Undefined, vec![]);
        g.value_mut(mid).clear_shape();
        g.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(input), Some(first)],
            vec![mid],
        ));
        g.replace_input(id, 0, Some(mid));
        let old = g.replace_input(id, 1, Some(second)).unwrap();
        if g.num_uses(old) == 0 {
            g.remove_initializer(old);
        }
    }
    nodes.len()
}

fn contiguous(capacity: usize, budget: u64) -> (ContiguousKvStore, Arc<LedgerGovernor>) {
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        budget,
        0,
    )));
    (
        ContiguousKvStore::new(
            capacity.try_into().unwrap(),
            books.clone(),
            HolderId::new(1),
        ),
        books,
    )
}

fn pool(pages: usize) -> anyhow::Result<PagedKvStore> {
    PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2)],
        pages,
    ))
}

fn session(
    graph: Graph,
    providers: impl Into<nxrt_session::SessionResources>,
    owner: &KvOwner,
) -> anyhow::Result<InvocationSession> {
    Ok(InvocationSession::new(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        providers,
        &[("kv_tensor_0", owner.clone())],
    )?)
}

fn staging_allocator(
    budget: u64,
) -> anyhow::Result<(
    nxrt_session::HostTensorAllocator,
    Arc<LedgerGovernor>,
    nxrt_ep_cpu::CpuBufferMemory,
)> {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_governor::ProcessMemoryManager;
    use nxrt_session::HostTensorAllocator;

    let manager = ProcessMemoryManager::new()?;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        budget,
        0,
    )));
    let memory = CpuBufferMemory::governed(&manager, books.clone())?;
    let allocator =
        HostTensorAllocator::new(Arc::new(CpuExecutionProvider::initialized_with_resources(
            CpuMemoryResources::default().with_buffer_memory(memory.clone())?,
        )?))?;
    Ok((allocator, books, memory))
}

#[test]
fn kv_staging_reserves_both_fields_before_read_and_moves_dense_result() -> anyhow::Result<()> {
    let (allocator, books, memory) = staging_allocator(32)?;
    let capacity = 8.try_into()?;
    let counts = StoreCounts::chunks();
    let store = pool(4)?;
    let owner = KvOwner::with_store(capacity, counts.observe(store.clone()));
    let graph = native::reload()?.0;
    let mut producer = session(graph.clone(), cpu()?, &owner)?;
    let empty = producer.empty("kv_tensor_0")?;
    let first = step(&mut producer, &empty, 1.)?;
    let second = step(&mut producer, first.state("next")?, 2.)?;
    let prefix = second.state("next")?;
    assert_eq!(prefix.export_bytes()?, 32);
    let tensor = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::for_ort_plugin()?));
    let mut projected = session(graph.clone(), tensor, &owner)?;
    projected.set_state_allocator(allocator.clone());
    let dense =
        session(graph, cpu()?, &KvOwner::dense(capacity))?.shared_state_input("kv_tensor_0")?;

    // Leave only enough for the key. All refusals happen before a store
    // read. The failed pair must release its provisional allocation.
    let held = allocator.zeros(DataType::Float32, vec![4])?;
    assert_eq!(books.used(Tier::Host), 16);
    assert!(prefix.export_in(&allocator).is_err());
    assert!(
        dense
            .plan_migration(prefix)?
            .unwrap()
            .stage(&allocator)
            .is_err()
    );
    assert!(step(&mut projected, prefix, 3.).is_err());
    assert_eq!(counts.calls().1, 0);
    assert_eq!(books.used(Tier::Host), 16);
    drop(held);
    memory.trim_idle(u64::MAX)?;

    // A second full-sized staging pair cannot fit alongside the result.
    let migrated = dense.plan_migration(prefix)?.unwrap().stage(&allocator)?;
    assert_eq!(books.used(Tier::Host), 32);
    assert_eq!(counts.calls().1, 1);
    assert_eq!(migrated.history()?, prefix.history()?);
    drop(migrated);
    memory.trim_idle(u64::MAX)?;
    let next = step(&mut projected, prefix, 3.)?;
    assert_eq!(counts.calls().1, 2);
    assert_eq!(
        next.state("next")?.export()?[1].to_vec_f32(),
        [1., 2., 2., 4., 3., 6.]
    );
    assert_eq!(prefix.export()?[1].to_vec_f32(), [1., 2., 2., 4.]);
    memory.trim_idle(u64::MAX)?;
    assert_eq!(books.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn kv_stream_reblocks_asymmetric_rows_under_bounded_staging() -> anyhow::Result<()> {
    const N: usize = 4099;
    let capacity = (N + 1).try_into()?;
    let input = |owner: KvOwner| -> anyhow::Result<_> {
        Ok(session(dynamic()?, cpu()?, &owner)?.shared_state_input("kv_tensor_0")?)
    };
    let paged = |rows: usize| -> anyhow::Result<_> {
        let pool = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
            rows,
            KvDType::F32,
            vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
            N.div_ceil(rows),
        ))?;
        Ok((
            input(KvOwner::with_store(capacity, Arc::new(pool.clone())))?,
            pool,
        ))
    };
    let field = |width: usize| -> anyhow::Result<_> {
        let mut data = (0..2 * N * width).map(|i| i as f32).collect::<Vec<_>>();
        data[0] = -0.;
        data[1] = f32::from_bits(0x7fc0_1234);
        Ok(Tensor::from_f32(&[1, 2, N, width], &data)?)
    };
    let (producer, _) = paged(16)?;
    let pin = producer.initial("history", [field(2)?, field(3)?])?;
    let h = pin.history()?;
    let (scratch, _, _memory) = staging_allocator(65536)?;
    assert!(pin.export_in(&scratch).is_err());
    let mut wire = Vec::new();
    pin.write_kv_rows(&scratch, &mut wire)?;
    assert_eq!(wire.len(), N * 40);
    let pair = pin.export()?;
    for (t, row) in wire.chunks_exact(40).enumerate() {
        for head in 0..2 {
            let at = head * N + t;
            let start = head * 20;
            assert_eq!(
                &row[start..start + 8],
                &pair[0].try_as_host_bytes()?[8 * at..8 * at + 8]
            );
            assert_eq!(
                &row[start + 8..start + 20],
                &pair[1].try_as_host_bytes()?[12 * at..12 * at + 12]
            );
        }
    }
    let (receiver, pages) = paged(32)?;
    let (page, _, _page_memory) = staging_allocator(32 * 40)?;
    let err = receiver
        .read_kv_rows(h, &page, &mut &wire[..wire.len() - 1])
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("read exact KV row 4098"),
        "{err:#}"
    );
    assert_eq!(pages.live_page_counts()?, (0, 0));
    let restored = receiver.read_kv_rows(h, &page, &mut wire.as_slice())?;
    let (bank, ledger) = contiguous(N + 1, ((N + 1) * 40) as u64);
    let direct = input(KvOwner::with_store(capacity, Arc::new(bank)))?;
    let (tiny, _, _tiny_memory) = staging_allocator(1)?;
    assert!(direct.read_kv_rows(h, &tiny, &mut &wire[..17]).is_err());
    assert_eq!(ledger.used(Tier::Host), 0);
    let contiguous = direct.read_kv_rows(h, &tiny, &mut wire.as_slice())?;
    let dense = input(KvOwner::dense(capacity))?.read_kv_rows(
        h,
        &nxrt_session::HostTensorAllocator::standalone(),
        &mut wire.as_slice(),
    )?;
    for state in [&restored, &contiguous, &dense] {
        for (got, want) in state.export()?.iter().zip(&pair) {
            assert_eq!(got.try_as_host_bytes()?, want.try_as_host_bytes()?);
        }
    }
    let mut encoded = Vec::new();
    dense.write_kv_rows(&tiny, &mut encoded)?;
    assert_eq!(encoded, wire);
    Ok(())
}

#[test]
fn empty_migration_still_checks_geometry_and_changes_authority() -> anyhow::Result<()> {
    let capacity = 8.try_into()?;
    let input = |owner: KvOwner| -> anyhow::Result<_> {
        Ok(session(native::reload()?.0, cpu()?, &owner)?.shared_state_input("kv_tensor_0")?)
    };
    let source = input(KvOwner::dense(capacity))?;
    let empty = source.empty()?;
    assert!(source.plan_migration(&empty)?.is_none());
    let incompatible = limited_pool(2, nxrt_kv::LayerTensorConfig::new(1, 3))?;
    let wrong = input(KvOwner::with_store(capacity, Arc::new(incompatible)))?;
    let err = wrong.plan_migration(&empty).err().expect("wrong geometry");
    assert!(format!("{err:#}").contains("geometry"), "{err:#}");
    let target = input(KvOwner::with_store(capacity, Arc::new(pool(4)?)))?;
    let plan = target.plan_migration(&empty)?.expect("foreign owner");
    assert_eq!(plan.payload_bytes(), 0);
    let moved = plan.stage(&nxrt_session::HostTensorAllocator::standalone())?;
    target.validate(&moved)?;
    assert!(source.validate(&moved).is_err());
    assert_eq!(moved.history()?, empty.history()?);
    Ok(())
}

#[test]
fn a_tensor_arm_cannot_join_an_opaque_successor() -> anyhow::Result<()> {
    use nxrt_ir::{
        Node, NodeId,
        state::{DOMAIN, kv_cache_type},
    };
    let (mut graph, _) = native::reload()?;
    let condition = graph.create_named_value("condition", DataType::Bool, vec![]);
    graph.add_input(condition);
    let selected = graph.create_named_value("selected", DataType::Undefined, vec![]);
    graph
        .value_mut(selected)
        .set_declared_type(Some(kv_cache_type()));
    let choose = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![selected],
    ));
    graph.add_output(selected);

    // Capture the parent and one row by name. Only one arm produces a KV value.
    let row = |body: &mut Graph, name: &str| {
        body.create_named_value(
            name,
            DataType::Float32,
            vec![1.into(), 1.into(), 1.into(), 2.into()],
        )
    };
    let mut write = Graph::new();
    let parent = write.create_named_value("kv_tensor_0", DataType::Undefined, vec![]);
    let next = write.create_named_value("additional", DataType::Undefined, vec![]);
    for id in [parent, next] {
        write.value_mut(id).set_declared_type(Some(kv_cache_type()));
    }
    let k = row(&mut write, "k");
    let v = row(&mut write, "v");
    write.insert_node(
        Node::new(
            NodeId(0),
            "KVAppend",
            vec![Some(parent), Some(k), Some(v)],
            vec![next],
        )
        .with_domain(DOMAIN),
    );
    write.add_output(next);
    graph.set_subgraph(choose, "then_branch", write);

    let mut tensor = Graph::new();
    let input = row(&mut tensor, "v");
    let output = row(&mut tensor, "row");
    tensor.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(input)],
        vec![output],
    ));
    tensor.add_output(output);
    graph.set_subgraph(choose, "else_branch", tensor);
    graph.validate().unwrap();

    let store = pool(8)?;
    let paged = KvOwner::with_store(16.try_into()?, Arc::new(store.clone()));
    for owner in [paged, KvOwner::dense(16.try_into()?)] {
        let error = session(graph.clone(), cpu()?, &owner).err().unwrap();
        let message = format!("{error:#}");
        assert!(
            message.contains("then_branch capture")
                && message.contains("kv_tensor_0")
                && message.contains("KVRead"),
            "{message}"
        );
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

fn step(
    s: &mut InvocationSession,
    history: &StateValue,
    x: f32,
) -> anyhow::Result<InvocationOutputs> {
    let k = Tensor::from_f32(&[1, 1, 1, 2], &[x, 1.])?;
    let v = Tensor::from_f32(&[1, 1, 1, 2], &[x, 2. * x])?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let q2 = Tensor::from_f32(&[1, 2, 1, 2], &[1., 0., -1., 0.])?;
    Ok(s.invoke(
        &[("v", &v), ("q", &q), ("q2", &q2), ("k", &k)],
        &[("kv_tensor_0", history)],
    )?)
}

#[test]
fn retained_versions_cross_sessions_and_branch_without_a_manifest() -> anyhow::Result<()> {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<StateValue>();
    let (g, _) = native::reload()?;
    let store = pool(8)?;
    let owner = KvOwner::with_store(3.try_into()?, Arc::new(store.clone()));
    let mut decode = session(g.clone(), cpu()?, &owner)?;
    assert!(decode.row_provider().is_some());
    assert!(matches!(
        &decode.inputs()[0].kind,
        InvocationType::State { domain, name, requirements: nxrt_session::state::StateRequirements::Kv { constraints: requirements, .. } }
            if domain == "pkg.nxrt.state" && name == "KVCache" && requirements.heads == Some(1)
    ));
    assert_eq!(decode.outputs()[2].name, "next");
    // The same artifact and owner. A tensor-only EP declines before lowering.
    let tensor = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::for_ort_plugin()?));
    let mut prefill = session(g.clone(), tensor, &owner)?;
    assert!(prefill.row_provider().is_none());
    let initial = prefill.empty("kv_tensor_0")?;
    let prefix = step(&mut prefill, &initial, 1.)?.state("next")?.clone();
    drop(prefill);
    drop(initial);
    assert_eq!(store.live_page_counts()?, (1, 0));
    let a = step(&mut decode, &prefix, 3.)?;
    let b = step(&mut decode, &prefix, 7.)?;
    assert_eq!(a.tensor("context")?.to_vec_f32(), [2., 4., 2., 4.]);
    assert_eq!(b.tensor("context")?.to_vec_f32(), [4., 8., 4., 8.]);
    let child = step(&mut decode, b.state("next")?, 4.)?;
    assert_eq!(child.state("next")?.history()?.length, 3);
    assert_eq!(store.live_page_counts()?, (3, 2));
    let error = step(&mut decode, child.state("next")?, 9.).err().unwrap();
    assert!(error.to_string().contains("capacity"), "{error}");
    assert_eq!(store.live_page_counts()?, (3, 2));
    let mut other = session(
        g.clone(),
        cpu()?,
        &KvOwner::with_store(3.try_into()?, Arc::new(store.clone())),
    )?;
    let error = step(&mut other, &prefix, 8.).err().unwrap();
    assert!(error.to_string().contains("foreign"), "{error}");
    let mut dense = session(g, cpu()?, &KvOwner::dense(3.try_into()?))?;
    let dense_start = dense.initial("kv_tensor_0", prefix.export()?)?;
    let reference = step(&mut dense, &dense_start, 3.)?;
    for name in ["context", "second"] {
        for (x, y) in a
            .tensor(name)?
            .to_vec_f32()
            .iter()
            .zip(reference.tensor(name)?.to_vec_f32())
        {
            assert!((x - y).abs() < 2e-5);
        }
    }
    drop((a, b, child, decode, owner));
    assert_eq!(store.live_page_counts()?, (1, 0));
    let [_, mut exported] = prefix.export()?;
    exported.unique_host_bytes_mut()?.fill(0);
    assert_eq!(prefix.export()?[1].to_vec_f32(), [1., 2.]);
    drop(prefix);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn read_only_requires_an_explicit_nonempty_compatible_input() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let bank = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into(), 2.into()],
    )?;
    let y = bank.attention(&mut g.ops(), &q, None)?;
    g.output("y", &y)?;
    let owner = KvOwner::dense(4.try_into()?);
    let graph = g.finish()?;
    let mut s = session(graph.clone(), cpu()?, &owner)?;
    let input = s.shared_state_input("kv_tensor_0")?;
    assert_eq!(
        input.kv_requirements()?.empty_history(),
        Err(KvEmptyError::NeedsRows)
    );
    let err = s.empty("kv_tensor_0").err().unwrap();
    assert!(err.to_string().contains("nonempty history"), "{err}");
    let bad = Tensor::zeros(DataType::Float32, vec![1, 3, 1, 2])?;
    assert!(input.initial("kv_tensor_0", [bad.clone(), bad]).is_err());
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let k = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?;
    let v = Tensor::from_f32(&[1, 1, 2, 3], &[2., 4., 6., 4., 6., 8.])?;
    let value = s.initial("kv_tensor_0", [k, v])?;
    for _ in 0..2 {
        let result = s.invoke(&[("q", &q)], &[("kv_tensor_0", &value)])?;
        assert_eq!(result.tensor("y")?.to_vec_f32(), [3., 5., 7., 3., 5., 7.]);
        assert!(result.into_parts().1.is_empty());
    }
    let err = s
        .invoke(&[("q", &q), ("kv_tensor_0", &q)], &[])
        .err()
        .unwrap();
    assert!(err.to_string().contains("opaque"), "{err}");
    let err = s.invoke(&[("q", &q)], &[]).err().unwrap();
    assert!(err.to_string().contains("missing input"), "{err}");
    assert!(
        s.invoke(&[("q", &q), ("q", &q)], &[("kv_tensor_0", &value)])
            .is_err()
    );
    assert_eq!(value.history()?.length, 2);

    // An ONNX graph may return the original input as well as the read.
    let mut graph = graph;
    graph.add_output(graph.inputs()[0]);
    let store = pool(2)?;
    let owner = KvOwner::with_store(4.try_into()?, Arc::new(store.clone()));
    let mut reader = session(graph, cpu()?, &owner)?;
    let pair = [
        Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?,
        Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?,
    ];
    let past = reader.initial("kv_tensor_0", pair)?;
    let read = reader.invoke(&[("q", &q)], &[("kv_tensor_0", &past)])?;
    assert_eq!(store.live_page_counts()?, (1, 0));
    drop(past);
    assert_eq!(
        read.state("kv_tensor_0")?.export()?[1].to_vec_f32(),
        [1., 2.]
    );
    drop(read);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn readers_constrain_initialization_across_sessions() -> anyhow::Result<()> {
    let owner = KvOwner::dense(8.try_into()?);
    let reader = |heads: usize| -> anyhow::Result<_> {
        let mut g = GraphBuilder::new(Limits {
            max_nodes: 1,
            max_inline_bytes: 0,
        });
        let bank = g.kv_state_input("kv_tensor_0")?;
        let q = g.input(
            "q",
            DataType::Float32,
            vec![1.into(), heads.into(), 1.into(), 2.into()],
        )?;
        let y = bank.attention(&mut g.ops(), &q, None)?;
        g.output("y", &y)?;
        Ok(session(g.finish()?, cpu()?, &owner)?.shared_state_input("kv_tensor_0")?)
    };
    let pair = |heads| -> anyhow::Result<_> {
        let k = Tensor::zeros(DataType::Float32, vec![1, heads, 1, 2])?;
        Ok([k.clone(), k])
    };
    let shared = reader(6)?.intersect(reader(4)?)?;
    assert_eq!(shared.kv_requirements()?.query_heads_gcd.unwrap().get(), 2);
    assert_eq!(shared.kv_requirements()?.heads, None);
    shared.initial("bank", pair(1)?)?;
    shared.initial("bank", pair(2)?)?;
    assert!(shared.initial("bank", pair(3)?).is_err());
    let single = shared.intersect(reader(5)?)?;
    assert_eq!(single.kv_requirements()?.heads, Some(1));
    assert_eq!(
        single.kv_requirements()?.empty_history(),
        Err(KvEmptyError::NeedsRows)
    );

    // The producer fixes two KV heads. A reader with three query heads
    // cannot consume any version it produces, even with caller-supplied data.
    let producer = session(dynamic()?, cpu()?, &owner)?;
    let err = producer
        .shared_state_input("kv_tensor_0")?
        .intersect(reader(3)?)
        .err()
        .unwrap();
    assert!(err.to_string().contains("KV heads 2"), "{err}");
    let valid = reader(4)?.intersect(producer.shared_state_input("kv_tensor_0")?)?;
    assert_eq!(valid.empty()?.history()?.heads, 2);
    Ok(())
}

fn dynamic() -> anyhow::Result<Graph> {
    row_graph(None)
}
fn row_graph(count: Option<usize>) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let t = match count {
        Some(n) => n.into(),
        None => g.symbol("tokens")?,
    };
    let mut input = |name, width: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), 2.into(), t, width.into()],
        )
    };
    let q = input("q", 2)?;
    let k = input("k", 2)?;
    let v = input("v", 3)?;
    let next = history.append(&mut g.ops(), &k, &v)?;
    let y = next.attention(&mut g.ops(), &q, None)?;
    g.output("y", &y)?;
    g.kv_state_output("next", &next)?;
    let graph = g.finish()?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

fn chunk(
    s: &mut InvocationSession,
    history: &StateValue,
    t: usize,
    offset: f32,
) -> anyhow::Result<InvocationOutputs> {
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, t, 2])?;
    let series = |n: usize| (0..n).map(|i| offset + i as f32).collect::<Vec<_>>();
    let k = Tensor::from_f32(&[1, 2, t, 2], &series(t * 4))?;
    let v = Tensor::from_f32(&[1, 2, t, 3], &series(t * 6))?;
    Ok(s.invoke(
        &[("q", &q), ("k", &k), ("v", &v)],
        &[("kv_tensor_0", history)],
    )?)
}

#[test]
fn contiguous_import_guards_shape_and_forks_exact_strided_prefixes() -> anyhow::Result<()> {
    use nxrt_ir::state::KvHistory;
    use nxrt_session::state::KvRowStore;
    let (store, books) = contiguous(4, 96);
    let h = KvHistory {
        batch: 1,
        heads: 2,
        length: 2,
        key_width: 1,
        value_width: 2,
    };
    for bad in [
        KvHistory { batch: 2, ..h },
        KvHistory { length: 5, ..h },
        KvHistory { key_width: 0, ..h },
        KvHistory {
            heads: usize::MAX,
            ..h
        },
    ] {
        assert!(store.check_exact_import(bad).is_err());
    }
    let k = Tensor::from_f32(&[1, 2, 2, 1], &[-0., 1., 2., 3.])?;
    let v = Tensor::from_f32(&[1, 2, 2, 2], &[0., 1., 2., 3., 4., 5., 6., 7.])?;
    assert!(store.import(h, &[v.clone(), k.clone()]).is_err());
    assert_eq!(books.used(Tier::Host), 0);
    let value = store.import(h, &[k, v])?;
    let cuts = value.exact_prefixes().unwrap();
    assert!(cuts.fork_prefix(3).is_err());
    let prefix = cuts.fork_prefix(1)?;
    drop(value);
    assert_eq!(books.used(Tier::Host), 96);
    let [key, val] = nxrt_session::state::KvExport::read(
        prefix.as_ref(),
        KvHistory { length: 1, ..h },
        &nxrt_session::HostTensorAllocator::standalone(),
    )?;
    assert_eq!(
        key.as_bytes(),
        Tensor::from_f32(&[1, 2, 1, 1], &[-0., 2.])?.as_bytes()
    );
    assert_eq!(val.to_vec_f32(), [0., 1., 4., 5.]);
    drop(prefix);
    assert_eq!(books.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn contiguous_branches_copy_only_the_pinned_prefix_and_reuse_retired_rows() -> anyhow::Result<()> {
    // Two heads, asymmetric K and V. A retired extension must stop
    // protecting its tail even when older checkpoints remain live.
    const ROW: u64 = 2 * (2 + 3) * 4;
    const BANK: u64 = 8 * ROW;
    let (store, books) = contiguous(8, 2 * BANK);
    let owner = store.owner();
    let graph = dynamic()?;
    let mut prefill = session(graph.clone(), cpu()?, &owner)?;
    let empty = prefill.empty("kv_tensor_0")?;
    let parent = chunk(&mut prefill, &empty, 3, 0.)?.state("next")?.clone();
    drop((empty, prefill));
    let saved = parent.export()?;
    let mut decode = session(graph.clone(), cpu()?, &owner)?;
    let mut writes = nxrt_session::state::KvAppendBatch::default();
    let one = std::num::NonZeroUsize::MIN;
    assert_eq!(writes.estimate(&parent, one)?.private_bytes, 0);
    let duplicate = writes.estimate(&parent, one)?;
    assert_eq!(
        (duplicate.private_bytes, duplicate.cow_bytes),
        (BANK, 3 * ROW)
    );
    let first = chunk(&mut decode, &parent, 2, 100.)?;
    assert_eq!(books.used(Tier::Host), BANK);
    assert_eq!(store.fork_bytes_copied(), 0);
    let second = chunk(&mut decode, &parent, 1, -10.)?;
    let split = second.state("next")?;
    let usage = nxrt_session::state::StateStorageUsage::measure([&parent, split, split])?;
    assert_eq!((usage.cow_units, usage.cow_bytes), (1, 3 * ROW));
    assert_eq!(usage.shared_bytes, BANK);
    assert_eq!(books.used(Tier::Host), 2 * BANK);
    assert_eq!(store.fork_bytes_copied(), 3 * ROW);
    let err = chunk(&mut decode, &parent, 1, 20.)
        .err()
        .expect("third bank exceeds the budget");
    assert!(
        format!("{err:#}").contains("reserving a contiguous Host KV bank"),
        "{err:#}"
    );
    assert!(!decode.has_tensor_projection());
    assert_eq!(store.fork_bytes_copied(), 3 * ROW);
    for (actual, expected) in parent.export()?.iter().zip(&saved) {
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let mut reference = session(graph, cpu()?, &KvOwner::dense(8.try_into()?))?;
    let source = reference.initial("kv_tensor_0", saved)?;
    let check = |actual: &InvocationOutputs, expected: InvocationOutputs| -> anyhow::Result<()> {
        for (a, b) in actual
            .state("next")?
            .export()?
            .iter()
            .zip(expected.state("next")?.export()?)
        {
            assert_eq!(a.shape, b.shape);
            assert_eq!(a.as_bytes(), b.as_bytes());
        }
        for (a, b) in actual
            .tensor("y")?
            .to_vec_f32()
            .iter()
            .zip(expected.tensor("y")?.to_vec_f32())
        {
            assert!((a - b).abs() < 2e-5);
        }
        Ok(())
    };
    check(&first, chunk(&mut reference, &source, 2, 100.)?)?;
    drop(first);
    let retry = chunk(&mut decode, &parent, 1, 20.)?;
    check(&retry, chunk(&mut reference, &source, 1, 20.)?)?;
    check(&second, chunk(&mut reference, &source, 1, -10.)?)?;
    assert_eq!(store.fork_bytes_copied(), 3 * ROW);
    drop((parent, retry));
    assert_eq!(books.used(Tier::Host), BANK);
    drop(second);
    assert_eq!(books.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn one_graph_alternates_chunks_and_rows_and_keeps_each_version() -> anyhow::Result<()> {
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
        10,
    ))?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let graph = dynamic()?;
    let mut s = session(graph.clone(), cpu()?, &owner)?;
    let mut dense = session(graph, cpu()?, &KvOwner::dense(8.try_into()?))?;
    assert!(s.row_provider().is_some());
    assert!(!s.has_tensor_projection());
    let mut past = s.empty("kv_tensor_0")?;
    let mut oracle = dense.empty("kv_tensor_0")?;
    assert_eq!(past.export_bytes()?, 0);
    for (i, t) in [1, 2, 1, 3, 1].into_iter().enumerate() {
        let result = chunk(&mut s, &past, t, 10. * i as f32)?;
        let control = chunk(&mut dense, &oracle, t, 10. * i as f32)?;
        assert!(!s.has_tensor_projection());
        assert_eq!(result.tensor("y")?.shape, [1, 2, t, 3]);
        for (actual, expected) in result
            .tensor("y")?
            .to_vec_f32()
            .iter()
            .zip(control.tensor("y")?.to_vec_f32())
        {
            assert!((actual - expected).abs() < 2e-5);
        }
        let next = result.state("next")?;
        assert_eq!(past.history()?.length + t, next.history()?.length);
        past = next.clone();
        oracle = control.state("next")?.clone();
        let payload = past.history()?.length * 2 * (2 + 3) * 4;
        assert_eq!(past.export_bytes()?, payload);
        assert_eq!(oracle.export_bytes()?, payload);
        for (a, b) in past.export()?.iter().zip(oracle.export()?) {
            assert_eq!(a.to_vec_f32(), b.to_vec_f32());
        }
    }
    assert_eq!(store.live_page_counts()?, (4, 0));
    drop(past);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn fixed_prefill_hands_shared_pages_to_a_one_row_session() -> anyhow::Result<()> {
    let store = limited_pool(3, nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3))?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(store.clone()));
    let mut prefill = session(row_graph(Some(3))?, cpu()?, &owner)?;
    let mut decode = session(row_graph(Some(1))?, cpu()?, &owner)?;
    let initial = prefill.empty("kv_tensor_0")?;
    let prefix = chunk(&mut prefill, &initial, 3, 0.)?.state("next")?.clone();
    assert!(!prefill.has_tensor_projection());
    drop(prefill);
    let left = chunk(&mut decode, &prefix, 1, 18.)?;
    let right = chunk(&mut decode, &prefix, 1, 42.)?;
    assert_eq!(counts.calls(), (1, 0, 3));
    assert_eq!(store.live_page_counts()?, (3, 2));
    // Uniform scores. Head zero sees [0,3,6,18] or [0,3,6,42].
    assert_eq!(left.tensor("y")?.to_vec_f32()[0], 6.75);
    assert_eq!(right.tensor("y")?.to_vec_f32()[0], 12.75);
    assert_eq!(prefix.history()?.length, 3);
    drop((left, right, prefix));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn a_singleton_provider_does_not_inherit_chunk_support_from_the_store() -> anyhow::Result<()> {
    let counts = StoreCounts::chunks();
    let store = limited_pool(5, nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3))?;
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(store));
    // The wrapper delegates the row compiler but makes no chunk claim.
    let mut dynamic = session(dynamic()?, negotiation::rewriting(|_| {})?, &owner)?;
    assert!(dynamic.row_provider().is_some());
    let empty = dynamic.empty("kv_tensor_0")?;
    let prefix = chunk(&mut dynamic, &empty, 2, 1.)?;
    assert!(dynamic.has_tensor_projection());
    assert_eq!(counts.calls(), (2, 1, 0));
    chunk(&mut dynamic, prefix.state("next")?, 1, 4.)?;
    assert_eq!(counts.calls(), (2, 1, 1));
    let fixed = session(row_graph(Some(2))?, negotiation::rewriting(|_| {})?, &owner)?;
    assert!(fixed.row_provider().is_none());
    assert!(fixed.has_tensor_projection());
    Ok(())
}

#[test]
fn projected_contiguous_append_protects_every_pinned_tail() -> anyhow::Result<()> {
    const BANK: u64 = 8 * 2 * (2 + 3) * 4;
    let (store, books) = contiguous(8, BANK);
    let owner = store.owner();
    let tensor = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::for_ort_plugin()?));
    let mut projected = session(dynamic()?, tensor, &owner)?;
    assert!(projected.row_provider().is_none());
    let empty = projected.empty("kv_tensor_0")?;
    let parent = chunk(&mut projected, &empty, 3, 1.)?.state("next")?.clone();
    drop(empty);
    let before = parent.export()?;
    let mut reference = session(dynamic()?, cpu()?, &KvOwner::dense(8.try_into()?))?;
    let dense = reference.initial("kv_tensor_0", before.clone())?;
    let first = chunk(&mut projected, &parent, 2, 20.)?;
    assert!(projected.has_tensor_projection());
    let first_ref = chunk(&mut reference, &dense, 2, 20.)?;
    // The parent sees an older cut. A divergent result needs independent
    // storage while the longer result is still pinned.
    let error = chunk(&mut projected, &parent, 3, 30.)
        .err()
        .expect("only one bank");
    assert!(
        format!("{error:#}").contains("reserving a contiguous Host KV bank"),
        "{error:#}"
    );
    let compare =
        |result: &InvocationOutputs, expected: &InvocationOutputs| -> anyhow::Result<()> {
            for (got, want) in result
                .state("next")?
                .export()?
                .iter()
                .zip(expected.state("next")?.export()?)
            {
                assert_eq!(got.as_bytes(), want.as_bytes());
            }
            Ok(())
        };
    compare(&first, &first_ref)?;
    drop(first);
    let retry = chunk(&mut projected, &parent, 3, 30.)?;
    compare(&retry, &chunk(&mut reference, &dense, 3, 30.)?)?;
    for (got, want) in parent.export()?.iter().zip(before) {
        assert_eq!(got.as_bytes(), want.as_bytes());
    }
    assert_eq!(books.used(Tier::Host), BANK);
    drop((retry, parent));
    assert_eq!(books.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn projected_chunks_reuse_verified_rows_and_retry_after_pressure() -> anyhow::Result<()> {
    for rows in [2, 3] {
        // Two rows per page. With the original pinned, only one more page
        // fits. A full reimport would need at least two even on retry.
        let store = limited_pool(rows, nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3))?;
        let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
        let tensor = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::for_ort_plugin()?));
        let mut projected = session(dynamic()?, tensor, &owner)?;
        assert!(projected.row_provider().is_none());
        let mut reference = session(dynamic()?, cpu()?, &KvOwner::dense(8.try_into()?))?;
        let empty = projected.empty("kv_tensor_0")?;
        let prefix = chunk(&mut projected, &empty, rows, 1.)?
            .state("next")?
            .clone();
        let before = prefix.export()?;
        let dense = reference.initial("kv_tensor_0", before.clone())?;
        let base = rows.div_ceil(2);
        // Cross the last available boundary, including after a private
        // candidate has filled the parent's spare row.
        let error = chunk(&mut projected, &prefix, (base + 1) * 2 + 1 - rows, 20.)
            .err()
            .expect("private tail ran out of pages");
        assert!(format!("{error:#}").contains("page"), "{error:#}");
        assert_eq!(store.live_page_counts()?, (base, 0));
        let next = chunk(&mut projected, &prefix, 2, 10.)?;
        let expected = chunk(&mut reference, &dense, 2, 10.)?;
        assert_eq!(store.live_page_counts()?, (base + 1, base));
        assert_eq!(
            next.tensor("y")?.to_vec_f32(),
            expected.tensor("y")?.to_vec_f32()
        );
        for (a, b) in next
            .state("next")?
            .export()?
            .iter()
            .zip(expected.state("next")?.export()?)
        {
            assert_eq!(a.as_bytes(), b.as_bytes());
        }
        for (a, b) in prefix.export()?.iter().zip(before) {
            assert_eq!(a.as_bytes(), b.as_bytes());
        }
        // The live successor exhausted the pool and filled any spare row.
        // Retire it and retry the exact same input.
        assert!(chunk(&mut projected, &prefix, 1, 30.).is_err());
        drop(next);
        let retry = chunk(&mut projected, &prefix, 1, 30.)?;
        assert_eq!(store.live_page_counts()?, ((rows + 1).div_ceil(2), base));
        drop((prefix, retry));
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn exhausted_chunk_discards_the_private_tail_before_retry() -> anyhow::Result<()> {
    let store = limited_pool(2, nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3))?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(store.clone()));
    let mut prefill = session(dynamic()?, cpu()?, &owner)?;
    let mut decode = session(dynamic()?, cpu()?, &owner)?;
    let empty = prefill.empty("kv_tensor_0")?;
    let prefix = chunk(&mut prefill, &empty, 2, 1.)?.state("next")?.clone();
    drop(prefill);
    // One full shared page. A three-token write runs out of space after
    // staging two tokens. Releasing it must leave room for an exact retry.
    assert_eq!(store.live_page_counts()?, (1, 0));
    let error = chunk(&mut decode, &prefix, 3, 20.)
        .err()
        .expect("pool pressure");
    assert!(format!("{error:#}").contains("page"), "{error:#}");
    assert_eq!(store.live_page_counts()?, (1, 0));
    let next = chunk(&mut decode, &prefix, 2, 10.)?;
    assert_eq!(prefix.history()?.length, 2);
    assert_eq!(next.state("next")?.history()?.length, 4);
    assert_eq!(counts.calls(), (1, 0, 3));
    assert!(!decode.has_tensor_projection());
    assert_eq!(store.live_page_counts()?, (2, 1));
    drop((next, prefix));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn row_selection_checks_each_query_and_write_length_separately() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let history = g.kv_state_input("kv_tensor_0")?;
    let steps = g.symbol("writes")?;
    let queries = g.symbol("queries")?;
    let shape = |t| vec![1.into(), 1.into(), t, 2.into()];
    let k = g.input("k", DataType::Float32, shape(steps))?;
    let v = g.input("v", DataType::Float32, shape(steps))?;
    let q = g.input("q", DataType::Float32, shape(queries))?;
    let next = history.append(&mut g.ops(), &k, &v)?;
    let context = next.attention(&mut g.ops(), &q, None)?;
    g.kv_state_output("next", &next)?;
    g.output("context", &context)?;
    let graph = g.finish()?;
    for chunks in [true, false] {
        let counts = if chunks {
            StoreCounts::chunks()
        } else {
            Arc::new(StoreCounts::default())
        };
        let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(8)?));
        let mut s = session(graph.clone(), cpu()?, &owner)?;
        assert!(s.row_provider().is_some());
        let mut past = s.empty("kv_tensor_0")?;
        for (writes, queries) in [(1, 2), (2, 1), (1, 1)] {
            let q = Tensor::zeros(DataType::Float32, vec![1, 1, queries, 2])?;
            let k = Tensor::zeros(DataType::Float32, vec![1, 1, writes, 2])?;
            let start = past.history()?.length;
            let end = start + writes;
            let values = (start + 1..=end)
                .flat_map(|i| [i as f32, -(i as f32)])
                .collect::<Vec<_>>();
            let v = Tensor::from_f32(&[1, 1, writes, 2], &values)?;
            let (imports, exports, appends) = counts.calls();
            let result = s.invoke(
                &[("k", &k), ("v", &v), ("q", &q)],
                &[("kv_tensor_0", &past)],
            )?;
            let context = result.tensor("context")?;
            assert_eq!(context.shape, [1, 1, queries, 2]);
            let mean = (end + 1) as f32 / 2.;
            for (actual, expected) in context
                .to_vec_f32()
                .into_iter()
                .zip([mean, -mean].repeat(queries))
            {
                assert!((actual - expected).abs() < 2e-5);
            }
            assert_eq!(result.state("next")?.history()?.length, end);
            if chunks || (writes == 1 && queries == 1) {
                assert_eq!(counts.calls(), (imports, exports, appends + 1));
            } else {
                // Check both directions before handing the store a writer.
                assert_eq!(counts.calls(), (imports + 1, exports + 1, appends));
            }
            assert_eq!(s.has_tensor_projection(), !chunks);
            past = result.state("next")?.clone();
        }
    }
    Ok(())
}

fn one_page() -> anyhow::Result<PagedKvStore> {
    limited_pool(1, nxrt_kv::LayerTensorConfig::new(1, 2))
}

fn limited_pool(pages: usize, layer: nxrt_kv::LayerTensorConfig) -> anyhow::Result<PagedKvStore> {
    bounded_pages(2, pages, layer)
}

fn one_row_pool() -> anyhow::Result<PagedKvStore> {
    bounded_pages(1, 1, nxrt_kv::LayerTensorConfig::new(1, 2))
}

fn bounded_pages(
    rows: usize,
    pages: usize,
    layer: nxrt_kv::LayerTensorConfig,
) -> anyhow::Result<PagedKvStore> {
    use nxrt_kv::{KvQuantConfig, PageTable};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};
    let layers = vec![layer];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let bytes = PageTable::planned_pool_bytes(rows, pages, &layers, Some(&quant));
    let governor = LedgerGovernor::new(LeaseLedger::new(0, bytes, 0));
    let cache = PagedKvCache::new_leased(
        rows,
        quant,
        layers,
        pages,
        &governor,
        Tier::Host,
        HolderId::new(1),
    )?;
    PagedKvStore::new(cache)
}

#[test]
fn projected_tail_rechecks_occupied_rows_before_export() -> anyhow::Result<()> {
    let store = one_page()?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let tensor = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::for_ort_plugin()?));
    let mut projected = session(native::reload()?.0, tensor, &owner)?;
    let mut direct = session(native::reload()?.0, cpu()?, &owner)?;
    let empty = direct.empty("kv_tensor_0")?;
    let first = step(&mut direct, &empty, 2.)?;
    let parent = first.state("next")?;
    let child = step(&mut projected, parent, 9.)?;
    assert!(projected.has_tensor_projection());
    assert_eq!(store.live_page_counts()?, (1, 1));
    // A staging allocator too small for even one field would fail export.
    // The pool should refuse first because the longer child pins row two.
    let (tiny, _, _memory) = staging_allocator(1)?;
    let (normal, _, _normal_memory) = staging_allocator(1024)?;
    projected.set_state_allocator(tiny);
    let err = step(&mut projected, parent, 1.)
        .err()
        .expect("occupied row");
    assert!(format!("{err:#}").contains("release a page"), "{err:#}");
    assert_eq!(
        child.state("next")?.export()?[1].to_vec_f32(),
        [2., 4., 9., 18.]
    );
    assert_eq!(parent.export()?[1].to_vec_f32(), [2., 4.]);
    drop(child);
    projected.set_state_allocator(normal);
    let retry = step(&mut projected, parent, 1.)?;
    assert_eq!(
        retry.state("next")?.export()?[1].to_vec_f32(),
        [2., 4., 1., 2.]
    );
    drop((first, retry));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn impossible_projection_never_exports_the_history() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(one_row_pool()?));
    let providers = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::for_ort_plugin()?));
    let mut s = session(native::reload()?.0, providers, &owner)?;
    let empty = s.empty("kv_tensor_0")?;
    let first = step(&mut s, &empty, 2.)?;
    assert!(s.has_tensor_projection());
    let before = counts.calls();
    let error = step(&mut s, first.state("next")?, 1.)
        .err()
        .expect("no private page");
    assert!(format!("{error:#}").contains("release a page"), "{error:#}");
    assert_eq!(counts.calls(), before);
    drop(first);
    step(&mut s, &empty, 3.)?;
    Ok(())
}

#[test]
fn pressure_never_substitutes_tensor_execution_for_a_failed_claim() -> anyhow::Result<()> {
    let store = one_page()?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let mut s = session(native::reload()?.0, cpu()?, &owner)?;
    let empty = s.empty("kv_tensor_0")?;
    let first = step(&mut s, &empty, 2.)?;
    let prefix = first.state("next")?;
    // The first child fits without another page. A conflicting sibling
    // must fail instead of overwriting it or switching execution paths.
    let one = std::num::NonZeroUsize::MIN;
    let mut writes = nxrt_session::state::KvAppendBatch::default();
    assert_eq!(writes.estimate(prefix, one)?.private_bytes, 0);
    let extra = writes.estimate(prefix, 2.try_into()?)?;
    assert_eq!((extra.private_bytes, extra.cow_bytes), (64, 32));
    let child = step(&mut s, prefix, 9.)?;
    assert!(step(&mut s, prefix, 1.).is_err());
    assert_eq!(
        child.state("next")?.export()?[1].to_vec_f32(),
        [2., 4., 9., 18.]
    );
    drop(child);
    assert!(!s.has_tensor_projection());
    assert_eq!(prefix.export()?[1].to_vec_f32(), [2., 4.]);
    assert_eq!(store.live_page_counts()?, (1, 0));
    // Retiring the longer branch makes the tail reusable on retry.
    let retry = step(&mut s, prefix, 1.)?;
    assert_eq!(
        retry.state("next")?.export()?[1].to_vec_f32(),
        [2., 4., 1., 2.]
    );
    drop((retry, first));
    let pair = [
        Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?,
        Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?,
    ];
    assert!(s.initial("kv_tensor_0", pair).is_err());
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

fn dynamic_batch_append() -> anyhow::Result<InvocationSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let b = g.symbol("batch")?;
    let cache = g.kv_state_input("kv_tensor_0")?;
    let k = g.input(
        "k",
        DataType::Float32,
        vec![b, 1.into(), 1.into(), 2.into()],
    )?;
    let v = g.input(
        "v",
        DataType::Float32,
        vec![b, 1.into(), 1.into(), 3.into()],
    )?;
    let next = cache.append(&mut g.ops(), &k, &v)?;
    g.kv_state_output("next", &next)?;
    session(g.finish()?, cpu()?, &KvOwner::dense(8.try_into()?))
}

#[test]
fn kv_stream_respects_batch_order_and_slot_boundaries() -> anyhow::Result<()> {
    let input = dynamic_batch_append()?.shared_state_input("kv_tensor_0")?;
    let allocator = nxrt_session::HostTensorAllocator::standalone();
    let h = nxrt_ir::state::KvHistory {
        batch: 2,
        heads: 1,
        length: 2,
        key_width: 2,
        value_width: 3,
    };
    let data = (0..20)
        .flat_map(|n| (n as f32).to_le_bytes())
        .chain([9])
        .collect::<Vec<_>>();
    let mut reader = data.as_slice();
    let mut writer = Vec::new();
    let empty = input.read_kv_rows(
        nxrt_ir::state::KvHistory { length: 0, ..h },
        &allocator,
        &mut reader,
    )?;
    empty.write_kv_rows(&allocator, &mut writer)?;
    assert!(writer.is_empty());
    assert_eq!(reader, data);
    let state = input.read_kv_rows(h, &allocator, &mut reader)?;
    assert_eq!(reader, [9]);
    let [k, v] = state.export()?;
    assert_eq!(k.to_vec_f32(), [0., 1., 10., 11., 5., 6., 15., 16.]);
    assert_eq!(
        v.to_vec_f32(),
        [2., 3., 4., 12., 13., 14., 7., 8., 9., 17., 18., 19.]
    );
    state.write_kv_rows(&allocator, &mut writer)?;
    assert_eq!(writer, data[..80]);
    Ok(())
}

#[test]
fn unknown_batch_requires_initial_facts_and_real_operand_shapes() -> anyhow::Result<()> {
    let mut s = dynamic_batch_append()?;
    let init = nxrt_ir::state::KvHistory {
        batch: 2,
        heads: 1,
        length: 0,
        key_width: 2,
        value_width: 3,
    };
    let shared = s.shared_state_input("kv_tensor_0")?;
    assert_eq!(
        shared.kv_requirements()?.empty_history(),
        Err(KvEmptyError::NeedsDimensions)
    );
    assert!(s.empty("kv_tensor_0").is_err());
    assert_eq!(shared.empty_with(init)?.history()?, init);
    assert!(
        shared
            .empty_with(nxrt_ir::state::KvHistory { length: 1, ..init })
            .is_err()
    );
    assert!(
        s.empty_with(
            "kv_tensor_0",
            nxrt_ir::state::KvHistory { heads: 2, ..init }
        )
        .is_err()
    );
    let x = s.empty_with("kv_tensor_0", init)?;
    let k = Tensor::zeros(DataType::Float32, vec![2, 1, 1, 2])?;
    let v = Tensor::zeros(DataType::Float32, vec![2, 1, 1, 3])?;
    let wrong = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 3])?;
    assert!(
        s.invoke(&[("k", &k), ("v", &wrong)], &[("kv_tensor_0", &x)])
            .is_err()
    );
    let out = s.invoke(&[("k", &k), ("v", &v)], &[("kv_tensor_0", &x)])?;
    assert_eq!(
        out.state("next")?.history()?,
        nxrt_ir::state::KvHistory { length: 1, ..init }
    );
    Ok(())
}

#[path = "invoke/slots.rs"]
mod slots;

#[path = "invoke/window.rs"]
mod window;

#[path = "invoke/counts.rs"]
mod counts;
use counts::StoreCounts;

#[path = "../../../nxrt-ep-cpu/tests/support/allocation_observer.rs"]
pub(super) mod allocation_observer;

#[path = "invoke/projected.rs"]
mod projected;

#[path = "invoke/multiple.rs"]
mod multiple;

#[path = "invoke/read.rs"]
mod read;

#[path = "invoke/scores.rs"]
mod scores;

#[path = "invoke/borrow.rs"]
mod borrow;

#[path = "invoke/paired.rs"]
mod paired;

#[path = "invoke/stack.rs"]
mod stack;

#[path = "invoke/rotary.rs"]
mod rotary;

#[path = "invoke/trajectory.rs"]
mod trajectory;

#[path = "invoke/provenance.rs"]
mod provenance;
