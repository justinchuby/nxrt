// ===================================================================
// F5 Stage 1 — steady-state decode-plan memo guard tests.
// ===================================================================

/// A decode-like symbolic graph: input `x` of shape `[batch, seq]` (both
/// symbolic) feeds an `Add(x, x)` whose output is length-*variant*, while an
/// inline initializer `w` of static shape `[4]` feeds a `Mul(y, w)` whose
/// output is length-*invariant*. This exercises both memo partitions.
#[cfg(test)]
struct DecodeMemoIds {
    batch: SymbolId,
    seq: SymbolId,
    x2: ValueId,
    ymul: ValueId,
}

#[cfg(test)]
fn decode_memo_test_graph() -> (Graph, DecodeMemoIds) {
    use nxrt_ir::TensorData;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let batch = graph.intern_symbol("batch");
    let seq = graph.intern_symbol("seq");

    // Length-variant spine: x[batch, seq] -> Add(x, x) -> x2[batch, seq].
    let x = graph.create_named_value("x", DataType::Float32, vec![batch.into(), seq.into()]);
    graph.add_input(x);
    let x2 = graph.create_named_value("x2", DataType::Float32, vec![batch.into(), seq.into()]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(x)],
        vec![x2],
    ));
    graph.add_output(x2);

    // Length-invariant tail: y[4] (required input) * w[4] (initializer).
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(y);
    let w = graph.create_named_value("w", DataType::Float32, static_shape([4]));
    graph.set_initializer(
        w,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![4],
                [1.0f32, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let ymul = graph.create_named_value("ymul", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(y), Some(w)],
        vec![ymul],
    ));
    graph.add_output(ymul);
    (
        graph,
        DecodeMemoIds {
            batch,
            seq,
            x2,
            ymul,
        },
    )
}

#[cfg(test)]
fn decode_memo_run(exec: &mut Executor, batch: usize, seq: usize) -> Vec<Vec<f32>> {
    let x = Tensor::from_f32(
        &[batch, seq],
        &(0..batch * seq).map(|i| i as f32 + 1.0).collect::<Vec<_>>(),
    )
    .unwrap();
    let y = Tensor::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    exec.run(&[("x", &x), ("y", &y)])
        .unwrap()
        .into_iter()
        .map(|t| t.to_vec_f32())
        .collect()
}

/// F5 Stage 2 test graph. The persistent-KV spine (`kv[L] -> Relu -> kvout[L]`)
/// keeps the memo eligible, and an invariant tail (`y[4] * w[4] -> Sqrt`)
/// feeds a `Reshape(root, [2,2]) -> yview` — a pure invariant zero-copy view.
/// Stage 2 must reinstate `yview` and elide the Reshape's dispatch on replay.
/// Returns the graph and the `root` value id (the view's source buffer).
#[cfg(test)]
fn stage2_view_graph() -> (Graph, ValueId) {
    use nxrt_ir::{TensorData, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let l = graph.intern_symbol("L");
    let kv = graph.create_named_value("kv", DataType::Float32, vec![l.into()]);
    graph.add_input(kv);
    let kvout = graph.create_named_value("kvout", DataType::Float32, vec![l.into()]);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(kv)], vec![kvout]));
    graph.add_output(kvout);

    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(y);
    let w = graph.create_named_value("w", DataType::Float32, static_shape([4]));
    graph.set_initializer(
        w,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![4],
                [1.0f32, 2.0, 3.0, 4.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let ymul = graph.create_named_value("ymul", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(y), Some(w)],
        vec![ymul],
    ));
    let root = graph.create_named_value("root", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Sqrt", vec![Some(ymul)], vec![root]));

    // Reshape root[4] -> yview[2,2] is a zero-copy view over the Sqrt output.
    let yshape = graph.create_named_value("yshape", DataType::Int64, static_shape([2]));
    graph.set_initializer(
        yshape,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [2i64, 2].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let yview = graph.create_named_value("yview", DataType::Float32, static_shape([2, 2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(root), Some(yshape)],
        vec![yview],
    ));
    graph.add_output(yview);
    (graph, root)
}

/// Run one persistent-KV decode step against [`stage2_view_graph`]: grow the KV
/// length to `len`, feed a fresh `y` (so `root` — and thus the elided `yview` —
/// varies each step, proving the reinstated view reads the freshly computed
/// source bytes), and return the materialized `yview` output.
#[cfg(test)]
fn stage2_run(
    exec: &mut Executor,
    kv_binding: &mut DeviceIoBinding,
    len: usize,
    y_bias: f32,
) -> Vec<f32> {
    kv_binding.set_logical_shape(vec![len]).unwrap();
    let bytes: Vec<u8> = (0..len).flat_map(|i| (i as f32).to_le_bytes()).collect();
    kv_binding.write_bytes(0, &bytes).unwrap();
    let y = Tensor::from_f32(
        &[4],
        &[y_bias + 1.0, y_bias + 2.0, y_bias + 3.0, y_bias + 4.0],
    )
    .unwrap();
    let outs = exec
        .run_with_device_bindings(&[("y", &y)], std::slice::from_mut(kv_binding))
        .unwrap();
    // Graph outputs are [kvout (bound → None), yview (returned)].
    outs.into_iter()
        .flatten()
        .next()
        .expect("yview output")
        .to_vec_f32()
}

#[cfg(test)]
fn stage2_kv_binding(exec: &Executor) -> DeviceIoBinding {
    exec.allocate_device_binding(
        "kv".into(),
        Some("kvout".into()),
        DataType::Float32,
        vec![256],
        vec![1],
    )
    .unwrap()
}

/// Build a parent graph with a single `Scan` over a **multi-node** body so the
/// single-trip inline dual-path and the generic loop are exercised on identical
/// non-trivial work. `steps` is the scan-axis length (`1` = a decode step; `>1`
/// = a prefill-shaped run). The body threads carried state through two scan
/// inputs across three ops and emits one carried-state output plus one
/// per-iteration scan output:
///
///   `state_x  = Add(state, x)`
///   `state_out = Mul(state_x, y)`   (next carried state)
///   `scan_out  = Sub(state_out, x)` (stacked on the scan axis)
fn scan_inline_test_graph(steps: usize) -> Graph {
    const W: usize = 3;

    let mut body = Graph::new();
    body.set_opset_import(String::new(), 17);
    let state = body.create_named_value("state", DataType::Float32, static_shape([W]));
    let x = body.create_named_value("x", DataType::Float32, static_shape([W]));
    let y = body.create_named_value("y", DataType::Float32, static_shape([W]));
    body.add_input(state);
    body.add_input(x);
    body.add_input(y);
    let state_x = body.create_named_value("state_x", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(state), Some(x)],
        vec![state_x],
    ));
    let state_out = body.create_named_value("state_out", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(state_x), Some(y)],
        vec![state_out],
    ));
    let scan_out = body.create_named_value("scan_out", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Sub",
        vec![Some(state_out), Some(x)],
        vec![scan_out],
    ));
    body.add_output(state_out);
    body.add_output(scan_out);

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let initial = init_inline(&mut graph, "initial", &[W], vec![0.0; W]);
    let x_in = graph.create_named_value("X", DataType::Float32, static_shape([steps, W]));
    let y_in = graph.create_named_value("Y", DataType::Float32, static_shape([steps, W]));
    graph.add_input(x_in);
    graph.add_input(y_in);
    let final_state = graph.create_named_value("final_state", DataType::Float32, static_shape([W]));
    let scan_output =
        graph.create_named_value("scan_output", DataType::Float32, static_shape([steps, W]));
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![Some(initial), Some(x_in), Some(y_in)],
        vec![final_state, scan_output],
    );
    scan.attributes
        .insert("num_scan_inputs".to_string(), Attribute::Int(2));
    let scan_id = graph.insert_node(scan);
    graph.set_subgraph(scan_id, "body", body);
    graph.add_output(final_state);
    graph.add_output(scan_output);
    graph
}

fn init_inline(graph: &mut Graph, name: &str, dims: &[usize], data: Vec<f32>) -> ValueId {
    use nxrt_ir::{TensorData, WeightRef};
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let value =
        graph.create_named_value(name, DataType::Float32, static_shape(dims.iter().copied()));
    graph.set_initializer(
        value,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, dims.to_vec(), bytes).into()),
    );
    value
}

fn run_scan_inline_graph(steps: usize, inline: bool) -> (Vec<Vec<u8>>, u64) {
    let mut exec = crate::session_build::build(
        scan_inline_test_graph(steps),
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    exec.scan_inline_single_trip_enabled = inline;

    let n = steps * 3;
    let x: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
    let y: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 + 2.0).collect();
    let x_t = Tensor::from_f32(&[steps, 3], &x).unwrap();
    let y_t = Tensor::from_f32(&[steps, 3], &y).unwrap();
    let outputs = exec.run(&[("X", &x_t), ("Y", &y_t)]).unwrap();
    let bytes = outputs.iter().map(|t| t.as_bytes().to_vec()).collect();
    (bytes, exec.scan_inline_single_trip_count())
}

#[cfg(test)]
mod einsum_workspace_tests {
    use super::*;
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, HostWorkspacePool, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    struct Fixture {
        books: Arc<MemoryLedger>,
        manager: AllocationRegistry,
        pool: HostWorkspacePool,
        provider: Arc<dyn ExecutionProvider>,
    }
    impl Fixture {
        fn new(capacity: u64) -> Self {
            let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                capacity,
                0,
            )));
            let manager = AllocationRegistry::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let resources = nxrt_ep_cpu::CpuMemoryResources::new(
                nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
                    .unwrap(),
                Default::default(),
            )
            .unwrap()
            .with_cache_retention(nxrt_ep_cpu::CpuCacheRetention::new(false))
            .with_workspace_pool(pool.clone())
            .unwrap();
            let provider =
                Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
            Self {
                books,
                manager,
                pool,
                provider,
            }
        }
    }
    fn einsum(id: u32, input: ValueId, output: ValueId, equation: &str) -> Node {
        let mut node = Node::new(NodeId(id), "Einsum", vec![Some(input)], vec![output]);
        node.attributes.insert(
            "equation".into(),
            Attribute::String(equation.as_bytes().to_vec()),
        );
        node
    }
    #[test]
    fn sequential_reductions_use_one_prepared_peak_without_weight_retention() {
        let fixture = Fixture::new(24);
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([2, 3, 4]));
        let middle = graph.create_named_value("middle", DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(einsum(0, input, middle, "ijk->ij"));
        graph.insert_node(einsum(1, middle, output, "ij->i"));
        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            fixture.provider.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![2, 3, 4],
            &[1f32.to_le_bytes(); 24].concat(),
        )
        .unwrap();
        let mut identity = None;
        for _ in 0..8 {
            let requirement = executor
                .prepare_with_device_bindings(&[("input", &input)], &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            assert_eq!(
                requirement.step().capacity.minimum(),
                24,
                "max(24,8), never a sum or a fixed process budget"
            );
            let output = executor.run(&[("input", &input)]).unwrap();
            assert_eq!(output[0].try_as_slice_f32().unwrap(), &[12.; 2]);
            let allocations = fixture.manager.snapshot().unwrap().allocations;
            assert_eq!(allocations.len(), 1);
            let expected = identity.get_or_insert(allocations[0].identity);
            assert_eq!(*expected, allocations[0].identity);
            assert_eq!(fixture.books.used(Tier::Host), 24);
        }
        drop(executor);
        fixture.pool.trim_idle(24).unwrap();
        assert_eq!(fixture.books.used(Tier::Host), 0);
    }
    #[test]
    fn if_reductions_borrow_the_enclosing_workspace() {
        let fixture = Fixture::new(8);
        let mut branch = Graph::new();
        let input = branch.create_named_value("data", DataType::Float32, static_shape([3, 2]));
        branch.set_initializer(
            input,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![3, 2],
                    [1f32.to_le_bytes(); 6].concat(),
                )
                .into(),
            ),
        );
        let output = branch.create_named_value("result", DataType::Float32, static_shape([2]));
        branch.add_output(output);
        branch.insert_node(einsum(0, input, output, "ij->j"));
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
        graph.add_input(cond);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2]));
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
        graph.set_subgraph(NodeId(0), "then_branch", branch.clone());
        graph.set_subgraph(NodeId(0), "else_branch", branch);
        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            fixture.provider.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        for cond in [true, false, true] {
            let cond = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(cond)]).unwrap();
            assert_eq!(
                executor
                    .prepare_with_device_bindings(&[("cond", &cond)], &mut [])
                    .unwrap()
                    .require_complete()
                    .unwrap()
                    .step()
                    .capacity
                    .minimum(),
                8
            );
            assert_eq!(
                executor.run(&[("cond", &cond)]).unwrap()[0]
                    .try_as_slice_f32()
                    .unwrap(),
                &[3.; 2]
            );
            assert_eq!(
                fixture.manager.snapshot().unwrap().allocations.len(),
                1,
                "child must borrow the parent's funded peak"
            );
            assert_eq!(fixture.books.used(Tier::Host), 8);
        }
        drop(executor);
        fixture.pool.trim_idle(8).unwrap();
        assert_eq!(fixture.books.used(Tier::Host), 0);
    }
}

fn check_qlinear_prepared_graph_peak(plugin_fallback: bool) {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, HostWorkspacePool, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        80,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_cache_retention(nxrt_ep_cpu::CpuCacheRetention::new(false))
    .with_workspace_pool(pool.clone())
    .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let provider = if plugin_fallback {
        Arc::new(
            crate::PluginExecutionProvider::new(
                crate::plugin_interop::NativePluginSpec::host(
                    "unused-plugin-library".into(),
                    None,
                    "test-plugin",
                    "cpu",
                    Default::default(),
                    crate::plugin_interop::PluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                cpu.clone(),
            )
            .unwrap(),
        ) as Arc<dyn ExecutionProvider>
    } else {
        cpu.clone()
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let rows = graph.create_symbol(None);
    let row_shape = |width| vec![Dim::Symbolic(rows), Dim::Static(width)];
    let a = graph.create_named_value("a", DataType::Uint8, row_shape(3));
    graph.add_input(a);
    let scale = graph.create_named_value("scale", DataType::Float32, static_shape([]));
    graph.set_initializer(
        scale,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Float32, vec![], 1f32.to_le_bytes().to_vec())
                .into(),
        ),
    );
    let zero = graph.create_named_value("zero", DataType::Uint8, static_shape([]));
    graph.set_initializer(
        zero,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(DataType::Uint8, vec![], vec![0]).into(),
        ),
    );
    let b = graph.create_named_value("b", DataType::Uint8, static_shape([3, 2]));
    let c = graph.create_named_value("c", DataType::Uint8, row_shape(3));
    for (value, shape) in [(b, vec![3, 2]), (c, vec![2, 3])] {
        graph.set_initializer(
            value,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(DataType::Uint8, shape, vec![1; 6]).into(),
            ),
        );
    }
    let intermediate = graph.create_named_value("intermediate", DataType::Uint8, row_shape(2));
    let output = graph.create_named_value("output", DataType::Uint8, row_shape(3));
    graph.add_output(output);
    for (id, lhs, rhs, result) in [(0, a, b, intermediate), (1, intermediate, c, output)] {
        graph.insert_node(Node::new(
            NodeId(id),
            "QLinearMatMul",
            vec![
                Some(lhs),
                Some(scale),
                Some(zero),
                Some(rhs),
                Some(scale),
                Some(zero),
                Some(scale),
                Some(zero),
            ],
            vec![result],
        ));
    }
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // No plugin compiler is needed for an unclaimed graph. Exercise the actual
    // bridge for all metadata planning, workspace ownership and CPU dispatch.
    executor.ep = provider;
    let input = Tensor::from_raw(DataType::Uint8, vec![2, 3], &[1; 6]).unwrap();
    let mut identity = None;
    let mut admitted_peak = None;
    for _ in 0..8 {
        let report = executor
            .prepare_with_device_bindings(&[("a", &input)], &mut [])
            .unwrap();
        assert_eq!(report.known().step().capacity.minimum(), 0);
        assert!(
            matches!(report, WorkspacePreparationReport::Deferred { ref pending, .. } if pending.len() == 2 && pending.iter().all(|node| node.contains("QLinearMatMul") && node.contains("live tensor bindings")))
        );
        assert_deferred_collection(&executor);
        let outputs = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(outputs[0].as_bytes(), &[6; 6]);
        let allocations = manager.snapshot().unwrap().allocations;
        assert_eq!(allocations.len(), 1);
        let expected = identity.get_or_insert(allocations[0].identity);
        assert_eq!(*expected, allocations[0].identity);
        // Portable payload lanes need max(52,72), max(68,80) with AVX2 pairs, or max(54,75) with
        // MLAS byte zero points. Neither route may charge the sum.
        let peak = books.used(Tier::Host);
        assert!(matches!(peak, 72 | 75 | 80), "unexpected live peak: {peak}");
        assert_eq!(*admitted_peak.get_or_insert(peak), peak);
        assert_eq!(manager.process_used(Tier::Host), peak);
        assert_deferred_collection(&executor);
    }
    pool.trim_idle(80).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert!(
        executor
            .prepare_with_device_bindings(&[("a", &input)], &mut [])
            .unwrap()
            .require_complete()
            .is_err()
    );
    assert_eq!(books.used(Tier::Host), 0);
    executor.run(&[("a", &input)]).unwrap();
    assert_eq!(books.used(Tier::Host), admitted_peak.unwrap());
    let small = Tensor::from_raw(DataType::Uint8, vec![1, 3], &[1; 3]).unwrap();
    assert_eq!(
        executor.run(&[("a", &small)]).unwrap()[0].as_bytes(),
        &[6; 3]
    );
    let oversized = Tensor::from_raw(DataType::Uint8, vec![3, 3], &[1; 9]).unwrap();
    let error = executor.run(&[("a", &oversized)]).unwrap_err().to_string();
    assert!(!error.is_empty(), "capacity failure must carry a reason");
    assert_deferred_collection(&executor);
    assert_eq!(
        executor.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[6; 6]
    );
    let wrong_dtype = Tensor::from_raw(DataType::Int8, vec![2, 3], &[1; 6]).unwrap();
    assert!(
        executor
            .prepare_with_device_bindings(&[("a", &wrong_dtype)], &mut [])
            .is_err(),
        "deferred preparation must still validate input dtype"
    );
    drop(executor);
    pool.trim_idle(80).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

fn nested_gemm_workspace_graph() -> Graph {
    let mut branch = Graph::new();
    let a = branch.create_named_value("a", DataType::Float32, static_shape([3, 2]));
    let b = branch.create_named_value("b", DataType::Float32, static_shape([3, 2]));
    for input in [a, b] {
        branch.set_initializer(
            input,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    vec![3, 2],
                    [1f32; 6].into_iter().flat_map(f32::to_le_bytes).collect(),
                )
                .into(),
            ),
        );
    }
    let output = branch.create_named_value("child_output", DataType::Float32, static_shape([2, 2]));
    branch.add_output(output);
    let mut gemm = Node::new(NodeId(0), "Gemm", vec![Some(a), Some(b)], vec![output]);
    gemm.attributes
        .insert("transA".into(), nxrt_ir::Attribute::Int(1));
    branch.insert_node(gemm);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    graph.add_input(cond);
    let output = graph.create_named_value("out", DataType::Float32, static_shape([2, 2]));
    graph.add_output(output);
    graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
    graph.set_subgraph(NodeId(0), "then_branch", branch.clone());
    graph.set_subgraph(NodeId(0), "else_branch", branch);
    graph
}

// Query complete live geometry without admitting workspace or building derived
// weights. Numeric fixture tensors own real, aligned Host input/output storage.
fn cpu_fixture_workspace(
    provider: &CpuExecutionProvider,
    graph: &Graph,
    node_id: NodeId,
    inputs: &[&Tensor],
    output_shape: &[usize],
) -> WorkspaceRequirement {
    let node = graph.node(node_id);
    assert_eq!(node.inputs().len(), inputs.len());
    let shapes = inputs
        .iter()
        .map(|tensor| tensor.shape.clone())
        .collect::<Vec<_>>();
    let strides = shapes
        .iter()
        .map(|shape| compute_contiguous_strides(shape).unwrap())
        .collect::<Vec<_>>();
    let views = inputs
        .iter()
        .zip(&strides)
        .map(|(tensor, strides)| {
            TensorView::new(
                DevicePtr(tensor.device_ptr()),
                tensor.dtype,
                &tensor.shape,
                strides,
                nxrt_ir::DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let metadata = views
        .iter()
        .map(|view| TensorMetadata::new(view.dtype, view.shape, true))
        .collect::<Vec<_>>();
    let dtype = graph.value(node.outputs()[0].unwrap()).dtype();
    let mut storage =
        vec![0u128; (output_shape.iter().product::<usize>() * dtype.byte_size()).div_ceil(16)];
    let output_strides = compute_contiguous_strides(output_shape).unwrap();
    let output = TensorMut::new(
        DevicePtrMut(storage.as_mut_ptr().cast()),
        dtype,
        output_shape,
        &output_strides,
        nxrt_ir::DeviceId::cpu(),
    );
    let output_metadata = [OutputMetadata::from_view(&output)];
    let mut kernel = provider
        .get_kernel(node, &shapes, effective_opset(graph, node))
        .unwrap();
    kernel.set_constant_inputs(
        &node
            .inputs()
            .iter()
            .map(|input| input.is_some_and(|id| graph.initializers().contains_key(&id)))
            .collect::<Vec<_>>(),
    );
    kernel
        .workspace_requirement_for_execution(&views, &[output], &metadata, &output_metadata, None)
        .unwrap()
        .require_ready()
        .expect("these fixture kernels must resolve their live workspace without admission")
}

fn check_sequential_nbits_funded_peak() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, HostWorkspacePool, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let a = graph.create_named_value("a", DataType::Float16, static_shape([2, 16]));
    let b = graph.create_named_value("b", DataType::Uint8, static_shape([8, 1, 8]));
    let c = graph.create_named_value("c", DataType::Uint8, static_shape([2, 1, 8]));
    let s = graph.create_named_value("s", DataType::Float32, static_shape([8, 1]));
    let t = graph.create_named_value("t", DataType::Float32, static_shape([2, 1]));
    for value in [a, b, c, s, t] {
        graph.add_input(value);
    }
    let middle = graph.create_named_value("middle", DataType::Float16, static_shape([2, 8]));
    let y = graph.create_named_value("y", DataType::Float16, static_shape([2, 2]));
    graph.add_output(y);
    for (id, lhs, rhs, scales, out, k, n) in
        [(0, a, b, s, middle, 16, 8), (1, middle, c, t, y, 8, 2)]
    {
        let mut node = Node::new(
            NodeId(id),
            "MatMulNBits",
            vec![Some(lhs), Some(rhs), Some(scales)],
            vec![out],
        );
        node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        for (name, value) in [("K", k), ("N", n), ("bits", 4), ("block_size", 16)] {
            node.attributes
                .insert(name.into(), nxrt_ir::Attribute::Int(value));
        }
        graph.insert_node(node);
    }
    let a = Tensor::from_raw(
        DataType::Float16,
        vec![2, 16],
        &[half::f16::from_f32(0.5).to_bits().to_le_bytes(); 32].concat(),
    )
    .unwrap();
    let b = Tensor::from_raw(DataType::Uint8, vec![8, 1, 8], &[0x99; 64]).unwrap();
    let c = Tensor::from_raw(DataType::Uint8, vec![2, 1, 8], &[0x99; 16]).unwrap();
    let s = Tensor::from_raw(
        DataType::Float32,
        vec![8, 1],
        &[1f32.to_le_bytes(); 8].concat(),
    )
    .unwrap();
    let t = Tensor::from_raw(
        DataType::Float32,
        vec![2, 1],
        &[1f32.to_le_bytes(); 2].concat(),
    )
    .unwrap();
    let inputs = [("a", &a), ("b", &b), ("c", &c), ("s", &s), ("t", &t)];
    let sizing = CpuExecutionProvider::new().unwrap();
    let intermediate = Tensor::from_raw(DataType::Float16, vec![2, 8], &[0; 32]).unwrap();
    let mut peak = WorkspaceRequirement::NONE;
    for requirement in [
        cpu_fixture_workspace(&sizing, &graph, NodeId(0), &[&a, &b, &s], &[2, 8]),
        cpu_fixture_workspace(
            &sizing,
            &graph,
            NodeId(1),
            &[&intermediate, &c, &t],
            &[2, 2],
        ),
    ] {
        super::bindings::merge_workspace_peak(&mut peak, requirement);
    }
    assert!(peak.capacity.minimum() > 0);
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        peak.capacity.minimum(),
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        provider.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut identity = None;
    for _ in 0..8 {
        let report = executor
            .prepare_with_device_bindings(&inputs, &mut [])
            .unwrap();
        assert!(matches!(
            report,
            crate::WorkspacePreparationReport::Deferred { .. }
        ));
        assert_eq!(report.known().step().capacity.minimum(), 0);
        let output = executor.run(&inputs).unwrap();
        assert_eq!(
            output[0].as_bytes(),
            &[half::f16::from_f32(64.).to_bits().to_le_bytes(); 4].concat()
        );
        let allocations = manager.snapshot().unwrap().allocations;
        assert_eq!(allocations.len(), 1);
        assert_eq!(
            *identity.get_or_insert(allocations[0].identity),
            allocations[0].identity
        );
        assert_eq!(books.used(Tier::Host), peak.capacity.minimum());
        assert_eq!(manager.process_used(Tier::Host), peak.capacity.minimum());
    }
    // A second simultaneous owner must not fit the exact serial-peak budget.
    let held = provider
        .allocate_workspace(
            nxrt_ep_api::CapacityRange::exact(peak.capacity.minimum()),
            peak.alignment,
            peak.role(),
        )
        .unwrap();
    assert!(
        provider
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact(peak.capacity.minimum()),
                peak.alignment,
                peak.role()
            )
            .is_err()
    );
    assert_eq!(books.used(Tier::Host), peak.capacity.minimum());
    provider.deallocate_workspace(held).unwrap();
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    let report = executor
        .prepare_with_device_bindings(&inputs, &mut [])
        .unwrap();
    assert!(matches!(
        report,
        crate::WorkspacePreparationReport::Deferred { .. }
    ));
    assert_eq!(
        books.used(Tier::Host),
        0,
        "metadata is not a live layout loan"
    );
    executor.run(&inputs).unwrap();
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

fn minimal_workspace_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([1]));
    graph.add_input(a);
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    graph.add_output(out);
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(a)], vec![out]));
    graph
}

fn workspace_executor(graph: Graph) -> Executor {
    crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap()
}

enum ReplayProbe {
    Views,
    Branch,
    FailedFence { whole: bool, launch_failed: bool },
    Validation { whole: bool },
    FailedLaunch { whole: bool },
    PanicAfterLaunch { whole: bool },
}

fn replay_fixture(probe: ReplayProbe) {
    use crate::tensor::DeviceBindingSpec;
    use nxrt_ep_api::{
        CaptureSupport, Cost, DeviceBuffer, DeviceGraphResource, EpConfig, ExecutionProvider,
        ExecutionProviderCapabilities, Fence, Kernel, KernelMatch, Result as EpResult, TensorMut,
        TensorView, ViewOutput,
    };
    use nxrt_ir::{DeviceId, Shape, TensorLayout};
    use std::sync::Mutex;

    type RecordedOp = Box<dyn Fn() + Send + Sync>;

    struct SealedGraph {
        segments: Mutex<Option<Vec<Vec<RecordedOp>>>>,
        fail_after_launch: Mutex<bool>,
        panic_after_launch: AtomicBool,
        extra_segment: bool,
    }

    impl nxrt_ep_api::DeviceGraphExecutable for SealedGraph {
        fn is_live(&self) -> bool {
            self.segments.lock().unwrap().is_some()
        }

        fn segment_count(&self) -> usize {
            self.segments
                .lock()
                .unwrap()
                .as_ref()
                .map_or(0, |segments| {
                    segments.len() + usize::from(self.extra_segment)
                })
        }

        fn replay_segment(&self, index: usize) -> EpResult<()> {
            let segments = self.segments.lock().unwrap();
            let segment = segments
                .as_ref()
                .and_then(|segments| segments.get(index))
                .expect("only live sealed segments can replay");
            for op in segment {
                op();
            }
            drop(segments);
            if self.panic_after_launch.swap(false, Ordering::Relaxed) {
                panic!("injected replay unwind after launch");
            }
            if std::mem::take(&mut *self.fail_after_launch.lock().unwrap()) {
                return Err(EpError::KernelFailed("injected post-launch failure".into()));
            }
            Ok(())
        }
    }

    struct SegmentedViewMockEp {
        cpu: Arc<dyn ExecutionProvider>,
        capturing: Mutex<bool>,
        installation: Mutex<(u64, Option<DeviceGraphToken>)>,
        segments: Mutex<Vec<Vec<RecordedOp>>>,
        sealed: Mutex<Option<Arc<SealedGraph>>>,
        fail_seal: Mutex<bool>,
        fail_reset: Mutex<bool>,
        report_extra_segment: Mutex<bool>,
        validation: Mutex<Option<u32>>,
        syncs: Mutex<usize>,
        additions: Arc<AtomicUsize>,
        fail_sync: Mutex<bool>,
        replay_calls: Mutex<usize>,
        fail_install: Mutex<bool>,
        fail_abort: Mutex<bool>,
    }

    impl SegmentedViewMockEp {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                cpu: auto_detect_cpu_ep().unwrap(),
                capturing: Mutex::new(false),
                installation: Mutex::new((1, None)),
                segments: Mutex::new(Vec::new()),
                sealed: Mutex::new(None),
                fail_seal: Mutex::new(false),
                fail_reset: Mutex::new(false),
                report_extra_segment: Mutex::new(false),
                validation: Mutex::new(None),
                syncs: Mutex::new(0),
                additions: Arc::new(AtomicUsize::new(0)),
                fail_sync: Mutex::new(false),
                replay_calls: Mutex::new(0),
                fail_install: Mutex::new(false),
                fail_abort: Mutex::new(false),
            })
        }
    }

    struct AddOneKernel {
        ep: Arc<SegmentedViewMockEp>,
    }

    impl Kernel for AddOneKernel {
        fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> EpResult<()> {
            let len: usize = inputs[0].shape.iter().product();
            let in_ptr = inputs[0].data.as_ptr::<f32>() as usize;
            let out_ptr = outputs[0].data.as_ptr::<f32>() as usize;
            let additions = Arc::clone(&self.ep.additions);
            let run = move || unsafe {
                additions.fetch_add(1, Ordering::Relaxed);
                let src = std::slice::from_raw_parts(in_ptr as *const f32, len);
                let dst = std::slice::from_raw_parts_mut(out_ptr as *mut f32, len);
                for i in 0..len {
                    dst[i] = src[i] + 1.0;
                }
            };
            if *self.ep.capturing.lock().unwrap() {
                self.ep
                    .segments
                    .lock()
                    .unwrap()
                    .last_mut()
                    .unwrap()
                    .push(Box::new(run));
            } else {
                run();
            }
            Ok(())
        }

        fn capture_support(&self) -> CaptureSupport {
            CaptureSupport::Supported
        }
    }

    struct ZeroCopyUnsqueezeKernel;

    impl Kernel for ZeroCopyUnsqueezeKernel {
        fn view_outputs(
            &self,
            inputs: &[TensorView<'_>],
            _output_shapes: &[Vec<usize>],
            _num_outputs: usize,
        ) -> Option<Vec<ViewOutput>> {
            let mut shape = Vec::with_capacity(inputs[0].shape.len() + 1);
            shape.push(1);
            shape.extend_from_slice(inputs[0].shape);
            let strides = vec![inputs[0].shape[0] as i64, 1];
            Some(vec![ViewOutput {
                input_index: 0,
                shape,
                strides,
                byte_offset: 0,
            }])
        }

        fn execute(&self, _inputs: &[TensorView], _outputs: &mut [TensorMut]) -> EpResult<()> {
            panic!("ZeroCopyUnsqueezeKernel must execute via view_outputs, not copy")
        }

        fn capture_support(&self) -> CaptureSupport {
            CaptureSupport::Supported
        }
    }

    struct EagerSeamDoubleKernel;

    impl Kernel for EagerSeamDoubleKernel {
        fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> EpResult<()> {
            let len: usize = inputs[0].shape.iter().product();
            unsafe {
                let src = std::slice::from_raw_parts(inputs[0].data.as_ptr::<f32>(), len);
                let dst = std::slice::from_raw_parts_mut(outputs[0].data.as_ptr::<f32>(), len);
                for i in 0..len {
                    dst[i] = src[i] * 2.0;
                }
            }
            Ok(())
        }

        fn capture_support(&self) -> CaptureSupport {
            CaptureSupport::unsupported("forced eager seam for segmented replay test")
        }
    }

    struct SharedMockEp(Arc<SegmentedViewMockEp>);

    impl ExecutionProvider for SharedMockEp {
        fn name(&self) -> &str {
            "segmented-view-mock"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }
        fn device_id(&self) -> DeviceId {
            DeviceId::new(DeviceType::Cpu, 0)
        }
        fn initialize(&mut self, _config: &EpConfig) -> EpResult<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> EpResult<()> {
            Ok(())
        }
        fn capabilities(&self) -> ExecutionProviderCapabilities {
            ExecutionProviderCapabilities::stock()
        }
        fn supports_op(
            &self,
            op: &Node,
            _opset: u64,
            _shapes: &[Shape],
            _input_dtypes: &[DataType],
            _layouts: &[TensorLayout],
        ) -> KernelMatch {
            if matches!(
                op.op_type.as_str(),
                "AddOne" | "UnsqueezeView" | "EagerDouble"
            ) {
                KernelMatch::Supported {
                    cost: Cost::default(),
                    required_input_layouts: None,
                    output_layouts: Vec::new(),
                    workspace_planning: nxrt_ep_api::WorkspacePlanning::None,
                }
            } else {
                KernelMatch::Unsupported {
                    reason: "unsupported mock op".into(),
                }
            }
        }
        fn get_kernel(
            &self,
            op: &Node,
            _shapes: &[Vec<usize>],
            _opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            match op.op_type.as_str() {
                "AddOne" => Ok(Box::new(AddOneKernel {
                    ep: Arc::clone(&self.0),
                })),
                "UnsqueezeView" => Ok(Box::new(ZeroCopyUnsqueezeKernel)),
                "EagerDouble" => Ok(Box::new(EagerSeamDoubleKernel)),
                other => unreachable!("unexpected op {other}"),
            }
        }
        fn allocate(&self, bytes: usize, alignment: usize) -> EpResult<DeviceBuffer> {
            self.0.cpu.allocate(bytes, alignment)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
            self.0.cpu.deallocate(buffer)
        }
        fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
            self.0.cpu.copy(src, dst, size)
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> EpResult<Fence> {
            self.0.cpu.copy_async(src, dst, size)
        }
        fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> EpResult<()> {
            self.0.cpu.copy_from_host(src, dst)
        }
        fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> EpResult<()> {
            self.0.cpu.copy_to_host(src, dst)
        }
        fn sync(&self) -> EpResult<()> {
            *self.0.syncs.lock().unwrap() += 1;
            if std::mem::take(&mut *self.0.fail_sync.lock().unwrap()) {
                return Err(EpError::KernelFailed(
                    "injected replay fence failure".into(),
                ));
            }
            self.0.cpu.sync()
        }
        fn defers_device_validation(&self) -> bool {
            self.0.validation.lock().unwrap().is_some()
        }
        fn consume_device_validation_error(
            &self,
            _: &nxrt_ep_api::DeviceValidationRegistration,
            _: nxrt_ep_api::DeviceValidationToken,
        ) -> EpResult<u32> {
            Ok(self.0.validation.lock().unwrap().take().unwrap_or(0))
        }
        fn needs_capture_warm_shapes(&self) -> bool {
            true
        }

        fn begin_owned_device_graph_capture(
            &self,
            owner: DeviceGraphOwner,
            slot: DeviceGraphSlot,
            continuation: Option<DeviceGraphToken>,
            _kernels: &[&dyn Kernel],
            resources: Vec<DeviceGraphResource>,
        ) -> EpResult<DeviceGraphToken> {
            assert!(resources.is_empty());
            let mut installation = self.0.installation.lock().unwrap();
            assert_eq!(installation.1, continuation);
            let token = if let Some(token) = continuation {
                assert_eq!((token.owner(), token.slot()), (owner, slot));
                token
            } else {
                let token = DeviceGraphToken::new(owner, slot, installation.0);
                installation.0 += 1;
                installation.1 = Some(token);
                token
            };
            *self.0.capturing.lock().unwrap() = true;
            self.0.segments.lock().unwrap().push(Vec::new());
            Ok(token)
        }
        fn end_owned_device_graph_capture(&self, token: DeviceGraphToken) -> EpResult<()> {
            assert_eq!(self.0.installation.lock().unwrap().1, Some(token));
            if std::mem::take(&mut *self.0.fail_install.lock().unwrap()) {
                return Err(EpError::KernelFailed(
                    "injected graph install failure".into(),
                ));
            }
            *self.0.capturing.lock().unwrap() = false;
            Ok(())
        }
        fn abort_owned_device_graph_capture(&self, token: DeviceGraphToken) -> EpResult<()> {
            assert_eq!(self.0.installation.lock().unwrap().1, Some(token));
            if std::mem::take(&mut *self.0.fail_abort.lock().unwrap()) {
                return Err(EpError::KernelFailed("injected graph abort failure".into()));
            }
            let mut capturing = self.0.capturing.lock().unwrap();
            if std::mem::take(&mut *capturing) {
                self.0.segments.lock().unwrap().pop();
            }
            Ok(())
        }
        fn replay_owned_device_graph_segment(
            &self,
            token: DeviceGraphToken,
            index: usize,
        ) -> EpResult<()> {
            assert_eq!(self.0.installation.lock().unwrap().1, Some(token));
            *self.0.replay_calls.lock().unwrap() += 1;
            let segments = self.0.segments.lock().unwrap();
            for op in &segments[index] {
                op();
            }
            Ok(())
        }
        fn retain_owned_device_graph_executable(
            &self,
            token: DeviceGraphToken,
        ) -> EpResult<nxrt_ep_api::SharedDeviceGraphExecutable> {
            assert_eq!(self.0.installation.lock().unwrap().1, Some(token));
            if std::mem::take(&mut *self.0.fail_seal.lock().unwrap()) {
                return Err(EpError::KernelFailed(
                    "injected graph sealing failure".into(),
                ));
            }
            let segments = std::mem::take(&mut *self.0.segments.lock().unwrap());
            let executable = Arc::new(SealedGraph {
                segments: Mutex::new(Some(segments)),
                fail_after_launch: Mutex::new(false),
                panic_after_launch: AtomicBool::new(false),
                extra_segment: std::mem::take(&mut *self.0.report_extra_segment.lock().unwrap()),
            });
            *self.0.sealed.lock().unwrap() = Some(executable.clone());
            Ok(executable)
        }
        fn reset_owned_device_graph(&self, token: DeviceGraphToken) -> EpResult<bool> {
            let mut installation = self.0.installation.lock().unwrap();
            if installation.1 != Some(token) {
                return Ok(false);
            }
            if std::mem::take(&mut *self.0.fail_reset.lock().unwrap()) {
                return Err(EpError::KernelFailed("injected graph reset failure".into()));
            }
            assert!(!*self.0.capturing.lock().unwrap());
            let mut segs = self.0.segments.lock().unwrap();
            let had_sealed = if let Some(executable) = self.0.sealed.lock().unwrap().take() {
                executable.segments.lock().unwrap().take().is_some()
            } else {
                false
            };
            let had = !segs.is_empty() || had_sealed;
            segs.clear();
            installation.1 = None;
            Ok(had)
        }
    }

    let whole = match probe {
        ReplayProbe::Views | ReplayProbe::Branch => false,
        ReplayProbe::Validation { whole }
        | ReplayProbe::FailedFence { whole, .. }
        | ReplayProbe::PanicAfterLaunch { whole }
        | ReplayProbe::FailedLaunch { whole } => whole,
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let branch = matches!(probe, ReplayProbe::Branch);
    let input_shape = if branch { vec![1, 2] } else { vec![2] };
    let x = graph.create_named_value("x", DataType::Float32, static_shape(input_shape.clone()));
    graph.add_input(x);
    let a = graph.create_named_value("a", DataType::Float32, static_shape(input_shape.clone()));
    let view_shape = if branch {
        ["rows", "cols"]
            .map(|s| nxrt_ir::Dim::Symbolic(graph.intern_symbol(s)))
            .to_vec()
    } else {
        static_shape([1, 2])
    };
    let v = graph.create_named_value("v", DataType::Float32, view_shape);
    let output_shape = if whole { vec![2] } else { vec![1, 2] };
    let y = graph.create_named_value("y", DataType::Float32, static_shape(output_shape.clone()));
    if matches!(probe, ReplayProbe::Views) {
        // One destination for many public positions. Capture returns the
        // positional result list. Segmented replay only updates the binding.
        graph.set_outputs(vec![y; 32]);
    } else {
        graph.add_output(y);
    }

    if whole {
        graph.insert_node(Node::new(NodeId(0), "AddOne", vec![Some(x)], vec![y]));
    } else if branch {
        let cond = graph.create_named_value("cond", DataType::Bool, static_shape([1]));
        graph.add_input(cond);
        let alt = graph.create_named_value("alt", DataType::Float32, static_shape([2, 1]));
        graph.add_input(alt);
        graph.insert_node(Node::new(NodeId(0), "AddOne", vec![Some(x)], vec![a]));
        let gate = graph.insert_node(Node::new(NodeId(1), "If", vec![Some(cond)], vec![v]));
        for (name, source, shape) in [("then_branch", "a", [1, 2]), ("else_branch", "alt", [2, 1])]
        {
            let mut body = Graph::new();
            body.set_opset_import(String::new(), 17);
            let input = body.create_named_value(source, DataType::Float32, static_shape(shape));
            let out = body.create_named_value("out", DataType::Float32, static_shape(shape));
            body.insert_node(Node::new(NodeId(0), "AddOne", vec![Some(input)], vec![out]));
            body.add_output(out);
            graph.set_subgraph(gate, name, body);
        }
        graph.insert_node(Node::new(NodeId(2), "AddOne", vec![Some(v)], vec![y]));
    } else {
        graph.insert_node(Node::new(NodeId(0), "AddOne", vec![Some(x)], vec![a]));
        graph.insert_node(Node::new(
            NodeId(1),
            "UnsqueezeView",
            vec![Some(a)],
            vec![v],
        ));
        graph.insert_node(Node::new(NodeId(2), "EagerDouble", vec![Some(v)], vec![y]));
    }

    let state = SegmentedViewMockEp::new();
    let ep: Arc<dyn ExecutionProvider> = Arc::new(SharedMockEp(Arc::clone(&state)));
    let mut exec = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::clone(&ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let binding = |name: &str, dtype, shape: Vec<usize>, output: bool| {
        DeviceIoBinding::allocate(
            Arc::clone(&ep),
            DeviceBindingSpec {
                input_name: name.into(),
                bind_input: !output,
                output_name: output.then(|| name.into()),
                dtype,
                physical_shape: shape.clone(),
                logical_shape: shape,
                expose_logical_input_shape: false,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
        .unwrap()
    };
    let mut x_binding = binding("x", DataType::Float32, input_shape, false);
    let mut y_binding = binding("y", DataType::Float32, output_shape, true);

    let write_f32 = |binding: &mut DeviceIoBinding, vals: &[f32]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        binding.write_bytes(0, &bytes).unwrap();
    };
    let read_f32 = |binding: &mut DeviceIoBinding| -> Vec<f32> {
        let bytes = binding.read_bytes().unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    write_f32(&mut x_binding, &[1.0, 2.0]);
    write_f32(&mut y_binding, &[f32::NAN, f32::NAN]);
    let mut bindings = vec![x_binding, y_binding];
    if branch {
        let mut cond = binding("cond", DataType::Bool, vec![1], false);
        cond.write_bytes(0, &[1]).unwrap();
        let mut alt = binding("alt", DataType::Float32, vec![2, 1], false);
        write_f32(&mut alt, &[10., 20.]);
        bindings.extend([cond, alt]);
    }

    // Step 1: eager warmup.
    exec.run_with_device_bindings(&[], &mut bindings).unwrap();
    if !matches!(probe, ReplayProbe::Views) {
        assert!(matches!(
            exec.try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(
            exec.capture
                .capture_schedule
                .as_ref()
                .unwrap()
                .is_single_graph(),
            whole
        );
        let sealed = state.sealed.lock().unwrap().clone().unwrap();
        if branch {
            assert_eq!(read_f32(&mut bindings[1]), vec![4., 5.]);
            assert_eq!(exec.captured_segment_count(), 2);
            bindings[2].write_bytes(0, &[0]).unwrap();
            let before = state.additions.load(Ordering::Relaxed);
            assert_eq!(
                exec.replay_device_graph(&mut bindings).unwrap(),
                DeviceGraphReplayResult::ExecutedAndRetired
            );
            // One captured prefix, one selected branch and one eager suffix.
            assert_eq!(state.additions.load(Ordering::Relaxed) - before, 3);
            assert_eq!(read_f32(&mut bindings[1]), vec![12., 22.]);
            assert!(exec.pending_device_validation.is_none());
            assert!(exec.capture.installed.is_none());
            assert!(sealed.segments.lock().unwrap().is_none());
            return;
        }
        let before = *state.syncs.lock().unwrap();
        if matches!(probe, ReplayProbe::PanicAfterLaunch { .. }) {
            sealed.panic_after_launch.store(true, Ordering::Relaxed);
            let launches = state.additions.load(Ordering::Relaxed);
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = exec.replay_device_graph(&mut bindings);
            }));
            assert!(panic.is_err());
            assert_eq!(state.additions.load(Ordering::Relaxed), launches + 1);
            assert_eq!(*state.syncs.lock().unwrap(), before + 1);
            assert_eq!(
                exec.replay_device_graph(&mut bindings).unwrap(),
                DeviceGraphReplayResult::NotExecuted,
                "a partially submitted recording must never replay, whole={whole}"
            );
            assert_eq!(state.additions.load(Ordering::Relaxed), launches + 1);
            assert!(sealed.segments.lock().unwrap().is_none());
            assert!(matches!(
                exec.try_capture_with_device_bindings(&[], &mut bindings)
                    .unwrap(),
                DeviceGraphCaptureResult::Captured(_)
            ));
            assert_eq!(
                exec.replay_device_graph(&mut bindings).unwrap(),
                DeviceGraphReplayResult::Replayed
            );
            return;
        }
        if matches!(probe, ReplayProbe::Validation { .. }) {
            *state.validation.lock().unwrap() = Some(0x40);
            let error = exec.replay_device_graph(&mut bindings).unwrap_err();
            assert!(error.to_string().contains("flags=0x40"), "{error}");
            assert!(state.validation.lock().unwrap().is_none());
            assert!(exec.pending_device_validation.is_none());
        } else {
            let lose_fence = matches!(probe, ReplayProbe::FailedFence { .. });
            let launch_failed = !matches!(
                probe,
                ReplayProbe::FailedFence {
                    launch_failed: false,
                    ..
                }
            );
            *sealed.fail_after_launch.lock().unwrap() = launch_failed;
            *state.fail_sync.lock().unwrap() = lose_fence;
            let error = exec.replay_device_graph(&mut bindings).unwrap_err();
            if launch_failed {
                assert!(
                    error.to_string().contains("injected post-launch failure"),
                    "{error}"
                );
            }
            assert!(exec.capture.capture_schedule.is_none());
            if lose_fence {
                assert_eq!(
                    matches!(error, RuntimeError::DeviceGraphCleanupFailed { .. }),
                    launch_failed
                );
                assert!(
                    error.to_string().contains("injected replay fence failure"),
                    "{error}"
                );
                assert!(exec.pending_device_validation.is_some());
                assert!(exec.capture.installed.is_some());
                assert!(sealed.segments.lock().unwrap().is_some());
            } else {
                assert!(exec.capture.installed.is_none());
                assert!(sealed.segments.lock().unwrap().is_none());
            }
        }
        let fences = *state.syncs.lock().unwrap() - before;
        assert_eq!(fences, 1);
        assert!(exec.workspace_completion == WorkspaceCompletion::Pending);
        if matches!(probe, ReplayProbe::Validation { .. }) {
            // The next request can reuse a recording after a completed validation error.
            *state.validation.lock().unwrap() = Some(0);
            assert_eq!(
                exec.replay_device_graph(&mut bindings).unwrap(),
                DeviceGraphReplayResult::Replayed
            );
            assert!(exec.pending_device_validation.is_none());
            assert!(exec.workspace_completion == WorkspaceCompletion::Completed);
            assert_eq!(
                read_f32(&mut bindings[1]),
                if whole { vec![2., 3.] } else { vec![4., 6.] }
            );
        }
        if matches!(probe, ReplayProbe::FailedFence { .. }) {
            assert!(exec.reset_device_graph().unwrap());
            assert!(exec.pending_device_validation.is_none());
            assert!(sealed.segments.lock().unwrap().is_none());
        }
        return;
    }
    // This provider uses CPU buffers but records device graphs.
    assert!(exec.capture.capture_warm_signature.is_some());
    assert!(!exec.capture.capture_warm_shapes.is_empty());
    assert_eq!(exec.decode_memo_counts(), (0, 0, 0, 1));
    assert_eq!(read_f32(&mut bindings[1]), vec![4.0, 6.0]);

    *state.fail_install.lock().unwrap() = true;
    let failed = exec
        .try_capture_with_device_bindings(&[], &mut bindings)
        .unwrap();
    let DeviceGraphCaptureResult::NotCapturable(report) = failed else {
        panic!("a settled install failure should decline capture");
    };
    assert!(
        report
            .to_string()
            .contains("injected graph install failure")
    );
    assert!(!*state.capturing.lock().unwrap());
    assert!(exec.capture.device_graph.is_none());

    *state.report_extra_segment.lock().unwrap() = true;
    let Err(error) = exec.try_capture_with_device_bindings(&[], &mut bindings) else {
        panic!("a retained executable must match the capture schedule");
    };
    assert!(
        error
            .to_string()
            .contains("retained graph has 2 live segments")
    );
    assert!(state.sealed.lock().unwrap().is_none());
    assert!(exec.capture.device_graph.is_none());
    assert!(exec.capture.installed.is_none());

    // Step 2: segmented capture (segment 0: AddOne + UnsqueezeView; seam: EagerDouble).
    write_f32(&mut bindings[1], &[f32::NAN, f32::NAN]);
    let cap = exec
        .try_capture_with_device_bindings(&[], &mut bindings)
        .unwrap();
    let DeviceGraphCaptureResult::Captured(outputs) = cap else {
        panic!("segmented capture must install the prepared graph");
    };
    assert_eq!(outputs.len(), 32);
    assert!(outputs.iter().all(Option::is_none));
    assert_eq!(exec.captured_segment_count(), 1);
    let registration = exec.capture.device_graph.as_deref().unwrap();
    for index in 0..2 {
        assert!(std::ptr::eq(
            exec.capture.registration_for(index).unwrap(),
            registration
        ));
    }
    assert!(
        exec.capture.registration_for(2).is_none(),
        "an eager seam owns no captured addresses"
    );
    let executable = exec.capture.installed_graph().unwrap().executable.clone();
    assert_eq!(exec.capture_segmentation().len(), 1);
    assert_eq!(read_f32(&mut bindings[1]), vec![4.0, 6.0]);
    assert!(!exec.buffers.contains_key(&v));

    // Step 3: segmented replay with NEW input bytes. Without view restoration,
    // `size_buffers` would allocate an uninitialized buffer for `v` and
    // `EagerDouble` would read garbage instead of `a` (`[11.0, 21.0]`).
    write_f32(&mut bindings[0], &[10.0, 20.0]);
    write_f32(&mut bindings[1], &[f32::NAN, f32::NAN]);
    let token_replays = *state.replay_calls.lock().unwrap();
    assert_eq!(
        exec.replay_device_graph(&mut bindings).unwrap(),
        DeviceGraphReplayResult::Replayed
    );
    assert_eq!(read_f32(&mut bindings[1]), vec![22.0, 42.0]);
    assert!(
        !exec.buffers.contains_key(&v),
        "segmented replay must not allocate a dead buffer for a captured zero-copy view"
    );
    assert_eq!(
        *state.replay_calls.lock().unwrap(),
        token_replays,
        "only recording may replay by token"
    );

    // A lost schedule and a provider eviction both leave stale bytes.
    // Only a subsequent eager invocation may publish the new result.
    for lost_schedule in [true, false] {
        let sealed = state.sealed.lock().unwrap().clone().unwrap();
        if lost_schedule {
            exec.capture.capture_schedule = None;
        } else {
            sealed.segments.lock().unwrap().take();
        }
        write_f32(&mut bindings[0], &[30.0, 40.0]);
        write_f32(&mut bindings[1], &[-1.0, -2.0]);
        assert_eq!(
            exec.replay_device_graph(&mut bindings).unwrap(),
            DeviceGraphReplayResult::NotExecuted,
        );
        assert_eq!(read_f32(&mut bindings[1]), vec![-1.0, -2.0]);
        assert!(exec.capture.device_graph.is_none());
        assert!(exec.capture.installed.is_none());
        assert!(!executable.is_live());
        exec.run_with_device_bindings(&[], &mut bindings).unwrap();
        assert_eq!(read_f32(&mut bindings[1]), vec![62.0, 82.0]);
        assert!(matches!(
            exec.try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
    }

    let sealed = state.sealed.lock().unwrap().clone().unwrap();
    *sealed.fail_after_launch.lock().unwrap() = true;
    let error = exec.replay_device_graph(&mut bindings).unwrap_err();
    assert!(error.to_string().contains("injected post-launch failure"));
    assert!(exec.capture.installed.is_none());
    assert!(sealed.segments.lock().unwrap().is_none());

    assert!(matches!(
        exec.try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    let sealed = state.sealed.lock().unwrap().clone().unwrap();
    *sealed.fail_after_launch.lock().unwrap() = true;
    *state.fail_reset.lock().unwrap() = true;
    let error = exec.replay_device_graph(&mut bindings).unwrap_err();
    assert!(matches!(
        error,
        RuntimeError::DeviceGraphCleanupFailed { .. }
    ));
    assert!(error.to_string().contains("injected post-launch failure"));
    assert!(error.to_string().contains("injected graph reset failure"));
    assert!(exec.capture.device_graph.is_some());
    assert!(exec.capture.capture_schedule.is_none());
    assert!(sealed.segments.lock().unwrap().is_some());
    assert!(exec.reset_device_graph().unwrap());
    assert!(exec.capture.installed.is_none());
    assert!(sealed.segments.lock().unwrap().is_none());

    // A recording has already executed. Losing its handle must retire
    // that generation without publishing a replay or an eager retry.
    *state.fail_seal.lock().unwrap() = true;
    let before = *state.replay_calls.lock().unwrap();
    let Err(error) = exec.try_capture_with_device_bindings(&[], &mut bindings) else {
        panic!("a failed seal cannot publish an executable or permit retry");
    };
    assert!(
        error.to_string().contains("injected graph sealing failure"),
        "{error}"
    );
    assert_eq!(*state.replay_calls.lock().unwrap(), before + 1);
    assert!(state.installation.lock().unwrap().1.is_none());
    assert!(exec.capture.installed.is_none());
    assert!(exec.capture.device_graph.is_none());
    assert!(exec.replay_device_graph(&mut bindings).is_err());
    assert_eq!(*state.replay_calls.lock().unwrap(), before + 1);

    // A failed reset leaves the registration pinned for cleanup only.
    *state.fail_seal.lock().unwrap() = true;
    *state.fail_reset.lock().unwrap() = true;
    let Err(error) = exec.try_capture_with_device_bindings(&[], &mut bindings) else {
        panic!("a failed seal with pending cleanup cannot publish a graph");
    };
    assert!(matches!(
        error,
        RuntimeError::DeviceGraphCleanupFailed { .. }
    ));
    assert!(error.to_string().contains("injected graph sealing failure"));
    assert!(error.to_string().contains("injected graph reset failure"));
    let pending = exec.capture.device_graph_token().unwrap();
    assert_eq!(state.installation.lock().unwrap().1, Some(pending));
    assert!(exec.capture.installed.is_none());
    assert!(exec.replay_device_graph(&mut bindings).is_err());
    assert_eq!(*state.replay_calls.lock().unwrap(), before + 2);
    assert!(exec.reset_device_graph().unwrap());
    assert!(state.installation.lock().unwrap().1.is_none());
    assert!(exec.capture.device_graph.is_none());

    *state.fail_install.lock().unwrap() = true;
    *state.fail_abort.lock().unwrap() = true;
    let Err(error) = exec.try_capture_with_device_bindings(&[], &mut bindings) else {
        panic!("unconfirmed graph cleanup must not produce an eager fallback");
    };
    assert!(matches!(
        error,
        RuntimeError::DeviceGraphCleanupFailed { .. }
    ));
    assert!(error.to_string().contains("injected graph install failure"));
    assert!(error.to_string().contains("injected graph abort failure"));
    assert!(
        !*state.capturing.lock().unwrap(),
        "the guard retries abort on drop"
    );
    let token = exec.capture.device_graph_token().unwrap();
    assert!(exec.capture.installed.is_none());
    let error = exec.replay_device_graph(&mut bindings).unwrap_err();
    assert!(error.to_string().contains("requires a successful capture"));
    assert_eq!(state.installation.lock().unwrap().1, Some(token));
    drop(bindings);
    assert!(state.installation.lock().unwrap().1.is_none());
}

#[path = "decode_memo_and_capture/alignment.rs"]
mod alignment;
#[path = "decode_memo_and_capture/binding.rs"]
mod binding;
#[path = "decode_memo_and_capture/materialization.rs"]
mod materialization;
#[path = "decode_memo_and_capture/memo.rs"]
mod memo;
#[path = "decode_memo_and_capture/planning.rs"]
mod planning;
#[path = "decode_memo_and_capture/quarantine.rs"]
mod quarantine;
#[path = "decode_memo_and_capture/segmented.rs"]
mod segmented;
