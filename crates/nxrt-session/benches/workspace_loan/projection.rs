//! Compare the winning production call with the complete Session boundary.
//! Session also owns output allocation and retirement, so the difference
//! includes those costs. Compare revisions within each arm.
use super::*;
use nxrt_session::{InferenceSession, Tensor as Input};

pub(super) fn run(samples: usize, smoke: bool) {
    for (rows, k, n) in [(1, 64, 256), (16, 64, 256), (1, 512, 1024)] {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 29);
        let mut value = |name: &str, dims: &[usize]| {
            g.create_named_value(name, DataType::Float32, static_shape(dims.iter().copied()))
        };
        let x = value("x", &[rows, k]);
        let w = value("w", &[k, n]);
        let b = value("b", &[n]);
        let mm = value("mm", &[rows, n]);
        let add = value("add", &[rows, n]);
        let y = value("y", &[rows, n]);
        g.add_input(x);
        let weights = vec![0.125f32; k * n];
        let bias: Vec<_> = (0..n)
            .map(|i| if i % 2 == 0 { 1. } else { -1024. })
            .collect::<Vec<f32>>();
        for (id, dims, data) in [(w, vec![k, n], &weights), (b, vec![n], &bias)] {
            g.set_initializer(
                id,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Float32,
                        dims,
                        data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    )
                    .into(),
                ),
            );
        }
        for (op, inputs, out) in [
            ("MatMul", vec![Some(x), Some(w)], mm),
            ("Add", vec![Some(mm), Some(b)], add),
            ("Relu", vec![Some(add)], y),
        ] {
            g.insert_node(Node::new(NodeId(0), op, inputs, vec![out]));
        }
        g.add_output(y);
        let (provider, _books, _pool, _manager) = resources(u64::MAX, k * n * 4);
        let start = Instant::now();
        let mut session = InferenceSession::from_graph_with_provider(
            g,
            Arc::new(nxrt_loader::WeightStore::new()),
            std::path::Path::new("."),
            provider.clone(),
            None,
        )
        .unwrap();
        let build = start.elapsed();
        let node = session
            .graph()
            .nodes()
            .values()
            .find(|v| v.op_type == "FusedGemm")
            .expect("projection did not fuse");
        assert_eq!(session.graph().nodes().len(), 1);
        let mut kernel = provider
            .get_kernel(node, &[vec![rows, k], vec![k, n], vec![n]], 1)
            .unwrap();
        kernel.set_constant_inputs(&[false, true, true]);
        let a = vec![0.5; rows * k];
        let input = Input::from_f32(&[rows, k], &a).unwrap();
        let x = Tensor::floats(FloatDType::F32, &[rows, k], &a);
        let w = Tensor::floats(FloatDType::F32, &[k, n], &weights);
        let b = Tensor::floats(FloatDType::F32, &[n], &bias);
        let inputs = [x.view(), w.view(), b.view()];
        let mut output = Tensor::zeros(FloatDType::F32, &[rows, n]);
        let mut bound = Bound::new(provider.as_ref(), kernel, &inputs, &output.view_mut());
        let req = bound.refine(&inputs, &output.view_mut());
        let start = Instant::now();
        let first = session.run(&[("x", &input)]).unwrap();
        let cold = start.elapsed();
        let expected: Vec<f32> = bias
            .iter()
            .map(|v| (k as f32 / 16. + v).max(0.))
            .collect::<Vec<_>>()
            .repeat(rows);
        assert_eq!(first[0].to_vec_f32(), expected);
        drop(first);
        let mut owner = (req.capacity.preferred() > 0).then(|| checkout(provider.as_ref(), req));
        let mut direct = |output: &mut Tensor| {
            bound
                .kernel
                .execute_in_context(
                    &inputs,
                    &mut [output.view_mut()],
                    nxrt_ep_api::resources::KernelExecutionContext::new(
                        owner.as_mut().map(view),
                        None,
                    ),
                )
                .unwrap();
        };
        direct(&mut output);
        assert_eq!(output.f32s(), expected);
        println!(
            "FusedGemm rows={rows} k={k} n={n} build={build:?} first={cold:?} workspace={:?}",
            req.capacity
        );
        let initial = session.cache_stats();
        for sample in 0..=samples {
            for arm in [sample % 2, 1 - sample % 2] {
                if arm == 0 {
                    timed(&format!("direct-{rows}"), k, n, sample, 16, smoke, || {
                        direct(&mut output)
                    });
                } else {
                    timed(&format!("session-{rows}"), k, n, sample, 16, smoke, || {
                        black_box(session.run(&[("x", &input)]).unwrap());
                    });
                }
            }
        }
        assert_eq!(output.f32s(), expected);
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            expected
        );
        let warm = session.cache_stats();
        assert_eq!(warm.entries, 1);
        assert_eq!(warm.misses, initial.misses);
        assert_eq!(warm.evictions, initial.evictions);
        assert!(warm.prebind_hits > initial.prebind_hits);
        println!("cache initial={initial:?} warm={warm:?}");
        if let Some(owner) = owner {
            provider.deallocate_workspace(owner).unwrap();
        }
    }
}

/// Separate from the timing process. Measure only the provider's governed
/// loans, including any idle workspace retained after output retirement.
#[cfg(feature = "fusion-ablation")]
pub(super) fn classifier(dir: &std::path::Path) {
    use nxrt_optimizer::ablation::{Ablation, Fusion};

    let bytes = std::fs::read(dir.join("images")).expect("read classifier images");
    let pixels = nxrt_ir::read_vec_le::<f32>(&bytes).unwrap();
    let input = Input::from_f32(&[pixels.len() / 64, 64], &pixels).unwrap();
    let (graph, weights) =
        nxrt_loader::load_model_with_weights(dir.join("digits.onnx"), &Default::default())
            .expect("load classifier");
    let mut reference = None;
    for enabled in [true, false] {
        let (provider, books, pool, _manager) = resources(u64::MAX, 1 << 20);
        let policy = if enabled {
            Ablation::default()
        } else {
            Ablation::default().without_exact([Fusion::OpMatMulBiasRelu])
        };
        let ep = Arc::new(Arc::into_inner(provider).unwrap().with_ablation(policy));
        let mut session = InferenceSession::from_graph_with_provider(
            graph.clone(),
            weights.clone(),
            dir,
            ep,
            None,
        )
        .unwrap();
        let plan = session.graph();
        let ops = plan
            .topological_order()
            .unwrap()
            .into_iter()
            .map(|id| plan.node(id).op_type.as_str())
            .collect::<Vec<_>>();
        if enabled {
            assert_eq!(ops, ["FusedGemm", "FusedMatMulBias", "ArgMax"]);
        } else {
            assert_eq!(
                ops,
                ["FusedMatMulBias", "Relu", "FusedMatMulBias", "ArgMax"]
            );
        }
        let used = || books.used(Tier::Host);
        let built = used();
        let mut run = || {
            let out = session.run(&[("image", &input)]).unwrap();
            let current = out
                .iter()
                .map(|v| v.as_bytes().to_vec())
                .collect::<Vec<_>>();
            assert_eq!(reference.get_or_insert_with(|| current.clone()), &current);
        };
        run();
        let first = used();
        for _ in 0..20 {
            run();
        }
        let warm = used();
        let idle = pool.trim_idle(u64::MAX).unwrap();
        let after_trim = used();
        assert_eq!(warm - after_trim, idle);
        drop(session);
        assert_eq!(
            used(),
            0,
            "classifier retained provider grants after teardown"
        );
        println!(
            "classifier enabled={enabled} built={built} first={first} warm={warm} idle_workspace={idle} after_trim={after_trim} grants={:?}",
            books.counts()
        );
    }
}
