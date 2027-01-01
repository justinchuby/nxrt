use super::*;

#[test]
#[cfg_attr(
    miri,
    ignore = "Miri cannot spawn the isolated environment witness process"
)]
fn backend_configuration_is_frozen_across_environment_changes_and_native_forks() {
    const CHILD: &str = "NXRT_CPU_BACKEND_CONTEXT_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["provider::tests::backend_configuration_is_frozen_across_environment_changes_and_native_forks", "--exact", "--test-threads=1"])
                .env(CHILD, "1")
                .env("NXRT_CPU_GEMM_BACKEND", "generic")
                .output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed; 0 ignored;"));
        return;
    }
    let mut provider = CpuExecutionProvider::new().unwrap();
    provider.initialize(&Default::default()).unwrap();
    assert_eq!(provider.backend(), crate::CpuBackend::Generic);
    // SAFETY: only this exact test runs in this isolated child process;
    // the mutation happens before any numerical execution starts workers.
    unsafe { std::env::set_var("NXRT_CPU_GEMM_BACKEND", "invalid-backend") };
    assert!(CpuExecutionProvider::new().is_err());
    assert!(CpuExecutionProvider::with_resources(Default::default()).is_err());
    assert!(CpuExecutionProvider::for_ort_plugin().is_err());
    assert!(crate::kernels::build_cpu_registry().is_err());
    let fork = provider.fork_for_native_execution().unwrap();
    for ep in [&provider, fork.as_ref()] {
        assert_eq!(ep.backend(), crate::CpuBackend::Generic);
        let a = [2.0f32, 3.0];
        let b = [4.0f32, 5.0];
        let mut output = [f32::NAN];
        let inputs = [
            nxrt_ep_api::TensorView::new(
                nxrt_ep_api::DevicePtr(a.as_ptr().cast()),
                DataType::Float32,
                &[1, 2],
                &[2, 1],
                DeviceId::cpu(),
            ),
            nxrt_ep_api::TensorView::new(
                nxrt_ep_api::DevicePtr(b.as_ptr().cast()),
                DataType::Float32,
                &[2, 1],
                &[1, 1],
                DeviceId::cpu(),
            ),
        ];
        let mut outputs = [nxrt_ep_api::TensorMut::new(
            nxrt_ep_api::DevicePtrMut(output.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, 1],
            &[1, 1],
            DeviceId::cpu(),
        )];
        let kernel = ep
            .get_kernel(
                &Node::new(nxrt_ir::NodeId(0), "MatMul", vec![], vec![]),
                &[vec![1, 2], vec![2, 1]],
                29,
            )
            .unwrap();
        kernel.execute(&inputs, &mut outputs).unwrap();
        assert_eq!(output, [23.]);
    }
}

#[test]
#[cfg_attr(miri, ignore = "Miri cannot spawn the child process this needs")]
fn workspace_context_is_lazy_and_distinguishes_selected_pool_widths() {
    const CHILD: &str = "NXRT_WORKSPACE_CONTEXT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let ep = CpuExecutionProvider::with_resources(Default::default()).unwrap();
        assert_eq!(
            ep.workspace_preparation_context().read(),
            nxrt_ep_api::WorkspaceContextKey::STABLE
        );
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build_global()
            .expect("context getter must not eagerly initialize global Rayon");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| ep.workspace_preparation_context().read()),
            nxrt_ep_api::WorkspaceContextKey::new(4)
        );
        assert_eq!(
            ep.workspace_preparation_context().read(),
            nxrt_ep_api::WorkspaceContextKey::STABLE
        );
        return;
    }
    let name = "provider::tests::workspace_context_is_lazy_and_distinguishes_selected_pool_widths";
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args([name, "--exact", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        result.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(stdout.contains(&format!("test {name} ... ok")), "{stdout}");
}

use nxrt_ep_api::abi::OrtGraphView;
use nxrt_ir::{Attribute, FrozenGraph, Graph, NodeId, static_shape};
use std::ffi::c_void;

fn stateful_csa_node(ratio: i64, input_count: usize, output_count: usize) -> Node {
    let mut graph = Graph::new();
    let inputs = (0..input_count)
        .map(|index| {
            Some(graph.create_named_value(
                format!("input_{index}"),
                DataType::Float32,
                static_shape([]),
            ))
        })
        .collect();
    let outputs = (0..output_count)
        .map(|index| {
            graph.create_named_value(
                format!("output_{index}"),
                DataType::Float32,
                static_shape([]),
            )
        })
        .collect();
    let mut node = Node::new(NodeId(0), "CompressedSparseAttention", inputs, outputs);
    node.set_domain("pkg.nxrt._private");
    node.attributes
        .insert("num_heads".into(), Attribute::Int(1));
    node.attributes
        .insert("head_dim".into(), Attribute::Int(512));
    node.attributes
        .insert("qk_rope_head_dim".into(), Attribute::Int(64));
    node.attributes
        .insert("compression_ratio".into(), Attribute::Int(ratio));
    if ratio == 4 {
        node.attributes
            .insert("index_num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("index_head_dim".into(), Attribute::Int(128));
        node.attributes
            .insert("index_topk".into(), Attribute::Int(1));
    }
    node
}

/// Builds a `pkg.nxrt._private::DsaIndexSelect` node plus the `(shapes, dtypes)`
/// claim metadata for a compatible baseline: batch=1, q_seq=2, heads=2,
/// head_dim=4, key_seq=3, top_k=2. Each shape/dtype axis matches
/// `DsaIndexSelectKernel::derive_dims`'s cross-input contract exactly, so
/// callers can flip exactly one axis to prove exactly one rejection.
fn dsa_index_select_baseline() -> (Node, Vec<Shape>, Vec<DataType>) {
    let mut graph = Graph::new();
    let value = |graph: &mut Graph, name: &str, dtype| {
        Some(graph.create_named_value(name.to_string(), dtype, static_shape([])))
    };
    let inputs = vec![
        value(&mut graph, "query", DataType::Float32),
        value(&mut graph, "key", DataType::Float32),
        value(&mut graph, "weights", DataType::Float32),
        value(&mut graph, "attention_bias", DataType::Float32),
    ];
    let output = graph.create_named_value(
        "selected_indices".to_string(),
        DataType::Int64,
        static_shape([]),
    );
    let mut node = Node::new(NodeId(0), "DsaIndexSelect", inputs, vec![output]);
    node.set_domain("pkg.nxrt._private");
    node.attributes.insert("top_k".into(), Attribute::Int(2));
    node.attributes
        .insert("scale".into(), Attribute::Float(1.0));
    let shapes = vec![
        static_shape([1, 2, 2, 4]), // query (B, S, H, D)
        static_shape([1, 3, 4]),    // key (B, T, D)
        static_shape([1, 2, 2]),    // weights (B, S, H)
        static_shape([1, 1, 2, 3]), // attention_bias (B, 1, S, T)
    ];
    let dtypes = vec![
        DataType::Float32,
        DataType::Float32,
        DataType::Float32,
        DataType::Float32,
    ];
    (node, shapes, dtypes)
}

mod execution;
mod execution_resources;
mod placement;
