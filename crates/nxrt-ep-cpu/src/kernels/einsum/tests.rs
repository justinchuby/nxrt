use super::*;
use crate::kernels::testutil::{Owned, PreparedTestKernel};
use nxrt_ep_api::abi::OrtGraphView;
use nxrt_ep_api::{DevicePtrMut, ExecutionProvider};
use nxrt_ir::{Attribute, DeviceId, Dim, FrozenGraph, Graph, NodeId, static_shape};

fn kernel_with_retention(
    equation: &str,
    shapes: &[Vec<usize>],
    mode: ExecutionMode,
    cache_retention: CpuCacheRetention,
) -> Box<dyn Kernel> {
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes.insert(
        "equation".into(),
        Attribute::String(equation.as_bytes().to_vec()),
    );
    let input_shape_refs: Vec<_> = shapes.iter().map(Vec::as_slice).collect();
    let plan = EinsumShapePlan::build(equation, &input_shape_refs).unwrap();
    Box::new(
        EinsumKernel::new(
            plan,
            MatMulKernel::new(
                CpuMemoryResources::default().with_cache_retention(cache_retention),
                None,
                crate::backend::CpuBackend::from_env().unwrap(),
            ),
            mode,
            &input_shape_refs,
            None,
            crate::backend::CpuBackend::from_env().unwrap(),
        )
        .unwrap(),
    )
}

fn kernel(equation: &str, shapes: &[Vec<usize>], mode: ExecutionMode) -> Box<dyn Kernel> {
    kernel_with_retention(equation, shapes, mode, CpuCacheRetention::default())
}

fn kernel_for_opset(
    equation: &str,
    shapes: &[Vec<usize>],
    opset: i64,
    mode: EinsumExecutionMode,
) -> Box<dyn Kernel> {
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.version = Some(opset);
    node.attributes.insert(
        "equation".into(),
        Attribute::String(equation.as_bytes().to_vec()),
    );
    EinsumFactory::with_execution_mode(
        CpuMemoryResources::default(),
        mode,
        crate::backend::CpuBackend::from_env().unwrap(),
    )
    .create(&node, shapes)
    .unwrap()
}

fn route(kernel: &dyn Kernel) -> u8 {
    kernel
        .as_any()
        .downcast_ref::<EinsumKernel>()
        .unwrap()
        .last_route
        .load(std::sync::atomic::Ordering::Relaxed)
}

#[test]
fn workspace_bounds_follow_accumulator_width_and_compiled_route() {
    let reduction = kernel("ij->i", &[vec![2, 3]], ExecutionMode::Optimized);
    for (dtype, width) in [
        (DataType::Int8, 1),
        (DataType::Int16, 2),
        (DataType::Int32, 4),
        (DataType::Int64, 8),
        (DataType::Float16, 4),
        (DataType::Float32, 4),
        (DataType::Float64, 8),
    ] {
        let request = reduction
            .workspace_requirement(&[TensorMetadata::new(dtype, &[2, 3], true)], &[])
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(
            (request.capacity.minimum(), request.alignment),
            (2 * width as u64, width)
        );
    }
    let view = kernel("ij->ji", &[vec![2, 3]], ExecutionMode::Optimized);
    assert_eq!(
        view.workspace_requirement(
            &[TensorMetadata::new(DataType::Float32, &[2, 3], true)],
            &[]
        )
        .unwrap()
        .require_ready()
        .unwrap(),
        WorkspaceRequirement::NONE
    );
    let gemm = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 4]],
        ExecutionMode::Optimized,
    );
    for (dtype, bytes) in [
        (DataType::Float32, 32),
        (DataType::Float64, 0),
        (DataType::Int64, 0),
    ] {
        let request = gemm
            .workspace_requirement(
                &[
                    TensorMetadata::new(dtype, &[2, 3], true),
                    TensorMetadata::new(dtype, &[3, 4], true),
                ],
                &[],
            )
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(request.capacity.minimum(), bytes);
    }
    let tree = kernel(
        "ab,bc,cd->ad",
        &[vec![2, 3], vec![3, 4], vec![4, 5]],
        ExecutionMode::Optimized,
    );
    for dtype in [
        DataType::Int8,
        DataType::Int16,
        DataType::Float32,
        DataType::Float64,
    ] {
        assert_eq!(
            tree.workspace_requirement(
                &[
                    TensorMetadata::new(dtype, &[2, 3], true),
                    TensorMetadata::new(dtype, &[3, 4], true),
                    TensorMetadata::new(dtype, &[4, 5], true)
                ],
                &[]
            )
            .unwrap()
            .require_ready()
            .unwrap(),
            WorkspaceRequirement::NONE,
            "a compiled tree must not reserve unused generic publication scratch"
        );
    }
    for metadata in [
        TensorMetadata::new(DataType::Float32, &[2, 3], false),
        TensorMetadata::new(DataType::Float32, &[3, 3], true),
    ] {
        let error = reduction
            .workspace_requirement(&[metadata], &[])
            .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("input 0") && error.contains("compiled"),
            "{error}"
        );
    }
    let large = kernel(
        "i->i",
        &[vec![isize::MAX as usize / 8 + 1]],
        ExecutionMode::GenericNative,
    );
    let error = large
        .workspace_requirement(
            &[TensorMetadata::new(
                DataType::Float64,
                &[isize::MAX as usize / 8 + 1],
                true,
            )],
            &[],
        )
        .and_then(nxrt_ep_api::WorkspacePreparation::require_ready)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("workspace") && error.contains("overflow"),
        "{error}"
    );
}

#[test]
fn fresh_workspace_initializes_zero_reductions_and_refuses_missing_backing() {
    let reduction = kernel("ij->i", &[vec![2, 3]], ExecutionMode::GenericNative);
    let input = Owned::f64(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let mut output = Owned::f64(&[2], &[73.; 2]);
    let error = reduction
        .execute(&[input.view()], &mut [output.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("16 bytes") && error.contains("prepare and pass"),
        "{error}"
    );
    assert_eq!(output.to_f64(), [73.; 2]);
    let mut scratch = [MaybeUninit::<u64>::uninit(); 2];
    let workspace = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), 16);
    reduction
        .execute_in_context(
            &[input.view()],
            &mut [output.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
        )
        .unwrap();
    assert_eq!(output.to_f64(), [6., 15.]);
    for mode in [ExecutionMode::GenericNative, ExecutionMode::Oracle] {
        let zero = kernel("ij->i", &[vec![2, 0]], mode);
        let empty = Owned::f32(&[2, 0], &[]);
        let mut output = Owned::f32(&[2], &[73.; 2]);
        zero.execute_in_context(
            &[empty.view()],
            &mut [output.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
        )
        .unwrap();
        assert_eq!(output.to_f32(), [0.; 2]);
    }
    let empty = kernel("ij->i", &[vec![0, 3]], ExecutionMode::GenericNative);
    assert_eq!(
        empty
            .workspace_requirement(
                &[TensorMetadata::new(DataType::Float64, &[0, 3], true)],
                &[]
            )
            .unwrap()
            .require_ready()
            .unwrap(),
        WorkspaceRequirement::NONE
    );
    empty
        .execute(
            &[Owned::f64(&[0, 3], &[]).view()],
            &mut [Owned::zeros(DataType::Float64, &[0]).view_mut()],
        )
        .unwrap();
}

#[test]
fn workspace_reuse_is_funded_independent_of_weight_retention_and_has_no_warm_issuer_calls() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{AllocationRegistry, HolderId, HostWorkspacePool, MemoryAuthority};
    use std::sync::Arc;
    let books = Arc::new(RecordingGovernor::new_host(16));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let providers = [true, false].map(|admitted| {
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap()
        .with_cache_retention(CpuCacheRetention::new(admitted))
        .with_workspace_pool(pool.clone())
        .unwrap();
        crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap()
    });
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes
        .insert("equation".into(), Attribute::String(b"ij->i".to_vec()));
    let kernels = providers
        .each_ref()
        .map(|provider| provider.get_kernel(&node, &[vec![2, 3]], 29).unwrap());
    let first = kernels[0]
        .workspace_requirement(
            &[TensorMetadata::new(DataType::Float64, &[2, 3], true)],
            &[],
        )
        .unwrap()
        .require_ready()
        .unwrap();
    let mut allocation = providers[0]
        .allocate_workspace(
            nxrt_ep_api::CapacityRange::exact(16),
            first.alignment,
            first.role(),
        )
        .unwrap();
    let identity = allocation.managed_owner().unwrap().identity();
    assert!(
        providers[1]
            .allocate_workspace(nxrt_ep_api::CapacityRange::exact(8), 4, first.role())
            .is_err(),
        "a second active lane must not execute without its own grant"
    );
    let input64 = Owned::f64(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let input32 = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let mut output64 = Owned::zeros(DataType::Float64, &[2]);
    let mut output32 = Owned::zeros_f32(&[2]);
    let workspace = Some(WorkspaceView::new(
        DevicePtrMut(allocation.as_mut_ptr()),
        allocation.len(),
    ));
    kernels[0]
        .execute_in_context(
            &[input64.view()],
            &mut [output64.view_mut()],
            nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
        )
        .unwrap();
    providers[0].deallocate_workspace(allocation).unwrap();
    let calls = (books.claims(), books.releases());
    for iteration in 0..4096 {
        let (provider, kernel) = (&providers[iteration % 2], &kernels[iteration % 2]);
        let (input, output) = if iteration % 2 == 0 {
            (&input64, &mut output64)
        } else {
            (&input32, &mut output32)
        };
        let request = kernel
            .workspace_requirement(&[TensorMetadata::new(input.dtype, &input.shape, true)], &[])
            .unwrap()
            .require_ready()
            .unwrap();
        let mut allocation = provider
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((request.capacity.minimum() as usize) as u64),
                request.alignment,
                request.role(),
            )
            .unwrap();
        assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
        let workspace = Some(WorkspaceView::new(
            DevicePtrMut(allocation.as_mut_ptr()),
            allocation.len(),
        ));
        kernel
            .execute_in_context(
                &[input.view()],
                &mut [output.view_mut()],
                nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
            )
            .unwrap();
        provider.deallocate_workspace(allocation).unwrap();
    }
    assert_eq!(output64.to_f64(), [6., 15.]);
    assert_eq!(output32.to_f32(), [6., 15.]);
    assert_eq!((books.claims(), books.releases()), calls);
    assert_eq!(books.used(Tier::Host), 16);
    assert_eq!(manager.process_used(Tier::Host), 16);
    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
    drop(kernels);
    drop(providers);
    pool.trim_idle(16).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn lowered_matmul_shares_funded_weights_across_variants_and_reclaims_under_pressure() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    const CAPACITY: u64 = 1 << 20;
    let books = RecordingGovernor::new_host(CAPACITY);
    let resources =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes
        .insert("equation".into(), Attribute::String(b"ik,jk->ij".to_vec()));
    let mut first = provider
        .get_kernel(&node, &[vec![2, 3], vec![2, 3]], 29)
        .unwrap();
    first.set_constant_inputs(&[false, true]);
    let b = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let run = |kernel: &dyn Kernel, rows| {
        let a = Owned::f32(&[rows, 3], &vec![1.; rows * 3]);
        let mut output = Owned::zeros_f32(&[rows, 2]);
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), [6., 15.].repeat(rows));
    };
    run(first.as_ref(), 2);
    let bytes = books.used(Tier::Host);
    assert!(
        bytes >= 24,
        "the lowered strided constant must own a real Host grant"
    );
    let mut peer = provider
        .get_kernel(&node, &[vec![4, 3], vec![2, 3]], 29)
        .unwrap();
    peer.set_constant_inputs(&[false, true]);
    assert!(
        peer.adopt_shareable_constant_state(first.shareable_constant_state().unwrap())
            .unwrap()
    );
    let calls = (books.claims(), books.releases());
    for iteration in 0..4096 {
        if iteration % 2 == 0 {
            run(first.as_ref(), 2);
        } else {
            run(peer.as_ref(), 4);
        }
    }
    assert_eq!(
        books.used(Tier::Host),
        bytes,
        "shape variants must share the same payload"
    );
    assert_eq!(
        (books.claims(), books.releases()),
        calls,
        "warm lowered weights must not call the issuer"
    );
    let pressure = books
        .reserve(Tier::Host, CAPACITY, MemoryRole::KvCache, HolderId::new(7))
        .unwrap();
    assert_eq!(
        books.used(Tier::Host),
        CAPACITY,
        "idle derived weights must yield to real Host pressure"
    );
    drop(pressure);
    assert_eq!(books.used(Tier::Host), 0);
    run(peer.as_ref(), 4);
    assert_eq!(books.used(Tier::Host), bytes);
    assert!(
        books.claims() > calls.0,
        "execution must re-admit reclaimed backing"
    );
    drop(first);
    assert_eq!(
        books.used(Tier::Host),
        bytes,
        "a surviving variant still owns the node preparation"
    );
    drop(peer);
    drop(provider);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn lowered_matmul_rejects_actual_quota_refusal_and_foreign_constant_state() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let books = RecordingGovernor::new_host(0);
    let resources =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap();
    let provider =
        crate::CpuExecutionProvider::initialized_with_resources(resources.clone()).unwrap();
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes
        .insert("equation".into(), Attribute::String(b"ik,jk->ij".to_vec()));
    let mut kernel = provider
        .get_kernel(&node, &[vec![2, 3], vec![2, 3]], 29)
        .unwrap();
    kernel.set_constant_inputs(&[false, true]);
    let a = Owned::f32(&[2, 3], &[1.; 6]);
    let b = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let mut output = Owned::f32(&[2, 2], &[73.; 4]);
    let error = kernel
        .execute_prepared(&[a.view(), b.view()], &mut [output.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("MatMul constant B widening admission") && error.contains("host"),
        "{error}"
    );
    assert_eq!(output.to_f32(), [73.; 4]);
    assert!(books.claims() > 0);
    assert_eq!(books.used(Tier::Host), 0);
    let state = kernel.shareable_constant_state().unwrap();
    let mut wrong_flags =
        EinsumFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
            .create(&node, &[vec![2, 3], vec![2, 3]])
            .unwrap();
    wrong_flags.set_constant_inputs(&[true, false]);
    assert!(
        wrong_flags
            .adopt_shareable_constant_state(state.clone())
            .unwrap_err()
            .to_string()
            .contains("constant flags")
    );
    let foreign =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(14)), Default::default())
            .unwrap();
    let mut foreign = EinsumFactory::new(foreign, crate::backend::CpuBackend::from_env().unwrap())
        .create(&node, &[vec![2, 3], vec![2, 3]])
        .unwrap();
    foreign.set_constant_inputs(&[false, true]);
    let error = foreign
        .adopt_shareable_constant_state(state)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Einsum lowered MatMul")
            && error.contains("different derived-weight grant source"),
        "{error}"
    );
}

#[test]
fn lowered_matmul_reuses_funded_original_view_materializations() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    let books = RecordingGovernor::new_host(1 << 20);
    let resources =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes.insert(
        "equation".into(),
        Attribute::String(b"abxy,cdxy->dcab".to_vec()),
    );
    let shapes = [vec![2, 2, 3, 3], vec![2, 2, 3, 3]];
    let mut kernel = provider.get_kernel(&node, &shapes, 29).unwrap();
    kernel.set_constant_inputs(&[false, true]);
    let a = Owned::f32(&shapes[0], &[1.; 36]);
    let b = Owned::f32(&shapes[1], &[1.; 36]);
    let mut output = Owned::zeros_f32(&[2, 2, 2, 2]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [output.view_mut()])
        .unwrap();
    let held = books.used(Tier::Host);
    assert!(
        held >= 144,
        "the original constant conversion must carry a real grant"
    );
    let calls = (books.claims(), books.releases());
    for _ in 0..4096 {
        kernel
            .execute_prepared(&[a.view(), b.view()], &mut [output.view_mut()])
            .unwrap();
    }
    assert_eq!(output.to_f32(), [9.; 16]);
    assert_eq!(
        route(kernel.as_ref()),
        7,
        "this must execute the materialized route"
    );
    assert_eq!(
        (books.claims(), books.releases()),
        calls,
        "warm preparation must reuse its original-view owner without grant churn"
    );
    assert_eq!(books.used(Tier::Host), held);
    drop(kernel);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn empty_lowered_matmul_never_prepares_weights_or_issues_quota_calls() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_memory_governor::HolderId;
    let books = RecordingGovernor::new_host(0);
    let resources =
        CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
            .unwrap();
    let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes
        .insert("equation".into(), Attribute::String(b"ik,jk->ij".to_vec()));
    for dtype in [DataType::Float16, DataType::Float32] {
        let mut kernel = provider
            .get_kernel(&node, &[vec![0, 3], vec![2, 3]], 29)
            .unwrap();
        kernel.set_constant_inputs(&[false, true]);
        let a = Owned::zeros(dtype, &[0, 3]);
        let b = Owned::zeros(dtype, &[2, 3]);
        let mut output = Owned::zeros(dtype, &[0, 2]);
        let calls = (books.claims(), books.releases());
        kernel
            .execute(&[a.view(), b.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!((books.claims(), books.releases()), calls);
    }
}

#[test]
fn compiled_kernel_is_naturally_sync_without_an_unsafe_assertion() {
    fn assert_sync<T: Sync>() {}
    assert_sync::<EinsumKernel>();
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: got {actual}, expected {expected}, tolerance {tolerance}"
        );
    }
}

#[test]
fn benchmark_route_probe_reports_the_branch_that_executed() {
    let direct = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
    let mut output = Owned::zeros_f32(&[2, 2]);
    let route = benchmark_execute_route(
        &*direct,
        &[a.view(), b.view()],
        &mut [output.view_mut()],
        None,
    )
    .unwrap();
    assert_eq!(route, Some("matmul-direct"));
    assert_eq!(output.to_f32(), [4., 5., 10., 11.]);
}

#[test]
fn permutation_and_diagonal_are_zero_copy_views() {
    let permutation = kernel("abc->bca", &[vec![2, 3, 4]], ExecutionMode::Optimized);
    let input = Owned::f32(&[2, 3, 4], &(0..24).map(|x| x as f32).collect::<Vec<_>>());
    let specs = permutation
        .view_outputs(&[input.view()], &[vec![3, 4, 2]], 1)
        .expect("permutation must be a view");
    assert_eq!(specs[0].shape, [3, 4, 2]);
    assert_eq!(specs[0].strides, [4, 1, 12]);

    let diagonal = kernel("ii->i", &[vec![3, 3]], ExecutionMode::Optimized);
    let matrix = Owned::f32(&[3, 3], &(0..9).map(|x| x as f32).collect::<Vec<_>>());
    let specs = diagonal
        .view_outputs(&[matrix.view()], &[vec![3]], 1)
        .expect("diagonal must be a view");
    assert_eq!(specs[0].strides, [4]);

    let scalar = kernel("->", &[vec![]], ExecutionMode::Optimized);
    let value = Owned::f32(&[], &[7.5]);
    let specs = scalar
        .view_outputs(&[value.view()], &[vec![]], 1)
        .expect("rank-0 identity must be a view");
    assert!(specs[0].shape.is_empty());
    assert!(specs[0].strides.is_empty());
}

#[test]
fn reduction_elementwise_and_outer_product_follow_plan_mappings() {
    let reduce = kernel("ij->i", &[vec![2, 3]], ExecutionMode::Optimized);
    let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let mut out = Owned::zeros_f32(&[2]);
    reduce
        .execute_prepared(&[x.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), [6., 15.]);
    assert_eq!(route(&*reduce), 2);

    let outer = kernel("i,j->ij", &[vec![2], vec![3]], ExecutionMode::Optimized);
    let left = Owned::f32(&[2], &[2., 3.]);
    let right = Owned::f32(&[3], &[5., 7., 11.]);
    let mut out = Owned::zeros_f32(&[2, 3]);
    outer
        .execute_prepared(&[left.view(), right.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), [10., 14., 22., 15., 21., 33.]);
}

#[test]
fn gemm_and_transpose_required_bmm_use_matmul_lowering() {
    let gemm = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 0.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    gemm.execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), [4., 2., 10., 5.]);
    assert_eq!(route(&*gemm), 6);

    let bmm = kernel(
        "bik,bjk->bij",
        &[vec![2, 2, 3], vec![2, 4, 3]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f32(
        &[2, 2, 3],
        &[1., 2., 3., 4., 5., 6., 1., 0., 1., 2., 1., 0.],
    );
    let b = Owned::f32(
        &[2, 4, 3],
        &[
            1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1., 1., 2., 3., 3., 2., 1., 2., 0., 1., 0.,
            1., 2.,
        ],
    );
    let mut out = Owned::zeros_f32(&[2, 2, 4]);
    bmm.execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(
        out.to_f32(),
        [
            1., 2., 3., 6., 4., 5., 6., 15., 4., 4., 3., 2., 4., 8., 4., 1.
        ]
    );
    assert_eq!(route(&*bmm), 6);
}

#[test]
fn broadcast_bmm_rank_one_and_zero_dimensions_are_supported() {
    let bmm = kernel(
        "mk,...kn->...mn",
        &[vec![2, 3], vec![2, 3, 2]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(
        &[2, 3, 2],
        &[1., 0., 0., 1., 1., 0., 2., 1., 1., 0., 0., 2.],
    );
    let mut out = Owned::zeros_f32(&[2, 2, 2]);
    bmm.execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), [4., 2., 10., 5., 4., 7., 13., 16.]);

    let dot = kernel("i,i->", &[vec![3], vec![3]], ExecutionMode::Optimized);
    let x = Owned::f32(&[3], &[1., 2., 3.]);
    let y = Owned::f32(&[3], &[4., 5., 6.]);
    let mut scalar = Owned::zeros_f32(&[]);
    dot.execute_prepared(&[x.view(), y.view()], &mut [scalar.view_mut()])
        .unwrap();
    assert_eq!(scalar.to_f32(), [32.]);

    let zero = kernel(
        "ik,kj->ij",
        &[vec![0, 3], vec![3, 4]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f32(&[0, 3], &[]);
    let b = Owned::f32(&[3, 4], &[1.; 12]);
    let mut out = Owned::zeros_f32(&[0, 4]);
    zero.execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert!(out.to_f32().is_empty());
}

#[test]
fn multi_axis_output_permutation_and_diagonal_contraction_are_correct() {
    let multi = kernel(
        "abxy,xycd->dcab",
        &[vec![2, 1, 2, 2], vec![2, 2, 2, 2]],
        ExecutionMode::Optimized,
    );
    let left = Owned::f32(&[2, 1, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let right = Owned::f32(
        &[2, 2, 2, 2],
        &[
            1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.,
        ],
    );
    let mut out = Owned::zeros_f32(&[2, 2, 2, 1]);
    multi
        .execute_prepared(&[left.view(), right.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(
        out.to_f32(),
        [90., 202., 110., 254., 100., 228., 120., 280.]
    );
    assert_eq!(route(&*multi), 7);

    let diagonal = kernel(
        "iik,kj->ij",
        &[vec![2, 2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let left = Owned::f32(
        &[2, 2, 3],
        &[1., 2., 3., 99., 99., 99., 99., 99., 99., 4., 5., 6.],
    );
    let right = Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    diagonal
        .execute_prepared(&[left.view(), right.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), [4., 5., 10., 11.]);

    // The output permutation forces the materialized fallback while the
    // left operand has an inserted broadcast batch axis. Its materialized
    // shape must retain batch=1 rather than pretending it owns the resolved
    // batch=3 storage.
    let equation = "abxy,...xycd->d...cab";
    let shapes = [vec![2, 1, 2, 2], vec![3, 2, 2, 2, 2]];
    let broadcasted = kernel(equation, &shapes, ExecutionMode::Optimized);
    let oracle = kernel(equation, &shapes, ExecutionMode::Oracle);
    let left = Owned::f32(&shapes[0], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let right = Owned::f32(
        &shapes[1],
        &(1..=48).map(|value| value as f32 / 8.0).collect::<Vec<_>>(),
    );
    let mut actual = Owned::zeros_f32(&[2, 3, 2, 2, 1]);
    let mut expected = Owned::zeros_f32(&[2, 3, 2, 2, 1]);
    broadcasted
        .execute_prepared(&[left.view(), right.view()], &mut [actual.view_mut()])
        .unwrap();
    oracle
        .execute_prepared(&[left.view(), right.view()], &mut [expected.view_mut()])
        .unwrap();
    assert_close(&actual.to_f32(), &expected.to_f32(), 1e-5);
    assert_eq!(route(&*broadcasted), 7);
}

#[test]
fn lowered_half_matmul_refines_and_borrows_the_complete_operation_lane() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let kernel = kernel(
                "ik,kj->ij",
                &[vec![2, 3], vec![3, 2]],
                ExecutionMode::Optimized,
            );
            let a = Owned::f16(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
            let b = Owned::f16(&[3, 2], &[1., 0., 0., 1., 1., 0.]);
            let mut y = Owned::f16(&[2, 2], &[19.; 4]);
            let metadata = [
                TensorMetadata::new(DataType::Float16, &[2, 3], true),
                TensorMetadata::new(DataType::Float16, &[3, 2], true),
            ];
            let preparation = kernel.workspace_requirement(&metadata, &[]).unwrap();
            assert_eq!(preparation, nxrt_ep_api::WorkspacePreparation::Deferred);
            let requirement = kernel
                .workspace_requirement_for_execution(
                    &[a.view(), b.view()],
                    &[y.view_mut()],
                    &metadata,
                    &[],
                    Some(preparation),
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(requirement.capacity.minimum(), 64);
            let mut backing = [0u128; 4];
            let short = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 63);
            assert!(
                kernel
                    .execute_in_context(
                        &[a.view(), b.view()],
                        &mut [y.view_mut()],
                        nxrt_ep_api::resources::KernelExecutionContext::new(Some(short), None)
                    )
                    .is_err()
            );
            assert_eq!(y.to_f16_as_f32(), vec![19.; 4]);
            let full = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 64);
            for _ in 0..2 {
                kernel
                    .execute_in_context(
                        &[a.view(), b.view()],
                        &mut [y.view_mut()],
                        nxrt_ep_api::resources::KernelExecutionContext::new(Some(full), None),
                    )
                    .unwrap();
                assert_eq!(y.to_f16_as_f32(), vec![4., 2., 10., 5.]);
                assert_eq!(
                    benchmark_last_workspace_bytes(&*kernel),
                    Some(64),
                    "nested half result and scratch report the complete selected layout"
                );
                assert_eq!(
                    route(&*kernel),
                    (EinsumRoute::MatMulDirect.telemetry_index() + 1) as u8
                );
            }
        });
}

#[test]
fn lowered_f32_direct_reports_the_selected_operation_phase() {
    let kernel = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f32(&[2, 3], &[1.; 6]);
    let b = Owned::f32(&[3, 2], &[1.; 6]);
    let mut y = Owned::zeros_f32(&[2, 2]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
        .unwrap();
    assert_eq!(y.to_f32(), [3.; 4]);
    assert_eq!(
        route(&*kernel),
        (EinsumRoute::MatMulDirect.telemetry_index() + 1) as u8
    );
    let phase =
        OperationPlan::f32_shapes(&[2, 3], &[3, 2], crate::backend::CpuBackend::detect()).unwrap();
    assert_eq!(
        benchmark_last_workspace_bytes(&*kernel),
        Some(phase.requirement().capacity.preferred() as usize)
    );
}

#[test]
fn lowered_half_alias_keeps_the_materialized_f32_accumulator_bound() {
    let kernel = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f16(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f16(&[3, 2], &[1., 0., 0., 1., 1., 0.]);
    let av = a.view();
    let mut output = TensorMut::new(
        DevicePtrMut(av.data.0.cast_mut()),
        DataType::Float16,
        &[2, 2],
        &[2, 1],
        av.device,
    );
    let metadata = [
        TensorMetadata::new(DataType::Float16, &[2, 3], true),
        TensorMetadata::new(DataType::Float16, &[3, 2], true),
    ];
    let preparation = kernel.workspace_requirement(&metadata, &[]).unwrap();
    let requirement = kernel
        .workspace_requirement_for_execution(
            &[av, b.view()],
            std::slice::from_ref(&output),
            &metadata,
            &[],
            Some(preparation),
        )
        .unwrap()
        .require_ready()
        .unwrap();
    assert_eq!(
        requirement.capacity.minimum(),
        16,
        "alias route still computes into the original f32 canonical accumulator"
    );
    let mut backing = [0u128; 1];
    let workspace = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 16);
    kernel
        .execute_in_context(
            &[av, b.view()],
            std::slice::from_mut(&mut output),
            nxrt_ep_api::resources::KernelExecutionContext::new(Some(workspace), None),
        )
        .unwrap();
    assert_eq!(a.to_f16_as_f32(), vec![4., 2., 10., 5., 5., 6.]);
    assert_eq!(
        route(&*kernel),
        (EinsumRoute::MatMulMaterialized.telemetry_index() + 1) as u8
    );
}

#[test]
fn float16_and_noncontiguous_inputs_match_expected_values() {
    let gemm = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f16(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f16(&[3, 2], &[1., 0., 0., 1., 1., 0.]);
    let mut out = Owned::zeros(DataType::Float16, &[2, 2]);
    gemm.execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_close(&out.to_f16_as_f32(), &[4., 2., 10., 5.], 0.05);

    let reduce = kernel("ij->i", &[vec![2, 3]], ExecutionMode::Optimized);
    let mut reduced = Owned::zeros(DataType::Float16, &[2]);
    reduce
        .execute_prepared(&[a.view()], &mut [reduced.view_mut()])
        .unwrap();
    assert_close(&reduced.to_f16_as_f32(), &[6., 15.], 0.05);

    let transpose = kernel("ij->ji", &[vec![2, 3]], ExecutionMode::Optimized);
    let mut transposed = Owned::zeros(DataType::Float16, &[3, 2]);
    transpose
        .execute_prepared(&[a.view()], &mut [transposed.view_mut()])
        .unwrap();
    assert_eq!(
        transposed.to_u16_bits(),
        [
            a.to_u16_bits()[0],
            a.to_u16_bits()[3],
            a.to_u16_bits()[1],
            a.to_u16_bits()[4],
            a.to_u16_bits()[2],
            a.to_u16_bits()[5],
        ],
        "view/copy semantics must preserve Float16 payload bits exactly"
    );

    let noncontiguous = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f32(&[3, 2], &[1., 4., 2., 5., 3., 6.]).with_view(&[2, 3], &[1, 2]);
    let b = Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 0.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    noncontiguous
        .execute_prepared(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
    assert_eq!(out.to_f32(), [4., 2., 10., 5.]);
}

#[test]
fn compute_fallback_is_alias_safe() {
    let permutation_kernel = kernel("ij->ji", &[vec![2, 2]], ExecutionMode::Optimized);
    let mut tensor = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
    let shape = tensor.shape.clone();
    let strides = tensor.strides.clone();
    let ptr = tensor.bytes.as_mut_ptr();
    let input = TensorView::new(
        nxrt_ep_api::DevicePtr(ptr.cast_const().cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let output_shape = [2usize, 2];
    let output_strides = [2i64, 1];
    let mut output = TensorMut::new(
        DevicePtrMut(ptr.cast()),
        DataType::Float32,
        &output_shape,
        &output_strides,
        DeviceId::cpu(),
    );
    permutation_kernel
        .execute_prepared(&[input], std::slice::from_mut(&mut output))
        .unwrap();
    tensor.shape = shape;
    tensor.strides = strides;
    assert_eq!(tensor.to_f32(), [1., 3., 2., 4.]);

    let gemm = kernel(
        "ik,kj->ij",
        &[vec![2, 2], vec![2, 2]],
        ExecutionMode::Optimized,
    );
    let mut left = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
    let right = Owned::f32(&[2, 2], &[2., 0., 0., 3.]);
    let left_shape = left.shape.clone();
    let left_strides = left.strides.clone();
    let left_ptr = left.bytes.as_mut_ptr();
    let left_input = TensorView::new(
        nxrt_ep_api::DevicePtr(left_ptr.cast_const().cast()),
        DataType::Float32,
        &left_shape,
        &left_strides,
        DeviceId::cpu(),
    );
    let mut aliased_output = TensorMut::new(
        DevicePtrMut(left_ptr.cast()),
        DataType::Float32,
        &left_shape,
        &left_strides,
        DeviceId::cpu(),
    );
    gemm.execute_prepared(
        &[left_input, right.view()],
        std::slice::from_mut(&mut aliased_output),
    )
    .unwrap();
    assert_eq!(left.to_f32(), [2., 6., 6., 12.]);
    assert_eq!(route(&*gemm), 7);
}

#[test]
fn generic_native_is_alias_safe_and_reads_negative_strides() {
    let generic = kernel("ij->ji", &[vec![2, 2]], EinsumExecutionMode::GenericNative);
    let mut tensor = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
    let shape = tensor.shape.clone();
    let strides = tensor.strides.clone();
    let pointer = tensor.bytes.as_mut_ptr();
    let input = TensorView::new(
        nxrt_ep_api::DevicePtr(pointer.cast_const().cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    let mut output = TensorMut::new(
        DevicePtrMut(pointer.cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    );
    generic
        .execute_prepared(&[input], std::slice::from_mut(&mut output))
        .unwrap();
    assert_eq!(tensor.to_f32(), [1., 3., 2., 4.]);
    assert_eq!(route(&*generic), 3);

    let reverse = kernel("i->i", &[vec![3]], EinsumExecutionMode::GenericNative);
    let storage = Owned::f32(&[3], &[1., 2., 3.]);
    let reverse_shape = [3usize];
    let reverse_strides = [-1i64];
    let reversed = TensorView::new(
        nxrt_ep_api::DevicePtr(storage.bytes.as_ptr().cast()),
        DataType::Float32,
        &reverse_shape,
        &reverse_strides,
        DeviceId::cpu(),
    )
    .with_byte_offset(2 * std::mem::size_of::<f32>());
    let mut output = Owned::zeros_f32(&[3]);
    reverse
        .execute_prepared(&[reversed], &mut [output.view_mut()])
        .unwrap();
    assert_eq!(output.to_f32(), [3., 2., 1.]);
}

#[test]
fn empty_integer_reduction_is_zero_and_validation_failure_is_transactional() {
    let reduction = kernel("i->", &[vec![0]], EinsumExecutionMode::GenericNative);
    let input = Owned::i32(&[0], &[]);
    let mut output = Owned::zeros(DataType::Int32, &[]);
    reduction
        .execute_prepared(&[input.view()], &mut [output.view_mut()])
        .unwrap();
    assert_eq!(output.to_i32(), [0]);

    let identity = kernel("i->i", &[vec![2]], EinsumExecutionMode::GenericNative);
    let input = Owned::i32(&[2], &[7, 11]);
    let mut output = Owned::f32(&[2], &[123.0, 456.0]);
    let before = output.bytes.clone();
    let error = identity
        .execute_prepared(&[input.view()], &mut [output.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(error.contains("output dtype"), "{error}");
    assert_eq!(
        output.bytes, before,
        "validation errors must not partially modify the output"
    );
}

#[test]
fn oracle_mode_is_high_precision_and_non_vacuously_selected() {
    let optimized = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let oracle_kernel = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Oracle,
    );
    let a = Owned::f32(&[2, 3], &[1e10, 1., -1e10, 3., 4., 5.]);
    let b = Owned::f32(&[3, 2], &[1., 2., 1., 1., 1., 0.]);
    let mut fast = Owned::zeros_f32(&[2, 2]);
    let mut oracle = Owned::zeros_f32(&[2, 2]);
    optimized
        .execute_prepared(&[a.view(), b.view()], &mut [fast.view_mut()])
        .unwrap();
    oracle_kernel
        .execute_prepared(&[a.view(), b.view()], &mut [oracle.view_mut()])
        .unwrap();
    assert_eq!(route(&*optimized), 6);
    assert_eq!(route(&*oracle_kernel), 9);
    assert_eq!(oracle.to_f32(), [1., 2e10, 12., 10.]);
    assert_close(&fast.to_f32(), &oracle.to_f32(), 1024.0);
}

fn einsum_graph_with_equation(
    dtype: DataType,
    equation: &str,
    output_shape: &[usize],
) -> FrozenGraph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let left = graph.create_named_value("A", dtype, static_shape([2, 3]));
    let right = graph.create_named_value("B", dtype, static_shape([3, 2]));
    let output = graph.create_named_value("C", dtype, static_shape(output_shape.iter().copied()));
    graph.add_input(left);
    graph.add_input(right);
    let mut node = Node::new(
        NodeId(0),
        "Einsum",
        vec![Some(left), Some(right)],
        vec![output],
    );
    node.attributes.insert(
        "equation".into(),
        Attribute::String(equation.as_bytes().to_vec()),
    );
    graph.insert_node(node);
    graph.add_output(output);
    FrozenGraph::build(graph).unwrap()
}

fn einsum_graph(dtype: DataType) -> FrozenGraph {
    einsum_graph_with_equation(dtype, "ik,kj->ij", &[2, 2])
}

#[test]
fn provider_placement_reaches_native_einsum_dtypes() {
    let provider = crate::CpuExecutionProvider::new().unwrap();

    for dtype in [DataType::Float32, DataType::Float16] {
        let frozen = einsum_graph(dtype);
        let view = frozen.view();
        let node_index = view.nodes().next().expect("one Einsum node");
        let support = provider.supports_node(&view, node_index, 29);
        assert!(
            support.is_supported(),
            "{dtype:?} Einsum must be reachable through normal provider placement: {support:?}"
        );
        let claims = OrtGraphView::new(&view)
            .query_capabilities(&provider)
            .unwrap();
        assert_eq!(
            claims.len(),
            1,
            "{dtype:?} Einsum must produce one non-vacuous provider capability"
        );
        let kernel = provider
            .get_kernel(view.node(node_index), &[vec![2, 3], vec![3, 2]], 29)
            .unwrap();
        let (left, right) = match dtype {
            DataType::Float32 => (
                Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]),
                Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 0.]),
            ),
            DataType::Float16 => (
                Owned::f16(&[2, 3], &[1., 2., 3., 4., 5., 6.]),
                Owned::f16(&[3, 2], &[1., 0., 0., 1., 1., 0.]),
            ),
            _ => unreachable!(),
        };
        let mut output = Owned::zeros(dtype, &[2, 2]);
        kernel
            .execute_prepared(&[left.view(), right.view()], &mut [output.view_mut()])
            .unwrap();
        let actual = match dtype {
            DataType::Float32 => output.to_f32(),
            DataType::Float16 => output.to_f16_as_f32(),
            _ => unreachable!(),
        };
        assert_close(&actual, &[4., 2., 10., 5.], 0.05);
    }

    let frozen = einsum_graph(DataType::BFloat16);
    let view = frozen.view();
    let node_index = view.nodes().next().expect("one Einsum node");
    let support = provider.supports_node(&view, node_index, 29);
    assert!(
        support.is_supported(),
        "BFloat16 must use the native executable-dtype policy: {support:?}"
    );
    assert_eq!(
        OrtGraphView::new(&view)
            .query_capabilities(&provider)
            .unwrap()
            .len(),
        1,
        "BFloat16 Einsum must reach native provider placement"
    );
}

#[test]
fn mixed_case_implicit_equation_reaches_cpu_placement_and_executes() {
    let provider = crate::CpuExecutionProvider::new().unwrap();
    let frozen = einsum_graph_with_equation(DataType::Float32, "Za,aB", &[2, 2]);
    let view = frozen.view();
    let node_index = view.nodes().next().expect("one Einsum node");
    let support = provider.supports_node(&view, node_index, 29);
    assert!(
        support.is_supported(),
        "mixed-case Einsum must be claimable: {support:?}"
    );
    assert_eq!(
        OrtGraphView::new(&view)
            .query_capabilities(&provider)
            .unwrap()
            .len(),
        1
    );
    let kernel = provider
        .get_kernel(view.node(node_index), &[vec![2, 3], vec![3, 2]], 29)
        .unwrap();
    let left = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let right = Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 0.]);
    let mut output = Owned::zeros_f32(&[2, 2]);
    kernel
        .execute_prepared(&[left.view(), right.view()], &mut [output.view_mut()])
        .unwrap();
    assert_eq!(
        output.to_f32(),
        [4., 10., 2., 5.],
        "implicit ASCII output order is [B, Z], the transpose of [Z, B]"
    );
}

#[test]
fn general_contractions_and_planner_fallback_execute_natively() {
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes.insert(
        "equation".into(),
        Attribute::String(b"ij,jk,kl->il".to_vec()),
    );
    let shapes = [
        static_shape([2, 3]),
        static_shape([3, 2]),
        static_shape([2, 2]),
    ];
    let dtypes = [DataType::Float32; 3];
    assert!(unsupported_reason_for_opset(&node, 12, &shapes, &dtypes).is_none());

    let provider = crate::CpuExecutionProvider::new().unwrap();
    let support = provider.supports_op(
        &node,
        29,
        &shapes,
        &dtypes,
        &[
            nxrt_ir::TensorLayout::contiguous(),
            nxrt_ir::TensorLayout::contiguous(),
            nxrt_ir::TensorLayout::contiguous(),
        ],
    );
    assert!(support.is_supported(), "{:?}", support.reason());
    let contraction = provider
        .get_kernel(&node, &[vec![2, 3], vec![3, 2], vec![2, 2]], 29)
        .expect("general contraction compiles");
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = Owned::f32(&[3, 2], &[1., 0., 0., 1., 1., 1.]);
    let c = Owned::f32(&[2, 2], &[2., 0., 0., 3.]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    contraction
        .execute_prepared(&[a.view(), b.view(), c.view()], &mut [out.view_mut()])
        .expect("general contraction executes");
    assert_eq!(out.to_f32(), [8., 15., 20., 33.]);
    assert_eq!(route(&*contraction), 4);

    let mut mixed = Node::new(NodeId(1), "Einsum", vec![], vec![]);
    mixed
        .attributes
        .insert("equation".into(), Attribute::String(b"aik,kj->ij".to_vec()));
    let mixed_shapes = [static_shape([7, 2, 3]), static_shape([3, 4])];
    let mixed_dtypes = [DataType::Float16; 2];
    assert!(unsupported_reason_for_opset(&mixed, 12, &mixed_shapes, &mixed_dtypes).is_none());
    EinsumFactory::default()
        .create(&mixed, &[vec![7, 2, 3], vec![3, 4]])
        .expect("mixed local reduction compiles");

    let arity = 128;
    let equation = format!(
        "{}->",
        std::iter::repeat_n("i", arity)
            .collect::<Vec<_>>()
            .join(",")
    );
    let mut large = Node::new(NodeId(2), "Einsum", vec![], vec![]);
    large
        .attributes
        .insert("equation".into(), Attribute::String(equation.into_bytes()));
    let shapes = vec![static_shape([1]); arity];
    let dtypes = vec![DataType::Float32; arity];
    assert!(unsupported_reason_for_opset(&large, 12, &shapes, &dtypes).is_none());
    let kernel = EinsumFactory::with_execution_mode(
        CpuMemoryResources::default(),
        EinsumExecutionMode::Optimized,
        crate::backend::CpuBackend::from_env().unwrap(),
    )
    .create(&large, &vec![vec![1]; arity])
    .expect("planner fallback compiles");
    let operands = (0..arity)
        .map(|_| Owned::f32(&[1], &[1.0]))
        .collect::<Vec<_>>();
    let views = operands.iter().map(Owned::view).collect::<Vec<_>>();
    let mut output = Owned::zeros_f32(&[]);
    kernel
        .execute_prepared(&views, &mut [output.view_mut()])
        .expect("128-input GenericNative fallback executes");
    assert_eq!(output.to_f32(), [1.0]);
    assert_eq!(route(&*kernel), 3);
}

#[test]
fn contraction_tree_boundary_counts_slots_without_publication_scratch() {
    const ROWS: usize = 4094;
    const COLUMNS: usize = 2048;
    const OUTPUT_BYTES: usize = ROWS * COLUMNS * std::mem::size_of::<f32>();
    const RETAINED_SLOT_BYTES: usize = COLUMNS * std::mem::size_of::<f32>();
    const EXPECTED_WORKSPACE_BYTES: usize = OUTPUT_BYTES + RETAINED_SLOT_BYTES;

    assert_eq!(EXPECTED_WORKSPACE_BYTES, EINSUM_TREE_WORKSPACE_LIMIT - 8192);

    let retention = CpuCacheRetention::default();
    let kernel = kernel_with_retention(
        "ab,bc,cd->ad",
        &[vec![ROWS, 1], vec![1, 1], vec![1, COLUMNS]],
        ExecutionMode::Optimized,
        retention.clone(),
    );
    let left = Owned::f32(&[ROWS, 1], &vec![1.0; ROWS]);
    let middle = Owned::f32(&[1, 1], &[1.0]);
    let right = Owned::f32(&[1, COLUMNS], &vec![1.0; COLUMNS]);
    let mut output = Owned::zeros_f32(&[ROWS, COLUMNS]);
    kernel
        .execute_prepared(
            &[left.view(), middle.view(), right.view()],
            &mut [output.view_mut()],
        )
        .expect("the admitted near-limit contraction tree executes");

    assert_eq!(route(&*kernel), 4);
    assert_eq!(
        benchmark_last_workspace_bytes(&*kernel),
        Some(EXPECTED_WORKSPACE_BYTES),
        "telemetry must count the final accumulator plus the retained temporary-slot capacity"
    );
    assert_eq!(
        kernel
            .workspace_requirement(
                &[left.view(), middle.view(), right.view()].map(|input| TensorMetadata::new(
                    input.dtype,
                    input.shape,
                    true
                )),
                &[]
            )
            .unwrap()
            .require_ready()
            .unwrap(),
        WorkspaceRequirement::NONE,
        "successful trees need no second publication accumulator"
    );
    assert_eq!(
        f32::from_ne_bytes(output.bytes[..4].try_into().unwrap()),
        1.0
    );
    assert_eq!(
        f32::from_ne_bytes(output.bytes[output.bytes.len() - 4..].try_into().unwrap()),
        1.0
    );
}

#[test]
fn claim_and_factory_resolve_einsum_schema_before_backend_dtype_support() {
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes
        .insert("equation".into(), Attribute::String(b"i->i".to_vec()));
    let shape = [static_shape([2])];

    let opset11 =
        unsupported_reason_for_opset(&node, 11, &shape, &[DataType::Float32]).expect("must reject");
    assert!(opset11.contains("predates Einsum-12"), "{opset11}");

    let opset27 = unsupported_reason_for_opset(&node, 27, &shape, &[DataType::BFloat16])
        .expect("must reject");
    assert!(opset27.contains("not admitted by Einsum-12"), "{opset27}");

    assert!(unsupported_reason_for_opset(&node, 28, &shape, &[DataType::BFloat16]).is_none());

    node.version = Some(28);
    EinsumFactory::default()
        .create(&node, &[vec![2]])
        .expect("shape-only factory accepts an Einsum-28 semantic plan");
}

#[test]
fn runtime_shape_and_dtype_errors_are_actionable() {
    let shape_kernel = kernel(
        "ik,kj->ij",
        &[vec![2, 3], vec![3, 2]],
        ExecutionMode::Optimized,
    );
    let a = Owned::f32(&[2, 3], &[1.; 6]);
    let b = Owned::f32(&[4, 2], &[1.; 8]);
    let mut out = Owned::zeros_f32(&[2, 2]);
    let error = shape_kernel
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("runtime shape validation failed"),
        "unexpected error: {error}"
    );
    assert!(
        error.contains("input #1") || error.contains("label `k`"),
        "error did not identify the rejected operand/axis: {error}"
    );

    let int_shape = vec![Dim::Static(2)];
    let mut node = Node::new(NodeId(0), "Einsum", vec![], vec![]);
    node.attributes
        .insert("equation".into(), Attribute::String(b"i->i".to_vec()));
    assert!(unsupported_reason_for_opset(&node, 12, &[int_shape], &[DataType::Int32]).is_none());

    let direct = kernel("i->i", &[vec![2]], ExecutionMode::GenericNative);
    let input = Owned::bf16(&[2], &[1.0, 2.0]);
    let mut output = Owned::zeros(DataType::BFloat16, &[2]);
    direct
        .execute_prepared(&[input.view()], &mut [output.view_mut()])
        .expect("native Einsum-12 BFloat16 executes");
    assert_eq!(output.to_u16_bits(), input.to_u16_bits());

    let bf16 = kernel_for_opset("i->i", &[vec![2]], 28, EinsumExecutionMode::GenericNative);
    let mut output = Owned::zeros(DataType::BFloat16, &[2]);
    bf16.execute_prepared(&[input.view()], &mut [output.view_mut()])
        .expect("Einsum-28 BFloat16 executes");
    assert_eq!(output.to_u16_bits(), input.to_u16_bits());
}
