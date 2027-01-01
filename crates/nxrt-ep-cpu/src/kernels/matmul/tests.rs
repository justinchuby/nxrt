use super::*;
// Mixed Gemm storage is an ORT-bridge contract. Test its underlying
// factory directly while exercising native dispatch for the other ops.
fn mixed_projection_kernel(
    provider: &crate::CpuExecutionProvider,
    resources: &CpuMemoryResources,
    node: &nxrt_ir::Node,
    shapes: &[Vec<usize>],
) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
    use nxrt_ep_api::{ExecutionProvider, KernelFactory};
    if node.op_type == "Gemm" {
        let mut legacy = node.clone();
        legacy.version = Some(17);
        return crate::kernels::gemm::GemmFactory::new(resources.clone(), provider.backend())
            .create(&legacy, shapes);
    }
    provider.get_kernel(node, shapes, if node.is_default_domain() { 29 } else { 1 })
}

use crate::kernels::testutil::Owned;
use crate::kernels::testutil::PreparedTestKernel;

fn two_ulp_projection_fixture() -> (Vec<f32>, Vec<f32>) {
    // Minimized from a rejected public BlockQuantizedMatMul run: changing
    // the K reduction to 16 lanes tied two logits and flipped the argmax.
    // The other two rows exercise the four-output native micro-tile.
    const K: usize = 1024;
    let mut weights = vec![0.0f32; 4 * K];
    for (row, feature) in [178usize, 1301].into_iter().enumerate() {
        let mut state = 0x7a63_51d9u32 ^ 2048u32.rotate_left(9) ^ K as u32;
        let next = |state: &mut u32| {
            *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *state
        };
        for _ in 0..feature * (K / 32) * 17 {
            next(&mut state);
        }
        for block in 0..K / 32 {
            let mut packed = [0u8; 17];
            packed[0] = 125 + ((next(&mut state) >> 28) % 3) as u8;
            for byte in &mut packed[1..] {
                *byte = (next(&mut state) >> 24) as u8;
            }
            let scale = nxrt_ep_ops::block_dequant::decode_e8m0_scale(packed[0]);
            for j in 0..16 {
                let start = row * K + block * 32;
                weights[start + j] = nxrt_ep_ops::block_dequant::decode_e2m1(packed[1 + j]) * scale;
                weights[start + j + 16] =
                    nxrt_ep_ops::block_dequant::decode_e2m1(packed[1 + j] >> 4) * scale;
            }
        }
    }
    let input: Vec<f32> = (0..K)
        .map(|p| ((10 * K + p) % 31) as f32 / 1000. - 0.015)
        .collect();
    (weights, input)
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn provider_decode_uses_only_final_transpose_before_and_after_source_reclamation() {
    if retention_control_in_child(
        "kernels::matmul::tests::provider_decode_uses_only_final_transpose_before_and_after_source_reclamation",
        Some("auto"),
    ) {
        return;
    }
    use crate::kernels::testutil::RecordingGovernor;

    use nxrt_ir::{Attribute, NodeId};
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    for prefill in [false, true] {
        for op in ["MatMul", "FusedMatMulBias", "FusedGemm", "Gemm"] {
            let gemm = op == "Gemm";
            let fused = op.starts_with("Fused");
            let books = RecordingGovernor::new(if prefill { 48 } else { 24 });
            let resources =
                CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
                    .unwrap();
            let provider = crate::CpuExecutionProvider::with_resources(resources.clone()).unwrap();
            assert_eq!(provider.backend(), CpuBackend::Accelerate);
            let mut node =
                crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
            if fused {
                node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            }
            if gemm {
                node.attributes.insert("transB".into(), Attribute::Int(1));
            }
            let shape = if gemm { vec![2, 3] } else { vec![3, 2] };
            let b = Owned::bf16(&shape, &[0.5; 6]);
            let bias = Owned::f32(&[2], &[0.125; 2]);
            let make = |rows| {
                let mut kernel = mixed_projection_kernel(
                    &provider,
                    &resources,
                    &node,
                    &[vec![rows, 3], shape.clone()],
                )
                .unwrap();
                kernel.set_constant_inputs(&[false, true]);
                kernel
            };
            let mut kernel = make(1);
            if prefill {
                let first = make(3);
                let a = Owned::f32(&[3, 3], &[0.25; 9]);
                let mut out = Owned::zeros_f32(&[3, 2]);
                let inputs = if fused {
                    vec![a.view(), b.view(), bias.view()]
                } else {
                    vec![a.view(), b.view()]
                };
                first
                    .execute_prepared(&inputs, &mut [out.view_mut()])
                    .unwrap();
                assert_eq!(out.to_f32(), vec![if fused { 0.5 } else { 0.375 }; 6]);
                assert!(
                    kernel
                        .adopt_shareable_constant_state(first.shareable_constant_state().unwrap())
                        .unwrap()
                );
                drop(first);
            }
            let a = Owned::f32(&[1, 3], &[0.25; 3]);
            let mut out = Owned::zeros_f32(&[1, 2]);
            let inputs = if fused {
                vec![a.view(), b.view(), bias.view()]
            } else {
                vec![a.view(), b.view()]
            };
            let mut run = || {
                kernel
                    .execute_prepared(&inputs, &mut [out.view_mut()])
                    .unwrap();
                assert_eq!(out.to_f32(), vec![if fused { 0.5 } else { 0.375 }; 2]);
            };
            let cold = books.claims();
            run();
            assert_eq!(
                books.claims(),
                cold + usize::from(!prefill || !gemm),
                "{op}: preparation must acquire only the final B representation"
            );
            assert_eq!(
                books.used(Tier::Host),
                if prefill && !gemm { 48 } else { 24 }
            );
            let warm = (books.claims(), books.releases());
            for _ in 0..4096 {
                run();
            }
            assert_eq!(
                (books.claims(), books.releases()),
                warm,
                "{op}: warm decode must not prepare a source copy"
            );
            if prefill {
                let kv = books
                    .reserve(Tier::Host, 24, MemoryRole::KvCache, HolderId::new(7))
                    .unwrap();
                assert_eq!(books.used(Tier::Host), 48);
                let after_reclaim = (books.claims(), books.releases());
                for _ in 0..32 {
                    run();
                }
                assert_eq!(
                    (books.claims(), books.releases()),
                    after_reclaim,
                    "{op}: reclaiming the unused source must not force reconstruction"
                );
                drop(kv);
            }
            drop(kernel);
            drop(provider);
            assert_eq!(books.used(Tier::Host), 0);
        }
    }
    // Optional preparation cannot take memory required by constant A.
    for op in ["MatMul", "FusedMatMulBias", "FusedGemm"] {
        let fused = op.starts_with("Fused");
        let books = RecordingGovernor::new(24);
        let resources =
            CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
                .unwrap();
        let provider = crate::CpuExecutionProvider::with_resources(resources.clone()).unwrap();
        let mut node = crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
        if fused {
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        }
        let mut kernel =
            mixed_projection_kernel(&provider, &resources, &node, &[vec![1, 3], vec![3, 2]])
                .unwrap();
        kernel.set_constant_inputs(&[true, true]);
        let a = Owned::bf16(&[1, 3], &[0.25; 3]);
        let b = Owned::f32(&[3, 2], &[0.5; 6]);
        let bias = Owned::f32(&[2], &[0.125; 2]);
        let mut out = Owned::zeros_f32(&[1, 2]);
        let inputs = if fused {
            vec![a.view(), b.view(), bias.view()]
        } else {
            vec![a.view(), b.view()]
        };
        kernel
            .execute_prepared(&inputs, &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![if fused { 0.5 } else { 0.375 }; 2]);
        assert_eq!(
            books.used(Tier::Host),
            12,
            "mandatory A fits while optional B must decline"
        );
        drop(kernel);
        drop(provider);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn provider_f32_transposes_are_funded_and_warm_without_accounting() {
    if retention_control_in_child(
        "kernels::matmul::tests::provider_f32_transposes_are_funded_and_warm_without_accounting",
        Some("auto"),
    ) {
        return;
    }
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::{Attribute, NodeId};
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    for (op, vector) in [
        ("MatMul", false),
        ("FusedMatMulBias", false),
        ("Gemm", false),
        ("FusedGemm", false),
        ("MatMul", true),
        ("FusedMatMulBias", true),
        ("FusedGemm", true),
    ] {
        let n = if vector { 1 } else { 7 };
        let bytes = (5 * n * 4) as u64;
        let gemm = op == "Gemm";
        let fused = op.starts_with("Fused");
        let books = RecordingGovernor::new(bytes);
        let resources =
            CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
                .unwrap();
        let provider = crate::CpuExecutionProvider::with_resources(resources).unwrap();
        assert_eq!(provider.backend(), CpuBackend::Accelerate);
        let mut node = crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
        if fused {
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        }
        if gemm {
            node.attributes.insert("transB".into(), Attribute::Int(1));
        }
        let shape = if vector {
            vec![5]
        } else if gemm {
            vec![n, 5]
        } else {
            vec![5, n]
        };
        let mut graph = Graph::new();
        let a_id = graph.create_named_value("A", DataType::Float32, nxrt_ir::static_shape([1, 5]));
        let b_id = graph.create_named_value(
            "B",
            DataType::Float32,
            nxrt_ir::static_shape(shape.iter().copied()),
        );
        graph.set_initializer(
            b_id,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float32,
                    shape.clone(),
                    vec![0; bytes as usize],
                )
                .into(),
            ),
        );
        let mut forecast_node = node.clone().with_outputs(vec![]);
        forecast_node.set_inputs(vec![Some(a_id), Some(b_id)]);
        graph.insert_node(forecast_node);
        assert_eq!(
            weight_transpose_cache_predicted_bytes(&graph),
            bytes,
            "{op}: declared transpose footprint must cover the executed f32 route"
        );
        let mut kernel = provider
            .get_kernel(
                &node,
                &[vec![1, 5], shape.clone()],
                if node.is_default_domain() { 29 } else { 1 },
            )
            .unwrap();
        kernel.set_constant_inputs(&[false, true]);
        let a = Owned::f32(&[1, 5], &[0.25; 5]);
        let b = Owned::f32(&shape, &vec![0.5; 5 * n]);
        let bias = Owned::f32(&[n], &vec![0.125; n]);
        let inputs = if fused {
            vec![a.view(), b.view(), bias.view()]
        } else {
            vec![a.view(), b.view()]
        };
        let mut out = Owned::zeros_f32(&if vector { vec![1] } else { vec![1, n] });
        let mut run = || {
            let result = kernel.execute_prepared(&inputs, &mut [out.view_mut()]);
            if result.is_ok() {
                assert_eq!(
                    out.to_f32(),
                    vec![if fused { 0.75 } else { 0.625 }; n],
                    "{op}"
                );
            }
            result
        };
        run().unwrap();
        assert_eq!(
            books.used(Tier::Host),
            bytes,
            "{op}: transpose must have an actual grant"
        );
        let before = (books.claims(), books.releases());
        for _ in 0..4096 {
            run().unwrap();
        }
        assert_eq!((books.claims(), books.releases()), before, "{op}");
        let kv = books
            .reserve(Tier::Host, bytes, MemoryRole::KvCache, HolderId::new(7))
            .unwrap();
        if gemm {
            let error = run().unwrap_err().to_string();
            assert!(error.contains("required B transpose admission"), "{error}");
        } else {
            run().unwrap();
        }
        assert_eq!(books.used(Tier::Host), bytes);
        drop(kv);
        run().unwrap();
        assert_eq!(books.used(Tier::Host), bytes);
        drop(kernel);
        drop(provider);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn provider_half_transpose_is_funded_and_falls_back_after_host_reclamation() {
    if retention_control_in_child(
        "kernels::matmul::tests::provider_half_transpose_is_funded_and_falls_back_after_host_reclamation",
        Some("auto"),
    ) {
        return;
    }
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::NodeId;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    for op in ["MatMul", "FusedMatMulBias"] {
        let books = RecordingGovernor::new(70);
        let resources =
            CpuMemoryResources::new(books.weight_memory(HolderId::new(13)), Default::default())
                .unwrap();
        let provider = crate::CpuExecutionProvider::with_resources(resources).unwrap();
        assert_eq!(provider.backend(), CpuBackend::Accelerate);
        let mut node = crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
        if op == "FusedMatMulBias" {
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
        }
        let mut kernel = provider
            .get_kernel(
                &node,
                &[vec![1, 5], vec![5, 7]],
                if node.is_default_domain() { 29 } else { 1 },
            )
            .unwrap();
        kernel.set_constant_inputs(&[false, true]);
        let a = Owned::f16(&[1, 5], &[0.25; 5]);
        let b = Owned::f16(&[5, 7], &[0.5; 35]);
        let bias = Owned::f32(&[7], &[0.125; 7]);
        let inputs = if op == "MatMul" {
            vec![a.view(), b.view()]
        } else {
            vec![a.view(), b.view(), bias.view()]
        };
        let mut output = Owned::zeros_f32(&[1, 7]);
        let mut run = || {
            kernel
                .execute_prepared(&inputs, &mut [output.view_mut()])
                .unwrap();
            assert_eq!(
                output.to_f32(),
                vec![if op == "MatMul" { 0.625 } else { 0.75 }; 7]
            );
        };
        run();
        assert_eq!(
            books.used(Tier::Host),
            70,
            "{op}: half transpose bytes must carry an actual Host grant"
        );
        let baseline = (books.claims(), books.releases());
        for _ in 0..4096 {
            run();
        }
        assert_eq!((books.claims(), books.releases()), baseline);
        let kv = books
            .reserve(Tier::Host, 70, MemoryRole::KvCache, HolderId::new(7))
            .unwrap();
        run();
        assert_eq!(
            books.used(Tier::Host),
            70,
            "declined optional preparation must use existing untransposed arithmetic"
        );
        drop(kv);
        run();
        assert_eq!(books.used(Tier::Host), 70);
        drop(kernel);
        drop(provider);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn warm_provider_execution_never_calls_weight_accounting() {
    if retention_control_in_child(
        "kernels::matmul::tests::warm_provider_execution_never_calls_weight_accounting",
        None,
    ) {
        return;
    }
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::NodeId;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, MemoryAuthority};
    for retained in [true, false] {
        let books = RecordingGovernor::new(1024 * 1024);

        let panel_bytes = 0u64;
        let cold_claims = 1 + usize::from(panel_bytes != 0);
        let source = books.weight_memory(HolderId::new(13));
        let resources = CpuMemoryResources::new(source, Default::default())
            .unwrap()
            .with_cache_retention(crate::CpuCacheRetention::new(retained));
        let provider = crate::CpuExecutionProvider::with_resources(resources).unwrap();
        let node = Node::new(NodeId(0), "MatMul", vec![], vec![]);
        let mut kernel = provider
            .get_kernel(&node, &[vec![2, 3], vec![3, 2]], 29)
            .unwrap();
        kernel.set_constant_inputs(&[false, true]);
        let a = Owned::f32(&[2, 3], &[0.25; 6]);
        let b = Owned::bf16(&[3, 2], &[0.5; 6]);
        let mut output = Owned::zeros_f32(&[2, 2]);
        let mut execute = || {
            kernel
                .execute_prepared(&[a.view(), b.view()], &mut [output.view_mut()])
                .unwrap();
            assert_eq!(output.to_f32(), [0.375; 4]);
        };
        let setup_claims = books.claims();
        assert_eq!(
            setup_claims, 1,
            "only the zero-byte source anchor is created during setup"
        );
        execute();
        assert_eq!(books.claims(), setup_claims + cold_claims);
        assert_eq!(books.releases(), usize::from(!retained));
        let repeats = if retained { 4096 } else { 32 };
        for _ in 0..repeats {
            execute();
        }
        assert_eq!(
            books.claims(),
            setup_claims + if retained { cold_claims } else { repeats + 1 }
        );
        assert_eq!(
            books.releases(),
            if retained { 0 } else { repeats + 1 },
            "warm cached readers never return the owning payload's grant; transient controls must exercise the observer"
        );
        assert_eq!(
            books.used(Tier::Host),
            if retained { 24 + panel_bytes } else { 0 }
        );
        drop(kernel);
        drop(provider);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(
            books.releases(),
            if retained { cold_claims } else { repeats + 1 }
        );
    }
}

#[test]
fn provider_matmul_family_reuses_only_equivalent_constant_views() {
    if retention_control_in_child(
        "kernels::matmul::tests::provider_matmul_family_reuses_only_equivalent_constant_views",
        None,
    ) {
        return;
    }
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::NodeId;
    let source = Owned::f64(&[12], &(1..=12).map(|n| n as f64).collect::<Vec<_>>());
    let shape = [2, 3];
    for op in ["MatMul", "Gemm", "FusedMatMulBias", "FusedGemm"] {
        for slot in [0, 1] {
            let provider = crate::CpuExecutionProvider::with_resources(Default::default()).unwrap();
            let mut node =
                crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
            if matches!(op, "FusedMatMulBias" | "FusedGemm") {
                node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            }
            let (m, k, n) = if slot == 0 { (2, 3, 2) } else { (2, 2, 3) };
            let a = Owned::f64(&[m, k], &vec![1.; m * k]);
            let b = Owned::f64(&[k, n], &vec![1.; k * n]);
            let bias = Owned::f64(&[n], &vec![0.; n]);
            let mut first = provider
                .get_kernel(
                    &node,
                    &[vec![m, k], vec![k, n]],
                    if node.is_default_domain() { 29 } else { 1 },
                )
                .unwrap();
            first.set_constant_inputs(&[slot == 0, slot == 1]);
            let mut peer = provider
                .get_kernel(
                    &node,
                    &[vec![m, k], vec![k, n]],
                    if node.is_default_domain() { 29 } else { 1 },
                )
                .unwrap();
            peer.set_constant_inputs(&[slot == 0, slot == 1]);
            for (index, strides) in [[4, 1], [1, 2], [4, 1]].iter().enumerate() {
                let mut constant = source.view();
                constant.shape = &shape;
                constant.strides = strides;
                let (av, bv) = if slot == 0 {
                    (constant, b.view())
                } else {
                    (a.view(), constant)
                };
                let inputs = if op == "MatMul" {
                    vec![av, bv]
                } else {
                    vec![av, bv, bias.view()]
                };
                let mut output = Owned::zeros(DataType::Float64, &[m, n]);
                let kernel = if index == 0 {
                    first.as_ref()
                } else {
                    peer.as_ref()
                };
                kernel
                    .execute_prepared(&inputs, &mut [output.view_mut()])
                    .unwrap();
                let expected = match (slot, index == 1) {
                    (0, false) => vec![6., 6., 18., 18.],
                    (0, true) => vec![9., 9., 12., 12.],
                    (1, false) => vec![6., 8., 10., 6., 8., 10.],
                    _ => vec![3., 7., 11., 3., 7., 11.],
                };
                assert_eq!(output.to_f64(), expected, "{op} slot {slot} layout {index}");
                if index == 0 {
                    assert!(
                        peer.adopt_shareable_constant_state(
                            first.shareable_constant_state().unwrap()
                        )
                        .unwrap()
                    );
                }
            }
        }
    }
}

#[test]
fn provider_matmul_family_shape_variants_share_one_operand_grant() {
    if retention_control_in_child(
        "kernels::matmul::tests::provider_matmul_family_shape_variants_share_one_operand_grant",
        None,
    ) {
        return;
    }

    use nxrt_ir::NodeId;
    use nxrt_memory_api::{MemoryError, MemoryRole, Tier};
    use nxrt_memory_governor::{
        HolderId, LeaseLedger, MemoryAuthority, MemoryAuthorityId, MemoryLease, MemoryLedger,
    };
    // No pressure callback can hide duplicate preparation by evicting a
    // sibling. Both variants must execute under exactly one payload budget.
    struct FixedBooks(MemoryLedger);
    impl MemoryAuthority for FixedBooks {
        fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
            self.0.authority_id(tier)
        }
        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> std::result::Result<MemoryLease, MemoryError> {
            self.0.reserve(tier, bytes, role, holder)
        }
        fn used(&self, tier: Tier) -> u64 {
            self.0.used(tier)
        }
        fn available(&self, tier: Tier) -> u64 {
            self.0.available(tier)
        }
    }
    for op in ["MatMul", "Gemm", "FusedMatMulBias", "FusedGemm"] {
        for constant_slot in [0, 1] {
            let books = FixedBooks(MemoryLedger::new(LeaseLedger::new(0, 24, 0)));
            let memory = crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap();
            assert!(!memory.supports_pressure_reclaim());
            let resources = CpuMemoryResources::new(memory, Default::default()).unwrap();
            let provider = crate::CpuExecutionProvider::with_resources(resources.clone()).unwrap();
            let mut node =
                crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
            if matches!(op, "FusedMatMulBias" | "FusedGemm") {
                node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            }
            let (a_shape, b_shape, next_a, next_b) = if constant_slot == 0 {
                ([2, 3], [3, 4], [2, 3], [3, 1])
            } else {
                ([4, 3], [3, 2], [1, 3], [3, 2])
            };
            let a = if constant_slot == 0 {
                Owned::bf16(&a_shape, &vec![0.25; a_shape.iter().product()])
            } else {
                Owned::f32(&a_shape, &vec![0.25; a_shape.iter().product()])
            };
            let b = if constant_slot == 1 {
                Owned::bf16(&b_shape, &vec![0.5; b_shape.iter().product()])
            } else {
                Owned::f32(&b_shape, &vec![0.5; b_shape.iter().product()])
            };
            let a2 = if constant_slot == 0 {
                Owned::bf16(&next_a, &vec![0.25; next_a.iter().product()])
            } else {
                Owned::f32(&next_a, &vec![0.25; next_a.iter().product()])
            };
            let b2 = if constant_slot == 1 {
                Owned::bf16(&next_b, &vec![0.5; next_b.iter().product()])
            } else {
                Owned::f32(&next_b, &vec![0.5; next_b.iter().product()])
            };
            let bias = Owned::f32(&[b_shape[1]], &vec![0.; b_shape[1]]);
            let bias2 = Owned::f32(&[next_b[1]], &vec![0.; next_b[1]]);
            let mut first = mixed_projection_kernel(
                &provider,
                &resources,
                &node,
                &[a_shape.to_vec(), b_shape.to_vec(), vec![b_shape[1]]],
            )
            .unwrap();
            let mut peer = mixed_projection_kernel(
                &provider,
                &resources,
                &node,
                &[next_a.to_vec(), next_b.to_vec(), vec![next_b[1]]],
            )
            .unwrap();
            let flags = [constant_slot == 0, constant_slot == 1, true];
            first.set_constant_inputs(&flags);
            peer.set_constant_inputs(&flags);
            let run = |kernel: &dyn Kernel,
                       a: TensorView<'_>,
                       b: TensorView<'_>,
                       bias: TensorView<'_>,
                       m: usize,
                       n: usize| {
                let mut output = Owned::zeros(DataType::Float32, &[m, n]);
                let inputs = if op == "MatMul" {
                    vec![a, b]
                } else {
                    vec![a, b, bias]
                };
                kernel
                    .execute_prepared(&inputs, &mut [output.view_mut()])
                    .unwrap();
                assert_eq!(output.to_f32(), vec![0.375; m * n]);
            };
            run(
                first.as_ref(),
                a.view(),
                b.view(),
                bias.view(),
                a_shape[0],
                b_shape[1],
            );
            assert_eq!(books.used(Tier::Host), 24);
            if let Some(state) = first.shareable_constant_state() {
                assert!(peer.adopt_shareable_constant_state(state).unwrap());
            }
            let peer_a = if constant_slot == 0 {
                a.view()
            } else {
                a2.view()
            };
            let peer_b = if constant_slot == 1 {
                b.view()
            } else {
                b2.view()
            };
            run(
                peer.as_ref(),
                peer_a,
                peer_b,
                bias2.view(),
                next_a[0],
                next_b[1],
            );
            assert_eq!(
                books.used(Tier::Host),
                24,
                "{op} operand {constant_slot}: shape variants must share one grant"
            );
            run(
                first.as_ref(),
                a.view(),
                b.view(),
                bias.view(),
                a_shape[0],
                b_shape[1],
            );
            drop(first);
            assert_eq!(
                books.used(Tier::Host),
                24,
                "a surviving variant owns the shared preparation"
            );
            drop(peer);
            drop(provider);
            assert_eq!(books.used(Tier::Host), 0);
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn provider_strided_half_copy_uses_host_authority() {
    if retention_control_in_child(
        "kernels::matmul::tests::provider_strided_half_copy_uses_host_authority",
        None,
    ) {
        return;
    }
    use nxrt_ep_api::ExecutionProvider;
    use nxrt_ir::NodeId;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let (m, k, n) = (3, 17, 9);
    let a = Owned::f16(&[m, k], &vec![0.25; m * k]);
    let b = Owned::f16(&[k, 2 * n], &vec![0.5; k * 2 * n]);
    let shape = [k, n];
    let strides = [(2 * n) as i64, 2];
    let bytes = (k * n * 2) as u64;
    for retained in [true, false] {
        let books = MemoryLedger::new(LeaseLedger::new(0, bytes, 0));
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_cache_retention(crate::CpuCacheRetention::new(retained));
        let provider = crate::CpuExecutionProvider::with_resources(resources).unwrap();
        let node = Node::new(NodeId(0), "MatMul", vec![], vec![]);
        let mut kernel = provider
            .get_kernel(&node, &[vec![m, k], vec![k, n]], 29)
            .unwrap();
        kernel.set_constant_inputs(&[false, true]);
        let run = || {
            let mut view = b.view();
            view.shape = &shape;
            view.strides = &strides;
            let mut output = Owned::zeros_f32(&[m, n]);
            kernel.execute_prepared(&[a.view(), view], &mut [output.view_mut()])?;
            assert_eq!(output.to_f32(), vec![k as f32 * 0.125; m * n]);
            Ok::<_, EpError>(())
        };
        run().unwrap();
        assert_eq!(books.used(Tier::Host), if retained { bytes } else { 0 });
        let kv = books
            .reserve(Tier::Host, bytes, MemoryRole::KvCache, HolderId::new(7))
            .unwrap();
        let error = run()
            .expect_err("occupied Host capacity must refuse the copy")
            .to_string();
        assert!(
            error.contains("MatMul constant f16 contiguous preparation admission"),
            "{error}"
        );
        drop(kv);
        run().unwrap();
        drop(kernel);
        drop(provider);
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn provider_matmul_family_widening_uses_its_host_authority() {
    if retention_control_in_child(
        "kernels::matmul::tests::provider_matmul_family_widening_uses_its_host_authority",
        None,
    ) {
        return;
    }

    use nxrt_ir::NodeId;
    use nxrt_memory_api::{MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let a = Owned::f32(&[2, 3], &[0.25; 6]);
    let b = Owned::bf16(&[3, 2], &[0.5; 6]);
    let bias = Owned::f32(&[2], &[0.; 2]);
    for op in ["MatMul", "Gemm", "FusedMatMulBias", "FusedGemm"] {
        for retained in [true, false] {
            let books = MemoryLedger::new(LeaseLedger::new(0, 24, 0));
            let resources = CpuMemoryResources::new(
                crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
                Default::default(),
            )
            .unwrap()
            .with_cache_retention(crate::CpuCacheRetention::new(retained));
            let provider = crate::CpuExecutionProvider::with_resources(resources.clone()).unwrap();
            let mut node =
                crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
            if matches!(op, "FusedMatMulBias" | "FusedGemm") {
                node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            }
            let mut kernel = mixed_projection_kernel(
                &provider,
                &resources,
                &node,
                &[vec![2, 3], vec![3, 2], vec![2]],
            )
            .unwrap();
            kernel.set_constant_inputs(&[false, true, true]);
            let run = || {
                let mut out = Owned::zeros(DataType::Float32, &[2, 2]);
                let inputs = if op == "MatMul" {
                    vec![a.view(), b.view()]
                } else {
                    vec![a.view(), b.view(), bias.view()]
                };
                kernel.execute_prepared(&inputs, &mut [out.view_mut()])?;
                assert_eq!(out.to_f32(), vec![0.375; 4]);
                Ok::<_, EpError>(())
            };
            run().unwrap();
            assert_eq!(
                books.used(Tier::Host),
                if retained { 24 } else { 0 },
                "{op}: actual factory must capture its grant source"
            );
            let kv = books
                .reserve(Tier::Host, 24, MemoryRole::KvCache, HolderId::new(7))
                .unwrap();
            let mut sentinel = Owned::f32(&[2, 2], &[73.0; 4]);
            let inputs = if matches!(op, "MatMul" | "Gemm") {
                vec![a.view(), b.view()]
            } else {
                vec![a.view(), b.view(), bias.view()]
            };
            let error = kernel
                .execute_prepared(&inputs, &mut [sentinel.view_mut()])
                .expect_err("full Host capacity must refuse conversion before allocation")
                .to_string();
            assert!(
                error.contains("MatMul constant B widening admission"),
                "{op}: {error}"
            );
            assert_eq!(
                sentinel.to_f32(),
                vec![73.0; 4],
                "{op}: refused widening must leave direct caller output untouched"
            );
            assert_eq!(books.used(Tier::Host), 24);
            drop(kv);
            run().unwrap();
            drop(kernel);
            drop(provider);
            assert_eq!(books.used(Tier::Host), 0);
        }
    }
}

// --- #1056: MatMulPrepack::dense governance ---------------------------

/// A single-`MatMul` graph whose `B` (input index 1) is a `[k, n]`
/// initializer of `dtype` when `constant`, else a plain activation input,
/// for driving [`matmul_dense_cache_predicted_bytes`].
fn dense_matmul_graph(k: usize, n: usize, dtype: DataType, constant: bool) -> Graph {
    use nxrt_ir::{NodeId, TensorData, WeightRef, static_shape};
    let mut graph = Graph::new();
    let a = graph.create_named_value("A", DataType::Float32, static_shape([1, k]));
    let b = graph.create_named_value("B", dtype, static_shape([k, n]));
    let y = graph.create_named_value("Y", DataType::Float32, static_shape([1, n]));
    graph.add_input(a);
    graph.add_input(b);
    let node = Node::new(NodeId(0), "MatMul", vec![Some(a), Some(b)], vec![y]);
    graph.insert_node(node);
    graph.add_output(y);
    if constant {
        let elem = dtype.byte_size();
        graph.set_initializer(
            b,
            WeightRef::Inline(
                TensorData::from_raw(dtype, vec![k, n], vec![0u8; k * n * elem]).into(),
            ),
        );
    }
    graph
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn constant_preparation_warms_transpose_only_for_own_admitted_provider() {
    if retention_control_in_child(
        "kernels::matmul::tests::constant_preparation_warms_transpose_only_for_own_admitted_provider",
        None,
    ) {
        return;
    }
    use nxrt_ep_api::{ExecutionProvider, KernelConstantInput};
    use nxrt_ir::NodeId;
    for (op, domain) in [
        ("MatMul", ""),
        ("MatMul", "ai.onnx"),
        ("FusedMatMulBias", nxrt_ir::RUNTIME_DOMAIN),
    ] {
        let mut node = crate::kernels::test_call(NodeId(0), op, if op == "MatMul" { 2 } else { 3 });
        node.set_domain(domain);
        for (admitted, constant_a) in [(false, false), (true, false), (true, true)] {
            let resources = crate::CpuMemoryResources::default()
                .with_cache_retention(crate::CpuCacheRetention::new(admitted));
            let provider = crate::CpuExecutionProvider::with_resources(resources.clone()).unwrap();
            let b = Owned::f16(&[5, 7], &[0.25; 35]);
            let state = provider
                .prepare_static_constants(
                    &node,
                    if node.is_default_domain() { 29 } else { 1 },
                    &[constant_a, true],
                    &[
                        None,
                        Some(KernelConstantInput {
                            dtype: b.dtype,
                            shape: &b.shape,
                            bytes: &b.bytes,
                            immutable_owner: None,
                        }),
                    ],
                )
                .unwrap();
            assert_eq!(state.is_some(), admitted);
            if let Some(state) = state {
                let prepack = state.downcast_ref::<SharedMatMulWeights>().unwrap();
                assert!(prepack.weights.half_transposes.test_first().is_some());
                let weights = prepack.weights.clone();
                let mut runtime = provider
                    .get_kernel(
                        &node,
                        &[vec![1, 5], vec![5, 7]],
                        if node.is_default_domain() { 29 } else { 1 },
                    )
                    .unwrap();
                runtime.set_constant_inputs(&[constant_a, true]);
                assert!(runtime.adopt_shareable_constant_state(state).unwrap());
                let adopted = runtime.shareable_constant_state().unwrap();
                assert!(Arc::ptr_eq(
                    &adopted
                        .downcast_ref::<SharedMatMulWeights>()
                        .unwrap()
                        .weights,
                    &weights
                ));
                let a = Owned::f16(&[1, 5], &[0.5; 5]);
                let mut out = Owned::zeros_f32(&[1, 7]);
                let bias = Owned::zeros_f32(&[7]);
                let mut inputs = vec![a.view(), b.view()];
                if op == "FusedMatMulBias" {
                    inputs.push(bias.view());
                }
                runtime
                    .execute_prepared(&inputs, &mut [out.view_mut()])
                    .unwrap();
                assert_eq!(out.to_f32(), vec![0.625; 7]);
            }
        }
    }
}

// ── #845: weight-transpose cache identity ────────────────────────────
//
// These run on every target: the memos they exercise are compiled
// everywhere even though only the Apple Accelerate kernels consume them.
// The defect they cover reached CI precisely because the affected code
// could not be tested off macOS.

/// Reference transpose, independent of the production tiled/parallel code.
fn reference_transpose(src: &[f32], k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    for j in 0..n {
        for i in 0..k {
            out[j * k + i] = src[i * n + j];
        }
    }
    out
}

// Fixtures construct a real logical input; production callers carry the
// original view even when its dense conversion later retires.
fn cached_f32(
    prepack: &MatMulPrepack,
    b: &[f32],
    k: usize,
    n: usize,
) -> Option<Arc<GrantedWeight>> {
    let matches = k.checked_mul(n) == Some(b.len());
    let shape = if matches { vec![k, n] } else { vec![b.len()] };
    let strides = if matches { vec![n as i64, 1] } else { vec![1] };
    let view = TensorView::new(
        nxrt_ep_api::DevicePtr(b.as_ptr().cast()),
        DataType::Float32,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    );
    prepack.transposed_b(&view, k, n).unwrap()
}

fn constant_b_prepack() -> MatMulPrepack {
    let mut prepack = MatMulPrepack::default();
    prepack.set_constant_inputs(&[false, true]);
    prepack
}

/// Round an `f32` into the given 16-bit format and return its bits.
#[cfg(target_arch = "x86_64")]
fn narrow_bits(format: HalfFormat, value: f32) -> u16 {
    match format {
        HalfFormat::F16 => half::f16::from_f32(value).to_bits(),
        HalfFormat::Bf16 => half::bf16::from_f32(value).to_bits(),
    }
}

/// Run real-kernel controls alone: platform dispatch counters are shared
/// by the existing libtest process and negative guards observe their deltas.
fn retention_control_in_child(name: &str, backend: Option<&str>) -> bool {
    const CHILD: &str = "NXRT_TEST_MATMUL_RETENTION_CHILD";
    if std::env::var(CHILD).as_deref() == Ok(name) {
        return false;
    }
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, name)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(backend) = backend {
        command.env("NXRT_CPU_GEMM_BACKEND", backend);
    }
    let mut child = command.spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let timed_out = loop {
        if child.try_wait().unwrap().is_some() {
            break false;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            break true;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !timed_out && output.status.success() && stdout.contains(&format!("test {name} ... ok")),
        "named retention child must run and pass; timed_out={timed_out}; stdout={stdout}; stderr={stderr}"
    );
    true
}

#[test]
fn strided_half_preparation_honors_retention() {
    if retention_control_in_child(
        "kernels::matmul::tests::strided_half_preparation_honors_retention",
        None,
    ) {
        return;
    }
    let (m, k, n) = (3usize, 17usize, 9usize);
    let weights: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 / 32.).collect();
    let backing: Vec<f32> = weights.iter().flat_map(|&value| [value, -99.]).collect();
    let storage = Owned::f16(&[k, 2 * n], &backing);
    let shape = [k, n];
    let strides = [(2 * n) as i64, 2];
    let mut b = storage.view();
    b.shape = &shape;
    b.strides = &strides;
    let expected_bits: Vec<u16> = weights
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    for admitted in [false, true] {
        use nxrt_memory_api::Tier;
        use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
        let bytes = (k * n * 2) as u64;
        let books = MemoryLedger::new(LeaseLedger::new(0, bytes, 0));
        let resources = CpuMemoryResources::new(
            crate::DerivedWeightMemory::governed(&books, HolderId::new(13)).unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_cache_retention(crate::CpuCacheRetention::new(admitted));
        let mut kernel = MatMulKernel {
            backend: CpuBackend::from_env().unwrap(),
            prepack: MatMulPrepack::new(resources),
            flops: None,
        };
        kernel.set_constant_inputs(&[false, true]);
        for _ in 0..3 {
            let prepared = kernel.prepack.contiguous_b_f16(&b).unwrap().unwrap();
            assert_eq!(prepared.as_slice(), &expected_bits);
            assert_eq!(books.used(Tier::Host), bytes);
            assert_eq!(
                kernel.prepack.weights.contiguous_b_f16.stats().0 != 0,
                admitted,
                "noncontiguous f16 copying must follow retention permission"
            );
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let values: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 / 16.).collect();
            let a = Owned::f16(&[m, k], &values);
            let mut output = Owned::zeros_f32(&[m, n]);
            kernel
                .execute_with_backend(
                    &[a.view(), b],
                    &mut [output.view_mut()],
                    CpuBackend::Accelerate,
                )
                .unwrap();
            let expected: Vec<f32> = (0..m * n)
                .map(|i| {
                    (0..k)
                        .map(|j| values[i / n * k + j] * weights[j * n + i % n])
                        .sum()
                })
                .collect();
            assert_eq!(
                output.to_f32(),
                expected,
                "declining reuse must not turn the rescue output into zeros"
            );
            assert_eq!(
                kernel.prepack.weights.contiguous_b_f16.stats().0 != 0,
                admitted
            );
            assert_eq!(kernel.prepack.dense_live_bytes(), 0);
            assert_eq!(books.used(Tier::Host), if admitted { bytes } else { 0 });
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let _ = m;
    }
}

/// A single-node `MatMul` graph with a constant 2-D `B` of `format`'s
/// dtype, so a test can ask the predictor what the plan would budget for
/// the very shape it just ran.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn half_matmul_node(format: HalfFormat, k: usize, n: usize) -> (Node, Graph) {
    use nxrt_ir::{NodeId, TensorData, WeightRef, static_shape};
    let dtype = match format {
        HalfFormat::F16 => DataType::Float16,
        HalfFormat::Bf16 => DataType::BFloat16,
    };
    let mut graph = Graph::new();
    let a = graph.create_named_value("A", dtype, static_shape([1, k]));
    let b = graph.create_named_value("B", dtype, static_shape([k, n]));
    let y = graph.create_named_value("Y", DataType::Float32, static_shape([1, n]));
    graph.add_input(a);
    graph.add_input(b);
    let node = Node::new(NodeId(0), "MatMul", vec![Some(a), Some(b)], vec![y]);
    graph.insert_node(node.clone());
    graph.add_output(y);
    graph.set_initializer(
        b,
        WeightRef::Inline(TensorData::from_raw(dtype, vec![k, n], vec![0u8; k * n * 2]).into()),
    );
    (node, graph)
}

// --- Direct f32 output path (Option A) --------------------------------

/// Reference row-major GEMM for verifying the direct path numerically.
fn naive_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            for j in 0..n {
                c[i * n + j] += aip * b[p * n + j];
            }
        }
    }
    c
}

/// Independent transcription of the previous per-column K-panel sum. The
/// panel addition boundary is observable in f32 and must not be reassociated.
fn generic_panel_order_reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for column in 0..n {
            for start in (0..k).step_by(KC) {
                let mut panel = 0.0f32;
                for inner in start..(start + KC).min(k) {
                    panel += a[row * k + inner] * b[inner * n + column];
                }
                out[row * n + column] += panel;
            }
        }
    }
    out
}

// Frozen pre-borrowing implementation from the base commit, test-only.
// Its original data copies and arithmetic serve as a same-binary A/B and
// exact-output reference; no compatibility entry exists in production.
mod copying_generic_reference {
    use super::super::{KC, MAX_MC, MR, NR};
    use rayon::prelude::*;
    pub(super) fn gemm_generic(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
        if m == 0 || n == 0 {
            return;
        }
        let threads = rayon::current_num_threads();
        if threads > 1 && m < threads && n > 1 {
            gemm_generic_col_parallel(a, b, c, m, k, n, threads);
            return;
        }
        let mc = if threads <= 1 {
            MAX_MC.min(m)
        } else {
            let target_tasks = threads.saturating_mul(2);
            let rows = m.div_ceil(target_tasks).clamp(1, MAX_MC);
            if rows == 1 {
                1
            } else {
                rows.div_ceil(MR).saturating_mul(MR).min(MAX_MC)
            }
        };
        // Parallelize over row blocks of C; each block owns a disjoint slice of `c`
        // and reads shared, immutable `a`/`b`, so there is no aliasing. Size the
        // blocks from the Rayon pool: prefill commonly has fewer rows than cores,
        // while large matrices retain MR-row reuse and bounded task counts.
        // `for_each_init` rather than `for_each` so a worker-lane span covers this
        // worker's whole row block instead of being reopened per block.
        c.par_chunks_mut(mc * n).enumerate().for_each_init(
            || crate::trace::worker_span("MatMul.row_block"),
            |_span, (blk, c_block)| {
                let i0 = blk * mc;
                let rows = c_block.len() / n; // last block may be short
                let a_block = &a[i0 * k..i0 * k + rows * k];
                gemm_block(a_block, b, c_block, rows, k, n);
            },
        );
    }

    fn gemm_generic_col_parallel(
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        threads: usize,
    ) {
        use rayon::prelude::*;
        let cols_per_strip = n.div_ceil(threads).max(1);
        let strips: Vec<(usize, usize)> = (0..n)
            .step_by(cols_per_strip)
            .map(|j0| (j0, cols_per_strip.min(n - j0)))
            .collect();
        let results: Vec<(usize, usize, Vec<f32>)> = strips
            .into_par_iter()
            .map(|(j0, strip_n)| {
                let mut b_strip = vec![0.0f32; k * strip_n];
                for row in 0..k {
                    b_strip[row * strip_n..row * strip_n + strip_n]
                        .copy_from_slice(&b[row * n + j0..row * n + j0 + strip_n]);
                }
                let mut c_strip = vec![0.0f32; m * strip_n];
                gemm_block(a, &b_strip, &mut c_strip, m, k, strip_n);
                (j0, strip_n, c_strip)
            })
            .collect();
        for (j0, strip_n, c_strip) in results {
            for row in 0..m {
                c[row * n + j0..row * n + j0 + strip_n]
                    .copy_from_slice(&c_strip[row * strip_n..row * strip_n + strip_n]);
            }
        }
    }

    /// Compute `c_block[rows,n] = a_block[rows,k] @ b[k,n]` (overwrite) for one row
    /// block, blocking over K and register-tiling MR x NR.
    fn gemm_block(a: &[f32], b: &[f32], c: &mut [f32], rows: usize, k: usize, n: usize) {
        for v in c.iter_mut() {
            *v = 0.0;
        }
        let mut kk = 0;
        while kk < k {
            let kc = KC.min(k - kk);
            let mut i = 0;
            while i < rows {
                let mr = MR.min(rows - i);
                let mut j = 0;
                while j < n {
                    let nr = NR.min(n - j);
                    micro_kernel(a, b, c, k, n, i, j, kk, kc, mr, nr);
                    j += NR;
                }
                i += MR;
            }
            kk += KC;
        }
    }

    /// Accumulate an `mr x nr` (≤ `MR x NR`) tile of C over the K-panel
    /// `[kk, kk+kc)`, adding into the existing `c` contents.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn micro_kernel(
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        k: usize,
        n: usize,
        i: usize,
        j: usize,
        kk: usize,
        kc: usize,
        mr: usize,
        nr: usize,
    ) {
        let mut acc = [[0.0f32; NR]; MR];
        for p in kk..kk + kc {
            let brow = &b[p * n + j..p * n + j + nr];
            for (ii, acc_row) in acc.iter_mut().enumerate().take(mr) {
                let aik = a[(i + ii) * k + p];
                for (jj, acc_v) in acc_row.iter_mut().enumerate().take(nr) {
                    *acc_v += aik * brow[jj];
                }
            }
        }
        for (ii, acc_row) in acc.iter().enumerate().take(mr) {
            let c_row = &mut c[(i + ii) * n + j..(i + ii) * n + j + nr];
            for (jj, cv) in c_row.iter_mut().enumerate().take(nr) {
                *cv += acc_row[jj];
            }
        }
    }
}

/// Independent scalar oracle for [`gemm_bt`]: `c[i][j] = Σ_p a[i][p]*bt[j][p]`
/// with left-to-right accumulation, sharing no code with production.
#[allow(clippy::needless_range_loop)]
fn naive_bt(a: &[f32], bt: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * k + p] * bt[j * k + p];
            }
            c[i * n + j] = sum;
        }
    }
    c
}

/// Small deterministic LCG stream in `[-0.125, 0.125)`, matching the style of
/// [`matmul_generic_block_boundaries_match_naive_reference`].
fn lcg_stream(seed: u32) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.25
    }
}

mod decode;
mod gemm;
mod grants;
mod half_precision;
mod identity;
mod operand_cache;
mod parallel;
mod preparation;
mod retention;
