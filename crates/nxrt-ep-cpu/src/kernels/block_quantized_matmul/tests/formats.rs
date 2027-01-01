use super::*;

#[test]
fn selected_decoders_are_bit_exact_with_scalar_reference() {
    for format in [
        BlockFormat::Mxfp4,
        BlockFormat::Iq4Nl,
        BlockFormat::Iq4Xs,
        BlockFormat::Iq3S,
        BlockFormat::Iq3Xxs,
        BlockFormat::Iq2S,
        BlockFormat::Iq2Xs,
        BlockFormat::Iq2Xxs,
        BlockFormat::Iq1S,
        BlockFormat::Iq1M,
    ] {
        let mut block = vec![0u8; format.block_bytes()];
        for (index, byte) in block.iter_mut().enumerate() {
            *byte = index.wrapping_mul(73).wrapping_add(19) as u8;
        }
        match format {
            BlockFormat::Mxfp4 => block[0] = 128,
            BlockFormat::Iq1M => block[48..56].fill(0),
            _ => block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes()),
        }

        let mut scalar = [0.0f32; IQ_SUPER_QK];
        let mut selected = [0.0f32; IQ_SUPER_QK];
        format.scalar_decoder()(&block, &mut scalar[..format.qk()]);
        format.decoder()(&block, &mut selected[..format.qk()]);
        assert_eq!(
            scalar[..format.qk()]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            selected[..format.qk()]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "{format:?} selected decoder changed f32 bits"
        );
    }
}

#[test]
fn new_iq_formats_register_with_upstream_block_sizes() {
    for (format, block_bytes) in [
        ("iq2_xs", IQ2_XS_BLOCK_BYTES),
        ("iq2_s", IQ2_S_BLOCK_BYTES),
        ("iq3_xxs", IQ3_XXS_BLOCK_BYTES),
        ("iq1_s", IQ1_S_BLOCK_BYTES),
        ("iq1_m", IQ1_M_BLOCK_BYTES),
    ] {
        let (graph, node) = model_node(
            format,
            &[1, IQ_SUPER_QK],
            &[1, 1, block_bytes],
            &[1, 1],
            IQ_SUPER_QK,
            1,
            false,
        );
        let model = Model::new(&graph);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 1)
            .expect("implemented IQ format must create a CPU kernel");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_decoded_projection_preserves_serial_order_and_short_strip_fallback() {
    if !std::arch::is_aarch64_feature_detected!("neon") {
        return;
    }
    for (rows, k, width) in [
        (31, 33, 4),
        (32, 32, 4),
        (33, 33, 4),
        (39, 94, 4),
        (65, 127, 4),
        (129, 128, 3),
    ] {
        let input: Vec<_> = (0..rows * k)
            .map(|i| ((i * 17 % 101) as f32 - 37.) / 13.)
            .collect();
        let original: Vec<_> = (0..width * k)
            .map(|i| ((i * 19 % 83) as f32 - 53.) / 11.)
            .collect();
        let mut weights = original.clone();
        let mut result = vec![f32::NAN; rows * width];
        project_packed_tile::<4>(&input, &mut weights, &mut result, rows, k, width).unwrap();
        if rows < 32 || width < 4 {
            assert_eq!(weights, original);
        } else {
            assert_ne!(weights, original);
        }
        for (w, col) in original.chunks_exact(k).zip(result.chunks_exact(rows)) {
            for (x, value) in input.chunks_exact(k).zip(col) {
                let expected = x.iter().zip(w).fold(0f32, |sum, (a, b)| sum + a * b);
                assert_eq!(value.to_bits(), expected.to_bits());
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_multi_column_strips_match_single_columns_with_strided_output() {
    let q4 = BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q4_0);
    let bias: Vec<_> = (0..11).map(|i| i as f32 / 13.0).collect();
    for (format, rows, k) in [
        (BlockFormat::Q8_0, 1, 256),
        (
            BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q8_0),
            1,
            1024,
        ),
        (BlockFormat::Q8_0, 1, 1056),
        (q4, 8, 1024),
        (q4, 65, 93),
        (q4, 379, 896),
    ] {
        let packed = packed_for_format(format, 1, 11, k);
        let input: Vec<_> = (0..rows * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
            .collect();
        for offsets in [None, Some(bias.as_slice())] {
            let meta =
                PackedProjectionRows::new(format, &packed, &input, rows, k, 11, offsets).unwrap();
            let project = |step: usize| {
                let mut dst = vec![f32::NAN; rows * 13];
                for col in (0..7).step_by(step) {
                    // SAFETY: the strip starts at 3 and ends before 10
                    // in each exclusively owned row of 13 elements.
                    unsafe {
                        project_col_strip_serial(
                            format,
                            meta,
                            &input,
                            rows,
                            false,
                            &mut [],
                            offsets,
                            2 + col,
                            step,
                            13,
                            3 + col,
                            dst.as_mut_ptr(),
                        )
                    }
                    .unwrap();
                }
                dst.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            let calls = super::super::super::matmul::serial_neon_calls;
            let before = calls();
            let actual = project(7);
            if rows == 1 && std::arch::is_aarch64_feature_detected!("neon") {
                // One full vector and a three-column tail. K=1056
                // cannot lend four rows from the existing stack tile.
                assert_eq!(calls() - before, usize::from(k <= 1024));
            }
            let after = calls();
            assert_eq!(actual, project(1));
            if rows == 1 {
                assert_eq!(calls(), after);
            }
        }
    }
}

#[test]
fn packed_rows_preserve_exact_values_and_bounds_across_full_and_partial_blocks() {
    for format in [
        BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q4K),
        BlockFormat::Q6K,
        BlockFormat::Q8_0,
        BlockFormat::Mxfp4,
        BlockFormat::Iq4Xs,
    ] {
        let width = format.qk();
        for k in [width, 2 * width, 2 * width - 3] {
            let packed = packed_for_format(format, 1, 2, k);
            let input = vec![0.25; k];
            let rows = PackedProjectionRows::new(format, &packed, &input, 1, k, 2, None).unwrap();
            let mut decode = rows.decoder();
            for feature in 0..2 {
                let mut expected = Vec::new();
                for bytes in packed[feature * rows.stride..(feature + 1) * rows.stride]
                    .chunks_exact(format.block_bytes())
                {
                    let mut block = vec![0.0; width];
                    (format.decoder())(bytes, &mut block);
                    expected.extend(block);
                }
                expected.truncate(k);
                let mut guarded = vec![-123.0; k + 2];
                decode(feature, &mut guarded[1..k + 1]).unwrap();
                assert_eq!(guarded[0], -123.0);
                assert_eq!(guarded[k + 1], -123.0);
                assert_eq!(
                    guarded[1..k + 1]
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "{format:?}, k={k}, feature={feature}"
                );
            }
        }
    }
}

#[test]
fn streamed_rows_match_dense_projection_oracle_for_all_formats_and_tails() {
    for format in [
        BlockFormat::Mxfp4,
        BlockFormat::Iq4Nl,
        BlockFormat::Iq4Xs,
        BlockFormat::Iq3S,
        BlockFormat::Iq3Xxs,
        BlockFormat::Iq2S,
        BlockFormat::Iq2Xs,
        BlockFormat::Iq2Xxs,
        BlockFormat::Iq1S,
        BlockFormat::Iq1M,
        BlockFormat::Q2K,
        BlockFormat::Q3K,
        BlockFormat::Q5K,
        BlockFormat::Q6K,
        BlockFormat::Q8_0,
    ] {
        let n = 5;
        let (width, packed) = packed_smoke_matrix(format, n);
        for k in [width, width - 3] {
            let dense_kn = dequantize_weight_kn(format, k, n, &packed).unwrap();
            for rows in [0, 1, 7] {
                let input = (0..rows * k)
                    .map(|index| ((index * 7 % 29) as f32 - 14.) / 16.)
                    .collect::<Vec<_>>();
                let bias = (0..n).map(|i| i as f32 / 8.).collect::<Vec<_>>();
                let actual =
                    linear_packed_grouped(format, &packed, &input, rows, k, n, Some(&bias))
                        .unwrap();
                for row in 0..rows {
                    for column in 0..n {
                        let expected = (0..k)
                            .map(|i| input[row * k + i] as f64 * dense_kn[i * n + column] as f64)
                            .sum::<f64>()
                            + bias[column] as f64;
                        let delta = (actual[row * n + column] as f64 - expected).abs();
                        assert!(
                            delta <= 1e-5 + 1e-4 * expected.abs(),
                            "{format:?} rows={rows} k={k}, [{row},{column}]: {} vs {expected}",
                            actual[row * n + column]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn streamed_workspace_is_required_and_warm_loans_make_no_issuer_calls() {
    use crate::kernels::testutil::RecordingGovernor;
    use nxrt_ep_api::{DevicePtrMut, ExecutionProvider};
    use nxrt_memory_governor::{AllocationRegistry, HolderId, HostWorkspacePool};
    for (arithmetic, format, budget) in [
        (ActivationArithmetic::Float32, BlockFormat::Mxfp4, 0),
        (ActivationArithmetic::Float32, BlockFormat::Q8_0, 1 << 20),
        (ActivationArithmetic::Q8_0, BlockFormat::Q8_0, 0),
        (ActivationArithmetic::Q8_0, BlockFormat::Q8_0, 1 << 20),
        (
            ActivationArithmetic::Q8_0,
            BlockFormat::Onnx(nxrt_ir::dequantize_packed::Format::Q4_0),
            1 << 20,
        ),
    ] {
        let block_bytes = format.block_bytes();
        let (m, k, n) = (3, 35, 13);
        let packed = packed_for_format(format, 1, n, k);
        let activations: Vec<f32> = (0..m * k).map(|i| (i % 19) as f32 / 16.).collect();
        let a = Owned::f32(&[m, k], &activations);
        let b = Owned::u8(&[n, k.div_ceil(32), block_bytes], &packed);
        let mut y = Owned::zeros_f32(&[m, n]);
        let books = RecordingGovernor::new_host(1 << 20);
        let memory = books.weight_memory(HolderId::new(13));
        let manager = AllocationRegistry::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
        let resources = crate::CpuMemoryResources::new(memory.clone(), Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
        let cpu = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let kernel = BlockQuantizedMatMulKernel {
            backend: crate::backend::CpuBackend::from_env().unwrap(),
            arithmetic,
            k,
            n,
            format,
            packed_b_constant: true,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::new(WeightCache::new(memory, budget)),
        };
        let views = [a.view(), b.view()];
        let metadata = views
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
            .collect::<Vec<_>>();
        assert!(matches!(
            kernel.workspace_requirement(&metadata, &[]).unwrap(),
            nxrt_ep_api::WorkspacePreparation::Deferred
        ));
        let requirement = kernel
            .workspace_requirement_for_execution(&views, &[y.view_mut()], &metadata, &[], None)
            .unwrap()
            .initial_requirement()
            .unwrap();
        assert!(requirement.capacity.minimum() > 0);
        let error = kernel
            .execute(&[a.view(), b.view()], &mut [y.view_mut()])
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("BlockQuantizedMatMul execution workspace binding"),
            "{error}"
        );
        let mut expected = vec![0.; m * n];
        let plan = PackedProjectionPlan::for_current_pool(arithmetic);
        let mut reference_storage = vec![0.; plan.layout(m, k, n).unwrap().bytes() / 4];
        plan.project(
            format,
            &packed,
            &activations,
            m,
            k,
            n,
            None,
            &mut ProjectionScratch::test_binding(&mut reference_storage),
            &mut expected,
        )
        .unwrap();
        let mut warm_counts = None;
        for iteration in 0..65 {
            let mut loan = cpu
                .allocate_workspace(
                    nxrt_ep_api::CapacityRange::exact(
                        (requirement.capacity.minimum() as usize) as u64,
                    ),
                    requirement.alignment,
                    requirement.role(),
                )
                .unwrap();
            let view = WorkspaceView::new(DevicePtrMut(loan.as_mut_ptr()), loan.len());
            kernel
                .workspace_requirement_for_execution(&views, &[y.view_mut()], &metadata, &[], None)
                .unwrap()
                .initial_requirement()
                .unwrap();
            kernel
                .execute_admitted_with_workspace(
                    &[a.view(), b.view()],
                    &mut [y.view_mut()],
                    Some(view),
                )
                .unwrap();
            cpu.deallocate_workspace(loan).unwrap();
            let counts = (books.claims(), books.releases());
            if iteration == 0 {
                warm_counts = Some(counts);
            }
            assert_eq!(
                Some(counts),
                warm_counts,
                "warm checkout/compute/return must not call the issuer, including zero-byte calls"
            );
            assert_eq!(y.to_f32(), expected);
        }
        if arithmetic == ActivationArithmetic::Float32 && budget != 0 {
            assert_eq!(
                kernel.node_state.cache.stats().0,
                1,
                "dense route must retain its admitted weight"
            );
            assert!(
                kernel.node_state.cache.activity().1 > 0,
                "dense positive control must exercise expansion"
            );
        } else {
            assert_eq!(kernel.node_state.cache.activity(), (0, 0));
        }
        drop(cpu);
        pool.trim_idle(u64::MAX).unwrap();
        assert!(
            books.releases() > warm_counts.unwrap().1,
            "actual physical trim must return funding"
        );
    }
}
