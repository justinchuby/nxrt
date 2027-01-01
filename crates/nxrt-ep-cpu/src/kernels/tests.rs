#[test]
fn unique_bfloat16_requires_current_revision() {
    use super::testutil::Owned;
    use nxrt_ep_api::{ExecutionProvider, resources::KernelExecutionContext};
    use nxrt_ir::{DataType, Node, NodeId, TensorLayout, ValueId, static_shape};

    let provider = crate::provider::CpuExecutionProvider::new().unwrap();
    let node = Node::new(
        NodeId(0),
        "Unique",
        vec![Some(ValueId(0))],
        vec![ValueId(1)],
    );
    let input = Owned::zeros(DataType::BFloat16, &[2]);
    for opset in [27, 29] {
        let claim = provider.supports_op(
            &node,
            opset,
            &[static_shape([2])],
            &[DataType::BFloat16],
            &[TensorLayout::contiguous()],
        );
        if opset == 27 {
            assert!(claim.reason().unwrap().contains("requires opset 29"));
            assert!(provider.get_kernel(&node, &[vec![2]], opset).is_err());
        } else {
            let output = provider
                .get_kernel(&node, &[vec![2]], opset)
                .unwrap()
                .execute_kernel_sized(
                    &[input.view()],
                    &[true],
                    KernelExecutionContext::new(None, None),
                );

            assert!(claim.is_supported(), "{claim:?}");
            let output = output.unwrap();
            let y = output[0].as_ref().unwrap();
            assert_eq!(y.dtype, DataType::BFloat16);
            assert_eq!(y.shape, [1]);
        }
    }
}

#[test]
fn dsa_index_select_advertises_exact_mixed_edge_dtypes() {
    let dtypes = supported_dtypes_for_op("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN);
    assert_eq!(
        dtypes,
        &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int64,
        ]
    );

    let constraints = input_dtype_constraints_for_op("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN);
    assert_eq!(constraints.len(), 4);
    assert_eq!(constraints[0], (0, FLOAT_COMPUTE_DTYPES));
    assert_eq!(constraints[1], (1, FLOAT_COMPUTE_DTYPES));
    assert_eq!(constraints[2], (2, FLOAT_COMPUTE_DTYPES));
    assert_eq!(constraints[3], (3, F32_ONLY));

    assert_eq!(
        output_dtype_constraints_for_op("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN),
        &[(0, I64_ONLY)]
    );
}

/// The plugin EP's node filter refuses a node unless *every* input and
/// output dtype appears in this list, so a list written from the compute
/// dtype alone silently excludes the whole op. `MatMulNBits` carries a
/// `uint8` packed weight, an optional `uint8` zero-point and an optional
/// `int32` `g_idx` alongside its float activation.
#[test]
fn matmul_nbits_advertises_its_quantized_edge_dtypes() {
    let dtypes = supported_dtypes_for_op("MatMulNBits", nxrt_ir::RUNTIME_DOMAIN);
    for required in [
        DataType::Float32,
        DataType::Float16,
        DataType::BFloat16,
        DataType::Uint8,
        DataType::Int32,
    ] {
        assert!(
            dtypes.contains(&required),
            "MatMulNBits must advertise {required:?}; without it the plugin EP's \
                 dtype filter drops every node and ORT runs the op instead"
        );
    }
}

/// Same trap, other quantized matmul: `QLinearMatMul` mixes `uint8`/`int8`
/// operands with `float` scales.
#[test]
fn qlinear_matmul_advertises_its_quantized_edge_dtypes() {
    let dtypes = supported_dtypes_for_op("QLinearMatMul", "");
    for required in [DataType::Float32, DataType::Uint8, DataType::Int8] {
        assert!(
            dtypes.contains(&required),
            "QLinearMatMul must advertise {required:?}"
        );
    }
}

#[test]
fn dft_advertises_floating_signal_output_and_integer_control_roles() {
    assert_eq!(supported_dtypes_for_op("DFT", ""), DFT_DTYPES);
    assert_eq!(
        input_dtype_constraints_for_op("DFT", ""),
        [(0, FLOAT_DTYPES), (1, INDEX_DTYPES), (2, I64_ONLY),]
    );
    assert_eq!(
        output_dtype_constraints_for_op("DFT", ""),
        [(0, FLOAT_DTYPES)]
    );
}

#[test]
fn stft_advertises_only_its_f32_compute_and_scalar_edge_dtypes() {
    let dtypes = supported_dtypes_for_op("STFT", "");
    assert_eq!(dtypes, STFT_DTYPES);
    assert!(!dtypes.contains(&DataType::Float64));

    let slots = input_dtype_constraints_for_op("STFT", "");
    assert_eq!(slots[0], (0, FLOAT_COMPUTE_DTYPES));
    assert_eq!(slots[1], (1, INDEX_DTYPES));
    assert_eq!(slots[2], (2, FLOAT_COMPUTE_DTYPES));
    assert_eq!(slots[3], (3, INDEX_DTYPES));
}

#[test]
fn nms_advertises_exact_mixed_edge_dtypes() {
    assert_eq!(supported_dtypes_for_op("NonMaxSuppression", ""), NMS_DTYPES);
    assert_eq!(
        input_dtype_constraints_for_op("NonMaxSuppression", ""),
        [
            (0, F32_ONLY),
            (1, F32_ONLY),
            (2, I64_ONLY),
            (3, F32_ONLY),
            (4, F32_ONLY),
        ]
    );
}

use super::*;
use crate::strided::{elem_offset, next_index};
use nxrt_ep_api::tensor::view_in_bounds;
use testutil::Owned;

#[cfg(not(feature = "ops-cnn"))]
#[test]
fn minimal_registry_excludes_deselected_cnn_group() {
    use nxrt_operator_selection::CPU_OPERATOR_CATALOG;

    let registry = build_cpu_registry().unwrap();
    assert!(registry.lookup("MatMul", "ai.onnx", 21).is_some());
    for entry in CPU_OPERATOR_CATALOG
        .iter()
        .filter(|entry| entry.group.feature == "ops-cnn")
    {
        assert!(
            registry
                .lookup(entry.op_type, entry.domain, entry.since_version)
                .is_none(),
            "{}::{} should be excluded without ops-cnn",
            entry.domain,
            entry.op_type
        );
    }
}

#[test]
fn shared_numeric_accessors_accept_unaligned_origins_and_strides() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;

    let floats = [f32::from_bits(0x7fc0_1234), -0., -3.5];
    for dtype in [DataType::Float32, DataType::Int32, DataType::Int64] {
        let encoded: Vec<Vec<u8>> = match dtype {
            DataType::Float32 => floats.iter().map(|v| v.to_le_bytes().to_vec()).collect(),
            DataType::Int32 => [-7i32, 0, 99]
                .iter()
                .map(|v| v.to_le_bytes().to_vec())
                .collect(),
            _ => [-7i64, 0, 99]
                .iter()
                .map(|v| v.to_le_bytes().to_vec())
                .collect(),
        };
        let size = dtype.byte_size();
        for stride in [1i64, 2, -2] {
            let strides = [stride];
            for offset in [0, size] {
                // Aligned backing + one byte establishes misalignment even
                // under allocators that normally overalign small objects.
                let mut backing = [0u64; 8];
                let len = std::mem::size_of_val(&backing);
                // SAFETY: unique byte access to live all-bits-valid u64 storage.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), len)
                };
                bytes.fill(0xa5);
                let origin = offset + if stride < 0 { 4 * size } else { 0 };
                let positions: Vec<usize> = (0..3)
                    .map(|i| (1 + origin) as isize + i * stride as isize * size as isize)
                    .map(|i| i as usize)
                    .collect();
                let mut touched = vec![false; bytes.len()];
                for (&start, value) in positions.iter().zip(&encoded) {
                    bytes[start..start + size].copy_from_slice(value);
                    touched[start..start + size].fill(true);
                }
                {
                    let view = TensorView::new(
                        DevicePtr(bytes.as_ptr().wrapping_add(1).cast()),
                        dtype,
                        &[3],
                        &strides,
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(origin);
                    if dtype == DataType::Float32 {
                        assert_eq!(
                            to_dense_f32(&view)
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            floats.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        );
                    } else {
                        assert_eq!(to_dense_i64(&view).unwrap(), [-7, 0, 99]);
                    }
                }
                if dtype == DataType::Float32 {
                    for &start in &positions {
                        bytes[start..start + size].fill(0);
                    }
                    let mut out = TensorMut::new(
                        DevicePtrMut(bytes.as_mut_ptr().wrapping_add(1).cast()),
                        dtype,
                        &[3],
                        &strides,
                        DeviceId::cpu(),
                    )
                    .with_byte_offset(origin);
                    write_dense_f32(&mut out, &floats).unwrap();
                    for (&start, value) in positions.iter().zip(&encoded) {
                        assert_eq!(&bytes[start..start + size], value);
                    }
                }
                for (&byte, touched) in bytes.iter().zip(touched) {
                    if !touched {
                        assert_eq!(byte, 0xa5);
                    }
                }
            }
        }
    }
}

#[test]
fn direct_f32_borrow_checks_alignment_but_accepts_empty_byte_storage() {
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::DeviceId;
    let storage = [0u64; 2];
    let pointer = storage.as_ptr().cast::<u8>().wrapping_add(1);
    let view = TensorView::new(
        DevicePtr(pointer.cast()),
        DataType::Float32,
        &[1],
        &[1],
        DeviceId::cpu(),
    );
    let error = contiguous_f32_slice(&view).unwrap_err().to_string();
    assert!(
        error.contains("aligned element origin") && error.contains("owned conversion"),
        "{error}"
    );
    let empty = TensorView::new(
        DevicePtr(pointer.cast()),
        DataType::Float32,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    assert!(contiguous_f32_slice(&empty).unwrap().is_empty());
    let floats = [1f32, 2.];
    let aligned = TensorView::new(
        DevicePtr(floats.as_ptr().cast()),
        DataType::Float32,
        &[2],
        &[1],
        DeviceId::cpu(),
    );
    let borrowed = contiguous_f32_slice(&aligned).unwrap();
    assert_eq!(borrowed.as_ptr(), floats.as_ptr());
    assert_eq!(borrowed, floats);
}

#[test]
fn dense_roundtrip_contiguous() {
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let v = a.view();
    assert_eq!(to_dense_f32(&v).unwrap(), vec![1., 2., 3., 4., 5., 6.]);
}

#[test]
fn dense_reads_transposed_view() {
    // Backing [2,3] row-major; expose as transposed [3,2] with strides [1,3].
    let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).with_view(&[3, 2], &[1, 3]);
    let v = a.view();
    // Transpose of [[1,2,3],[4,5,6]] is [[1,4],[2,5],[3,6]].
    assert_eq!(to_dense_f32(&v).unwrap(), vec![1., 4., 2., 5., 3., 6.]);
}

#[test]
fn write_dense_contiguous_bulk_copies() {
    // Contiguous output takes the bulk-copy fast path.
    let mut backing = Owned::f32(&[2, 3], &[0.0; 6]);
    let mut out = backing.view_mut();
    write_dense_f32(&mut out, &[1., 2., 3., 4., 5., 6.]).unwrap();
    assert_eq!(backing.to_f32(), vec![1., 2., 3., 4., 5., 6.]);
}

/// Transcription of the pre-bulk-copy `to_dense_bytes` body: the
/// per-element strided walk with no contiguity fast path. This is the
/// oracle the bulk-copy path must reproduce byte for byte.
fn to_dense_bytes_via_strided_walk(view: &TensorView) -> Vec<u8> {
    let esize = elem_size(view.dtype).unwrap();
    let n = numel(view.shape);
    let mut out = vec![0u8; n * esize];
    if n == 0 {
        return out;
    }
    let origin = view.data_ptr::<u8>();
    let mut idx = vec![0usize; view.shape.len()];
    let mut w = 0usize;
    loop {
        let byte_off = elem_offset(view.strides, &idx) * esize as isize;
        // SAFETY: same in-shape, in-bounds read as the production walk.
        unsafe {
            std::ptr::copy_nonoverlapping(origin.offset(byte_off), out.as_mut_ptr().add(w), esize);
        }
        w += esize;
        if !next_index(view.shape, &mut idx) {
            break;
        }
    }
    out
}

#[test]
fn to_dense_bytes_bulk_copy_matches_the_strided_walk() {
    // The contiguous fast path must be byte-identical to the walk it
    // replaces. Odd dimensions and a rank-3 shape exercise the carry chain;
    // the payload spans the full `u8` range so a truncation or sign bug
    // could not hide.
    for shape in [
        vec![7usize],
        vec![3, 5],
        vec![2, 3, 7],
        vec![1, 41],
        vec![41, 1],
    ] {
        let n: usize = shape.iter().product();
        let data: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(37) % 256) as u8).collect();
        let owned = Owned::u8(&shape, &data);
        let view = owned.view();
        assert!(view.is_contiguous(), "{shape:?} should be contiguous");
        assert_eq!(
            to_dense_bytes(&view).unwrap(),
            to_dense_bytes_via_strided_walk(&view),
            "bulk copy diverged from the strided walk for {shape:?}"
        );
        assert_eq!(to_dense_bytes(&view).unwrap(), data, "payload changed");
    }
}

#[test]
fn to_dense_bytes_still_gathers_a_strided_view() {
    // Backing [2,3] row-major exposed as transposed [3,2] with strides
    // [1,3]: not contiguous, so the fast path must be skipped and the
    // gather must still apply the strides. Without this the fast path could
    // be reached unconditionally and every test above would still pass.
    let owned = Owned::u8(&[2, 3], &[1, 2, 3, 4, 5, 6]).with_view(&[3, 2], &[1, 3]);
    let view = owned.view();
    assert!(!view.is_contiguous());
    assert_eq!(to_dense_bytes(&view).unwrap(), vec![1, 4, 2, 5, 3, 6]);
    assert_eq!(
        to_dense_bytes(&view).unwrap(),
        to_dense_bytes_via_strided_walk(&view)
    );
}

#[test]
fn to_dense_bytes_reads_multi_byte_elements_whole() {
    // `esize > 1` is where a byte/element unit mix-up in the bulk copy
    // shows up: it must copy `n * esize` bytes, not `n`.
    let data: Vec<i64> = vec![-1, 0, i64::MAX, i64::MIN, 7, -9];
    let owned = Owned::i64(&[2, 3], &data);
    let view = owned.view();
    let dense = to_dense_bytes(&view).unwrap();
    assert_eq!(dense.len(), 6 * 8);
    assert_eq!(dense, to_dense_bytes_via_strided_walk(&view));
    assert_eq!(dense, owned.bytes);
}

#[test]
fn write_dense_bytes_bulk_copy_and_scatter_agree_with_their_layouts() {
    // The same payload written through a contiguous output (fast path) and
    // through a transposed output (strided scatter) must land in storage
    // the way each layout dictates, so the fast path cannot be taken
    // unconditionally.
    let payload: Vec<u8> = (1..=6u8).collect();

    let mut contiguous = Owned::u8(&[2, 3], &[0; 6]);
    write_dense_bytes(&mut contiguous.view_mut(), &payload).unwrap();
    assert_eq!(contiguous.bytes, payload);

    let mut strided = Owned::u8(&[2, 3], &[0; 6]).with_view(&[3, 2], &[1, 3]);
    write_dense_bytes(&mut strided.view_mut(), &payload).unwrap();
    assert_eq!(strided.bytes, vec![1, 3, 5, 2, 4, 6]);
}

#[test]
fn write_dense_bytes_round_trips_multi_byte_elements() {
    let data: Vec<i64> = vec![-1, 0, i64::MAX, i64::MIN, 7, -9];
    let source = Owned::i64(&[2, 3], &data);
    let dense = to_dense_bytes(&source.view()).unwrap();

    let mut sink = Owned::i64(&[2, 3], &[0; 6]);
    write_dense_bytes(&mut sink.view_mut(), &dense).unwrap();
    assert_eq!(sink.to_i64(), data);
    assert_eq!(sink.bytes, source.bytes);
}

#[test]
fn to_dense_bytes_honors_a_nonzero_byte_offset() {
    // The fast path must read from the *element origin*
    // (`data + byte_offset`), not from the allocation base. `Owned::view`
    // builds a zero-offset view, so construct the offset view directly.
    // Both paths route through `data_ptr`, but nothing else here pins that
    // down for the bulk copy.
    let backing = Owned::u8(&[6], &[10, 20, 30, 40, 50, 60]);
    let shape = [3usize];
    let strides = [1i64];
    let mut view = TensorView::new(
        nxrt_ep_api::DevicePtr(backing.bytes.as_ptr() as *const std::ffi::c_void),
        DataType::Uint8,
        &shape,
        &strides,
        nxrt_ir::DeviceId::cpu(),
    );
    view.byte_offset = 2;
    assert!(view.is_contiguous());
    assert_eq!(to_dense_bytes(&view).unwrap(), vec![30, 40, 50]);
    assert_eq!(
        to_dense_bytes(&view).unwrap(),
        to_dense_bytes_via_strided_walk(&view)
    );
}

#[test]
fn to_dense_bytes_handles_a_rank_zero_scalar() {
    // `numel([]) == 1` and `is_contiguous([], [])` is true, so a scalar
    // takes the fast path with `n * esize == esize`.
    let owned = Owned::i64(&[], &[-7]);
    let view = owned.view();
    assert!(view.is_contiguous());
    let dense = to_dense_bytes(&view).unwrap();
    assert_eq!(dense.len(), 8);
    assert_eq!(dense, to_dense_bytes_via_strided_walk(&view));

    let mut sink = Owned::i64(&[], &[0]);
    write_dense_bytes(&mut sink.view_mut(), &dense).unwrap();
    assert_eq!(sink.to_i64(), vec![-7]);
}

#[test]
fn write_dense_strided_matches_logical_order() {
    // Backing [2,3] row-major exposed as transposed [3,2] with strides
    // [1,3] so the write must scatter through the non-contiguous stride
    // walk. `to_f32` reads raw storage order to confirm the scatter.
    let mut backing = Owned::f32(&[2, 3], &[0.0; 6]).with_view(&[3, 2], &[1, 3]);
    let mut out = backing.view_mut();
    // Logical [[1,2],[3,4],[5,6]] over strides [1,3] lands in storage as
    // [1,3,5, 2,4,6].
    write_dense_f32(&mut out, &[1., 2., 3., 4., 5., 6.]).unwrap();
    assert_eq!(backing.to_f32(), vec![1., 3., 5., 2., 4., 6.]);
}

#[cfg(feature = "full")]
#[test]
fn private_registrations_pin_revision_and_validate_calls() {
    use nxrt_ir::{Node, NodeId, RUNTIME_DOMAIN, ValueId};
    let reg = build_cpu_registry().unwrap();
    for key in reg.keys().filter(|k| {
        matches!(
            k.domain.as_str(),
            RUNTIME_DOMAIN | crate::optimizer::CPU_DOMAIN
        )
    }) {
        assert_eq!(reg.explicit_end_version(key), key.since_version, "{key:?}");
        let blank = Node::new(NodeId(0), &key.op_type, vec![], vec![]).with_domain(&key.domain);
        assert!(
            reg.lookup_node(&blank, key.since_version).is_none(),
            "{key:?}"
        );
    }
    // Exercise real slots as well as the blank negative controls above.
    // A unary signature on RmsNormMul used to pass those controls.
    use nxrt_ir::ai_ggml::{normalization::Kind, reduction::Reduction};
    for name in Kind::ALL
        .map(Kind::name)
        .into_iter()
        .chain(Reduction::ALL.map(Reduction::name))
    {
        let arity = if matches!(name, "RmsNormBack" | "RmsNormMul" | "CountEqual") {
            2
        } else {
            1
        };
        for len in 1..=3 {
            let mut node = Node::new(
                NodeId(0),
                name,
                vec![Some(ValueId(0)); len],
                vec![ValueId(1)],
            )
            .with_domain(RUNTIME_DOMAIN);
            assert_eq!(
                reg.lookup_node(&node, 1).is_some(),
                len == arity,
                "{name} with {len} slots"
            );
            node.set_input(len - 1, None);
            assert!(
                reg.lookup_node(&node, 1).is_none(),
                "{name} missing operand"
            );
        }
    }
    let v = ValueId(0);
    let mut call = Node::new(
        NodeId(0),
        "BlockQuantizedMultiMatMul",
        vec![Some(v), Some(v), None, Some(v)],
        vec![ValueId(1), ValueId(2)],
    )
    .with_domain(RUNTIME_DOMAIN);
    assert!(reg.lookup_node(&call, 1).is_some());
    assert!(reg.lookup_node(&call, 2).is_none());
    call.version = Some(2);
    assert!(reg.lookup_node(&call, 1).is_none());
    call.version = Some(1);
    call.overload = "different".into();
    assert!(reg.lookup_node(&call, 1).is_none());
    call.overload.clear();
    call.set_input(3, None);
    assert!(reg.lookup_node(&call, 1).is_none());
}

#[cfg(feature = "full")]
#[test]
fn registry_has_all_phase1_ops() {
    let reg = build_cpu_registry().unwrap();
    let current = nxrt_ir::TARGET_ONNX_OPSET;
    for key in reg.keys().filter(|k| k.domain.is_empty()) {
        assert_eq!(key.since_version, current, "{}", key.op_type);
        assert!(reg.supports(&key.op_type, "ai.onnx", current));
        for revision in [1, current - 1, current + 1] {
            assert!(!reg.supports(&key.op_type, "", revision));
        }
    }
    assert_eq!(
        reg.keys()
            .filter(|key| {
                key.domain == nxrt_ir::RUNTIME_DOMAIN
                    && key.op_type == nxrt_ir::routed_moe::softmax_first::OP
            })
            .map(|key| key.since_version)
            .collect::<Vec<_>>(),
        [1],
    );
    for op in PHASE1_OPS.iter().copied().chain([
        "AveragePool",
        "BitCast",
        "BlackmanWindow",
        "Conv",
        "ConvTranspose",
        "CumProd",
        "CumSum",
        "DFT",
        "Dropout",
        "GlobalLpPool",
        "GridSample",
        "HammingWindow",
        "HannWindow",
        "LogSoftmax",
        "LpPool",
        "MaxPool",
        "QLinearMatMul",
        "ReduceLogSumExp",
        "Resize",
        "STFT",
        "ScatterND",
        "Softmax",
        "SpaceToDepth",
        "Split",
        "Unique",
    ]) {
        assert!(
            reg.lookup(op, "", current).is_some(),
            "missing {op} at opset {current}"
        );
    }
    assert!(
        reg.lookup("MatMulNBits", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup("SelectedQuantizedExperts", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert_eq!(nxrt_ir::RUNTIME_DOMAIN, "pkg.nxrt._private");
    for key in reg
        .keys()
        .filter(|key| key.domain == nxrt_ir::RUNTIME_DOMAIN)
    {
        assert!(
            reg.lookup(&key.op_type, "pkg.nxrt", key.since_version)
                .is_none(),
            "old private domain must not alias {} at opset {}",
            key.op_type,
            key.since_version
        );
    }
    assert!(
        reg.lookup("SelectedExperts", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(reg.lookup("GroupedMatMul", "", 29).is_some());
    assert!(
        reg.lookup("BlockQuantizedMatMul", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup(block_quantized_fused::OP_MULTI, nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup(block_quantized_fused::OP_SWIGLU, nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup(
            block_quantized_fused::OP_SHORTCONV,
            nxrt_ir::RUNTIME_DOMAIN,
            1
        )
        .is_some()
    );
    assert!(
        reg.lookup(block_quantized_fused::OP_GATED, nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup("BlockQuantizedMoE", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup("IndexShare", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup("VarlenAttention", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup("PackedVarlenAttention", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup("PackedMultiHeadAttention", "com.microsoft", 1)
            .is_none()
    );
    assert!(
        reg.lookup("SparseKvGather", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup("CompressedSparseAttention", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(reg.keys().all(|k| k.domain != "com.microsoft"));
    assert!(reg.lookup("Conv", "", 29).is_some());
    assert!(
        reg.lookup("GroupQueryAttention", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(
        reg.lookup("MultiHeadAttention", "com.microsoft", 1)
            .is_none()
    );
    assert!(
        reg.lookup("CausalConvWithState", "com.microsoft", 1)
            .is_none()
    );
    assert!(reg.lookup("LinearAttention", "com.microsoft", 1).is_none());
    for op in ["LinearAttention", "CausalConvWithState"] {
        assert!(!reg.supports(op, "", 26));
        assert!(!reg.supports(op, "ai.onnx", 28));
        assert!(reg.supports(op, "", 29));
        assert!(reg.lookup(op, "", 29).is_some());
    }
    assert!(
        reg.lookup("BlockwiseEmbedding", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(reg.lookup("SimplifiedLayerNormalization", "", 29).is_some());
    assert!(reg.supports("MatMul", "ai.onnx", 29));
    // The `MatMul + Add` fusion's contrib op now has a CPU kernel.
    assert!(reg.supports("FusedMatMulBias", nxrt_ir::RUNTIME_DOMAIN, 1));
    // The `MatMul + Add + Relu` fusion's contrib op now has a CPU kernel.
    assert!(reg.supports("FusedGemm", nxrt_ir::RUNTIME_DOMAIN, 1));
    assert!(
        reg.lookup("FusedGemm", nxrt_ir::RUNTIME_DOMAIN, 1)
            .is_some()
    );
    assert!(reg.supports("SelectedExperts", nxrt_ir::RUNTIME_DOMAIN, 1));
    for op in [
        "SkipLayerNormalization",
        "SkipSimplifiedLayerNormalization",
        "SimplifiedLayerNormalization",
    ] {
        assert!(reg.lookup(op, "com.microsoft", 1).is_none());
    }
    for op in [
        "BatchNormalization",
        "Gelu",
        "GroupNormalization",
        "InstanceNormalization",
        "LpNormalization",
        "MeanVarianceNormalization",
        "PRelu",
        "RMSNormalization",
        "RotaryEmbedding",
        "Selu",
        "ThresholdedRelu",
    ] {
        assert!(reg.lookup(op, "", current).is_some(), "{op}");
    }
    assert!(reg.lookup("RotaryEmbedding", "com.microsoft", 1).is_none());
    for &op in nxrt_ir::linalg_ops::OPS {
        assert!(
            reg.lookup(op, nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN, 1)
                .is_some(),
            "missing factory for pkg.torch.aten::{op}"
        );
    }
    for op in ["Swish", "Attention"] {
        assert!(reg.lookup(op, "ai.onnx", current).is_some());
    }
}

#[test]
fn dense_read_stays_in_bounds() {
    let a = Owned::f32(&[3, 2], &[1., 4., 2., 5., 3., 6.]);
    let v = a.view();
    view_in_bounds(v.shape, v.strides, v.byte_offset, 4, a.bytes.len()).unwrap();
}

// ─── Registry-entry derivation tests ─────────────────────────────────

/// Shared fixture: build the registry + descriptors once for all
/// descriptor-related tests, avoiding ~8 redundant full-registry
/// constructions that inflate peak memory and wall-clock time.
fn shared_registry_with_descriptors() -> &'static (OpRegistry, Vec<CpuOpDescriptor>) {
    use std::sync::OnceLock;
    static FIXTURE: OnceLock<(OpRegistry, Vec<CpuOpDescriptor>)> = OnceLock::new();
    FIXTURE.get_or_init(|| build_cpu_registry_with_descriptors().unwrap())
}

#[test]
fn build_cpu_registry_with_descriptors_returns_nonempty() {
    let (_reg, descriptors) = shared_registry_with_descriptors();
    assert!(
        descriptors.len() > 100,
        "expected >100 descriptors, got {}",
        descriptors.len()
    );
}

#[test]
fn descriptors_include_add_with_f16_bf16() {
    let (_reg, descriptors) = shared_registry_with_descriptors();
    let add_entries: Vec<_> = descriptors
        .iter()
        .filter(|d| d.op_type == "Add" && d.domain.is_empty())
        .collect();
    assert!(!add_entries.is_empty(), "Add must appear in descriptors");
    for entry in &add_entries {
        assert!(
            entry.supported_dtypes.contains(&DataType::Float16),
            "Add must advertise Float16"
        );
        assert!(
            entry.supported_dtypes.contains(&DataType::BFloat16),
            "Add must advertise BFloat16"
        );
    }
}

#[test]
fn descriptors_include_matmul_with_f16_bf16() {
    let (_reg, descriptors) = shared_registry_with_descriptors();
    let matmul_entries: Vec<_> = descriptors
        .iter()
        .filter(|d| d.op_type == "MatMul" && d.domain.is_empty())
        .collect();
    assert!(
        !matmul_entries.is_empty(),
        "MatMul must appear in descriptors"
    );
    for entry in &matmul_entries {
        assert!(
            entry.supported_dtypes.contains(&DataType::Float16),
            "MatMul must advertise Float16"
        );
        assert!(
            entry.supported_dtypes.contains(&DataType::BFloat16),
            "MatMul must advertise BFloat16"
        );
    }
}

#[test]
fn fail_closed_unknown_op_gets_f32_only() {
    // An op not in our dtype mapping should get only f32.
    let dtypes = supported_dtypes_for_op("TotallyFakeOp", "");
    assert_eq!(dtypes, &[DataType::Float32]);
    assert!(
        !dtypes.contains(&DataType::Float16),
        "unknown op must not advertise Float16"
    );
}

#[test]
fn fail_closed_pkg_nxrt_ops_get_f32_only() {
    let dtypes = supported_dtypes_for_op("BlockQuantizedMatMul", nxrt_ir::RUNTIME_DOMAIN);
    assert_eq!(dtypes, &[DataType::Float32]);
}

#[test]
fn descriptors_derived_from_real_registry_not_hand_maintained() {
    // Every plugin-visible registration must have a descriptor.
    //
    // This used to allow a delta of up to 50 and documented CNN ops as the
    // expected difference. That tolerance was hiding a real bug: the plugin
    // builds its `KernelRegistryEntry` list from these descriptors and
    // `node_passes_dtype_filter` fails closed on an op with no entry, so
    // each of the 18 missing ops (`PRelu`, `BatchNormalization`,
    // `InstanceNormalization`, `GroupNormalization`, `Conv`, pooling,
    // `Resize`, ...) was claimed by `supports_op` and then silently handed
    // back to ORT's CPU EP at capability time.
    let (reg, descriptors) = shared_registry_with_descriptors();
    let advertised: std::collections::BTreeSet<_> = descriptors
        .iter()
        .map(|d| (d.op_type.as_str(), d.domain.as_str(), d.since_version))
        .collect();
    let expected: std::collections::BTreeSet<_> = reg
        .plugin_keys()
        .filter(|k| {
            !(k.domain.is_empty() && matches!(k.op_type.as_str(), "RoiAlign" | "MaxRoiPool"))
        })
        .map(|k| (k.op_type.as_str(), k.domain.as_str(), k.since_version))
        .collect();
    assert_eq!(advertised, expected);
    assert_eq!(descriptors.len(), expected.len());
}

#[test]
fn bitshift_plugin_descriptor_keeps_open_ended_unsigned_coverage() {
    let (_, descriptors) = shared_registry_with_descriptors();
    let shifts: Vec<_> = descriptors
        .iter()
        .filter(|d| d.domain.is_empty() && d.op_type == "BitShift")
        .collect();
    assert_eq!(shifts.len(), 1);
    assert_eq!(
        (shifts[0].since_version, shifts[0].end_version),
        (11, u64::MAX)
    );
    assert_eq!(
        shifts[0].supported_dtypes,
        &[
            DataType::Uint8,
            DataType::Uint16,
            DataType::Uint32,
            DataType::Uint64
        ]
    );
}

/// Advertised dtypes must be what the kernel accepts, not a superset.
///
/// The plugin turns these into the `KernelRegistryEntry` dtype filter, so
/// an over-claim is not harmless: ORT routes the node to us, capability
/// passes, and it fails at `Run` instead of being declined up front.
/// `Conv` is the live case -- it computes through MLAS in f32 and
/// `ConvKernel::execute` rejects f64 outright, so it must advertise
/// `FLOAT_COMPUTE_DTYPES` and not `FLOAT_DTYPES`.
#[test]
fn conv_does_not_advertise_a_dtype_its_kernel_rejects() {
    let dtypes = supported_dtypes_for_op("Conv", "");
    assert!(
        !dtypes.contains(&DataType::Float64),
        "Conv advertises f64 but ConvKernel::execute rejects it: {dtypes:?}"
    );
    for want in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        assert!(dtypes.contains(&want), "Conv must still advertise {want:?}");
    }
}

#[test]
fn conv_descriptors_advertise_bf16_only_from_opset_22() {
    let (_, descriptors) = shared_registry_with_descriptors();
    let conv = descriptors
        .iter()
        .filter(|descriptor| descriptor.domain.is_empty() && descriptor.op_type == "Conv")
        .collect::<Vec<_>>();
    assert_eq!(conv.len(), 2);
    assert_eq!((conv[0].since_version, conv[0].end_version), (1, 21));
    assert_eq!(
        conv[0].supported_dtypes,
        nxrt_ir::conv::SCHEMA_PRE_BF16_DTYPES
    );
    assert_eq!((conv[1].since_version, conv[1].end_version), (22, u64::MAX));
    assert_eq!(conv[1].supported_dtypes, nxrt_ir::conv::DTYPES);
}

#[test]
fn einsum_descriptor_matches_the_canonical_kernel_dtype_contract() {
    let dtypes = supported_dtypes_for_op("Einsum", "");
    assert_eq!(dtypes, ARITH_DTYPES);
    assert!(dtypes.contains(&DataType::BFloat16));
}

#[test]
fn abs_neg_sign_descriptors_advertise_supported_integers() {
    assert_eq!(supported_dtypes_for_op("Abs", ""), ARITH_DTYPES);
    assert_eq!(supported_dtypes_for_op("Sign", ""), ARITH_DTYPES);
    assert_eq!(supported_dtypes_for_op("Neg", ""), SIGNED_ARITH_DTYPES);

    let (_reg, descriptors) = build_cpu_registry_with_descriptors().unwrap();
    let neg = descriptors
        .iter()
        .find(|d| d.domain.is_empty() && d.op_type == "Neg")
        .unwrap();
    assert!(neg.supported_dtypes.contains(&DataType::Int8));
    assert!(neg.supported_dtypes.contains(&DataType::Int16));
    assert!(!neg.supported_dtypes.contains(&DataType::Uint8));

    let sign = descriptors
        .iter()
        .find(|d| d.domain.is_empty() && d.op_type == "Sign")
        .unwrap();
    assert!(sign.supported_dtypes.contains(&DataType::Int16));
    assert!(sign.supported_dtypes.contains(&DataType::Uint8));
}

/// The descriptor order is leaked into a `'static` slice handed to ORT, so
/// it must not depend on hash-map iteration order.
#[test]
fn descriptors_are_deterministically_ordered() {
    let (_r, a) = build_cpu_registry_with_descriptors().unwrap();
    let (_r2, b) = build_cpu_registry_with_descriptors().unwrap();
    let key = |d: &CpuOpDescriptor| (d.domain.clone(), d.op_type.clone(), d.since_version);
    assert_eq!(
        a.iter().map(key).collect::<Vec<_>>(),
        b.iter().map(key).collect::<Vec<_>>()
    );
}

#[test]
fn packed_cast_dtypes_do_not_expand_plugin_descriptors() {
    let (registry, descriptors) = build_cpu_registry_with_descriptors().unwrap();
    for opset in [21, 25] {
        assert!(registry.supports("Cast", "", opset));
        assert!(registry.supports("CastLike", "", opset));
    }
    let cast_versions = descriptors
        .iter()
        .filter(|descriptor| descriptor.op_type == "Cast")
        .map(|descriptor| descriptor.since_version)
        .collect::<Vec<_>>();
    let cast_like_versions = descriptors
        .iter()
        .filter(|descriptor| descriptor.op_type == "CastLike")
        .map(|descriptor| descriptor.since_version)
        .collect::<Vec<_>>();
    assert_eq!(cast_versions, vec![1, 28]);
    assert_eq!(cast_like_versions, vec![15]);
    for descriptor in descriptors
        .iter()
        .filter(|descriptor| matches!(descriptor.op_type.as_str(), "Cast" | "CastLike"))
    {
        for packed in [
            DataType::Uint4,
            DataType::Int4,
            DataType::Uint2,
            DataType::Int2,
        ] {
            assert!(
                !descriptor.supported_dtypes.contains(&packed),
                "CPU ORT plugin descriptor {:?} must not advertise standalone packed dtype {packed:?}",
                descriptor.op_type
            );
        }
    }
}

#[test]
fn dense_byte_helpers_reject_non_host_and_avoid_empty_shape_overflow() {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;

    let gpu_in = TensorView::new(
        DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
        DataType::Float32,
        &[2],
        &[1],
        DeviceId::cuda(0),
    );
    let err = to_dense_bytes(&gpu_in).unwrap_err().to_string();
    assert!(err.contains("Host-accessible"), "{err}");

    let mut gpu_out = TensorMut::new(
        DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
        DataType::Float32,
        &[2],
        &[1],
        DeviceId::cuda(0),
    );
    let err = write_dense_bytes(&mut gpu_out, &[0u8; 8])
        .unwrap_err()
        .to_string();
    assert!(err.contains("Host-accessible"), "{err}");

    // Huge non-zero axes paired with a zero axis must return empty without overflowing.
    let huge = 1usize << (usize::BITS / 2 + 1);
    let empty_shape = [huge, huge, 0];
    let empty_in = TensorView::new(
        DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
        DataType::Float32,
        &empty_shape,
        &[0, 0, 1],
        DeviceId::cpu(),
    );
    assert!(to_dense_bytes(&empty_in).unwrap().is_empty());

    let mut empty_out = TensorMut::new(
        DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
        DataType::Float32,
        &empty_shape,
        &[0, 0, 1],
        DeviceId::cpu(),
    );
    write_dense_bytes(&mut empty_out, &[]).unwrap();

    // Broadcast view whose materialized byte count exceeds isize::MAX must
    // return a clean error rather than panicking inside `vec!`.
    let mut one = 7u8;
    let giant_shape = [1usize << (usize::BITS - 2), 2];
    let giant = TensorView::new(
        DevicePtr((&raw mut one).cast()),
        DataType::Uint8,
        &giant_shape,
        &[0, 0],
        DeviceId::cpu(),
    );
    let err = to_dense_bytes(&giant).unwrap_err().to_string();
    assert!(err.contains("allocation limit"), "{err}");

    // `to_dense_f32` and `write_dense_f32` share the same host & empty-shape guards.
    assert!(
        to_dense_f32(&gpu_in)
            .unwrap_err()
            .to_string()
            .contains("Host-accessible")
    );
    assert!(
        write_dense_f32(&mut gpu_out, &[0.0, 0.0])
            .unwrap_err()
            .to_string()
            .contains("Host-accessible")
    );
    assert!(to_dense_f32(&empty_in).unwrap().is_empty());
    assert!(contiguous_f32_slice(&empty_in).unwrap().is_empty());
    write_dense_f32(&mut empty_out, &[]).unwrap();
}
