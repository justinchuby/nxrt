use super::*;

pub(super) fn model_node(
    a_shape: &[usize],
    b_shape: &[usize],
    scales_shape: &[usize],
    zero_points_shape: Option<&[usize]>,
    output_shape: &[usize],
    k: usize,
    n: usize,
    block_size: usize,
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let mut inputs = Vec::new();
    for (name, dtype, shape) in [
        ("A", DataType::Float32, a_shape),
        ("B", DataType::Uint8, b_shape),
        ("scales", DataType::Float32, scales_shape),
    ] {
        let value = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
        graph.add_input(value);
        inputs.push(Some(value));
    }
    if let Some(shape) = zero_points_shape {
        let value = graph.create_named_value(
            "zero_points",
            DataType::Uint8,
            static_shape(shape.iter().copied()),
        );
        graph.add_input(value);
        inputs.push(Some(value));
    }
    let output = graph.create_named_value(
        "Y",
        DataType::Float32,
        static_shape(output_shape.iter().copied()),
    );
    let mut node = Node::new(NodeId(0), "MatMulNBits", inputs, vec![output]);
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    node.attributes.insert("K".into(), Attribute::Int(k as i64));
    node.attributes.insert("N".into(), Attribute::Int(n as i64));
    node.attributes.insert("bits".into(), Attribute::Int(4));
    node.attributes
        .insert("block_size".into(), Attribute::Int(block_size as i64));
    let node = graph.insert_node(node);
    graph.add_output(output);
    (graph, node)
}

pub(super) fn governed_dense_resources(
    bytes: usize,
    retention: usize,
) -> (
    nxrt_memory_governor::MemoryLedger,
    crate::CpuMemoryResources,
) {
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};
    let governor = MemoryLedger::new(LeaseLedger::new(0, bytes as u64, 0));
    let memory = crate::DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap();
    let resources = crate::CpuMemoryResources::new(
        memory,
        crate::CpuWeightCacheLimits {
            dense_bytes: retention,
            expert_bytes: 0,
        },
    )
    .unwrap();
    (governor, resources)
}

pub(super) fn governed_dense_node(k: usize, n: usize, bits: usize, block: usize) -> Node {
    let mut node = crate::kernels::test_call(NodeId(0), "MatMulNBits", 3);
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in [("K", k), ("N", n), ("bits", bits), ("block_size", block)] {
        node.attributes
            .insert(name.into(), Attribute::Int(value as i64));
    }
    node
}

pub(super) fn cached_dense_weight(kernel: &MatMulNBitsKernel) -> Option<Arc<GrantedWeight>> {
    kernel.dense_weights.test_get(&kernel.dense_key().unwrap())
}

pub(super) fn set_test_dense_retention(kernel: &mut MatMulNBitsKernel, enabled: bool) {
    kernel.dense_weights = Arc::new(WeightCache::new(
        crate::DerivedWeightMemory::default(),
        if enabled {
            super::super::super::weight_cache::configured_dense_weight_cache_bytes()
        } else {
            0
        },
    ));
}

pub(super) fn test_kernel(k: usize, n: usize, block_size: usize) -> MatMulNBitsKernel {
    MatMulNBitsKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        k,
        n,
        bits: 4,
        block_size,
        accuracy_level: 0,
        post_store_bias: false,
        round_affine_weights: false,
        flops: None,
        constant_inputs: [false; 5],
        dense_weights: Arc::new(WeightCache::default()),
        weight_memory: DerivedWeightMemory::default(),
        native_packs: Arc::new(NativePackCaches::new(&DerivedWeightMemory::default())),
        shared_pack_registry: Arc::new(SharedNBitsPackRegistry::default()),
        shared_pack_entry: None,
    }
}

/// [`test_kernel`] with `bits = 8`, for tests that need to call a
/// bit-width-gated method directly rather than through `dyn Kernel`.
#[cfg(target_arch = "x86_64")]
pub(super) fn test_kernel_8bit(k: usize, n: usize, block_size: usize) -> MatMulNBitsKernel {
    MatMulNBitsKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        bits: 8,
        ..test_kernel(k, n, block_size)
    }
}

/// Reference dequant of a packed int4 weight against `f32` activations, in
/// `f64`.
///
/// Independent of every production helper on purpose: it reads the ONNX
/// nibble layout literally (element `2i` is the low nibble of byte `i`) and
/// accumulates in `f64`, so it is a statement about what the operator
/// *means* rather than about how any kernel computes it.
pub(super) fn int4_f64_reference(
    activation: &[f32],
    packed: &[u8],
    scales: &[f32],
    zero_points: Option<&[u8]>,
    n: usize,
    k: usize,
    block_size: usize,
) -> Vec<f64> {
    let k_blocks = k.div_ceil(block_size);
    let blob = block_size / 2;
    let zp_row_bytes = k_blocks.div_ceil(2);
    let mut out = vec![0.0f64; n];
    for (column, value) in out.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for block in 0..k_blocks {
            let scale = scales[column * k_blocks + block] as f64;
            let zero_point = zero_points.map_or(8u8, |points| {
                let byte = points[column * zp_row_bytes + block / 2];
                if block.is_multiple_of(2) {
                    byte & 0x0f
                } else {
                    byte >> 4
                }
            }) as f64;
            let base = (column * k_blocks + block) * blob;
            for offset in 0..block_size {
                let depth = block * block_size + offset;
                if depth >= k {
                    break;
                }
                let byte = packed[base + offset / 2];
                let quantized = if offset.is_multiple_of(2) {
                    byte & 0x0f
                } else {
                    byte >> 4
                } as f64;
                acc += (quantized - zero_point) * scale * activation[depth] as f64;
            }
        }
        *value = acc;
    }
    out
}

pub(super) fn accuracy4_kernel(k: usize, n: usize, block_size: usize) -> MatMulNBitsKernel {
    MatMulNBitsKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        accuracy_level: 4,
        ..test_kernel(k, n, block_size)
    }
}

/// Serializes tests that positively assert a node
/// reached MLAS SQNBit, so they never observe each other's setting under
/// Rust's parallel test harness. Route-agnostic correctness tests do not need
/// it: both the borrowed and MLAS routes are byte-identical, and every
/// residency assertion checks `is_none`, which a disabled flag preserves.
pub(super) static CACHE_FLAG_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Build the constant `MatMulNBits` decode inputs for a bits=4 weight.
pub(super) fn cache_probe_inputs(
    weights: &[f32],
    a: &[f32],
    n: usize,
    k: usize,
    block_size: usize,
    asymmetric: bool,
) -> (Owned, Owned, Owned, Option<Owned>) {
    let blocks = k.div_ceil(block_size);
    let (packed, scales, zps, _) = quantize(weights, n, k, block_size, asymmetric);
    let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
    let scales_t = Owned::f32(&[n, blocks], &scales);
    let a_t = Owned::f32(&[1, k], a);
    let zp_t = zps.as_ref().map(|z| Owned::u8(&[n, blocks.div_ceil(2)], z));
    (b, scales_t, a_t, zp_t)
}

/// `None` if none is populated yet. Which cache is filled depends on the
/// route: MLAS SQNBit (`mlas_shards` or serialized `mlas_packed`) when
/// available, otherwise the hand GEMV/int8 caches. Returning a raw address
/// lets tests assert the cache is *reused* (stable) across calls, not merely
/// populated. Native packs and f32 payloads keep stable Arc allocations
/// while retained, and may be rebuilt after pressure evicts an idle slot.
pub(super) fn prepack_cache_ptr(kernel: &MatMulNBitsKernel) -> Option<*const ()> {
    if let Some(w) = cached_dense_weight(kernel) {
        return Some(Arc::as_ptr(&w).cast());
    }
    if let Some(w) = kernel.native_packs.int8_weight.get() {
        return Some(Arc::as_ptr(&w).cast());
    }
    if let Some(w) = kernel.native_packs.packed_int4_weight.get() {
        return Some(Arc::as_ptr(&w).cast());
    }
    if let Some(w) = kernel.native_packs.packed_kai_qsi4_weight.get() {
        return Some(Arc::as_ptr(&w).cast());
    }
    if let Some(w) = kernel.native_packs.packed_nbits_weight.get() {
        return Some(Arc::as_ptr(&w).cast());
    }
    if let Some(w) = kernel.native_packs.packed_kai_qsi8_weight.get() {
        return Some(Arc::as_ptr(&w).cast());
    }

    None
}

/// True when a constant `MatMulNBits` weight has been prepacked into any of
/// the reuse caches (see [`prepack_cache_ptr`]).
pub(super) fn prepack_cache_populated(kernel: &MatMulNBitsKernel) -> bool {
    prepack_cache_ptr(kernel).is_some()
}
