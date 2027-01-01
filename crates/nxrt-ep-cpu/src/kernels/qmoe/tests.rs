mod snapshot_workspace_tests;
use crate::kernels::moe::reference_routing_weights;

use super::*;
use crate::CpuExecutionProvider;
use crate::kernels::testutil::{Owned, PreparedTestKernel};
use crate::weight_offload::{WeightOffloadMode, WeightOffloadStats, metrics};
use nxrt_ep_api::{DevicePtr, ExecutionProvider};
use nxrt_ir::weight_layout::Pageability;
use nxrt_ir::{Attribute, DeviceId, Graph, NodeId, WeightRef, static_shape};
use nxrt_loader::{Model, WeightStore, load_model_with_weights};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

fn with_routing_bytes(
    base: usize,
    rows: usize,
    experts: usize,
    k: usize,
    has_weights: bool,
) -> usize {
    if rows == 0 {
        return base;
    }
    let k = k.min(experts);
    let index = std::mem::size_of::<usize>();
    let selection = std::mem::size_of::<(usize, f32)>();
    let body = rows * k * (selection + index)
        + (3 * experts + 1) * index
        + if has_weights { 0 } else { experts * 4 };
    base.next_multiple_of(std::mem::align_of::<usize>())
        + body.next_multiple_of(std::mem::align_of::<(usize, f32)>())
        + k * selection
}

fn in_single_pool(body: impl FnOnce() + Send) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(body);
}

fn bank_snapshot_views<'a>(
    packed: TensorView<'a>,
    scales: TensorView<'a>,
    points: Option<TensorView<'a>>,
) -> [TensorView<'a>; input_workspace::COUNT] {
    let mut views = [TensorView::absent(DataType::Float32); input_workspace::COUNT];
    views[0] = scales;
    views[1] = scales;
    views[2] = packed;
    views[3] = scales;
    views[5] = packed;
    views[6] = scales;
    if let Some(points) = points {
        views[11] = points;
        views[12] = points;
    }
    views
}
fn bank_snapshot_storage(inputs: &InputSnapshots) -> [Vec<f32>; input_workspace::COUNT] {
    inputs
        .layouts(false)
        .unwrap()
        .map(|layout| vec![f32::NAN; layout.size() / 4])
}

fn fixed_plan(shards: usize) -> DecodedProjectionPlan {
    DecodedProjectionPlan::new(
        std::num::NonZeroUsize::new(shards).unwrap(),
        std::num::NonZeroUsize::new(1).unwrap(),
    )
}

fn test_kernel(graph: &Graph, node: NodeId) -> QMoEKernel {
    QMoEKernel::new(graph.node(node), test_resources().expert_cache().clone()).unwrap()
}

struct Quantized {
    packed: Vec<u8>,
    scales: Vec<f32>,
    zero_points: Option<Vec<u8>>,
    dequantized: Vec<f32>,
}

fn quantize(
    experts: usize,
    out_features: usize,
    in_features: usize,
    bits: usize,
    block_size: usize,
    affine: bool,
) -> Quantized {
    let pack_size = 8 / bits;
    let blocks = in_features / block_size;
    let packed_in = in_features / pack_size;
    let zp_bytes = blocks.div_ceil(pack_size);
    let mask = if bits == 8 {
        u8::MAX
    } else {
        (1u8 << bits) - 1
    };
    let default_zp = 1u8 << (bits - 1);
    let mut packed = vec![0u8; experts * out_features * packed_in];
    let mut scales = vec![0.0f32; experts * out_features * blocks];
    let mut zero_points = affine.then(|| vec![0u8; experts * out_features * zp_bytes]);
    let mut dequantized = vec![0.0f32; experts * out_features * in_features];

    for expert in 0..experts {
        for row in 0..out_features {
            for block in 0..blocks {
                let scale = 0.25 + 0.125 * ((expert + row + block) % 3) as f32;
                scales[(expert * out_features + row) * blocks + block] = scale;
                let zero_point = if affine {
                    default_zp.saturating_sub(((expert + row + block) % 2) as u8)
                } else {
                    default_zp
                };
                if let Some(points) = &mut zero_points {
                    let index = (expert * out_features + row) * zp_bytes + block / pack_size;
                    points[index] |= zero_point << ((block % pack_size) * bits);
                }
                for offset in 0..block_size {
                    let depth = block * block_size + offset;
                    let centered = ((expert * 3 + row * 5 + depth * 7) % 7) as i16 - 3;
                    let quantized = (centered + zero_point as i16) as u8 & mask;
                    let packed_index =
                        (expert * out_features + row) * packed_in + depth / pack_size;
                    packed[packed_index] |= quantized << ((depth % pack_size) * bits);
                    dequantized[(expert * out_features + row) * in_features + depth] =
                        (quantized as f32 - zero_point as f32) * scale;
                }
            }
        }
    }
    Quantized {
        packed,
        scales,
        zero_points,
        dequantized,
    }
}

fn model_node(
    op: &str,
    inputs: &[Option<(DataType, &[usize])>],
    output_shape: &[usize],
    attrs: &[(&str, Attribute)],
) -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let inputs = inputs
        .iter()
        .enumerate()
        .map(|(index, input)| {
            input.map(|(dtype, shape)| {
                let value = graph.create_named_value(
                    format!("input_{index}"),
                    dtype,
                    static_shape(shape.iter().copied()),
                );
                graph.add_input(value);
                value
            })
        })
        .collect();
    let output = graph.create_named_value(
        "output",
        DataType::Float32,
        static_shape(output_shape.iter().copied()),
    );
    let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in attrs {
        node.attributes.insert((*name).into(), value.clone());
    }
    let node = graph.insert_node(node);
    graph.add_output(output);
    (graph, node)
}

fn kernel(graph: &Graph, node: NodeId) -> Result<Box<dyn Kernel>> {
    let model = Model::new(graph);
    CpuExecutionProvider::with_resources(test_resources())
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
}

fn attributes(
    bits: usize,
    block_size: usize,
    k: usize,
    normalize: bool,
) -> Vec<(&'static str, Attribute)> {
    vec![
        ("expert_weight_bits", Attribute::Int(bits as i64)),
        ("block_size", Attribute::Int(block_size as i64)),
        ("k", Attribute::Int(k as i64)),
        ("activation_type", Attribute::String(b"identity".to_vec())),
        (
            "normalize_routing_weights",
            Attribute::Int(i64::from(normalize)),
        ),
    ]
}

fn assert_close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5,
            "index {index}: got {got}, want {want}"
        );
    }
}

fn tiny_owned(dtype: DataType, shape: &[usize]) -> Owned {
    Owned {
        bytes: vec![0; dtype.byte_size().max(1)],
        shape: shape.to_vec(),
        strides: vec![0; shape.len()],
        dtype,
    }
}

fn overflow_test_kernel() -> QMoEKernel {
    let inputs = [
        Some((DataType::Float32, &[1, 16][..])),
        Some((DataType::Float32, &[1, 1])),
        Some((DataType::Uint8, &[1, 16, 8])),
        Some((DataType::Float32, &[1, 16, 1])),
        None,
        Some((DataType::Uint8, &[1, 16, 8])),
        Some((DataType::Float32, &[1, 16, 1])),
    ];
    let attrs = attributes(4, 16, 1, false);
    let (graph, node) = model_node("SelectedQuantizedExperts", &inputs, &[1, 16], &attrs);
    test_kernel(&graph, node)
}

fn assert_kernel_failure_contains(result: Result<()>, expected: &str) {
    match result {
        Err(EpError::KernelFailed(message)) => {
            assert!(
                message.contains(expected),
                "expected error containing '{expected}', got '{message}'"
            );
        }

        Err(other) => panic!("expected KernelFailed, got {other}"),
        Ok(()) => panic!("overflowing QMoE input unexpectedly succeeded"),
    }
}

struct MmapRun {
    output: Vec<f32>,
    catalogs_pageable: bool,
    selected_source_bytes: usize,
}

fn interleave_u8(source: &[u8], experts: usize, rows: usize, cols: usize) -> Vec<u8> {
    let mut output = vec![0u8; source.len()];
    for expert in 0..experts {
        for row in 0..rows {
            for col in 0..cols {
                output[(row * experts + expert) * cols + col] =
                    source[(expert * rows + row) * cols + col];
            }
        }
    }
    output
}

fn interleave_f32(source: &[f32], experts: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; source.len()];
    for expert in 0..experts {
        for row in 0..rows {
            for col in 0..cols {
                output[(row * experts + expert) * cols + col] =
                    source[(expert * rows + row) * cols + col];
            }
        }
    }
    output
}

fn append_f32_bytes(target: &mut Vec<u8>, values: &[f32]) {
    target.extend(values.iter().flat_map(|value| value.to_le_bytes()));
}

struct TempExternalFixture {
    dir: PathBuf,
    path: PathBuf,
}

impl TempExternalFixture {
    fn write(bytes: &[u8]) -> Self {
        static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let base = std::env::temp_dir();
        for _ in 0..64 {
            let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = base.join(format!("onnx-genai-qmoe-{pid}-{id}-{nanos}"));
            let builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            let builder = {
                use std::os::unix::fs::DirBuilderExt;
                let mut private = builder;
                private.mode(0o700);
                private
            };
            match builder.create(&dir) {
                Ok(()) => {
                    let path = dir.join("weights.bin");
                    let fixture = Self { dir, path };
                    std::fs::write(&fixture.path, bytes).expect("write external weights");
                    return fixture;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("create private QMoE temp dir {}: {err}", dir.display()),
            }
        }
        panic!("failed to allocate unique private QMoE temp directory after 64 attempts");
    }

    fn path(&self) -> PathBuf {
        self.path.clone()
    }
}

impl Drop for TempExternalFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_dir(&self.dir);
    }
}

fn mapped_tensor_view<'a>(
    store: &'a WeightStore,
    weight: &'a WeightRef,
    shape: &'a [usize],
    strides: &'a [i64],
    dtype: DataType,
) -> TensorView<'a> {
    let bytes = store.bytes(weight).expect("mapped weight bytes");
    let (mapping_id, offset, len) = store
        .external_mmap_provenance(weight)
        .expect("mapped weight provenance");
    TensorView::new(
        DevicePtr(bytes.as_ptr().cast()),
        dtype,
        shape,
        strides,
        DeviceId::cpu(),
    )
    .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
        mapping_id,
        offset,
        len,
    }))
}

fn run_mmap_qmoe(enabled: bool, interleaved: bool, input: &[f32], router: &[f32]) -> MmapRun {
    run_mmap_qmoe_with_k(enabled, interleaved, input, router, 1)
}

fn run_mmap_qmoe_with_k(
    enabled: bool,
    interleaved: bool,
    input: &[f32],
    router: &[f32],
    k: usize,
) -> MmapRun {
    run_mmap_qmoe_sequence(enabled, interleaved, input, &[router], k)
}

fn run_mmap_qmoe_sequence(
    enabled: bool,
    interleaved: bool,
    input: &[f32],
    routers: &[&[f32]],
    k: usize,
) -> MmapRun {
    run_mmap_qmoe_sequence_prefetch(
        enabled,
        interleaved,
        input,
        routers,
        k,
        true,
        test_resources(),
        1.0,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_mmap_qmoe_sequence_prefetch(
    enabled: bool,
    interleaved: bool,
    input: &[f32],
    routers: &[&[f32]],
    k: usize,
    prefetch_experts: bool,
    resources: crate::CpuMemoryResources,
    scale_multiplier: f32,
) -> MmapRun {
    const EXPERTS: usize = 4;
    const HIDDEN: usize = 16;
    assert!(input.len().is_multiple_of(HIDDEN));
    let rows = input.len() / HIDDEN;
    const INTER: usize = 16;
    const BITS: usize = 4;
    const BLOCK: usize = 16;
    const PACKED: usize = HIDDEN / 2;
    const BLOCKS: usize = 1;

    let mut fc1 = quantize(EXPERTS, INTER, HIDDEN, BITS, BLOCK, false);
    let mut fc2 = quantize(EXPERTS, HIDDEN, INTER, BITS, BLOCK, false);
    for scale in fc1.scales.iter_mut().chain(&mut fc2.scales) {
        *scale *= scale_multiplier;
    }
    let fc1_packed = if interleaved {
        interleave_u8(&fc1.packed, EXPERTS, INTER, PACKED)
    } else {
        fc1.packed
    };
    let fc1_scales = if interleaved {
        interleave_f32(&fc1.scales, EXPERTS, INTER, BLOCKS)
    } else {
        fc1.scales
    };
    let fc2_packed = if interleaved {
        interleave_u8(&fc2.packed, EXPERTS, HIDDEN, PACKED)
    } else {
        fc2.packed
    };
    let fc2_scales = if interleaved {
        interleave_f32(&fc2.scales, EXPERTS, HIDDEN, BLOCKS)
    } else {
        fc2.scales
    };

    let mut external = vec![0u8; 4];
    let fc1_packed_offset = external.len();
    external.extend_from_slice(&fc1_packed);
    let fc1_scales_offset = external.len();
    append_f32_bytes(&mut external, &fc1_scales);
    let fc2_packed_offset = external.len();
    external.extend_from_slice(&fc2_packed);
    let fc2_scales_offset = external.len();
    append_f32_bytes(&mut external, &fc2_scales);

    let fixture = TempExternalFixture::write(&external);
    let path = fixture.path();
    let fc1_packed_ref = WeightRef::External {
        path: path.clone(),
        offset: fc1_packed_offset,
        length: fc1_packed.len(),
        dtype: DataType::Uint8,
        dims: vec![EXPERTS, INTER, PACKED],
    };
    let fc1_scales_ref = WeightRef::External {
        path: path.clone(),
        offset: fc1_scales_offset,
        length: fc1_scales.len() * 4,
        dtype: DataType::Float32,
        dims: vec![EXPERTS, INTER, BLOCKS],
    };
    let fc2_packed_ref = WeightRef::External {
        path: path.clone(),
        offset: fc2_packed_offset,
        length: fc2_packed.len(),
        dtype: DataType::Uint8,
        dims: vec![EXPERTS, HIDDEN, PACKED],
    };
    let fc2_scales_ref = WeightRef::External {
        path: path.clone(),
        offset: fc2_scales_offset,
        length: fc2_scales.len() * 4,
        dtype: DataType::Float32,
        dims: vec![EXPERTS, HIDDEN, BLOCKS],
    };

    let order = if interleaved {
        ExpertStorageOrder::Interleaved
    } else {
        ExpertStorageOrder::ExpertMajor
    };
    let layout = |rows_per_expert, storage_elements_per_row| ExpertTensorLayout {
        version: 1,
        source_shape: vec![EXPERTS, rows_per_expert, storage_elements_per_row],
        experts: EXPERTS,
        rows_per_expert,
        storage_elements_per_row,
        order,
        quantization: Some(ExpertQuantization {
            bits: BITS,
            block_size: BLOCK,
            blocks_per_row: BLOCKS,
        }),
    };
    let catalogs = [
        WeightRegionCatalog::classify(&fc1_packed_ref, layout(INTER, PACKED)),
        WeightRegionCatalog::classify(&fc1_scales_ref, layout(INTER, BLOCKS)),
        WeightRegionCatalog::classify(&fc2_packed_ref, layout(HIDDEN, PACKED)),
        WeightRegionCatalog::classify(&fc2_scales_ref, layout(HIDDEN, BLOCKS)),
    ];
    let selected_source_bytes = [1usize, 3usize]
        .into_iter()
        .flat_map(|expert| catalogs.iter().map(move |catalog| (catalog, expert)))
        .map(|(catalog, expert)| catalog.region(expert).map_or(0, |region| region.len))
        .sum();

    let mut store = WeightStore::new();
    store.map_external(&path).expect("map external weights");
    let packed_strides = if interleaved {
        [PACKED as i64, (EXPERTS * PACKED) as i64, 1]
    } else {
        [(INTER * PACKED) as i64, PACKED as i64, 1]
    };
    let fc2_packed_strides = if interleaved {
        [PACKED as i64, (EXPERTS * PACKED) as i64, 1]
    } else {
        [(HIDDEN * PACKED) as i64, PACKED as i64, 1]
    };
    let scale_strides = if interleaved {
        [BLOCKS as i64, (EXPERTS * BLOCKS) as i64, 1]
    } else {
        [(INTER * BLOCKS) as i64, BLOCKS as i64, 1]
    };
    let fc2_scale_strides = if interleaved {
        [BLOCKS as i64, (EXPERTS * BLOCKS) as i64, 1]
    } else {
        [(HIDDEN * BLOCKS) as i64, BLOCKS as i64, 1]
    };
    let fc1_packed_shape = [EXPERTS, INTER, PACKED];
    let fc1_scale_shape = [EXPERTS, INTER, BLOCKS];
    let fc2_packed_shape = [EXPERTS, HIDDEN, PACKED];
    let fc2_scale_shape = [EXPERTS, HIDDEN, BLOCKS];
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/qmoe_weight_offload/model.onnx.textproto");
    let (graph, fixture_store) =
        load_model_with_weights(&fixture, &nxrt_loader::OnnxLoadLimits::default())
            .expect("load ONNX IR QMoE fixture");
    let node = graph
        .nodes()
        .iter()
        .find_map(|(id, node)| (node.op_type == "QMoE").then_some(id))
        .expect("QMoE fixture node");
    for input in [2usize, 3, 5, 6] {
        let value = graph.node(node).inputs()[input].expect("initializer input");
        assert!(matches!(
            graph.initializers().get(&value),
            Some(WeightRef::External { .. })
        ));
    }
    drop(fixture_store);
    let mut attributes = MoeAttributes::from_node(graph.node(node)).expect("attributes");
    attributes.k = k;
    let kernel = QMoEKernel {
        layer_id: graph.node(node).id().0,
        attributes,
        bits: BITS,
        block_size: BLOCK,
        weight_offload: WeightOffloadMode { enabled },
        host_cache: resources.expert_cache().clone(),
        prefetch_experts,
        prepared_projection: std::cell::Cell::new(None),
    };
    let x = Owned::f32(&[rows, HIDDEN], input);
    let mut final_output = None;
    for router in routers {
        let router = Owned::f32(&[rows, EXPERTS], router);
        let mut output = Owned::zeros_f32(&[rows, HIDDEN]);
        kernel
            .execute_prepared(
                &[
                    x.view(),
                    router.view(),
                    mapped_tensor_view(
                        &store,
                        &fc1_packed_ref,
                        &fc1_packed_shape,
                        &packed_strides,
                        DataType::Uint8,
                    ),
                    mapped_tensor_view(
                        &store,
                        &fc1_scales_ref,
                        &fc1_scale_shape,
                        &scale_strides,
                        DataType::Float32,
                    ),
                    TensorView::absent(DataType::Float32),
                    mapped_tensor_view(
                        &store,
                        &fc2_packed_ref,
                        &fc2_packed_shape,
                        &fc2_packed_strides,
                        DataType::Uint8,
                    ),
                    mapped_tensor_view(
                        &store,
                        &fc2_scales_ref,
                        &fc2_scale_shape,
                        &fc2_scale_strides,
                        DataType::Float32,
                    ),
                ],
                &mut [output.view_mut()],
            )
            .expect("run mmap QMoE");
        final_output = Some(output.to_f32());
    }
    let output = final_output.expect("at least one QMoE execution");
    drop(store);
    drop(fixture);
    MmapRun {
        output,
        catalogs_pageable: catalogs
            .iter()
            .all(|catalog| catalog.pageability() == &Pageability::Pageable),
        selected_source_bytes,
    }
}

/// Configurable mmap-backed route-first QMoE workload used for A/B
/// prefetch benchmarking. Unlike [`run_mmap_qmoe_sequence_prefetch`] (small
/// 16-wide fixture), this builds arbitrarily sized expert-major weights so
/// the host-side dequant cost is large enough to observe compute/transfer
/// overlap. Returns the final output, a stats snapshot, and the wall-clock
/// elapsed across all decode steps.
#[allow(clippy::too_many_arguments)]
fn run_route_first_bench(
    experts: usize,
    hidden: usize,
    inter: usize,
    bits: usize,
    block: usize,
    rows: usize,
    k: usize,
    host_cache_budget: u64,
    routers: &[Vec<f32>],
    prefetch_experts: bool,
) -> (Vec<f32>, WeightOffloadStats, std::time::Duration) {
    let pack_size = 8 / bits;
    let packed_fc1 = hidden / pack_size;
    let packed_fc2 = inter / pack_size;
    let blocks_fc1 = hidden / block;
    let blocks_fc2 = inter / block;

    let fc1 = quantize(experts, inter, hidden, bits, block, false);
    let fc2 = quantize(experts, hidden, inter, bits, block, false);

    let mut external = vec![0u8; 4];
    let fc1_packed_offset = external.len();
    external.extend_from_slice(&fc1.packed);
    let fc1_scales_offset = external.len();
    append_f32_bytes(&mut external, &fc1.scales);
    let fc2_packed_offset = external.len();
    external.extend_from_slice(&fc2.packed);
    let fc2_scales_offset = external.len();
    append_f32_bytes(&mut external, &fc2.scales);

    let fixture = TempExternalFixture::write(&external);
    let path = fixture.path();

    let fc1_packed_ref = WeightRef::External {
        path: path.clone(),
        offset: fc1_packed_offset,
        length: fc1.packed.len(),
        dtype: DataType::Uint8,
        dims: vec![experts, inter, packed_fc1],
    };
    let fc1_scales_ref = WeightRef::External {
        path: path.clone(),
        offset: fc1_scales_offset,
        length: fc1.scales.len() * 4,
        dtype: DataType::Float32,
        dims: vec![experts, inter, blocks_fc1],
    };
    let fc2_packed_ref = WeightRef::External {
        path: path.clone(),
        offset: fc2_packed_offset,
        length: fc2.packed.len(),
        dtype: DataType::Uint8,
        dims: vec![experts, hidden, packed_fc2],
    };
    let fc2_scales_ref = WeightRef::External {
        path: path.clone(),
        offset: fc2_scales_offset,
        length: fc2.scales.len() * 4,
        dtype: DataType::Float32,
        dims: vec![experts, hidden, blocks_fc2],
    };

    let layout = |rows_per_expert, storage_elements_per_row, blocks_per_row| ExpertTensorLayout {
        version: 1,
        source_shape: vec![experts, rows_per_expert, storage_elements_per_row],
        experts,
        rows_per_expert,
        storage_elements_per_row,
        order: ExpertStorageOrder::ExpertMajor,
        quantization: Some(ExpertQuantization {
            bits,
            block_size: block,
            blocks_per_row,
        }),
    };
    let catalogs = [
        WeightRegionCatalog::classify(&fc1_packed_ref, layout(inter, packed_fc1, blocks_fc1)),
        WeightRegionCatalog::classify(&fc1_scales_ref, layout(inter, blocks_fc1, blocks_fc1)),
        WeightRegionCatalog::classify(&fc2_packed_ref, layout(hidden, packed_fc2, blocks_fc2)),
        WeightRegionCatalog::classify(&fc2_scales_ref, layout(hidden, blocks_fc2, blocks_fc2)),
    ];
    assert!(
        catalogs
            .iter()
            .all(|catalog| catalog.pageability() == &Pageability::Pageable),
        "benchmark weights must be pageable to exercise route-first offload"
    );

    let mut store = WeightStore::new();
    store.map_external(&path).expect("map external weights");
    let fc1_packed_shape = [experts, inter, packed_fc1];
    let fc1_scale_shape = [experts, inter, blocks_fc1];
    let fc2_packed_shape = [experts, hidden, packed_fc2];
    let fc2_scale_shape = [experts, hidden, blocks_fc2];
    let fc1_packed_strides = [(inter * packed_fc1) as i64, packed_fc1 as i64, 1];
    let fc1_scale_strides = [(inter * blocks_fc1) as i64, blocks_fc1 as i64, 1];
    let fc2_packed_strides = [(hidden * packed_fc2) as i64, packed_fc2 as i64, 1];
    let fc2_scale_strides = [(hidden * blocks_fc2) as i64, blocks_fc2 as i64, 1];

    let (graph, node) = model_node(
        "SelectedQuantizedExperts",
        &[
            Some((DataType::Float32, &[rows, hidden][..])),
            Some((DataType::Float32, &[rows, experts])),
            Some((DataType::Uint8, &[experts, inter, packed_fc1])),
            Some((DataType::Float32, &[experts, inter, blocks_fc1])),
            None,
            Some((DataType::Uint8, &[experts, hidden, packed_fc2])),
            Some((DataType::Float32, &[experts, hidden, blocks_fc2])),
        ],
        &[rows, hidden],
        &attributes(bits, block, k, false),
    );
    let attributes = MoeAttributes::from_node(graph.node(node)).expect("attributes");
    reset_offload_test_state(host_cache_budget);
    let kernel = QMoEKernel {
        layer_id: graph.node(node).id().0,
        attributes,
        bits,
        block_size: block,
        weight_offload: WeightOffloadMode { enabled: true },
        host_cache: test_resources().expert_cache().clone(),
        prefetch_experts,
        prepared_projection: std::cell::Cell::new(None),
    };

    let input = pseudo_random_values(rows * hidden, 0xa5a5_1234);
    let x = Owned::f32(&[rows, hidden], &input);
    let mut final_output = None;
    let start = std::time::Instant::now();
    for router_values in routers {
        let router = Owned::f32(&[rows, experts], router_values);
        let mut output = Owned::zeros_f32(&[rows, hidden]);
        kernel
            .execute_prepared(
                &[
                    x.view(),
                    router.view(),
                    mapped_tensor_view(
                        &store,
                        &fc1_packed_ref,
                        &fc1_packed_shape,
                        &fc1_packed_strides,
                        DataType::Uint8,
                    ),
                    mapped_tensor_view(
                        &store,
                        &fc1_scales_ref,
                        &fc1_scale_shape,
                        &fc1_scale_strides,
                        DataType::Float32,
                    ),
                    TensorView::absent(DataType::Float32),
                    mapped_tensor_view(
                        &store,
                        &fc2_packed_ref,
                        &fc2_packed_shape,
                        &fc2_packed_strides,
                        DataType::Uint8,
                    ),
                    mapped_tensor_view(
                        &store,
                        &fc2_scales_ref,
                        &fc2_scale_shape,
                        &fc2_scale_strides,
                        DataType::Float32,
                    ),
                ],
                &mut [output.view_mut()],
            )
            .expect("run mmap QMoE");
        final_output = Some(output.to_f32());
    }
    let elapsed = start.elapsed();
    let stats = crate::weight_offload_stats();
    drop(store);
    drop(fixture);
    (
        final_output.expect("at least one execution"),
        stats,
        elapsed,
    )
}

fn bench_routers(experts: usize, rows: usize, steps: usize, seed: u64) -> Vec<Vec<f32>> {
    (0..steps)
        .map(|step| pseudo_random_values(rows * experts, seed.wrapping_add(step as u64 * 97)))
        .collect()
}

#[derive(Default)]
struct PrefetchDriverProbe {
    live: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
    loaded: Mutex<Vec<usize>>,
    computed: Mutex<Vec<usize>>,
    dropped: Mutex<Vec<usize>>,
}

struct PrefetchDriverWeight {
    expert: usize,
    probe: Arc<PrefetchDriverProbe>,
}

impl PrefetchDriverWeight {
    fn new(expert: usize, probe: Arc<PrefetchDriverProbe>) -> Self {
        let live = probe.live.fetch_add(1, Ordering::SeqCst) + 1;
        probe.peak.fetch_max(live, Ordering::SeqCst);
        Self { expert, probe }
    }
}

impl Drop for PrefetchDriverWeight {
    fn drop(&mut self) {
        let previous = self.probe.live.fetch_sub(1, Ordering::SeqCst);
        assert!(previous > 0, "driver payload cannot retire twice");
        self.probe.dropped.lock().unwrap().push(self.expert);
    }
}

fn prefetch_driver_test_groups(ids: &[usize]) -> BTreeMap<usize, Vec<(usize, usize, f32)>> {
    ids.iter().map(|&id| (id, vec![(id, 0, 1.)])).collect()
}

fn bounded_prefetch_driver_test(body: impl FnOnce() -> Result<()> + Send + 'static) -> Result<()> {
    use std::sync::mpsc;
    use std::time::Duration;
    let (tx, rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let result = body();
        let _ = tx.send(result);
    });
    let result = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("prefetch driver must finish and join on success or callback failure");
    worker
        .join()
        .expect("prefetch driver harness must not panic");
    result
}

fn pseudo_random_values(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 40) as u32 as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn metrics_test_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Serialize the offload tests on the shared process-global metrics, and do
/// so *robustly against poisoning*.
///
/// These tests all mutate the same process-wide `metrics()` singleton, so
/// they must run one at a time. If any one of them panics (a genuine
/// assertion failure) while holding this mutex, the standard library marks
/// the mutex poisoned; every subsequent `lock().expect(...)` then panics
/// with `PoisonError` instead of running. That amplifies a single real
/// failure into a cascade of unrelated "failures" that hides the true
/// culprit. We therefore recover the guard from a poisoned mutex: the
/// offending test still reports its own failure, but the remaining tests
/// continue to run and report honestly (one failure stays one failure).
struct MetricsTestGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Drop for MetricsTestGuard {
    fn drop(&mut self) {
        // TLS destructors run after the test function returns, when a bare
        // mutex guard has already let the next test reset process gauges.
        // Retire this thread's resources while the metrics lock is held.
        // Drop payloads outside the RefCell borrow for accountant callbacks.
        let old = TEST_RESOURCES
            .with(|resources| resources.replace(crate::CpuMemoryResources::default()));
        drop(old);
    }
}

fn hold_metrics_test_lock() -> MetricsTestGuard {
    MetricsTestGuard {
        _lock: metrics_test_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    }
}

thread_local! {
    static TEST_RESOURCES: std::cell::RefCell<crate::CpuMemoryResources> =
        std::cell::RefCell::new(crate::CpuMemoryResources::default());
}

fn test_resources() -> crate::CpuMemoryResources {
    TEST_RESOURCES.with(|resources| resources.borrow().clone())
}

fn reset_offload_test_state(host_cache_budget: u64) {
    TEST_RESOURCES.with(|resources| {
        let mut resources = resources.borrow_mut();
        resources.expert_cache().clear();
        *resources = crate::CpuMemoryResources::new(
            DerivedWeightMemory::default(),
            crate::CpuWeightCacheLimits {
                expert_bytes: host_cache_budget,
                ..Default::default()
            },
        )
        .unwrap();
    });
    metrics().reset();
}

fn cache_key(expert: usize) -> ExpertCacheKey {
    ExpertCacheKey {
        layer_id: 7,
        expert,
        bits: 4,
        block_size: 16,
        out_and_in_features: vec![(1, 1)],
        source_regions: Vec::new(),
    }
}

fn run_equivalence(
    bits: usize,
    hidden: usize,
    inter: usize,
    block_size: usize,
    k: usize,
    normalize: bool,
    affine: bool,
) {
    run_equivalence_shape(bits, hidden, inter, block_size, k, normalize, affine, 2, 2);
}

#[allow(clippy::too_many_arguments)]
fn run_equivalence_shape(
    bits: usize,
    hidden: usize,
    inter: usize,
    block_size: usize,
    k: usize,
    normalize: bool,
    affine: bool,
    experts: usize,
    rows: usize,
) {
    let fc1 = quantize(experts, inter, hidden, bits, block_size, affine);
    let fc2 = quantize(experts, hidden, inter, bits, block_size, affine);
    let input: Vec<f32> = (0..rows * hidden)
        .map(|index| (index % 5) as f32 * 0.25 - 0.5)
        .collect();
    let router: Vec<f32> = (0..rows * experts)
        .map(|index| ((index * 7 + index / experts * 5) % 17) as f32 - 8.0)
        .collect();
    let pack_size = 8 / bits;
    let hidden_blocks = hidden / block_size;
    let inter_blocks = inter / block_size;

    let float_shapes = [
        Some((DataType::Float32, &[rows, hidden][..])),
        Some((DataType::Float32, &[rows, experts])),
        Some((DataType::Float32, &[experts, inter, hidden])),
        None,
        Some((DataType::Float32, &[experts, hidden, inter])),
    ];
    let float_attrs = [
        ("k", Attribute::Int(k as i64)),
        ("activation_type", Attribute::String(b"identity".to_vec())),
        (
            "normalize_routing_weights",
            Attribute::Int(i64::from(normalize)),
        ),
    ];
    let (float_graph, float_node) = model_node(
        "SelectedExperts",
        &float_shapes,
        &[rows, hidden],
        &float_attrs,
    );
    let x = Owned::f32(&[rows, hidden], &input);
    let router_tensor = Owned::f32(&[rows, experts], &router);
    let fc1_float = Owned::f32(&[experts, inter, hidden], &fc1.dequantized);
    let fc2_float = Owned::f32(&[experts, hidden, inter], &fc2.dequantized);
    let mut float_output = Owned::zeros_f32(&[rows, hidden]);
    kernel(&float_graph, float_node)
        .unwrap()
        .execute_prepared(
            &[
                x.view(),
                router_tensor.view(),
                fc1_float.view(),
                TensorView::absent(DataType::Float32),
                fc2_float.view(),
            ],
            &mut [float_output.view_mut()],
        )
        .unwrap();
    let moe_attributes =
        crate::kernels::moe::MoeAttributes::from_node(float_graph.node(float_node)).unwrap();
    let mut dense_fallback = vec![0.0f32; rows * hidden];
    for row in 0..rows {
        for (expert, route_weight) in crate::kernels::moe::reference_routing_weights(
            &router[row * experts..(row + 1) * experts],
            None,
            k,
            normalize,
        ) {
            let expert_output = crate::kernels::moe::run_expert(
                &input[row * hidden..(row + 1) * hidden],
                &fc1.dequantized[expert * inter * hidden..(expert + 1) * inter * hidden],
                None,
                &fc2.dequantized[expert * hidden * inter..(expert + 1) * hidden * inter],
                None,
                None,
                None,
                inter,
                hidden,
                inter,
                &moe_attributes,
            );
            for feature in 0..hidden {
                dense_fallback[row * hidden + feature] += route_weight * expert_output[feature];
            }
        }
    }
    assert_close(&float_output.to_f32(), &dense_fallback);

    let fc1_zero_point_shape = [experts, inter, hidden_blocks.div_ceil(pack_size)];
    let fc2_zero_point_shape = [experts, hidden, inter_blocks.div_ceil(pack_size)];
    let q_shapes = [
        Some((DataType::Float32, &[rows, hidden][..])),
        Some((DataType::Float32, &[rows, experts])),
        Some((DataType::Uint8, &[experts, inter, hidden / pack_size])),
        Some((DataType::Float32, &[experts, inter, hidden_blocks])),
        None,
        Some((DataType::Uint8, &[experts, hidden, inter / pack_size])),
        Some((DataType::Float32, &[experts, hidden, inter_blocks])),
        None,
        None,
        None,
        None,
        affine.then_some((DataType::Uint8, &fc1_zero_point_shape[..])),
        affine.then_some((DataType::Uint8, &fc2_zero_point_shape[..])),
    ];
    let q_attrs = attributes(bits, block_size, k, normalize);
    let (q_graph, q_node) = model_node(
        "SelectedQuantizedExperts",
        &q_shapes,
        &[rows, hidden],
        &q_attrs,
    );
    let fc1_packed = Owned::u8(&[experts, inter, hidden / pack_size], &fc1.packed);
    let fc1_scales = Owned::f32(&[experts, inter, hidden_blocks], &fc1.scales);
    let fc2_packed = Owned::u8(&[experts, hidden, inter / pack_size], &fc2.packed);
    let fc2_scales = Owned::f32(&[experts, hidden, inter_blocks], &fc2.scales);
    let fc1_zero_points = fc1
        .zero_points
        .as_ref()
        .map(|points| Owned::u8(&[experts, inter, hidden_blocks.div_ceil(pack_size)], points));
    let fc2_zero_points = fc2
        .zero_points
        .as_ref()
        .map(|points| Owned::u8(&[experts, hidden, inter_blocks.div_ceil(pack_size)], points));
    let q_inputs = [
        x.view(),
        router_tensor.view(),
        fc1_packed.view(),
        fc1_scales.view(),
        TensorView::absent(DataType::Float32),
        fc2_packed.view(),
        fc2_scales.view(),
        TensorView::absent(DataType::Float32),
        TensorView::absent(DataType::Uint8),
        TensorView::absent(DataType::Float32),
        TensorView::absent(DataType::Float32),
        fc1_zero_points
            .as_ref()
            .map_or_else(|| TensorView::absent(DataType::Uint8), Owned::view),
        fc2_zero_points
            .as_ref()
            .map_or_else(|| TensorView::absent(DataType::Uint8), Owned::view),
    ];
    let mut q_output = Owned::zeros_f32(&[rows, hidden]);
    kernel(&q_graph, q_node)
        .unwrap()
        .execute_prepared(&q_inputs, &mut [q_output.view_mut()])
        .unwrap();
    assert_close(&q_output.to_f32(), &float_output.to_f32());
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let expanded_bytes = (inter * hidden + hidden * inter) * std::mem::size_of::<f32>();
    for capacity in [0, expanded_bytes - 1, expanded_bytes] {
        let governor = MemoryLedger::new(LeaseLedger::new(0, capacity as u64, 0));
        let provider = CpuExecutionProvider::with_resources(
            crate::CpuMemoryResources::new(
                DerivedWeightMemory::governed(&governor, HolderId::new(13)).unwrap(),
                crate::CpuWeightCacheLimits::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let governed = provider.get_kernel(q_graph.node(q_node), &[], 1).unwrap();
        governed
            .execute_prepared(&q_inputs, &mut [q_output.view_mut()])
            .unwrap();
        assert_close(&q_output.to_f32(), &float_output.to_f32());
        assert_eq!(
            governor.used(Tier::Host),
            0,
            "transient payloads must return their grants after execution"
        );
    }
}

fn lease_fixture_expert(operation: &HostCacheOperation<'_>, expert: usize) -> Result<ExpertLease> {
    operation.lease(
        expert,
        &ExpertMemoryScope::OnDemand(&operation.cache.memory),
        |grant| {
            let mut payload = expert_payload(1.0);
            payload._grant = grant;
            Ok(payload)
        },
    )
}

fn expert_payload(value: f32) -> DequantizedExpert {
    DequantizedExpert {
        expert: 0,
        fc1: vec![value],
        fc2: vec![],
        fc3: None,
        _residency: None,
        _grant: None,
    }
}

/// Independent oracle for the clipped-SwiGLU formula this kernel must
/// match, transcribed directly from the CUDA reference
/// (`swiglu_value` in `nxrt-ep-cuda/src/kernels/qmoe.rs`):
/// `min(gate, limit) * sigmoid(alpha * min(gate, limit)) * (clamp(linear, -limit, limit) + beta)`.
/// Kept deliberately separate from `MoeAttributes::swiglu` so a bug
/// introduced into the production formula does not silently pass by
/// comparing against itself.
fn reference_clipped_swiglu(gate: f32, linear: f32, alpha: f32, beta: f32, limit: f32) -> f32 {
    let bounded_gate = gate.min(limit);
    let bounded_linear = linear.clamp(-limit, limit);
    let sigmoid = 1.0 / (1.0 + (-(alpha * bounded_gate)).exp());
    bounded_gate * sigmoid * (bounded_linear + beta)
}

/// Builds a single-expert, unfused-gate (fc3) QMoE node quantized at
/// `expert_weight_bits=8` (so the dequantization is exact and the test
/// isolates activation-formula correctness, not quantization noise), runs
/// it with the given `activation_alpha`/`activation_beta`/`swiglu_limit`,
/// and returns the CPU kernel's output alongside an oracle computed
/// directly from `reference_clipped_swiglu`.
fn run_clipped_swiglu(alpha: f32, beta: f32, limit: f32) -> (Vec<f32>, Vec<f32>) {
    const HIDDEN: usize = 16;
    const INTER: usize = 16;
    const EXPERTS: usize = 1;
    const BLOCK: usize = 16;
    const BITS: usize = 8;

    let fc1 = quantize(EXPERTS, INTER, HIDDEN, BITS, BLOCK, false);
    let fc2 = quantize(EXPERTS, HIDDEN, INTER, BITS, BLOCK, false);
    let fc3 = quantize(EXPERTS, INTER, HIDDEN, BITS, BLOCK, false);
    let input: Vec<f32> = (0..HIDDEN).map(|i| (i as f32 * 0.2) - 1.5).collect();
    let router = vec![1.0f32];

    let q_shapes = [
        Some((DataType::Float32, &[1, HIDDEN][..])),
        Some((DataType::Float32, &[1, EXPERTS])),
        Some((DataType::Uint8, &[EXPERTS, INTER, HIDDEN])),
        Some((DataType::Float32, &[EXPERTS, INTER, 1])),
        None,
        Some((DataType::Uint8, &[EXPERTS, HIDDEN, INTER])),
        Some((DataType::Float32, &[EXPERTS, HIDDEN, 1])),
        None,
        Some((DataType::Uint8, &[EXPERTS, INTER, HIDDEN])),
        Some((DataType::Float32, &[EXPERTS, INTER, 1])),
    ];
    let q_attrs = vec![
        ("expert_weight_bits", Attribute::Int(BITS as i64)),
        ("block_size", Attribute::Int(BLOCK as i64)),
        ("k", Attribute::Int(1)),
        ("activation_type", Attribute::String(b"swiglu".to_vec())),
        ("swiglu_fusion", Attribute::Int(0)),
        ("activation_alpha", Attribute::Float(alpha)),
        ("activation_beta", Attribute::Float(beta)),
        ("swiglu_limit", Attribute::Float(limit)),
    ];
    let (q_graph, q_node) = model_node(
        "SelectedQuantizedExperts",
        &q_shapes,
        &[1, HIDDEN],
        &q_attrs,
    );
    let x = Owned::f32(&[1, HIDDEN], &input);
    let router_tensor = Owned::f32(&[1, EXPERTS], &router);
    let fc1_packed = Owned::u8(&[EXPERTS, INTER, HIDDEN], &fc1.packed);
    let fc1_scales = Owned::f32(&[EXPERTS, INTER, 1], &fc1.scales);
    let fc2_packed = Owned::u8(&[EXPERTS, HIDDEN, INTER], &fc2.packed);
    let fc2_scales = Owned::f32(&[EXPERTS, HIDDEN, 1], &fc2.scales);
    let fc3_packed = Owned::u8(&[EXPERTS, INTER, HIDDEN], &fc3.packed);
    let fc3_scales = Owned::f32(&[EXPERTS, INTER, 1], &fc3.scales);
    let mut q_output = Owned::zeros_f32(&[1, HIDDEN]);
    kernel(&q_graph, q_node)
        .unwrap()
        .execute_prepared(
            &[
                x.view(),
                router_tensor.view(),
                fc1_packed.view(),
                fc1_scales.view(),
                TensorView::absent(DataType::Float32),
                fc2_packed.view(),
                fc2_scales.view(),
                TensorView::absent(DataType::Float32),
                fc3_packed.view(),
                fc3_scales.view(),
            ],
            &mut [q_output.view_mut()],
        )
        .unwrap();

    // Reference: dequantized dense matmuls, then the clipped-SwiGLU
    // oracle applied elementwise, matching `run_expert`'s unfused-gate
    // path with the exact same weights.
    let (gate, linear_part): (Vec<f32>, Vec<f32>) = (0..INTER)
        .map(|row| {
            let mut g = 0.0f32;
            let mut l = 0.0f32;
            for (col, &x) in input.iter().enumerate() {
                g += x * fc1.dequantized[row * HIDDEN + col];
                l += x * fc3.dequantized[row * HIDDEN + col];
            }
            (g, l)
        })
        .unzip();
    let activated: Vec<f32> = gate
        .iter()
        .zip(&linear_part)
        .map(|(&g, &l)| reference_clipped_swiglu(g, l, alpha, beta, limit))
        .collect();
    let oracle: Vec<f32> = (0..HIDDEN)
        .map(|row| {
            activated
                .iter()
                .enumerate()
                .map(|(col, &a)| a * fc2.dequantized[row * INTER + col])
                .sum()
        })
        .collect();
    (q_output.to_f32(), oracle)
}

mod decoder;
mod grants;
mod mapped;
mod prefetch;
mod quantized;
mod routing;
mod streaming;
mod workspace;
