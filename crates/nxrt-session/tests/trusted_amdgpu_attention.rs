#![cfg(target_os = "linux")]

use std::{collections::HashMap, sync::Arc};

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
    PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition, PluginPartitionArtifact,
    PluginSessionOptions, StrictDevicePluginSpec,
};
use nxrt_ir::{
    Attribute, DataType, DeviceType, Dim, Graph, Node, NodeId, SymbolId, TensorData, ValueId,
    WeightRef,
};
use nxrt_session::plugin_interop::amdgpu::discover_amdgpu_plugin_library;
use nxrt_session::{DevicePreference, InferenceSession, PluginExecutionProvider, Tensor};

fn graph(
    b: usize,
    qh: usize,
    kh: usize,
    kd: usize,
    vd: usize,
    scale: f32,
) -> (Graph, [SymbolId; 3]) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let seq = graph.intern_symbol("sequence");
    let past = graph.intern_symbol("past");
    let present = graph.intern_symbol("present");
    let activation = |width| vec![Dim::Static(b), Dim::Symbolic(seq), Dim::Static(width)];
    let kv = |length, width| {
        vec![
            Dim::Static(b),
            Dim::Static(kh),
            Dim::Symbolic(length),
            Dim::Static(width),
        ]
    };
    let q = graph.create_named_value("q", DataType::Float32, activation(qh * kd));
    let k = graph.create_named_value("k", DataType::Float32, activation(kh * kd));
    let v = graph.create_named_value("v", DataType::Float32, activation(kh * vd));
    let pk = graph.create_named_value("past_k", DataType::Float32, kv(past, kd));
    let pv = graph.create_named_value("past_v", DataType::Float32, kv(past, vd));
    let y = graph.create_named_value("y", DataType::Float32, activation(qh * vd));
    let yo_k = graph.create_named_value("present_k", DataType::Float32, kv(present, kd));
    let yo_v = graph.create_named_value("present_v", DataType::Float32, kv(present, vd));
    graph.set_inputs(vec![q, k, v, pk, pv]);
    graph.set_outputs(vec![y, yo_k, yo_v]);
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, yo_k, yo_v],
    );
    node.attributes.extend([
        ("is_causal".into(), Attribute::Int(1)),
        ("q_num_heads".into(), Attribute::Int(qh as i64)),
        ("kv_num_heads".into(), Attribute::Int(kh as i64)),
        ("scale".into(), Attribute::Float(scale)),
    ]);
    graph.insert_node(node);
    (graph, [seq, past, present])
}

fn data(shape: [usize; 3], salt: usize) -> Tensor {
    let count = shape.iter().product::<usize>();
    let values: Vec<_> = (0..count)
        .map(|i| (((i * 13 + salt * 7) % 31) as f32 - 15.) / 16.)
        .collect();
    Tensor::from_f32(&shape, &values).unwrap()
}

fn as_f32(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|part| f32::from_ne_bytes(part.try_into().unwrap()))
}

fn symbolic_rocm_spec() -> Result<StrictDevicePluginSpec, Box<dyn std::error::Error>> {
    let library = discover_amdgpu_plugin_library()?;
    // SAFETY: this test trusts the local AMD plugin. The caller supplies
    // concrete logical extents for every symbolic port on each invocation.
    Ok(unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?)
}

fn cast_port(graph: &mut Graph, source: ValueId, target: ValueId) {
    let dtype = graph.value(target).dtype();
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(source)], vec![target]);
    node.attributes
        .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
    graph.insert_node(node);
}

fn half_cache_graph(key: usize, value: usize) -> (Graph, [SymbolId; 3], ValueId) {
    let (mut g, symbols) = graph(1, 2, 1, key, value, 0.17);
    let attn = g.nodes().values().next().unwrap().id();
    let [q, k, v, pk, pv] = <[ValueId; 5]>::try_from(g.inputs()).unwrap();
    let [y, nk, nv] = <[ValueId; 3]>::try_from(g.outputs()).unwrap();
    let shaped =
        |g: &mut Graph, original, dtype| g.create_value(dtype, g.value(original).shape().to_vec());
    let bias = g.create_named_value("q_bias", DataType::Float32, vec![1.into()]);
    g.set_initializer(
        bias,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![1],
            vec![0; 4],
        ))),
    );
    let q_bias = shaped(&mut g, q, DataType::Float32);
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(q), Some(bias)],
        vec![q_bias],
    ));
    let kh = g.create_named_value(
        "half_current_k",
        DataType::Float16,
        g.value(k).shape().to_vec(),
    );
    let vh = shaped(&mut g, v, DataType::Float16);
    let kf = shaped(&mut g, k, DataType::Float32);
    let vf = shaped(&mut g, v, DataType::Float32);
    for (from, to) in [(k, kh), (kh, kf), (v, vh), (vh, vf)] {
        cast_port(&mut g, from, to);
    }
    let pk_shape = g.value(pk).shape().to_vec();
    let pv_shape = g.value(pv).shape().to_vec();
    let pk_half = g.create_named_value("half_past_k", DataType::Float16, pk_shape);
    let pv_half = g.create_named_value("half_past_v", DataType::Float16, pv_shape);
    g.set_inputs(vec![q, k, v, pk_half, pv_half]);
    cast_port(&mut g, pk_half, pk);
    cast_port(&mut g, pv_half, pv);
    g.set_node_inputs(
        attn,
        vec![Some(q_bias), Some(kf), Some(vf), None, Some(pk), Some(pv)],
    );
    let nk_shape = g.value(nk).shape().to_vec();
    let nv_shape = g.value(nv).shape().to_vec();
    let nk_half = g.create_named_value("half_present_k", DataType::Float16, nk_shape);
    let nv_half = g.create_named_value("half_present_v", DataType::Float16, nv_shape);
    cast_port(&mut g, nk, nk_half);
    cast_port(&mut g, nv, nv_half);
    g.set_outputs(vec![y, nk_half, nv_half]);
    g.validate().unwrap();
    (g, symbols, kh)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_masked_flash_graph_matches_cpu_with_growing_cache()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(false, false, false, FlashKey::Host)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_shared_mask_flash_graph_matches_cpu_with_growing_cache()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, false, false, FlashKey::Host)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_aggregate_masked_flash_matches_cpu_with_growing_cache()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, false, FlashKey::Host)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_masked_flash_replays_growing_device_kv()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::Host)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_sealed_get_rows_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::Packed)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_rms_norm_between_get_rows_and_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedRmsNorm)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlashKey {
    Host,
    Packed,
    PackedRmsNorm,
    PackedRmsProjection,
    PackedRmsProjectionBias,
    PackedRmsQ8ProjectionBias,
    PackedRmsQ8ProjectionRotary,
    PackedFlashContextProjection,
    PackedResidualRms,
    PackedResidualSwiGlu,
    PackedResidualSwiGluQ6K,
    PackedResidualSwiGluQ4K,
    PackedResidualDenseAdd,
    PackedResidualObservableRms,
}

#[derive(Clone, Copy)]
enum FixtureKDown {
    Q4,
    Q6,
}

impl FixtureKDown {
    fn weight_name(self) -> &'static str {
        match self {
            Self::Q4 => "swiglu_down_q4_weight",
            Self::Q6 => "swiglu_down_q6_weight",
        }
    }
}

impl FlashKey {
    fn k_down(self) -> Option<FixtureKDown> {
        match self {
            Self::PackedResidualSwiGluQ4K
            | Self::PackedResidualDenseAdd
            | Self::PackedResidualObservableRms => Some(FixtureKDown::Q4),
            Self::PackedResidualSwiGluQ6K => Some(FixtureKDown::Q6),
            _ => None,
        }
    }

    fn dense_add(self) -> bool {
        matches!(
            self,
            Self::PackedResidualDenseAdd | Self::PackedResidualObservableRms
        )
    }
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_q5_projection_between_rms_norm_and_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedRmsProjection)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_q5_projection_bias_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedRmsProjectionBias)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_q8_projection_bias_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedRmsQ8ProjectionBias)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_rotary_phase_and_embedding_feed_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedRmsQ8ProjectionRotary)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_flash_context_feeds_host_packed_projection()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedFlashContextProjection)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_residual_rms_feeds_masked_flash() -> Result<(), Box<dyn std::error::Error>>
{
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedResidualRms)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_packed_swiglu_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedResidualSwiGlu)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_q6_k_down_projection_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedResidualSwiGluQ6K)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_q4_k_down_projection_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedResidualSwiGluQ4K)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_dense_add_of_two_live_producers_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedResidualDenseAdd)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_observable_rms_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_masked_flash_with_growing_cache(true, true, true, FlashKey::PackedResidualObservableRms)
}

fn rotary_frequency(pair: usize) -> f32 {
    ((pair * 5 % 17) as i32 - 8) as f32 * (1.0 / 128.0)
}

fn add_rotary_key_phase(
    g: &mut Graph,
    x: ValueId,
    y: ValueId,
    seq: SymbolId,
    heads: i64,
) -> (ValueId, ValueId, ValueId, NodeId) {
    let b = Dim::Static(1);
    let s = Dim::Symbolic(seq);
    let fp32 = DataType::Float32;
    let i64 = DataType::Int64;
    let positions = g.create_named_value("rotary_positions", i64, vec![b, s]);
    g.add_input(positions);
    let frequency = g.create_named_value("rotary_frequency", fp32, vec![32.into()]);
    g.set_initializer(
        frequency,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            fp32,
            vec![32],
            (0..32)
                .flat_map(|i| rotary_frequency(i).to_le_bytes())
                .collect(),
        ))),
    );
    let axes = g.create_named_value("rotary_axes", i64, vec![1.into()]);
    g.set_initializer(
        axes,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            i64,
            vec![1],
            (-1i64).to_le_bytes().to_vec(),
        ))),
    );
    let cast = g.create_value(fp32, vec![b, s]);
    let column = g.create_value(fp32, vec![b, s, 1.into()]);
    let phase = g.create_value(fp32, vec![b, s, 32.into()]);
    let cosine = g.create_value(fp32, vec![b, s, 32.into()]);
    let sine = g.create_value(fp32, vec![b, s, 32.into()]);
    cast_port(g, positions, cast);
    for (op, inputs, out) in [
        ("Unsqueeze", vec![Some(cast), Some(axes)], column),
        ("Mul", vec![Some(frequency), Some(column)], phase),
        ("Cos", vec![Some(phase)], cosine),
        ("Sin", vec![Some(phase)], sine),
    ] {
        g.insert_node(Node::new(NodeId(0), op, inputs, vec![out]));
    }
    let mut apply = Node::new(
        NodeId(0),
        "RotaryEmbedding",
        vec![Some(x), Some(cosine), Some(sine)],
        vec![y],
    );
    apply
        .attributes
        .insert("num_heads".into(), Attribute::Int(heads));
    (frequency, cosine, sine, g.insert_node(apply))
}

fn append_fixture_q5(bytes: &mut Vec<u8>, scale: u16, signed_code: impl Fn(usize) -> i8) {
    let mut high = 0u32;
    let mut low = [0u8; 16];
    for lane in 0..32 {
        let code = (signed_code(lane) + 16) as u8;
        high |= u32::from(code >> 4) << lane;
        low[lane % 16] |= (code & 15) << (4 * (lane / 16));
    }
    bytes.extend(scale.to_le_bytes());
    bytes.extend(high.to_le_bytes());
    bytes.extend(low);
}

fn context_lanes(col: usize) -> [usize; 2] {
    [col, 64 + (col + 13) % 64]
}

fn project_flash_context(
    g: &mut Graph,
    seq: SymbolId,
) -> Result<ValueId, Box<dyn std::error::Error>> {
    let context = g.outputs()[0];
    let y = g.create_named_value(
        "projected_context",
        DataType::Float32,
        vec![1.into(), Dim::Symbolic(seq), 64.into()],
    );
    add_fixture_q5_projection(g, context, y, 128, "context_output_weight", |col, index| {
        let [a, b] = context_lanes(col);
        if index == a {
            2
        } else if index == b {
            1
        } else {
            0
        }
    })?;
    let mut outputs = g.outputs().to_vec();
    outputs[0] = y;
    g.set_outputs(outputs);
    Ok(context)
}

fn add_fixture_q5_projection(
    g: &mut Graph,
    x: ValueId,
    y: ValueId,
    depth: usize,
    name: &str,
    code: impl Fn(usize, usize) -> i8,
) -> Result<(), Box<dyn std::error::Error>> {
    let width = g
        .value(y)
        .shape()
        .last()
        .and_then(|dim| dim.as_static())
        .ok_or("downstream Q5_0 fixture requires a known result width")?;
    let mut bytes = Vec::new();
    for col in 0..width {
        for block in 0..depth / 32 {
            append_fixture_q5(&mut bytes, 0x3800, |lane| code(col, block * 32 + lane));
        }
    }
    add_fixture_packed_projection(
        g,
        x,
        y,
        depth,
        nxrt_ir::dequantize_packed::Format::Q5_0,
        name,
        bytes,
    )
}

fn add_fixture_packed_projection(
    g: &mut Graph,
    x: ValueId,
    y: ValueId,
    depth: usize,
    format: nxrt_ir::dequantize_packed::Format,
    name: &str,
    bytes: Vec<u8>,
) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::gguf_functions;
    let width = g
        .value(y)
        .shape()
        .last()
        .and_then(|dim| dim.as_static())
        .ok_or("downstream fixture requires a known result width")?;
    let weight = g.create_named_value(name, DataType::Uint8, vec![bytes.len().into()]);
    g.set_initializer(
        weight,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![bytes.len()],
            bytes,
        ))),
    );
    let fun = gguf_functions::packed_mul_mat(format, width as i64, depth as i64)
        .ok_or("invalid downstream packed projection fixture geometry")?;
    let mut call = Node::new(NodeId(0), &fun.name, vec![Some(x), Some(weight)], vec![y]);
    call.set_domain(&fun.domain);
    call.overload = fun.overload.clone();
    call.version = Some(gguf_functions::VERSION);
    g.insert_node(call);
    g.model_functions.insert(
        nxrt_ir::ModelFunctionKey::from_function(&fun),
        nxrt_loader::build_model_function(&fun, Some(12), Arc::from([]))?,
    );
    Ok(())
}

fn residual_scale(col: usize) -> f32 {
    [0.5, 1.0, -1.25][col % 3]
}

const SWIGLU_FIXTURE_WIDTH: usize = 96;
const K_FIXTURE_DEPTH: usize = 512;

fn fixture_gate_input(col: usize, wide: bool) -> usize {
    (col + if wide { 5 * (col / 64) } else { 0 }) % 64
}

fn fixture_up_input(col: usize, wide: bool) -> usize {
    (col + 17 + if wide { 11 * (col / 64) } else { 0 }) % 64
}

fn swiglu_down_lanes(col: usize) -> [usize; 2] {
    [
        (col + 13) % SWIGLU_FIXTURE_WIDTH,
        (col + 32) % SWIGLU_FIXTURE_WIDTH,
    ]
}

fn fixture_k_taps(col: usize, format: FixtureKDown) -> [(usize, i8, i8); 4] {
    let indices = [
        col,
        128 + (col + 7) % 64,
        320 + (col + 13) % 64,
        448 + (col + 23) % 64,
    ];
    let (codes, scales) = match format {
        FixtureKDown::Q4 => ([0, 3, 0, 4], [21, 23, 27, 29]),
        FixtureKDown::Q6 => ([16, -24, 24, -17], [2, -2, -1, 2]),
    };
    std::array::from_fn(|i| (indices[i], codes[i], scales[i]))
}

fn fixture_q4_down_weights() -> Vec<u8> {
    let mut bytes = Vec::new();
    for col in 0..64 {
        let taps = fixture_k_taps(col, FixtureKDown::Q4);
        for (number, (delta, minimum_delta)) in [(0x2400_u16, 0x2000_u16), (0x2000, 0x1c00)]
            .into_iter()
            .enumerate()
        {
            let mut block = [0u8; 144];
            block[..2].copy_from_slice(&delta.to_le_bytes());
            block[2..4].copy_from_slice(&minimum_delta.to_le_bytes());
            let mut scales = [0u8; 8];
            let mut minima = [0u8; 8];
            for (index, code, group_scale) in taps {
                if index / 256 != number {
                    continue;
                }
                let i = index % 256;
                let group = i / 32;
                let lane = i % 32;
                let shift = 4 * (group % 2);
                let start = 16 + (group / 2) * 32;
                scales[group] = group_scale as u8;
                minima[group] = 2 * group_scale as u8;
                // With minimum delta half of delta, code 1 cancels the group minimum.
                for packed in &mut block[start..start + 32] {
                    *packed |= 1 << shift;
                }
                block[start + lane] =
                    (block[start + lane] & !(15 << shift)) | ((code as u8) << shift);
            }
            for g in 0..4 {
                block[4 + g] = scales[g] | ((scales[g + 4] >> 4) << 6);
                block[8 + g] = minima[g] | ((minima[g + 4] >> 4) << 6);
                block[12 + g] = (scales[g + 4] & 15) | ((minima[g + 4] & 15) << 4);
            }
            bytes.extend_from_slice(&block);
        }
    }
    bytes
}

fn fixture_q6_down_weights() -> Vec<u8> {
    let mut bytes = Vec::new();
    for col in 0..64 {
        let taps = fixture_k_taps(col, FixtureKDown::Q6);
        for (number, scale) in [0x2400_u16, 0x2800].into_iter().enumerate() {
            let mut block = [0u8; 210];
            // Quant code 32 is zero: fill the high planes with binary 10.
            block[128..192].fill(0xaa);
            block[192..208].fill(1);
            for (index, code, group_scale) in taps {
                if index / 256 != number {
                    continue;
                }
                let i = index % 256;
                let (half, quarter, lane) = (i / 128, i / 32 % 4, i % 32);
                let q = (code + 32) as u8;
                let low = &mut block[64 * half + 32 * (quarter % 2) + lane];
                let shift = 4 * (quarter / 2);
                *low = (*low & !(15 << shift)) | ((q & 15) << shift);
                let high = &mut block[128 + 32 * half + lane];
                let shift = 2 * quarter;
                *high = (*high & !(3 << shift)) | ((q >> 4) << shift);
                block[192 + i / 16] = group_scale as u8;
            }
            block[208..].copy_from_slice(&scale.to_le_bytes());
            bytes.extend_from_slice(&block);
        }
    }
    bytes
}

fn fixture_k_dot(col: usize, format: FixtureKDown, gated: impl Fn(usize) -> f32) -> f32 {
    let mut lanes = [0.0_f32; 32];
    for (index, code, group_scale) in fixture_k_taps(col, format) {
        let (quant, denominator) = match format {
            FixtureKDown::Q4 => (code - 1, if index < 256 { 64.0 } else { 128.0 }),
            FixtureKDown::Q6 => (code, if index < 256 { 64.0 } else { 32.0 }),
        };
        let coefficient = f32::from(group_scale) * f32::from(quant) / denominator;
        lanes[index % 32] = gated(index).mul_add(coefficient, 0.0);
    }
    for distance in [16, 8, 4, 2, 1] {
        for i in 0..distance {
            lanes[i] += lanes[i + distance];
        }
    }
    lanes[0]
}

fn consume_fixture_swiglu(
    g: &mut Graph,
    normalized: ValueId,
    downstream: ValueId,
    k_down: Option<FixtureKDown>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut shape = g.value(normalized).shape().to_vec();
    let wide = k_down.is_some();
    let width = if wide {
        K_FIXTURE_DEPTH
    } else {
        SWIGLU_FIXTURE_WIDTH
    };
    *shape.last_mut().unwrap() = width.into();
    let [gate, up, activated, product] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, shape.clone()));
    add_fixture_q5_projection(g, normalized, gate, 64, "gate_weight", |col, index| {
        if index == fixture_gate_input(col, wide) {
            2
        } else {
            0
        }
    })?;
    add_fixture_q5_projection(g, normalized, up, 64, "up_weight", |col, index| {
        if index == fixture_up_input(col, wide) {
            -1
        } else {
            0
        }
    })?;
    g.insert_node(Node::new(
        NodeId(0),
        "Swish",
        vec![Some(gate)],
        vec![activated],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(up), Some(activated)],
        vec![product],
    ));
    if let Some(k_down) = k_down {
        use nxrt_ir::dequantize_packed::Format;
        let (format, bytes) = match k_down {
            FixtureKDown::Q4 => (Format::Q4K, fixture_q4_down_weights()),
            FixtureKDown::Q6 => (Format::Q6K, fixture_q6_down_weights()),
        };
        return add_fixture_packed_projection(
            g,
            product,
            downstream,
            K_FIXTURE_DEPTH,
            format,
            k_down.weight_name(),
            bytes,
        );
    }
    add_fixture_q5_projection(
        g,
        product,
        downstream,
        SWIGLU_FIXTURE_WIDTH,
        "swiglu_down_weight",
        |col, index| {
            let [a, b] = swiglu_down_lanes(col);
            if index == a {
                2
            } else if index == b {
                1
            } else {
                0
            }
        },
    )
}

fn consume_fixture_residual(
    g: &mut Graph,
    lhs: ValueId,
    swiglu_path: bool,
    k_down: Option<FixtureKDown>,
    key_source: FlashKey,
) -> Result<(NodeId, ValueId, ValueId), Box<dyn std::error::Error>> {
    let rhs = g.outputs()[0];
    let (residual, downstream) = (g.inputs()[6], g.inputs()[7]);
    g.set_inputs(
        g.inputs()
            .iter()
            .copied()
            .filter(|&id| id != residual && id != downstream)
            .collect(),
    );
    g.set_outputs(g.outputs()[1..].to_vec());
    let fp32 = DataType::Float32;
    let scale = g.create_named_value("residual_scale", fp32, vec![64.into()]);
    g.set_initializer(
        scale,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            fp32,
            vec![64],
            (0..64)
                .flat_map(|col| residual_scale(col).to_le_bytes())
                .collect(),
        ))),
    );
    let add = g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(lhs), Some(rhs)],
        vec![residual],
    ));
    let normalized = g.create_value(fp32, g.value(residual).shape().to_vec());
    let mut rms = Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(residual), Some(scale)],
        vec![normalized],
    );
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(1e-5));
    g.insert_node(rms);
    if swiglu_path {
        let dense_add = key_source.dense_add();
        let projected = if dense_add {
            g.create_value(fp32, g.value(downstream).shape().to_vec())
        } else {
            downstream
        };
        consume_fixture_swiglu(g, normalized, projected, k_down)?;
        if dense_add {
            let result = if key_source == FlashKey::PackedResidualObservableRms {
                g.create_named_value(
                    "dense_residual_sum",
                    fp32,
                    g.value(downstream).shape().to_vec(),
                )
            } else {
                downstream
            };
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(residual), Some(projected)],
                vec![result],
            ));
            if result != downstream {
                let final_scale = g.create_named_value("final_scale", fp32, vec![64.into()]);
                g.set_initializer(
                    final_scale,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        fp32,
                        vec![64],
                        (0..64)
                            .flat_map(|col| observable_scale(col).to_le_bytes())
                            .collect(),
                    ))),
                );
                let mut rms = Node::new(
                    NodeId(0),
                    "RMSNormalization",
                    vec![Some(result), Some(final_scale)],
                    vec![downstream],
                );
                rms.attributes
                    .insert("epsilon".into(), Attribute::Float(1e-5));
                g.insert_node(rms);
                g.add_output(downstream);
            }
        }
    } else {
        add_fixture_q5_projection(
            g,
            normalized,
            downstream,
            64,
            "normalized_weight",
            |col, index| if col == index { 2 } else { 0 },
        )?;
    }
    Ok((add, scale, residual))
}

fn observable_scale(col: usize) -> f32 {
    (5 + col % 5) as f32 * 0.125
}

fn check_residual_fixture_kv(
    ids: &[i64],
    current_values: &Tensor,
    (key, value, hidden): (&[u8], &[u8], Option<&[u8]>),
    all_false: bool,
    key_source: FlashKey,
    past_probe: bool,
) {
    let k_down = key_source.k_down();
    let dense_add = key_source.dense_add();
    let wide = k_down.is_some();
    let swiglu_path = wide || key_source == FlashKey::PackedResidualSwiGlu;
    let values = current_values.to_vec_f32();
    let cached_rows = ids.len() * 128;
    for (row, ((id, key), value)) in ids
        .iter()
        .zip(key[key.len() - cached_rows..].chunks_exact(128))
        .zip(value[value.len() - cached_rows..].chunks_exact(128))
        .enumerate()
    {
        let residual: [f32; 64] = std::array::from_fn(|col| {
            let lhs = ((id.rem_euclid(7) * 7 + col as i64) % 19 - 9) as f32 * 0.25;
            let rhs = if (past_probe || row + 1 == ids.len()) && !all_false {
                let [a, b] = context_lanes(col);
                let read = |lane| values[(ids.len() - 1) * 64 + lane % 64];
                read(a) + 0.5 * read(b)
            } else {
                0.0
            };
            lhs + rhs
        });
        let rms = (residual.iter().map(|x| x * x).sum::<f32>() / 64.0 + 1e-5).sqrt();
        let norm = |col| (residual[col] / rms) * residual_scale(col);
        let gated = |col, swap| {
            let g = norm(fixture_gate_input(col, wide)).mul_add(1.0, 0.0);
            let u = norm(fixture_up_input(col, wide)).mul_add(-0.5, 0.0);
            let (gate, up) = if swap { (u, g) } else { (g, u) };
            let exponent = (-gate.abs()).exp();
            let sigmoid = (if gate >= 0.0 { 1.0 } else { exponent }) / (1.0 + exponent);
            (gate * sigmoid) * up
        };
        let downstream = |col, swap| {
            if let Some(format) = k_down {
                return fixture_k_dot(col, format, |index| gated(index, swap));
            }
            let [a, b] = swiglu_down_lanes(col);
            gated(a, swap).mul_add(1.0, 0.0) + gated(b, swap).mul_add(0.5, 0.0)
        };
        if swiglu_path {
            assert!(
                (0..64).any(|col| {
                    half::f16::from_f32(downstream(col, false))
                        != half::f16::from_f32(downstream(col, true))
                }),
                "asymmetric gate and multiplier must not agree when swapped"
            );
        }
        if let Some(format) = k_down {
            let aliases: [fn(usize) -> usize; 2] = [|index| index % 256, |index| index ^ 64];
            for alias in aliases {
                assert!(
                    (0..64).any(|col| {
                        half::f16::from_f32(downstream(col, false))
                            != half::f16::from_f32(fixture_k_dot(col, format, |index| {
                                gated(alias(index), false)
                            }))
                    }),
                    "the FP16 oracle must detect repeated activation blocks and 64-lane group aliases"
                );
            }
        }
        if dense_add {
            for omit in [0, 1] {
                assert!(
                    (0..64).any(|col| {
                        let a = residual[col];
                        let b = downstream(col, false);
                        let one_operand = if omit == 0 { b } else { a };
                        half::f16::from_f32(a + b) != half::f16::from_f32(one_operand)
                    }),
                    "the FP16 observation must distinguish addition from either producer alone"
                );
            }
        }
        let final_rms = hidden.map(|_| {
            let sum: [f32; 64] = std::array::from_fn(|col| residual[col] + downstream(col, false));
            let rms = (sum.iter().map(|x| x * x).sum::<f32>() / 64.0 + 1e-5).sqrt();
            (sum, rms)
        });
        for (col, (r, n)) in key.chunks_exact(2).zip(value.chunks_exact(2)).enumerate() {
            let exact = half::f16::from_f32(residual[col]);
            assert_eq!(
                exact.to_f32().to_bits(),
                residual[col].to_bits(),
                "dyadic fixture residual must fit FP16 exactly"
            );
            assert_eq!(
                r,
                exact.to_bits().to_ne_bytes(),
                "residual cache row {row} lane {col}"
            );
            let projected = if swiglu_path {
                downstream(col, false)
            } else {
                norm(col).mul_add(1.0, 0.0)
            };
            let normalized = half::f16::from_f32(
                if let (Some(hidden), Some((sum, rms))) = (hidden, &final_rms) {
                    let at = (row * 64 + col) * 4;
                    let observed = f32::from_ne_bytes(hidden[at..at + 4].try_into().unwrap());
                    let reference = sum[col] / rms * observable_scale(col);
                    assert!(
                        (observed - reference).abs() <= 2e-6,
                        "independent public RMS row {row} lane {col}: {observed} versus {reference}"
                    );
                    observed
                } else if dense_add {
                    residual[col] + projected
                } else {
                    projected
                },
            );
            assert_eq!(
                n,
                normalized.to_bits().to_ne_bytes(),
                "downstream cache row {row} lane {col}, SwiGLU {swiglu_path}"
            );
        }
    }
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_flash_uses_distinct_typed_scratch_for_two_masks()
-> Result<(), Box<dyn std::error::Error>> {
    let (graph, symbols, pairs) = replicated_shared_masks::<2>(false)?;
    let names = graph
        .inputs()
        .iter()
        .map(|&id| graph.value(id).name.as_ref().unwrap().to_string())
        .collect::<Vec<_>>();
    let build = |g| {
        InferenceSession::builder()
            .model_graph(g, Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    // SAFETY: Match this fixture to the trusted local strict Device cdylib.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            PluginSessionOptions::new([(
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                "aggregate".into(),
            )])?,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )?
    };
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let gpu = build(graph.clone())
        .execution_provider(provider.clone())
        .build()?;
    assert!(gpu.execution_provider_fallback_report().is_none());
    assert_eq!(gpu.graph().num_nodes(), 1);
    let invocation =
        provider.prepare_resident_invocation(&gpu, &[PluginOutputDisposition::Host; 12])?;
    let ceiling = HashMap::from_iter(
        symbols[0]
            .into_iter()
            .zip([2, 7, 9])
            .chain(symbols[1].into_iter().zip([4, 12, 16])),
    );
    let mut replay = invocation.prepare_replay(&ceiling, &pairs)?;
    let mut cpu = build(graph).device(DevicePreference::Cpu).build()?;
    let empty = Tensor::zeros(DataType::Float16, vec![1, 1, 0, 64])?;
    let mut states = [
        [empty.clone(), empty.clone()],
        [empty.clone(), empty.clone()],
        [empty.clone(), empty.clone()],
        [empty.clone(), empty],
    ];
    let mut past = [0, 0];
    for (step, seq) in [[1, 3], [2, 1], [1, 4], [2, 2], [1, 1]]
        .into_iter()
        .enumerate()
    {
        let total = [past[0] + seq[0], past[1] + seq[1]];
        assert_ne!(total[0], total[1]);
        let extents = HashMap::from_iter(
            symbols[0]
                .into_iter()
                .zip([seq[0], past[0], total[0]])
                .chain(symbols[1].into_iter().zip([seq[1], past[1], total[1]])),
        );
        let mut tensors = Vec::new();
        for (branch, state) in states.iter().enumerate() {
            let s = seq[branch / 2];
            tensors.extend([
                data([1, s, 128], 7 + branch + step),
                data([1, s, 64], 2 + 3 * branch + step),
                data([1, s, 64], 3 + 5 * branch + step),
                state[0].clone(),
                state[1].clone(),
            ]);
        }
        for (group, length) in total.into_iter().enumerate() {
            let mask = (0..length)
                .map(|index| {
                    if step == group + 1 || index % 3 == group + 1 {
                        0
                    } else {
                        -3 - group as i64
                    }
                })
                .collect::<Vec<_>>();
            tensors.push(Tensor::from_i64(&[1, length], &mask)?);
        }
        let expected = cpu.run(
            &names
                .iter()
                .map(String::as_str)
                .zip(&tensors)
                .collect::<Vec<_>>(),
        )?;
        let seeds = tensors
            .iter()
            .enumerate()
            .map(|(index, tensor)| (index >= 20 || index % 5 < 3).then(|| tensor.as_bytes()))
            .collect::<Vec<_>>();
        let actual = replay.run(&seeds, &extents)?;
        assert_eq!(actual.len(), 12);
        for (index, state) in states.iter_mut().enumerate() {
            let group = index / 2;
            let ports = &actual[3 * index..3 * index + 3];
            let oracle = &expected[3 * index..3 * index + 3];
            let y = ports[0].as_deref().unwrap();
            assert_eq!(y.len(), oracle[0].as_bytes().len());
            for (gpu, cpu) in as_f32(y).zip(oracle[0].to_vec_f32()) {
                assert!(
                    (gpu - cpu).abs() <= 2e-6,
                    "wrong mask on group {group} step {step}"
                );
                if step == group + 1 {
                    assert_eq!(gpu.to_bits(), 0);
                }
            }
            for k in 0..2 {
                let raw = ports[k + 1].as_deref().unwrap();
                assert_eq!(
                    raw,
                    oracle[k + 1].as_bytes(),
                    "wrong KV on branch {index} step {step}"
                );
                state[k] = Tensor::from_raw(DataType::Float16, vec![1, 1, total[group], 64], raw)?;
            }
        }
        past = total;
    }
    Ok(())
}

type MultiMaskFixture<const GROUPS: usize> = (Graph, [[SymbolId; 3]; GROUPS], Vec<(usize, usize)>);

fn replicated_shared_masks<const GROUPS: usize>(
    single_query: bool,
) -> Result<MultiMaskFixture<GROUPS>, Box<dyn std::error::Error>> {
    let (mut branch, branch_symbols, _) = half_cache_graph(64, 64);
    let attn = branch
        .nodes()
        .values()
        .find(|node| node.op_type == "Attention")
        .unwrap();
    let (id, add) = (
        attn.id(),
        branch.value(attn.inputs()[0].unwrap()).producer().unwrap(),
    );
    branch.replace_input(id, 0, Some(branch.inputs()[0]));
    branch.remove_nodes(&[add]);
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let axes = graph.create_named_value("mask_axes", DataType::Int64, vec![2.into()]);
    graph.set_initializer(
        axes,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2],
            [1i64.to_le_bytes(), 2i64.to_le_bytes()].concat(),
        ))),
    );
    let symbols = std::array::from_fn(|group| {
        ["seq", "past", "present"].map(|name| graph.intern_symbol(&format!("{name}_{group}")))
    });
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut raw_masks = Vec::new();
    let mut pairs = Vec::new();
    for (group, group_symbols) in symbols.iter().enumerate() {
        let length = Dim::Symbolic(group_symbols[2]);
        let raw = graph.create_named_value(
            format!("mask_{group}"),
            DataType::Int64,
            vec![1.into(), length],
        );
        let boolean = graph.create_value(DataType::Bool, vec![1.into(), length]);
        cast_port(&mut graph, raw, boolean);
        let mask = graph.create_value(DataType::Bool, vec![1.into(), 1.into(), 1.into(), length]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(boolean), Some(axes)],
            vec![mask],
        ));
        raw_masks.push(raw);
        for replica in 0..2 {
            let mut remap = HashMap::new();
            let mut map_value = |g: &mut Graph, id| {
                let value = branch.value(id);
                let shape = value
                    .shape()
                    .iter()
                    .map(|&dim| {
                        if let Dim::Symbolic(symbol) = dim
                            && let Some(index) =
                                branch_symbols.iter().position(|&item| item == symbol)
                        {
                            return if single_query && index == 0 {
                                Dim::Static(1)
                            } else {
                                Dim::Symbolic(group_symbols[index])
                            };
                        }
                        dim
                    })
                    .collect();
                let mapped = if value.is_graph_input() || value.is_graph_output() {
                    g.create_named_value(
                        format!("g{group}_r{replica}_{}", value.name.as_deref().unwrap()),
                        value.dtype(),
                        shape,
                    )
                } else {
                    g.create_value(value.dtype(), shape)
                };
                remap.insert(id, mapped);
                mapped
            };
            let (first_input, first_output) = (inputs.len(), outputs.len());
            for &input in branch.inputs() {
                inputs.push(map_value(&mut graph, input));
            }
            for node in branch.topological_order()? {
                for output in branch.node(node).output_values() {
                    map_value(&mut graph, output);
                }
            }
            for node in branch.topological_order()? {
                let source = branch.node(node);
                let mut operands = source
                    .inputs()
                    .iter()
                    .map(|slot| slot.map(|id| remap[&id]))
                    .collect::<Vec<_>>();
                if node == id {
                    operands[3] = Some(mask);
                }
                let mut copy = Node::new(
                    NodeId(0),
                    &source.op_type,
                    operands,
                    source
                        .output_values()
                        .map(|id| remap[&id])
                        .collect::<Vec<_>>(),
                );
                copy.attributes = source.attributes.clone();
                graph.insert_node(copy);
            }
            outputs.extend(branch.outputs().iter().map(|id| remap[id]));
            pairs.extend([
                (first_input + 3, first_output + 1),
                (first_input + 4, first_output + 2),
            ]);
        }
    }
    inputs.extend(raw_masks);
    graph.set_inputs(inputs);
    graph.set_outputs(outputs);
    graph.validate().unwrap();
    Ok((graph, symbols, pairs))
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_q4_k_token_rows_feed_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::{
        dequantize_packed::Format,
        gguf_functions::{self, PackedGetRows},
    };

    const ROWS: usize = 7;
    const WIDTH: usize = 768;
    let tap = |column| (column * 137 + 17) % WIDTH;
    let (mut graph, [[seq, past, present]], pairs) = replicated_shared_masks::<1>(false)?;
    let (packed, decoded) = q4_k_token_fixture(ROWS);
    assert_eq!(packed.len(), ROWS * 3 * 144);
    let table =
        graph.create_named_value("q4_token_table", DataType::Uint8, vec![packed.len().into()]);
    graph.set_initializer(
        table,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![packed.len()],
            packed,
        ))),
    );
    let ids = graph.create_named_value("ids", DataType::Int64, vec![1.into(), Dim::Symbolic(seq)]);
    let selected = graph.create_value(
        DataType::Float32,
        vec![1.into(), Dim::Symbolic(seq), WIDTH.into()],
    );
    let function = PackedGetRows {
        format: Format::Q4K,
        shape: vec![ROWS as i64, WIDTH as i64],
        batch_dims: 0,
        output_dtype: DataType::Float32,
    }
    .function()
    .ok_or("invalid Q4_K token table")?;
    let mut call = Node::new(
        NodeId(0),
        &function.name,
        vec![Some(table), Some(ids)],
        vec![selected],
    );
    call.set_domain(&function.domain);
    call.overload = function.overload.clone();
    call.version = Some(gguf_functions::VERSION);
    graph.insert_node(call);
    graph.set_opset_import(gguf_functions::DOMAIN, 1);
    graph.model_functions.insert(
        nxrt_ir::ModelFunctionKey::from_function(&function),
        nxrt_loader::build_model_function(&function, Some(12), Arc::from([]))?,
    );
    let mut inputs = graph.inputs().to_vec();
    let projected = std::mem::replace(&mut inputs[1], ids);
    graph.set_inputs(inputs);
    add_fixture_q5_projection(
        &mut graph,
        selected,
        projected,
        WIDTH,
        "q4_row_tap_weight",
        |column, lane| if tap(column) == lane { 2 } else { 0 },
    )?;
    graph.refresh_model_function_specializations();
    graph.validate().unwrap();

    // SAFETY: this test trusts only the local, stage-matched first-party plugin.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            PluginSessionOptions::new([(
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                "aggregate".into(),
            )])?,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )?
    };
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let build = |g| {
        InferenceSession::builder()
            .model_graph(g, Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let gpu = build(graph.clone())
        .execution_provider(provider.clone())
        .build()?;
    assert_eq!(gpu.graph().num_nodes(), 1);
    assert!(gpu.execution_provider_fallback_report().is_none());
    let invocation =
        provider.prepare_resident_invocation(&gpu, &[PluginOutputDisposition::Host; 6])?;
    let mut replay =
        invocation.prepare_replay(&HashMap::from([(seq, 4), (past, 7), (present, 11)]), &pairs)?;
    let names = gpu
        .inputs()
        .iter()
        .map(|port| port.name.as_str())
        .collect::<Vec<_>>();
    let mut cpu = build(graph).device(DevicePreference::Cpu).build()?;
    let empty = Tensor::zeros(DataType::Float16, vec![1, 1, 0, 64])?;
    let mut state = [empty.clone(), empty.clone(), empty.clone(), empty];
    let mut p = 0;
    for (step, raw) in [
        &[-7, 6, 2][..],
        &[-1][..],
        &[5, -4][..],
        &[-2, 0, 1, -3][..],
    ]
    .into_iter()
    .enumerate()
    {
        let s = raw.len();
        let total = p + s;
        let mask: Vec<i64> = (0..total)
            .map(|row| if row % 3 == 1 { 0 } else { -3 })
            .collect();
        let tensors = [
            data([1, s, 128], 7 + step),
            Tensor::from_i64(&[1, s], raw)?,
            data([1, s, 64], 9 + step),
            state[0].clone(),
            state[1].clone(),
            data([1, s, 128], 11 + step),
            data([1, s, 64], 12 + step),
            data([1, s, 64], 14 + step),
            state[2].clone(),
            state[3].clone(),
            Tensor::from_i64(&[1, total], &mask)?,
        ];
        let extents = HashMap::from([(seq, s), (past, p), (present, total)]);
        let seeds: Vec<_> = tensors
            .iter()
            .enumerate()
            .map(|(slot, tensor)| {
                pairs
                    .iter()
                    .all(|&(past, _)| past != slot)
                    .then(|| tensor.as_bytes())
            })
            .collect();
        if step == 1 {
            for bad in [-8_i64, 7, i64::MIN, i64::MAX] {
                let bytes = bad.to_ne_bytes();
                let mut malformed = seeds.clone();
                malformed[1] = Some(&bytes);
                let error = replay.run(&malformed, &extents).unwrap_err().to_string();
                assert!(error.contains("outside [-7, 7)"), "{error}");
            }
        }
        let expected = cpu.run(&names.iter().copied().zip(&tensors).collect::<Vec<_>>())?;
        let actual = replay.run(&seeds, &extents)?;
        for out in [0, 3] {
            let actual = actual[out].as_deref().unwrap();
            let expected = expected[out].to_vec_f32();
            assert_eq!(actual.len(), expected.len() * 4);
            for (a, b) in as_f32(actual).zip(expected) {
                assert!(
                    (a - b).abs() <= 3e-5,
                    "Flash result {a} differs from CPU {b}"
                );
            }
        }
        let carried = actual[1].as_deref().unwrap();
        let prefix = state[0].as_bytes();
        assert_eq!(&carried[..prefix.len()], prefix);
        assert_eq!(carried.len(), total * 64 * 2);
        for (row, &raw) in raw.iter().enumerate() {
            let index = raw.rem_euclid(ROWS as i64) as usize;
            for col in 0..64 {
                let offset = ((p + row) * 64 + col) * 2;
                let value = half::f16::from_f32(decoded[index][tap(col)]).to_bits();
                assert_eq!(
                    u16::from_ne_bytes(carried[offset..offset + 2].try_into().unwrap()),
                    value,
                    "Q4_K row {index}, source lane {}",
                    tap(col),
                );
            }
        }
        for (index, output) in [1, 2, 4, 5].into_iter().enumerate() {
            let bytes = actual[output].as_ref().unwrap();
            assert_eq!(bytes, expected[output].as_bytes());
            state[index] = Tensor::from_raw(DataType::Float16, vec![1, 1, total, 64], bytes)?;
        }
        p = total;
    }
    println!(
        "Q4_K retained token rows matched independent FP16 taps and CPU Flash across four forwards"
    );
    Ok(())
}

fn q4_k_token_fixture(rows: usize) -> (Vec<u8>, Vec<Vec<f32>>) {
    let mut packed = Vec::new();
    let mut decoded = Vec::new();
    for row in 0..rows {
        let mut reference = Vec::new();
        for block_index in 0..3 {
            let mut block = [0_u8; 144];
            let d = [0x1800_u16, 0x1c00, 0x2000][block_index];
            let dm = [0x1c00_u16, 0x1800, 0x2000][(row + block_index) % 3];
            block[..2].copy_from_slice(&d.to_le_bytes());
            block[2..4].copy_from_slice(&dm.to_le_bytes());
            for group in 0..8 {
                let scale = (row * 13 + block_index * 11 + group * 7 + 3) as u8 & 63;
                let min = (row * 17 + block_index * 19 + group * 5 + 9) as u8 & 63;
                if group < 4 {
                    block[4 + group] = scale;
                    block[8 + group] = min;
                } else {
                    block[group] |= (scale >> 4) << 6;
                    block[group + 4] |= (min >> 4) << 6;
                    block[group + 8] = (scale & 15) | ((min & 15) << 4);
                }
                for lane in 0..32 {
                    let q =
                        ((row * 3 + block_index * 5 + group * 7 + lane * 11 + lane / 3) & 15) as u8;
                    block[16 + (group / 2) * 32 + lane] |= q << (4 * (group % 2));
                    reference.push(
                        half::f16::from_bits(d).to_f32() * f32::from(scale) * f32::from(q)
                            - half::f16::from_bits(dm).to_f32() * f32::from(min),
                    );
                }
            }
            packed.extend(block);
        }
        decoded.push(reference);
    }
    (packed, decoded)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_logical_gather_feeds_masked_flash()
-> Result<(), Box<dyn std::error::Error>> {
    run_retained_logical_gather(false)
}

#[test]
#[ignore = "requires gfx942, HIPRTC and the stage-matched AMD plugin cdylib"]
fn symbolic_rocm_retained_gather_feeds_host_q8_logits() -> Result<(), Box<dyn std::error::Error>> {
    run_retained_logical_gather(true)
}

const LOGITS_FIXTURE_WIDTH: usize = 1025;

fn logits_taps(column: usize) -> [(usize, i8, f32); 4] {
    let a = (column * 13 + column / 17) % 32;
    let b = (column * 19 + column / 31 + 3) % 32;
    [
        (a, 1 + (column % 7) as i8, 0.125),
        ((a + 11) % 32, -1 - (column % 11) as i8, 0.125),
        (32 + b, -1 - (column % 13) as i8, 0.0625),
        (32 + (b + 17) % 32, 1 + (column % 5) as i8, 0.0625),
    ]
}

fn run_retained_logical_gather(project_logits: bool) -> Result<(), Box<dyn std::error::Error>> {
    use nxrt_ir::gguf_functions::{self, PackedGetRows};
    let (mut graph, [[_, past, present]], mut pairs) = replicated_shared_masks::<1>(true)?;
    let hidden_seq = graph.intern_symbol("hidden_query");
    let fp32 = DataType::Float32;
    let i64 = DataType::Int64;
    let ids = graph.create_named_value("input_ids", i64, vec![1.into(), hidden_seq.into()]);
    let indices = graph.create_named_value("logits_indices", i64, vec![1.into()]);
    let gathered = graph.create_value(fp32, vec![1.into(), hidden_seq.into(), 64.into()]);
    let hidden = graph.create_named_value(
        "last_hidden_state",
        fp32,
        graph.value(gathered).shape().to_vec(),
    );
    let mut inputs = graph.inputs().to_vec();
    let rows = inputs.remove(2);
    for (input, _) in &mut pairs {
        *input -= 1;
    }
    inputs.extend([ids, indices]);
    graph.set_inputs(inputs);
    graph.add_output(hidden);
    let mut bytes = Vec::new();
    for row in 0..7 {
        for block in 0..2 {
            append_fixture_q5(&mut bytes, 0x3400, |lane| {
                ((row * 7 + (block * 32 + lane) as i64) % 19 - 9) as i8
            });
        }
    }
    let table = graph.create_named_value("packed_rows", DataType::Uint8, vec![bytes.len().into()]);
    graph.set_initializer(
        table,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![bytes.len()],
            bytes,
        ))),
    );
    let fun = PackedGetRows {
        format: nxrt_ir::dequantize_packed::Format::Q5_0,
        shape: vec![7, 64],
        batch_dims: 0,
        output_dtype: fp32,
    }
    .function()
    .unwrap();
    let mut get = Node::new(
        NodeId(0),
        &fun.name,
        vec![Some(table), Some(ids)],
        vec![gathered],
    );
    get.set_domain(&fun.domain);
    get.overload = fun.overload.clone();
    get.version = Some(gguf_functions::VERSION);
    graph.insert_node(get);
    graph.set_opset_import(gguf_functions::DOMAIN, 1);
    graph.model_functions.insert(
        nxrt_ir::ModelFunctionKey::from_function(&fun),
        nxrt_loader::build_model_function(&fun, Some(12), Arc::from([]))?,
    );
    graph.refresh_model_function_specializations();
    let scale = graph.create_named_value("final_scale", fp32, vec![64.into()]);
    graph.set_initializer(
        scale,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            fp32,
            vec![64],
            (0..64)
                .flat_map(|lane| observable_scale(lane).to_le_bytes())
                .collect(),
        ))),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "RMSNormalization",
        vec![Some(gathered), Some(scale)],
        vec![hidden],
    ));
    let mut select = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(hidden), Some(indices)],
        vec![rows],
    );
    select.attributes.insert("axis".into(), Attribute::Int(-2));
    let select = graph.insert_node(select);
    let logits = if project_logits {
        let output = graph.create_named_value(
            "logits",
            fp32,
            vec![1.into(), 1.into(), LOGITS_FIXTURE_WIDTH.into()],
        );
        let mut bytes = Vec::with_capacity(LOGITS_FIXTURE_WIDTH * 68);
        for column in 0..LOGITS_FIXTURE_WIDTH {
            let taps = logits_taps(column);
            for block in 0..2 {
                let mut packed = [0; 34];
                let scale = if block == 0 { 0x3000_u16 } else { 0x2c00 };
                packed[..2].copy_from_slice(&scale.to_le_bytes());
                for (lane, quant, _) in taps {
                    if lane / 32 == block {
                        packed[2 + lane % 32] = quant as u8;
                    }
                }
                bytes.extend_from_slice(&packed);
            }
        }
        add_fixture_packed_projection(
            &mut graph,
            rows,
            output,
            64,
            nxrt_ir::dequantize_packed::Format::Q8_0,
            "lm_head_weight",
            bytes,
        )?;
        graph.add_output(output);
        graph.refresh_model_function_specializations();
        Some(output)
    } else {
        None
    };
    graph.validate().unwrap();
    let build = |g| {
        InferenceSession::builder()
            .model_graph(g, Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    // SAFETY: Load only this test's stage-matched trusted strict Device cdylib.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            PluginSessionOptions::new([(
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                "aggregate".into(),
            )])?,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )?
    };
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let mut wrong_axis = graph.clone();
    wrong_axis
        .node_mut(select)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(0));
    let mut foreign = graph.clone();
    foreign.replace_input(select, 0, Some(gathered));
    let mut wrong_index = graph.clone();
    wrong_index.value_mut(indices).set_dtype(DataType::Int32);
    for bad in [wrong_axis, foreign, wrong_index] {
        assert!(
            build(bad)
                .execution_provider(provider.clone())
                .build()
                .is_err(),
            "retained Gather must decline a wrong axis, private source, or non-INT64 endpoint"
        );
    }
    if let Some(logits) = logits {
        let head = graph.value(logits).producer().unwrap();
        let weight = graph.node(head).inputs()[1].unwrap();
        let mut wrong_producer = graph.clone();
        let foreign = wrong_producer.create_value(fp32, graph.value(rows).shape().to_vec());
        add_fixture_q5_projection(
            &mut wrong_producer,
            rows,
            foreign,
            64,
            "foreign_head_source",
            |column, lane| if column == lane { 2 } else { 0 },
        )?;
        wrong_producer.refresh_model_function_specializations();
        wrong_producer.replace_input(head, 0, Some(foreign));
        let mut mutable = graph.clone();
        mutable.add_input(weight);
        let mut wrong_width = graph.clone();
        wrong_width
            .value_mut(logits)
            .set_dim(2, (LOGITS_FIXTURE_WIDTH - 1).into());
        for bad in [wrong_producer, mutable, wrong_width] {
            assert!(
                build(bad)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "terminal Q8_0 must reject wrong producer, mutable weights, and wrong logits width"
            );
        }
    }
    let gpu = build(graph.clone())
        .execution_provider(provider.clone())
        .build()?;
    assert!(gpu.execution_provider_fallback_report().is_none());
    assert_eq!(gpu.graph().num_nodes(), 1);
    let dispositions = vec![PluginOutputDisposition::Host; 7 + usize::from(project_logits)];
    let invocation = provider.prepare_resident_invocation(&gpu, &dispositions)?;
    let ceilings = HashMap::from([(hidden_seq, 4), (past, 4), (present, 5)]);
    if project_logits {
        assert_eq!(gpu.outputs()[7].name, "logits");
        let mut wrong = dispositions;
        wrong[7] = PluginOutputDisposition::Resident;
        let wrong = provider.prepare_resident_invocation(&gpu, &wrong)?;
        let error = wrong
            .prepare_replay(&ceilings, &pairs)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("Host disposition for every unpaired output"),
            "{error}"
        );
        let mut wrong = pairs.clone();
        wrong[0].1 = 7;
        let error = invocation
            .prepare_replay(&ceilings, &wrong)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("exact compiled past/present ports"),
            "{error}"
        );
    }
    let mut replay = invocation.prepare_replay(&ceilings, &pairs)?;
    let names = gpu
        .inputs()
        .iter()
        .map(|port| port.name.as_str())
        .collect::<Vec<_>>();
    let initial_names = graph
        .inputs()
        .iter()
        .map(|&id| graph.value(id).name.as_deref().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(names, initial_names);
    let mut cpu = build(graph).device(DevicePreference::Cpu).build()?;
    let empty = Tensor::zeros(DataType::Float16, vec![1, 1, 0, 64])?;
    let mut cache = [[empty.clone(), empty.clone()], [empty.clone(), empty]];
    for (p, (s, index)) in [(3, 0_i64), (1, -1), (2, -2), (4, -1), (2, 1)]
        .into_iter()
        .enumerate()
    {
        let token_ids: Vec<i64> = (0..s)
            .map(|row| [-7_i64, 6, 2, -3, 1][(p + row) % 5])
            .collect();
        let mut tensors = vec![
            data([1, 1, 128], 7 + p),
            data([1, 1, 64], 9 + p),
            cache[0][0].clone(),
            cache[0][1].clone(),
            data([1, 1, 128], 12 + p),
            data([1, 1, 64], 15 + p),
            data([1, 1, 64], 17 + p),
            cache[1][0].clone(),
            cache[1][1].clone(),
        ];
        let mut mask = vec![0_i64; p + 1];
        mask[p] = -3;
        tensors.extend([
            Tensor::from_i64(&[1, p + 1], &mask)?,
            Tensor::from_i64(&[1, s], &token_ids)?,
            Tensor::from_i64(&[1], &[index])?,
        ]);
        let extents = HashMap::from([(hidden_seq, s), (past, p), (present, p + 1)]);
        let seeds: Vec<_> = tensors
            .iter()
            .enumerate()
            .map(|(slot, tensor)| {
                pairs
                    .iter()
                    .all(|&(past, _)| past != slot)
                    .then(|| tensor.as_bytes())
            })
            .collect();
        for bad_index in [s as i64, -(s as i64) - 1, i64::MIN] {
            let bad_index = bad_index.to_ne_bytes();
            let mut bad = seeds.clone();
            bad[tensors.len() - 1] = Some(&bad_index);
            let error = replay.run(&bad, &extents).unwrap_err().to_string();
            assert!(
                error.contains(&format!("outside [{}, {s})", -(s as i64))),
                "{error}"
            );
        }
        let mut bad_tokens = token_ids.clone();
        bad_tokens[0] = 7;
        let bad_tokens = Tensor::from_i64(&[1, s], &bad_tokens)?;
        let mut bad = seeds.clone();
        bad[tensors.len() - 2] = Some(bad_tokens.as_bytes());
        let error = replay.run(&bad, &extents).unwrap_err().to_string();
        assert!(error.contains("outside [-7, 7)"), "{error}");
        let expected = cpu.run(&names.iter().copied().zip(&tensors).collect::<Vec<_>>())?;
        let actual = replay.run(&seeds, &extents)?;
        let hidden = actual[6].as_deref().unwrap();
        assert_eq!(hidden.len(), s * 64 * 4);
        for (observed, reference) in as_f32(hidden).zip(expected[6].to_vec_f32()) {
            assert!((observed - reference).abs() <= 2e-6);
        }
        let selected = if index < 0 {
            (s as i64 + index) as usize
        } else {
            index as usize
        };
        if project_logits {
            let logits = actual[7].as_deref().unwrap();
            assert_eq!(logits.len(), LOGITS_FIXTURE_WIDTH * 4);
            let selected: Vec<_> = as_f32(hidden).skip(selected * 64).take(64).collect();
            let cpu_logits = expected[7].to_vec_f32();
            assert_eq!(cpu_logits.len(), LOGITS_FIXTURE_WIDTH);
            for (column, (observed, cpu)) in as_f32(logits).zip(cpu_logits).enumerate() {
                let reference: f64 = logits_taps(column)
                    .into_iter()
                    .map(|(lane, quant, scale)| {
                        f64::from(selected[lane]) * f64::from(quant) * f64::from(scale)
                    })
                    .sum();
                assert!(
                    (f64::from(observed) - reference).abs() <= 2e-6
                        && (observed - cpu).abs() <= 4e-6,
                    "logits lane {column} step {p}: {observed}, scalar {reference}, CPU {cpu}"
                );
            }
        }
        let selected: Vec<_> = as_f32(hidden)
            .skip(selected * 64)
            .take(64)
            .map(half::f16::from_f32)
            .collect();
        let appended = &actual[2].as_deref().unwrap()[p * 128..];
        assert_eq!(
            appended,
            selected
                .iter()
                .flat_map(|v| v.to_bits().to_ne_bytes())
                .collect::<Vec<_>>()
        );
        for (lane, value) in as_f32(actual[0].as_deref().unwrap()).enumerate() {
            assert_eq!(value.to_bits(), selected[lane % 64].to_f32().to_bits());
        }
        for (branch, state) in cache.iter_mut().enumerate() {
            for kind in 0..2 {
                let slot = 3 * branch + kind + 1;
                let raw = actual[slot].as_deref().unwrap();
                assert_eq!(raw, expected[slot].as_bytes());
                state[kind] = Tensor::from_raw(DataType::Float16, vec![1, 1, p + 1, 64], raw)?;
            }
        }
    }
    Ok(())
}

fn run_masked_flash_with_growing_cache(
    shared: bool,
    aggregate: bool,
    retained: bool,
    key_source: FlashKey,
) -> Result<(), Box<dyn std::error::Error>> {
    let packed = key_source != FlashKey::Host;
    let k_down = key_source.k_down();
    let dense_add = key_source.dense_add();
    let observable_rms = key_source == FlashKey::PackedResidualObservableRms;
    let swiglu_path = k_down.is_some() || key_source == FlashKey::PackedResidualSwiGlu;
    let residual_path = swiglu_path || key_source == FlashKey::PackedResidualRms;
    let flash_context = residual_path || key_source == FlashKey::PackedFlashContextProjection;
    let rotate = flash_context || key_source == FlashKey::PackedRmsQ8ProjectionRotary;
    let q8 = rotate || key_source == FlashKey::PackedRmsQ8ProjectionBias;
    let add_bias = q8 || key_source == FlashKey::PackedRmsProjectionBias;
    let project = add_bias || key_source == FlashKey::PackedRmsProjection;
    let normalize = project || key_source == FlashKey::PackedRmsNorm;
    let depth = if project && !residual_path { 96 } else { 64 };
    let projected_width = if flash_context { 128 } else { 64 };
    let projection_terms = |col: usize| {
        [
            (col % 32, if col < 32 { 2 } else { -2 }),
            (depth - 32 + (col + 3) % 32, 1),
        ]
    };
    let bias_at = |col: usize| ((col * 5 % 13) as i32 - 6) as f32 * 0.125;
    let rms_scale = |col: usize| {
        if col.is_multiple_of(2) {
            0.5_f32
        } else {
            1.25_f32
        }
    };
    // SAFETY: Use the trusted local plugin in Native strict Device mode,
    // which owns each invocation's buffers until completion or quarantine.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            "amdgpu_ep",
            DeviceType::Rocm,
            PluginSessionOptions::new([(
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                if aggregate { "aggregate" } else { "1" }.into(),
            )])?,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )?
    };
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    for &s in if project {
        &[2][..]
    } else if retained {
        &[1][..]
    } else {
        &[1, 17]
    } {
        let (mut graph, [seq, past, present], _) = half_cache_graph(64, 64);
        let attn = graph
            .nodes()
            .values()
            .find(|n| n.op_type == "Attention")
            .unwrap();
        let id = attn.id();
        let q = graph.inputs()[0];
        let add = graph.value(attn.inputs()[0].unwrap()).producer().unwrap();
        graph.replace_input(id, 0, Some(q));
        graph.remove_nodes(&[add]);
        let mut attention = vec![id];
        if shared {
            let inputs = graph.inputs().to_vec();
            let mut mapping = HashMap::new();
            for &input in &inputs {
                let value = graph.value(input);
                let port = value.name.as_deref().unwrap();
                let name = if observable_rms && port == "v" {
                    "last_hidden_state".into()
                } else {
                    format!("second_{port}")
                };
                let copy = graph.create_named_value(name, value.dtype(), value.shape().to_vec());
                mapping.insert(input, copy);
            }
            for node in graph.topological_order()? {
                let source = graph.node(node).clone();
                let inputs = source
                    .inputs()
                    .iter()
                    .map(|slot| slot.map(|value| mapping[&value]))
                    .collect();
                let outputs = source
                    .output_values()
                    .map(|id| {
                        let value = graph.value(id);
                        let (dtype, shape) = (value.dtype(), value.shape().to_vec());
                        let copy = if let Some(port) = graph.outputs().iter().position(|&v| v == id)
                        {
                            let name =
                                ["second_y", "second_half_present_k", "second_half_present_v"];
                            graph.create_named_value(name[port], dtype, shape)
                        } else {
                            graph.create_value(dtype, shape)
                        };
                        mapping.insert(id, copy);
                        copy
                    })
                    .collect::<Vec<_>>();
                let mut copy = Node::new(NodeId(0), &source.op_type, inputs, outputs);
                copy.attributes = source.attributes.clone();
                let copy = graph.insert_node(copy);
                if node == id {
                    attention.push(copy);
                }
            }
            graph.set_inputs(
                inputs
                    .iter()
                    .copied()
                    .chain(inputs.iter().map(|id| mapping[id]))
                    .collect(),
            );
            let outputs = graph.outputs();
            graph.set_outputs(
                outputs
                    .iter()
                    .copied()
                    .chain(outputs.iter().map(|id| mapping[id]))
                    .collect(),
            );
        }
        let raw_mask = graph.create_named_value(
            "mask",
            DataType::Int64,
            vec![1.into(), Dim::Symbolic(present)],
        );
        let bool_mask = graph.create_value(DataType::Bool, vec![1.into(), Dim::Symbolic(present)]);
        cast_port(&mut graph, raw_mask, bool_mask);
        let mask = graph.create_value(
            DataType::Bool,
            vec![1.into(), 1.into(), 1.into(), Dim::Symbolic(present)],
        );
        let axes = graph.create_named_value("mask_axes", DataType::Int64, vec![2.into()]);
        graph.set_initializer(
            axes,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [1i64.to_le_bytes(), 2i64.to_le_bytes()].concat(),
            ))),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(bool_mask), Some(axes)],
            vec![mask],
        ));
        for id in attention {
            graph.replace_input(id, 3, Some(mask));
        }
        let mut inputs = graph.inputs().to_vec();
        inputs.push(raw_mask);
        let boundary = [inputs.as_slice(), &[axes]].concat();
        let mut graph =
            graph.isolate_region(&graph.topological_order()?, &boundary, graph.outputs())?;
        graph.set_inputs(inputs);
        let mut rotary = None;
        let mut gathered_rows = None;
        if packed {
            use nxrt_ir::gguf_functions::{self, PackedGetRows};
            let rows = 7;
            let format = nxrt_ir::dequantize_packed::Format::Q5_0;
            let mut packed_bytes = Vec::new();
            for row in 0..rows {
                for block in 0..depth / 32 {
                    append_fixture_q5(&mut packed_bytes, 0x3400, |lane| {
                        ((row * 7 + (block * 32 + lane) as i64) % 19 - 9) as i8
                    });
                }
            }
            let table = graph.create_named_value(
                "packed_rows",
                DataType::Uint8,
                vec![packed_bytes.len().into()],
            );
            graph.set_initializer(
                table,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    vec![packed_bytes.len()],
                    packed_bytes,
                ))),
            );
            let ids = graph.create_named_value(
                "ids",
                DataType::Int64,
                vec![1.into(), Dim::Symbolic(seq)],
            );
            let mut inputs = graph.inputs().to_vec();
            let k = std::mem::replace(&mut inputs[usize::from(!flash_context)], ids);
            graph.set_inputs(inputs);
            let fun = PackedGetRows {
                format,
                shape: vec![rows, depth as i64],
                batch_dims: 0,
                output_dtype: DataType::Float32,
            }
            .function()
            .ok_or("invalid packed GetRows fixture geometry")?;
            let gathered = if normalize {
                graph.create_named_value(
                    "gathered",
                    DataType::Float32,
                    vec![1.into(), Dim::Symbolic(seq), depth.into()],
                )
            } else {
                k
            };
            gathered_rows = Some(gathered);
            let mut call = Node::new(
                NodeId(0),
                &fun.name,
                vec![Some(table), Some(ids)],
                vec![gathered],
            );
            call.set_domain(&fun.domain);
            call.overload = fun.overload.clone();
            call.version = Some(gguf_functions::VERSION);
            graph.insert_node(call);
            graph.set_opset_import(gguf_functions::DOMAIN, 1);
            graph.model_functions.insert(
                nxrt_ir::ModelFunctionKey::from_function(&fun),
                nxrt_loader::build_model_function(&fun, Some(12), Arc::from([]))?,
            );
            if normalize {
                let scale =
                    graph.create_named_value("norm_scale", DataType::Float32, vec![depth.into()]);
                graph.set_initializer(
                    scale,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Float32,
                        vec![depth],
                        (0..depth)
                            .flat_map(|col| rms_scale(col).to_le_bytes())
                            .collect(),
                    ))),
                );
                let normalized = if project {
                    graph.create_named_value(
                        "normalized_rows",
                        DataType::Float32,
                        graph.value(gathered).shape().to_vec(),
                    )
                } else {
                    k
                };
                let mut rms = Node::new(
                    NodeId(0),
                    "RMSNormalization",
                    vec![Some(gathered), Some(scale)],
                    vec![normalized],
                );
                rms.attributes
                    .insert("epsilon".into(), Attribute::Float(1e-5));
                graph.insert_node(rms);
                if project {
                    let mut bytes = Vec::new();
                    for col in 0..projected_width {
                        let [a, b] = projection_terms(col);
                        for block in 0..depth / 32 {
                            let code = |lane| {
                                let position = block * 32 + lane;
                                if position == a.0 {
                                    a.1
                                } else if position == b.0 {
                                    b.1
                                } else {
                                    0
                                }
                            };
                            if q8 {
                                // Preserve the scalar coefficients with distinct
                                // per-block scales and signed codes beyond Q5_0.
                                let (scale, factor) = if block + 1 == depth / 32 {
                                    (0x2000_u16, 64)
                                } else {
                                    (0x2800_u16, 16)
                                };
                                bytes.extend(scale.to_le_bytes());
                                bytes.extend((0..32).map(|lane| (code(lane) * factor) as u8));
                            } else {
                                append_fixture_q5(&mut bytes, 0x3800, code);
                            }
                        }
                    }
                    let weight = graph.create_named_value(
                        "projection_weight",
                        DataType::Uint8,
                        vec![bytes.len().into()],
                    );
                    graph.set_initializer(
                        weight,
                        WeightRef::Inline(Arc::new(TensorData::from_raw(
                            DataType::Uint8,
                            vec![bytes.len()],
                            bytes,
                        ))),
                    );
                    let projection_format = if q8 {
                        nxrt_ir::dequantize_packed::Format::Q8_0
                    } else {
                        format
                    };
                    let fun = gguf_functions::packed_mul_mat(
                        projection_format,
                        projected_width as i64,
                        depth as i64,
                    )
                    .ok_or("invalid packed projection fixture geometry")?;
                    let projected = if add_bias {
                        graph.create_named_value(
                            "projected_rows",
                            DataType::Float32,
                            graph.value(k).shape().to_vec(),
                        )
                    } else {
                        k
                    };
                    let mut node = Node::new(
                        NodeId(0),
                        &fun.name,
                        vec![Some(normalized), Some(weight)],
                        vec![projected],
                    );
                    node.set_domain(&fun.domain);
                    node.overload = fun.overload.clone();
                    node.version = Some(gguf_functions::VERSION);
                    graph.insert_node(node);
                    graph.model_functions.insert(
                        nxrt_ir::ModelFunctionKey::from_function(&fun),
                        nxrt_loader::build_model_function(&fun, Some(12), Arc::from([]))?,
                    );
                    if add_bias {
                        let bias = graph.create_named_value(
                            "projection_bias",
                            DataType::Float32,
                            vec![projected_width.into()],
                        );
                        graph.set_initializer(
                            bias,
                            WeightRef::Inline(Arc::new(TensorData::from_raw(
                                DataType::Float32,
                                vec![projected_width],
                                (0..projected_width)
                                    .flat_map(|col| bias_at(col).to_le_bytes())
                                    .collect(),
                            ))),
                        );
                        let biased = if rotate {
                            graph.create_value(DataType::Float32, graph.value(k).shape().to_vec())
                        } else {
                            k
                        };
                        graph.insert_node(Node::new(
                            NodeId(0),
                            "Add",
                            vec![Some(projected), Some(bias)],
                            vec![biased],
                        ));
                        if rotate {
                            rotary = Some(add_rotary_key_phase(
                                &mut graph,
                                biased,
                                k,
                                seq,
                                if flash_context { 2 } else { 1 },
                            ));
                        }
                    }
                }
            }
        }
        let internal_context = flash_context
            .then(|| project_flash_context(&mut graph, seq))
            .transpose()?;
        let residual_region = if residual_path {
            Some(consume_fixture_residual(
                &mut graph,
                gathered_rows.ok_or("missing residual fixture rows")?,
                swiglu_path,
                k_down,
                key_source,
            )?)
        } else {
            None
        };
        if packed {
            graph.refresh_model_function_specializations();
        }
        let build = |g| {
            InferenceSession::builder()
                .model_graph(g, Default::default())
                .option("optimization", "none")
                .option("opset_conversion", "none")
        };
        if let Some(context) = internal_context.filter(|_| !residual_path) {
            let mut observed = graph.clone();
            observed.add_output(context);
            assert!(
                build(observed)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "Flash context shared with the Host boundary must not be reclassified as internal scratch"
            );
            let mut wrong_extent = graph.clone();
            let projected = wrong_extent.outputs()[0];
            wrong_extent.value_mut(context).set_dim(1, past.into());
            wrong_extent.value_mut(projected).set_dim(1, past.into());
            assert!(
                build(wrong_extent)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "Flash context must use the exact projected query geometry"
            );
            let mut foreign = graph.clone();
            let flash = foreign.value(context).producer().unwrap();
            let query = foreign.node(flash).inputs()[0].unwrap();
            let terminal = foreign.value(foreign.outputs()[0]).producer().unwrap();
            assert_eq!(foreign.value(query).shape(), foreign.value(context).shape());
            foreign.replace_input(terminal, 0, Some(query));
            foreign.add_output(context);
            assert!(
                build(foreign)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "a same-width rotary scratch query cannot substitute for certified Flash context"
            );
        }
        if let Some((add, scale, residual)) = residual_region {
            let mut replaceable = graph.clone();
            replaceable.add_input(scale);
            let mut alias = graph.clone();
            let lhs = alias.node(add).inputs()[0];
            alias.replace_input(add, 1, lhs);
            let mut escaping = graph.clone();
            escaping.add_output(residual);
            let mut short_scale = graph.clone();
            short_scale.value_mut(scale).set_dim(0, 1.into());
            short_scale.set_initializer(
                scale,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    0.5_f32.to_le_bytes().to_vec(),
                ))),
            );
            for (bad, description) in [
                (replaceable, "replaceable scale"),
                (alias, "duplicate operand scratch"),
                (escaping, "public residual"),
                (short_scale, "broadcast scale"),
            ] {
                assert!(
                    build(bad)
                        .execution_provider(provider.clone())
                        .build()
                        .is_err(),
                    "retained ResidualRms must reject {description} before submission"
                );
            }
            if swiglu_path {
                let swish = graph
                    .nodes()
                    .values()
                    .find(|node| node.op_type == "Swish")
                    .unwrap();
                let mut escaping = graph.clone();
                escaping.add_output(swish.outputs()[0].unwrap());
                let mut scaled = graph.clone();
                scaled
                    .node_mut(swish.id())
                    .attributes_mut()
                    .insert("alpha".into(), Attribute::Float(0.5));
                for bad in [escaping, scaled] {
                    assert!(
                        build(bad)
                            .execution_provider(provider.clone())
                            .build()
                            .is_err(),
                        "retained SwiGLU must reject an escaping Swish or nonunit alpha"
                    );
                }
            }
            if let Some(format) = k_down {
                let down = graph
                    .nodes()
                    .values()
                    .find(|node| {
                        node.inputs().get(1).copied().flatten().is_some_and(|id| {
                            graph.value(id).name.as_deref() == Some(format.weight_name())
                        })
                    })
                    .unwrap();
                let (activation, weight) = (down.inputs()[0].unwrap(), down.inputs()[1].unwrap());
                let Some(WeightRef::Inline(original)) = graph.initializer(weight) else {
                    return Err("K-quant fixture requires immutable inline packed weights".into());
                };
                let len = original.data.len() - 1;
                let mut short = graph.clone();
                short.value_mut(weight).set_dim(0, len.into());
                short.set_initializer(
                    weight,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Uint8,
                        vec![len],
                        original.data[..len].to_vec(),
                    ))),
                );
                let mut escaping = graph.clone();
                escaping.add_output(activation);
                for (bad, description) in [
                    (short, "truncated packed weights"),
                    (escaping, "public activation scratch"),
                ] {
                    assert!(
                        build(bad)
                            .execution_provider(provider.clone())
                            .build()
                            .is_err(),
                        "retained K-quant projection must reject {description} before submission"
                    );
                }
            }
            if dense_add {
                let dense_result = if observable_rms {
                    "dense_residual_sum"
                } else {
                    "second_v"
                };
                let add = graph
                    .nodes()
                    .values()
                    .find(|node| {
                        node.op_type == "Add"
                            && node
                                .output_values()
                                .any(|id| graph.value(id).name.as_deref() == Some(dense_result))
                    })
                    .unwrap();
                let (lhs, rhs) = (add.inputs()[0].unwrap(), add.inputs()[1].unwrap());
                let mut alias = graph.clone();
                alias.replace_input(add.id(), 0, Some(rhs));
                let mut foreign = graph.clone();
                let external =
                    foreign.create_value(DataType::Float32, graph.value(lhs).shape().to_vec());
                foreign.add_input(external);
                foreign.replace_input(add.id(), 0, Some(external));
                let mut escaping = graph.clone();
                escaping.add_output(add.outputs()[0].unwrap());
                for (bad, description) in [
                    (alias, "a duplicate producer"),
                    (foreign, "a foreign same-shape operand"),
                    (escaping, "a public result"),
                ] {
                    assert!(
                        build(bad)
                            .execution_provider(provider.clone())
                            .build()
                            .is_err(),
                        "retained dense Add must reject {description} before submission"
                    );
                }
            }
        }
        if let Some((frequency, cosine, sine, apply)) = rotary {
            let mut replaceable = graph.clone();
            replaceable.add_input(frequency);
            let mut escaping = graph.clone();
            escaping.add_output(cosine);
            let mut swapped = graph.clone();
            swapped.replace_input(apply, 1, Some(sine));
            swapped.replace_input(apply, 2, Some(cosine));
            for (bad, description) in [
                (replaceable, "a caller-overridable frequency"),
                (escaping, "an escaping cosine"),
                (swapped, "swapped cosine and sine"),
            ] {
                assert!(
                    build(bad)
                        .execution_provider(provider.clone())
                        .build()
                        .is_err(),
                    "retained rotary must reject {description} before submission"
                );
            }
        }
        if packed {
            let mut derived = graph.clone();
            let get_rows = derived
                .nodes()
                .values()
                .find(|node| node.op_type == nxrt_ir::gguf_functions::PACKED_GET_ROWS)
                .unwrap()
                .id();
            let ids = derived.inputs()[usize::from(!flash_context)];
            let produced =
                derived.create_value(DataType::Int64, derived.value(ids).shape().to_vec());
            derived.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(ids)],
                vec![produced],
            ));
            derived.replace_input(get_rows, 1, Some(produced));
            assert!(
                build(derived)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "strict retained GetRows must reject indices produced by a Device node"
            );
        }
        if normalize {
            let mut live_scale = graph.clone();
            let scale = live_scale
                .nodes()
                .values()
                .find(|node| node.op_type == "RMSNormalization")
                .unwrap()
                .inputs()[1]
                .unwrap();
            live_scale.remove_initializer(scale).unwrap();
            live_scale.add_input(scale);
            assert!(
                build(live_scale)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "retained RMSNorm must reject a replaceable scale"
            );
        }
        if project {
            let mut live_weight = graph.clone();
            let projection = graph
                .nodes()
                .values()
                .find(|node| node.op_type == nxrt_ir::gguf_functions::PACKED_MUL_MAT)
                .unwrap();
            let weight = projection.inputs()[1].unwrap();
            for exposed in [
                projection.inputs()[0].unwrap(),
                projection.outputs()[0].unwrap(),
            ] {
                let mut observable = graph.clone();
                observable.insert_output(observable.outputs().len(), exposed);
                assert!(
                    build(observable)
                        .execution_provider(provider.clone())
                        .build()
                        .is_err(),
                    "retained projection must reject boundary-visible activation or result scratch"
                );
            }
            live_weight.remove_initializer(weight).unwrap();
            live_weight.add_input(weight);
            assert!(
                build(live_weight)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "retained projection must reject replaceable packed weights"
            );
            if q8 {
                let mut short = graph.clone();
                let Some(WeightRef::Inline(original)) = graph.initializer(weight) else {
                    return Err("Q8_0 fixture requires immutable inline packed weights".into());
                };
                let len = original.data.len() - 1;
                short.value_mut(weight).set_dim(0, len.into());
                short.set_initializer(
                    weight,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Uint8,
                        vec![len],
                        original.data[..len].to_vec(),
                    ))),
                );
                assert!(
                    build(short)
                        .execution_provider(provider.clone())
                        .build()
                        .is_err(),
                    "retained Q8_0 projection must reject a short immutable weight span"
                );
            }
        }
        if add_bias {
            let add = graph
                .nodes()
                .values()
                .find(|node| node.op_type == "Add")
                .unwrap();
            let (add, bias) = (add.id(), add.inputs()[1].unwrap());
            let mut replaceable = graph.clone();
            replaceable.add_input(bias);
            assert!(
                build(replaceable)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "retained bias must reject even an initializer if it is caller-overridable"
            );
            let mut broadcast = graph.clone();
            let scalar_vector = broadcast.create_value(DataType::Float32, vec![1.into()]);
            broadcast.set_initializer(
                scalar_vector,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    0.25_f32.to_le_bytes().to_vec(),
                ))),
            );
            broadcast.replace_input(add, 1, Some(scalar_vector));
            broadcast.remove_initializer(bias).unwrap();
            assert!(
                build(broadcast)
                    .execution_provider(provider.clone())
                    .build()
                    .is_err(),
                "retained bias must reject a broadcastable vector with the wrong width"
            );
        }
        let mut all_live = graph.clone();
        all_live
            .remove_initializer(axes)
            .expect("immutable mask axes");
        all_live.insert_input(all_live.inputs().len(), axes);
        assert!(
            build(all_live)
                .execution_provider(provider.clone())
                .build()
                .is_err(),
            "the strict Device rewrite requires immutable axes for the zero-copy mask view"
        );
        let gpu = build(graph.clone())
            .execution_provider(provider.clone())
            .build()?;
        assert!(gpu.execution_provider_fallback_report().is_none());
        assert_eq!(
            gpu.graph().num_nodes(),
            1,
            "the entire source is one strict Device partition"
        );
        let branches = if shared { 2 } else { 1 };
        let output_count = 3 * branches - usize::from(residual_path) + usize::from(observable_rms);
        let carry_pairs = if residual_path {
            [(3, 0), (4, 1), (6, 3), (7, 4)]
        } else {
            [(3, 1), (4, 2), (8, 4), (9, 5)]
        };
        let invoke = provider.prepare_resident_invocation(
            &gpu,
            &vec![PluginOutputDisposition::Host; output_count],
        )?;
        let steps = if packed {
            5
        } else if retained {
            7
        } else {
            3
        };
        let mut replay = if retained {
            let ceilings =
                HashMap::from([(seq, s), (past, (steps - 1) * s), (present, steps * s + 1)]);
            if observable_rms {
                let hidden = *graph.outputs().last().unwrap();
                assert_eq!(
                    graph.value(hidden).name.as_deref(),
                    Some("last_hidden_state")
                );
                let rms = graph.node(graph.value(hidden).producer().unwrap());
                let [Some(dense), Some(scale)] = rms.inputs() else {
                    panic!("observable RMS must consume the dense Add and bound scale");
                };
                let add = graph.node(graph.value(*dense).producer().unwrap());
                let projected = add.inputs()[1].expect("dense Add's private Q4 projection");
                let mut replaceable = graph.clone();
                replaceable.add_input(*scale);
                let mut wrong_extent = graph.clone();
                wrong_extent.value_mut(hidden).set_dim(1, past.into());
                for bad in [replaceable, wrong_extent] {
                    assert!(
                        build(bad)
                            .execution_provider(provider.clone())
                            .build()
                            .is_err(),
                        "observable RMS must reject mutable scale or a different result extent"
                    );
                }

                let mut terminal = graph.clone();
                let readers: Vec<_> = graph
                    .nodes()
                    .values()
                    .flat_map(|node| {
                        node.inputs()
                            .iter()
                            .enumerate()
                            .filter_map(move |(slot, input)| {
                                (*input == Some(hidden)).then_some((node.id(), slot))
                            })
                    })
                    .collect();
                let [(consumer, slot)] = readers.as_slice() else {
                    panic!(
                        "the actual masked Flash V path must read the hidden result exactly once"
                    );
                };
                terminal.replace_input(*consumer, *slot, Some(projected));
                let terminal = build(terminal)
                    .execution_provider(provider.clone())
                    .build()?;
                let terminal = provider.prepare_resident_invocation(
                    &terminal,
                    &vec![PluginOutputDisposition::Host; output_count],
                )?;
                let error = terminal
                    .prepare_replay(&ceilings, &carry_pairs)
                    .err()
                    .unwrap()
                    .to_string();
                assert!(
                    error.contains("exact compiled past/present ports"),
                    "{error}"
                );

                let hidden_slot = output_count - 1;
                let mut outputs = vec![PluginOutputDisposition::Host; output_count];
                outputs[hidden_slot] = PluginOutputDisposition::Resident;
                let resident = provider.prepare_resident_invocation(&gpu, &outputs)?;
                let error = resident
                    .prepare_replay(&ceilings, &carry_pairs)
                    .err()
                    .unwrap()
                    .to_string();
                assert!(
                    error.contains("Host disposition for every unpaired output"),
                    "{error}"
                );
                let mut wrong = carry_pairs;
                wrong[3].1 = hidden_slot;
                let error = invoke
                    .prepare_replay(&ceilings, &wrong)
                    .err()
                    .unwrap()
                    .to_string();
                assert!(
                    error.contains("exact compiled past/present ports"),
                    "{error}"
                );
            }
            if flash_context && !residual_path {
                let mut outputs = vec![PluginOutputDisposition::Host; output_count];
                outputs[0] = PluginOutputDisposition::Resident;
                let resident = provider.prepare_resident_invocation(&gpu, &outputs)?;
                let error = resident
                    .prepare_replay(&ceilings, &[(3, 1), (4, 2), (8, 4), (9, 5)])
                    .err()
                    .unwrap()
                    .to_string();
                assert!(
                    error.contains("Host disposition for every unpaired output"),
                    "{error}"
                );
                let error = invoke
                    .prepare_replay(&ceilings, &[(3, 0), (4, 2), (8, 4), (9, 5)])
                    .err()
                    .unwrap()
                    .to_string();
                assert!(
                    error.contains("exact compiled past/present ports"),
                    "{error}"
                );
            }
            let [k, v, second_k, second_v] = carry_pairs;
            let swapped_kv = [(k.0, v.1), (v.0, k.1), second_k, second_v];
            let swapped_branches = [
                (k.0, second_k.1),
                (v.0, second_v.1),
                (second_k.0, k.1),
                (second_v.0, v.1),
            ];
            for wrong in [&swapped_kv[..], &swapped_branches, &carry_pairs[..3]] {
                let error = invoke
                    .prepare_replay(&ceilings, wrong)
                    .err()
                    .unwrap()
                    .to_string();
                assert!(
                    error.contains("exact compiled past/present ports"),
                    "{error}"
                );
            }
            Some(invoke.prepare_replay(&ceilings, &carry_pairs)?)
        } else {
            None
        };
        let mut cpu = build(graph).device(DevicePreference::Cpu).build()?;
        let empty = Tensor::zeros(DataType::Float16, vec![1, 1, 0, 64])?;
        let mut state = vec![[empty.clone(), empty]; branches];
        let mut p = 0;
        for step in 0..steps {
            let s = if observable_rms && step == 2 { 1 } else { s };
            let input = |salt| {
                let mut values = data([1, s, 64], salt).to_vec_f32();
                for value in &mut values {
                    *value /= 1.31;
                }
                Tensor::from_f32(&[1, s, 64], &values)
            };
            let sequence_ids: [i64; 5] = if project {
                [-7, 6, -2, 2, 1]
            } else {
                [-7, 6, -1, 2, 0]
            };
            let ids = (0..s)
                .map(|row| sequence_ids[(p + row) % sequence_ids.len()])
                .collect::<Vec<_>>();
            if project && s > 1 {
                assert_ne!(ids[0].rem_euclid(7), ids[1].rem_euclid(7));
            }
            let q = if flash_context {
                Tensor::from_i64(&[1, s], &ids)?
            } else {
                data([1, s, 128], 7)
            };
            let k = if packed && !flash_context {
                Tensor::from_i64(&[1, s], &ids)?
            } else {
                input(2 + p)?
            };
            let v = if residual_path {
                data([1, s, 64], 9 + p)
            } else {
                input(9 + p)?
            };
            let q_second = data([1, s, 128], 11);
            let k_second = input(12 + p)?;
            let v_second = input(16 + p)?;
            let all_false = step == if observable_rms { 1 } else { 2 };
            let context_mixed = flash_context && !residual_path && step == 3;
            let past_probe = swiglu_path && step == 4;
            let bits: Vec<i64> = (0..p + s)
                .map(|i| {
                    let enabled = if past_probe {
                        i == p - 1
                    } else if flash_context {
                        i == p + s - 1 || context_mixed && i == p
                    } else {
                        i % 3 != 1
                    };
                    if all_false || !enabled { 0 } else { -3 }
                })
                .collect();
            let mask = Tensor::from_i64(&[1, p + s], &bits)?;
            let positions = (0..s)
                .map(|row| (p + row + 1) as i64 * if row % 2 == 0 { 1 } else { -1 })
                .collect::<Vec<_>>();
            let position_tensor = rotate
                .then(|| Tensor::from_i64(&[1, s], &positions))
                .transpose()?;
            let mut binding = vec![
                (if flash_context { "ids" } else { "q" }, &q),
                (if packed && !flash_context { "ids" } else { "k" }, &k),
                ("v", &v),
                ("half_past_k", &state[0][0]),
                ("half_past_v", &state[0][1]),
            ];
            if shared {
                binding.push(("second_q", &q_second));
                if !residual_path {
                    binding.extend([("second_k", &k_second), ("second_v", &v_second)]);
                }
                binding.extend([
                    ("second_half_past_k", &state[1][0]),
                    ("second_half_past_v", &state[1][1]),
                ]);
            }
            binding.push(("mask", &mask));
            if let Some(positions) = &position_tensor {
                binding.push(("rotary_positions", positions));
            }
            let host_inputs = || {
                binding
                    .iter()
                    .enumerate()
                    .map(|(index, (_, x))| {
                        carry_pairs
                            .iter()
                            .all(|&(past, _)| past != index)
                            .then(|| x.as_bytes())
                    })
                    .collect::<Vec<_>>()
            };
            let extents = HashMap::from([(seq, s), (past, p), (present, p + s)]);
            if rotate && p == 0 {
                let mut bad = host_inputs();
                *bad.last_mut().unwrap() = Some(&[]);
                let error = replay
                    .as_mut()
                    .unwrap()
                    .run(&bad, &extents)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains("needs 16 bytes"), "{error}");
            }
            if packed && p == 2 {
                let original = host_inputs();
                for bad_index in [-8i64, 7, i64::MIN] {
                    let mut invalid = ids.clone();
                    invalid[0] = bad_index;
                    let bytes = invalid
                        .into_iter()
                        .flat_map(i64::to_ne_bytes)
                        .collect::<Vec<_>>();
                    let mut bad = original.clone();
                    bad[usize::from(!flash_context)] = Some(&bytes);
                    let err = replay
                        .as_mut()
                        .unwrap()
                        .run(&bad, &extents)
                        .unwrap_err()
                        .to_string();
                    assert!(err.contains("outside [-7, 7)"), "{err}");
                }
            }
            if let Some(replay) = &mut replay
                && !packed
                && p == 3 * s
            {
                let mut mismatched = extents.clone();
                mismatched.insert(present, p + s + 1);
                let wrong_length = Tensor::from_i64(&[1, p + s + 1], &vec![1; p + s + 1])?;
                let mut bad = host_inputs();
                *bad.last_mut().unwrap() = Some(wrong_length.as_bytes());
                let error = replay.run(&bad, &mismatched).err().unwrap().to_string();
                assert!(error.contains("current logical KV length"), "{error}");
            } else if aggregate && !retained && p == 0 {
                let mut mismatched = extents.clone();
                mismatched.insert(present, p + s + 1);
                let wrong_length = Tensor::from_i64(&[1, p + s + 1], &vec![1; p + s + 1])?;
                let mut malformed = binding
                    .iter()
                    .map(|(_, x)| PluginDeviceInput::Host(x.as_bytes()))
                    .collect::<Vec<_>>();
                *malformed.last_mut().unwrap() = PluginDeviceInput::Host(wrong_length.as_bytes());
                let error = invoke
                    .run(malformed, Some(&mismatched))
                    .err()
                    .unwrap()
                    .to_string();
                assert!(error.contains("current logical KV length"), "{error}");
            }
            let expected = cpu.run(&binding)?;
            let previous_context = past_probe.then(|| data([1, s, 64], 9 + p - s));
            let actual = if let Some(replay) = &mut replay {
                let seeds = host_inputs();
                replay
                    .run(&seeds, &extents)?
                    .into_iter()
                    .map(|value| PluginDeviceOutput::Host(value.expect("Host dispositions")))
                    .collect()
            } else {
                invoke.run(
                    binding
                        .iter()
                        .map(|(_, x)| PluginDeviceInput::Host(x.as_bytes()))
                        .collect(),
                    Some(&extents),
                )?
            };
            assert_eq!(actual.len(), output_count);
            assert_eq!(expected.len(), output_count);
            let hidden = if observable_rms {
                let index = output_count - 1;
                let PluginDeviceOutput::Host(hidden) = &actual[index] else {
                    panic!("expected fenced Host hidden result");
                };
                assert_eq!(hidden.len(), s * 64 * 4);
                assert_eq!(hidden.len(), expected[index].as_bytes().len());
                for (lane, (a, b)) in as_f32(hidden).zip(expected[index].to_vec_f32()).enumerate() {
                    assert!(
                        (a - b).abs() <= 2e-6,
                        "public RMS lane {lane} diverges at S={s}, P={p}: {a} versus {b}"
                    );
                }
                Some(hidden.as_slice())
            } else {
                None
            };
            for (branch, state) in state.iter_mut().enumerate() {
                let offset = branch * 3 - usize::from(residual_path && branch > 0);
                let has_y = !residual_path || branch > 0;
                let y = if has_y {
                    let PluginDeviceOutput::Host(y) = &actual[offset] else {
                        panic!("expected a Host activation");
                    };
                    assert_eq!(y.len(), expected[offset].as_bytes().len());
                    for (a, b) in as_f32(y).zip(expected[offset].to_vec_f32()) {
                        assert!(
                            (a - b).abs() <= 2e-6,
                            "masked Flash branch {branch} diverges at S={s}, P={p}: {a} versus {b}"
                        );
                        if all_false {
                            assert_eq!(a.to_bits(), 0);
                        }
                    }
                    if past_probe && branch == 1 {
                        // The only visible token is the last committed V row.
                        // Compare the attention read separately from KV copying.
                        let past = state[1].as_bytes();
                        let row = &past[past.len() - 128..];
                        for (i, observed) in as_f32(y).enumerate() {
                            let at = (i % 64) * 2;
                            let want = half::f16::from_bits(u16::from_ne_bytes(
                                row[at..at + 2].try_into().unwrap(),
                            ))
                            .to_f32();
                            assert_eq!(
                                observed.to_bits(),
                                want.to_bits(),
                                "committed V attention lane {i}"
                            );
                        }
                    }
                    Some(y)
                } else {
                    None
                };
                let cache = offset + usize::from(has_y);
                let [
                    PluginDeviceOutput::Host(key),
                    PluginDeviceOutput::Host(value),
                ] = &actual[cache..cache + 2]
                else {
                    panic!("expected present K and V readbacks");
                };
                assert_eq!(key, expected[cache].as_bytes());
                assert_eq!(value, expected[cache + 1].as_bytes());
                if residual_path && branch == 1 {
                    check_residual_fixture_kv(
                        &ids,
                        previous_context.as_ref().unwrap_or(&v),
                        (key, value, hidden),
                        all_false,
                        key_source,
                        past_probe,
                    );
                } else if flash_context && branch == 0 && !residual_path {
                    let y = y.expect("terminal projection has a Host result");
                    let values = v.to_vec_f32();
                    let read =
                        |row, lane| half::f16::from_f32(values[row * 64 + lane % 64]).to_f32();
                    if context_mixed {
                        assert!(
                            expected[0].to_vec_f32()[64..].iter().enumerate().any(
                                |(col, reference)| {
                                    let [a, b] = context_lanes(col);
                                    let uniform = 0.5 * (read(0, a) + read(1, a))
                                        + 0.25 * (read(0, b) + read(1, b));
                                    (reference - uniform).abs() > 1e-3
                                }
                            ),
                            "the two-visible-token control must distinguish live query scores from uniform attention"
                        );
                    } else {
                        assert_eq!(y, expected[0].as_bytes());
                        for (i, observed) in as_f32(y).enumerate() {
                            let [a, b] = context_lanes(i % 64);
                            // Only the last query can attend the single enabled
                            // current token, so Flash returns its exact widened V.
                            let scalar = if i / 64 == s - 1 && !all_false {
                                read(s - 1, a) + 0.5 * read(s - 1, b)
                            } else {
                                0.0
                            };
                            assert_eq!(
                                observed.to_bits(),
                                scalar.to_bits(),
                                "projected context lane {i}, P={p}"
                            );
                        }
                    }
                } else if packed && branch == 0 && !residual_path {
                    for ((selected_id, position), appended) in ids
                        .iter()
                        .copied()
                        .zip(positions.iter().copied())
                        .zip(key[key.len() - s * 128..].chunks_exact(128))
                    {
                        let row = if selected_id < 0 {
                            selected_id + 7
                        } else {
                            selected_id
                        };
                        let selected = (0..depth)
                            .map(|col| ((row * 7 + col as i64) % 19 - 9) as f32 * 0.25)
                            .collect::<Vec<_>>();
                        let divisor = (selected.iter().map(|x| x * x).sum::<f32>() / depth as f32
                            + 1e-5)
                            .sqrt();
                        let intermediate = |col| {
                            if normalize {
                                selected[col] / divisor * rms_scale(col)
                            } else {
                                selected[col]
                            }
                        };
                        let activation = |col| {
                            let value = if project {
                                let [a, b] = projection_terms(col);
                                intermediate(a.0) * (a.1 as f32 * 0.5)
                                    + intermediate(b.0) * (b.1 as f32 * 0.5)
                            } else {
                                intermediate(col)
                            };
                            if add_bias {
                                value + bias_at(col)
                            } else {
                                value
                            }
                        };
                        for (col, word) in appended.chunks_exact(2).enumerate() {
                            let scalar = if rotate {
                                let pair = col % 32;
                                let angle = position as f32 * rotary_frequency(pair);
                                let (sin, cos) = angle.sin_cos();
                                let a = activation(pair) * cos;
                                let b = activation(pair + 32) * cos;
                                if col < 32 {
                                    a - activation(pair + 32) * sin
                                } else {
                                    b + activation(pair) * sin
                                }
                            } else {
                                activation(col)
                            };
                            assert_eq!(word, half::f16::from_f32(scalar).to_bits().to_ne_bytes());
                        }
                    }
                }
                *state = [
                    Tensor::from_raw(DataType::Float16, vec![1, 1, p + s, 64], key)?,
                    Tensor::from_raw(DataType::Float16, vec![1, 1, p + s, 64], value)?,
                ];
            }
            p += s;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_fp16_cache_attention_matches_explicit_casts()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = Arc::new(PluginExecutionProvider::new(
        symbolic_rocm_spec()?,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    for (key, value) in [(64, 64), (63, 64), (64, 65)] {
        let (g, [sequence, past, present], escape) = half_cache_graph(key, value);
        let mut original = g.clone();
        original.insert_output(3, escape);
        let build = |g| -> Result<_, Box<dyn std::error::Error>> {
            Ok(InferenceSession::builder()
                .model_graph(g, Default::default())
                .execution_provider(provider.clone())
                .option("optimization", "none")
                .option("opset_conversion", "none")
                .build()?)
        };
        let fused = build(g)?;
        let explicit = build(original)?;
        for session in [&fused, &explicit] {
            assert!(session.execution_provider_fallback_report().is_none());
            assert_eq!(session.graph().num_nodes(), 1);
            assert_eq!(session.outputs()[1].name, "half_present_k");
            assert_eq!(session.outputs()[2].name, "half_present_v");
        }
        fn artifact(session: &InferenceSession) -> &PluginPartitionArtifact {
            session
                .graph()
                .nodes()
                .values()
                .next()
                .unwrap()
                .runtime_artifact::<PluginPartitionArtifact>()
                .unwrap()
        }
        fn slots(graph: &Graph, ports: &[ValueId], names: &[&str]) -> Vec<usize> {
            let slots = ports
                .iter()
                .map(|&id| {
                    let name = graph.value(id).name.as_deref().expect("named boundary");
                    names
                        .iter()
                        .position(|&n| n == name)
                        .unwrap_or_else(|| panic!("unexpected Attention port {name}"))
                })
                .collect::<Vec<_>>();
            let mut sorted = slots.clone();
            sorted.sort_unstable();
            assert!(sorted.into_iter().eq(0..names.len()));
            slots
        }
        let fused = artifact(&fused);
        let explicit = artifact(&explicit);
        let fused_graph = fused.shape_graph();
        let explicit_graph = explicit.shape_graph();
        let input_names = ["q", "k", "v", "half_past_k", "half_past_v"];
        let fused_slots = slots(fused_graph, fused_graph.inputs(), &input_names);
        let explicit_slots = slots(explicit_graph, explicit_graph.inputs(), &input_names);
        let fused_outputs = slots(
            fused_graph,
            fused_graph.outputs(),
            &["y", "half_present_k", "half_present_v"],
        );
        let explicit_outputs = slots(
            explicit_graph,
            explicit_graph.outputs(),
            &["y", "half_present_k", "half_present_v", "half_current_k"],
        );
        fn declared_order(
            outputs: Vec<PluginDeviceOutput>,
            slots: &[usize],
        ) -> Vec<PluginDeviceOutput> {
            assert_eq!(outputs.len(), slots.len());
            let mut named = slots.iter().copied().zip(outputs).collect::<Vec<_>>();
            named.sort_unstable_by_key(|&(slot, _)| slot);
            named.into_iter().map(|(_, output)| output).collect()
        }
        let read = fused
            .kernel()
            .prepare_device_invocation(&[PluginOutputDisposition::Host; 3])?;
        let dispositions = fused_outputs
            .iter()
            .map(|&slot| {
                if slot == 0 {
                    PluginOutputDisposition::Host
                } else {
                    PluginOutputDisposition::Resident
                }
            })
            .collect::<Vec<_>>();
        let chain = fused.kernel().prepare_device_invocation(&dispositions)?;
        let control = explicit
            .kernel()
            .prepare_device_invocation(&[PluginOutputDisposition::Host; 4])?;
        let mut resident = None;
        let mut history = [Vec::new(), Vec::new()];
        for (p, s, edge) in [(0, 3, false), (3, 1, false), (0, 1, true), (1, 1, true)] {
            let q = data([1, s, 2 * key], 11 + p);
            let mut k = (0..s * key)
                .map(|i| (((i * 13 + p * 19) % 79) as f32 - 40.) / 113.)
                .collect::<Vec<_>>();
            let mut v = (0..s * value)
                .map(|i| (((i * 17 + p * 23) % 71) as f32 - 36.) / 127.)
                .collect::<Vec<_>>();
            k[0] = 1.0_f32 + 2.0_f32.powi(-11);
            k[1] = k[0].next_up();
            v[0] = -2.0_f32.powi(-24);
            v[1] = -0.0;
            if edge {
                k[s * key - 1] = f32::INFINITY;
                v[s * value - 1] = f32::NAN;
            }
            let k = Tensor::from_f32(&[1, s, key], &k)?;
            let v = Tensor::from_f32(&[1, s, value], &v)?;
            let extents = HashMap::from([(sequence, s), (past, p), (present, p + s)]);
            let args = |slots: &[usize], use_resident| {
                slots
                    .iter()
                    .map(|&slot| match slot {
                        0 => PluginDeviceInput::Host(q.as_bytes()),
                        1 => PluginDeviceInput::Host(k.as_bytes()),
                        2 => PluginDeviceInput::Host(v.as_bytes()),
                        n => {
                            if let Some((pk, pv)) =
                                resident.as_ref().filter(|_| p != 0 && use_resident)
                            {
                                PluginDeviceInput::Resident(if n == 3 { pk } else { pv })
                            } else {
                                PluginDeviceInput::Host(if p == 0 {
                                    &[]
                                } else {
                                    history[n - 3].as_slice()
                                })
                            }
                        }
                    })
                    .collect()
            };
            let actual = declared_order(
                read.run(args(&fused_slots, true), Some(&extents))?,
                &fused_outputs,
            );
            let expected = declared_order(
                control.run(args(&explicit_slots, false), Some(&extents))?,
                &explicit_outputs,
            );
            let [
                PluginDeviceOutput::Host(y),
                PluginDeviceOutput::Host(k),
                PluginDeviceOutput::Host(v),
            ] = actual.as_slice()
            else {
                panic!("expected all three fused outputs in order");
            };
            let [
                PluginDeviceOutput::Host(ey),
                PluginDeviceOutput::Host(ek),
                PluginDeviceOutput::Host(ev),
                PluginDeviceOutput::Host(_),
            ] = expected.as_slice()
            else {
                panic!("expected explicit region outputs and escaping Cast");
            };
            assert_eq!(y.len(), ey.len());
            assert!(
                as_f32(y)
                    .zip(as_f32(ey))
                    .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
            );
            assert_eq!(k, ek);
            assert_eq!(v, ev);
            assert_eq!(k.len(), (p + s) * key * 2);
            assert_eq!(v.len(), (p + s) * value * 2);
            let result: [_; 3] = declared_order(
                chain.run(args(&fused_slots, true), Some(&extents))?,
                &fused_outputs,
            )
            .try_into()
            .ok()
            .expect("three outputs");
            let [
                PluginDeviceOutput::Host(yy),
                PluginDeviceOutput::Resident(pk),
                PluginDeviceOutput::Resident(pv),
            ] = result
            else {
                panic!("expected distinct resident present outputs");
            };
            assert_eq!(yy.as_slice(), y.as_slice());
            resident = Some((pk, pv));
            history = [ek.clone(), ev.clone()];
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_reuses_present_kv_across_prefill_and_decode()
-> Result<(), Box<dyn std::error::Error>> {
    let spec = symbolic_rocm_spec()?;
    for (batch, qh, kh, kd, vd) in [(2, 6, 3, 64, 64), (1, 4, 2, 137, 131)] {
        let (graph, [sequence, past, present]) = graph(batch, qh, kh, kd, vd, 0.17);
        let builder = || {
            InferenceSession::builder()
                .model_graph(graph.clone(), Default::default())
                .option("optimization", "none")
                .option("opset_conversion", "none")
        };
        let mut cpu = builder().device(DevicePreference::Cpu).build()?;
        let cpu_provider = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?);
        let provider = Arc::new(PluginExecutionProvider::new(spec.clone(), cpu_provider)?);
        let session = builder().execution_provider(provider.clone()).build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        let node = session.graph().nodes().values().next().unwrap();
        assert_eq!(node.op_type, PLUGIN_FUSED_OP);
        let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
        assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
        let source = artifact.shape_graph().nodes().values().next().unwrap();
        assert!(source.inputs()[3].is_none());
        let execution = provider.prepare_resident_invocation(
            &session,
            &[
                PluginOutputDisposition::Host,
                PluginOutputDisposition::Resident,
                PluginOutputDisposition::Resident,
            ],
        )?;
        let readback =
            provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 3])?;
        let mut pk = Tensor::zeros(DataType::Float32, vec![batch, kh, 0, kd])?;
        let mut pv = Tensor::zeros(DataType::Float32, vec![batch, kh, 0, vd])?;
        let mut resident = None;
        let mut p = 0;
        for s in [3, 1, 2] {
            let q = data([batch, s, qh * kd], 11 + p);
            let k = data([batch, s, kh * kd], 23 + p);
            let v = data([batch, s, kh * vd], 37 + p);
            let expected = cpu.run(&[
                ("q", &q),
                ("k", &k),
                ("v", &v),
                ("past_k", &pk),
                ("past_v", &pv),
            ])?;
            let extents = HashMap::from([(sequence, s), (past, p), (present, p + s)]);
            let inputs = || {
                let mut inputs = vec![
                    PluginDeviceInput::Host(q.as_bytes()),
                    PluginDeviceInput::Host(k.as_bytes()),
                    PluginDeviceInput::Host(v.as_bytes()),
                ];
                if let Some((pk, pv)) = &resident {
                    inputs.extend([
                        PluginDeviceInput::Resident(pk),
                        PluginDeviceInput::Resident(pv),
                    ]);
                } else {
                    inputs.extend([PluginDeviceInput::Host(&[]), PluginDeviceInput::Host(&[])]);
                }
                inputs
            };
            let bytes = readback.run(inputs(), Some(&extents))?;
            let [
                PluginDeviceOutput::Host(y),
                PluginDeviceOutput::Host(next_k),
                PluginDeviceOutput::Host(next_v),
            ] = bytes.as_slice()
            else {
                panic!("expected three explicit readbacks");
            };
            let want = expected[0].to_vec_f32();
            assert_eq!(y.len(), want.len() * 4);
            assert!(
                as_f32(y)
                    .zip(want)
                    .all(|(got, want)| (got - want).abs() <= 2e-5),
                "B={batch} S={s} P={p} QH={qh} K={kd} V={vd}"
            );
            assert_eq!(next_k.as_slice(), expected[1].as_bytes());
            assert_eq!(next_v.as_slice(), expected[2].as_bytes());
            let [actual, k_resident, v_resident]: [_; 3] = execution
                .run(inputs(), Some(&extents))?
                .try_into()
                .ok()
                .expect("three outputs");
            assert!(matches!(actual, PluginDeviceOutput::Host(actual) if actual == *y));
            let (
                PluginDeviceOutput::Resident(k_resident),
                PluginDeviceOutput::Resident(v_resident),
            ) = (k_resident, v_resident)
            else {
                panic!("KV must remain resident");
            };
            resident = Some((k_resident, v_resident));
            pk = expected[1].clone();
            pv = expected[2].clone();
            p += s;
        }
        let (rk, rv) = resident.as_ref().unwrap();
        let q = data([batch, 1, qh * kd], 41);
        let k = data([batch, 1, kh * kd], 43);
        let v = data([batch, 1, kh * vd], 47);
        let wrong = HashMap::from([(sequence, 1), (past, p), (present, p + 2)]);
        let inputs = || {
            vec![
                PluginDeviceInput::Host(q.as_bytes()),
                PluginDeviceInput::Host(k.as_bytes()),
                PluginDeviceInput::Host(v.as_bytes()),
                PluginDeviceInput::Resident(rk),
                PluginDeviceInput::Resident(rv),
            ]
        };
        let Err(error) = execution.run(inputs(), Some(&wrong)) else {
            panic!("mismatched logical present extent must not publish outputs");
        };
        let detail = error.to_string();
        assert!(detail.contains("requested shape differs"), "{error:#}");
        assert!(
            detail.contains(&format!("requested {:?}", [batch, kh, p + 1, kd]))
                && detail.contains(&format!("bound {:?}", [batch, kh, p + 2, kd])),
            "{error:#}"
        );
        assert!(!detail.contains("quarantined"), "{error:#}");
        let right = HashMap::from([(sequence, 1), (past, p), (present, p + 1)]);
        let actual = execution.run(inputs(), Some(&right))?;
        let expected = cpu.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("past_k", &pk),
            ("past_v", &pv),
        ])?;
        let [
            PluginDeviceOutput::Host(y),
            PluginDeviceOutput::Resident(_),
            PluginDeviceOutput::Resident(_),
        ] = actual.as_slice()
        else {
            panic!("retry must publish Y and resident K/V");
        };
        assert_eq!(y.len(), expected[0].as_bytes().len());
        assert!(
            as_f32(y)
                .zip(expected[0].to_vec_f32())
                .all(|(got, want)| (got - want).abs() <= 2e-5)
        );
        assert!(session.execution_provider_fallback_report().is_none());
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_keeps_large_finite_values_finite()
-> Result<(), Box<dyn std::error::Error>> {
    let (graph, [sequence, past, present]) = graph(1, 2, 1, 1, 1, 0.17);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    let provider = Arc::new(PluginExecutionProvider::new(
        symbolic_rocm_spec()?,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = builder().execution_provider(provider.clone()).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let invoke =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 3])?;
    let large = f32::from_bits(0x7f00_0000); // 2^127; its FP32 sum with itself overflows.
    let q = Tensor::from_f32(&[1, 2, 2], &[0.; 4])?;
    let k = Tensor::from_f32(&[1, 2, 1], &[0.; 2])?;
    let v = Tensor::from_f32(&[1, 2, 1], &[large; 2])?;
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 1])?;
    let expected = cpu.run(&[
        ("q", &q),
        ("k", &k),
        ("v", &v),
        ("past_k", &empty),
        ("past_v", &empty),
    ])?;
    assert_eq!(expected[0].to_vec_f32(), [large; 4]);
    let actual = invoke.run(
        [&q, &k, &v, &empty, &empty]
            .map(|t| PluginDeviceInput::Host(t.as_bytes()))
            .into(),
        Some(&HashMap::from([(sequence, 2), (past, 0), (present, 2)])),
    )?;
    assert_eq!(actual.len(), 3);
    for (got, want) in actual.iter().zip(expected) {
        assert!(matches!(got, PluginDeviceOutput::Host(bytes) if bytes == want.as_bytes()));
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_matches_native_cpu_for_nonfinite_scores()
-> Result<(), Box<dyn std::error::Error>> {
    let (graph, [sequence, past, present]) = graph(1, 1, 1, 1, 1, 1.0);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    let provider = Arc::new(PluginExecutionProvider::new(
        symbolic_rocm_spec()?,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = builder().execution_provider(provider.clone()).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let invoke =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 3])?;
    let extents = HashMap::from([(sequence, 1), (past, 1), (present, 2)]);
    let large = f32::from_bits(0x7180_0000); // 2^100, with an overflowing FP32 product.
    let q = Tensor::from_f32(&[1, 1, 1], &[large])?;
    let v = Tensor::from_f32(&[1, 1, 1], &[7.])?;
    let pv = Tensor::from_f32(&[1, 1, 1, 1], &[-2.])?;
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    for (name, keys, y) in [
        ("leading -inf", [-large, 0.], 7.),
        ("trailing -inf", [0., -large], -2.),
        ("all -inf", [-large, -large], 0.),
        ("+inf and finite", [large, 0.], f32::NAN),
        ("NaN and finite", [f32::NAN, 0.], f32::NAN),
        ("NaN and -inf", [f32::NAN, -large], 0.),
    ] {
        let pk = Tensor::from_f32(&[1, 1, 1, 1], &keys[..1])?;
        let k = Tensor::from_f32(&[1, 1, 1], &keys[1..])?;
        let expected = cpu.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("past_k", &pk),
            ("past_v", &pv),
        ])?;
        let cpu_y = expected[0].to_vec_f32();
        assert_eq!(cpu_y.len(), 1);
        assert!(same(cpu_y[0], y), "{name}: CPU Y={cpu_y:?}, want {y:?}");
        let actual = invoke.run(
            [&q, &k, &v, &pk, &pv]
                .map(|tensor| PluginDeviceInput::Host(tensor.as_bytes()))
                .into(),
            Some(&extents),
        )?;
        let [
            PluginDeviceOutput::Host(actual_y),
            PluginDeviceOutput::Host(actual_k),
            PluginDeviceOutput::Host(actual_v),
        ] = actual.as_slice()
        else {
            panic!("{name}: expected Y and both KV readbacks");
        };
        assert_eq!(actual_y.len(), 4);
        let gpu_y = as_f32(actual_y).next().unwrap();
        assert!(same(gpu_y, y), "{name}: ROCm Y={gpu_y:?}, CPU Y={cpu_y:?}");
        assert_eq!(actual_k.as_slice(), expected[1].as_bytes(), "{name}: K");
        assert_eq!(actual_v.as_slice(), expected[2].as_bytes(), "{name}: V");
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn symbolic_rocm_attention_applies_additive_causal_bias_to_future_scores()
-> Result<(), Box<dyn std::error::Error>> {
    let (graph, [sequence, past, present]) = graph(1, 1, 1, 1, 1, 1.0);
    let builder = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
            .option("opset_conversion", "none")
    };
    let mut cpu = builder().device(DevicePreference::Cpu).build()?;
    let provider = Arc::new(PluginExecutionProvider::new(
        symbolic_rocm_spec()?,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?);
    let session = builder().execution_provider(provider.clone()).build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    let invoke =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host; 3])?;
    let extents = HashMap::from([(sequence, 2), (past, 0), (present, 2)]);
    let large = f32::from_bits(0x7180_0000); // 2^100; squaring overflows FP32.
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 1])?;
    let v = Tensor::from_f32(&[1, 2, 1], &[7., 9.])?;
    for (name, query, keys, want) in [
        (
            "masked positive overflow",
            [large, 0.],
            [0., large],
            [f32::NAN, 8.],
        ),
        (
            "masked negative overflow",
            [large, 0.],
            [0., -large],
            [7., 8.],
        ),
        ("masked NaN key", [1., 0.], [0., f32::NAN], [f32::NAN; 2]),
        (
            "masked zero times infinity",
            [0.; 2],
            [0., f32::INFINITY],
            [f32::NAN; 2],
        ),
        ("masked finite score", [1., 0.], [0., 4.], [7., 8.]),
    ] {
        let q = Tensor::from_f32(&[1, 2, 1], &query)?;
        let k = Tensor::from_f32(&[1, 2, 1], &keys)?;
        let expected = cpu.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("past_k", &empty),
            ("past_v", &empty),
        ])?;
        let actual = invoke.run(
            [&q, &k, &v, &empty, &empty]
                .map(|tensor| PluginDeviceInput::Host(tensor.as_bytes()))
                .into(),
            Some(&extents),
        )?;
        let [
            PluginDeviceOutput::Host(actual_y),
            PluginDeviceOutput::Host(actual_k),
            PluginDeviceOutput::Host(actual_v),
        ] = actual.as_slice()
        else {
            panic!("{name}: expected Y and both KV readbacks");
        };
        let cpu_y = expected[0].to_vec_f32();
        let gpu_y: Vec<_> = as_f32(actual_y).collect();
        for (device, got) in [("CPU", cpu_y), ("ROCm", gpu_y)] {
            assert_eq!(got.len(), want.len());
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(&x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())),
                "{name}: {device} Y={got:?}, expected {want:?}"
            );
        }
        assert_eq!(actual_k.as_slice(), expected[1].as_bytes(), "{name}: K");
        assert_eq!(actual_v.as_slice(), expected[2].as_bytes(), "{name}: V");
    }
    Ok(())
}
