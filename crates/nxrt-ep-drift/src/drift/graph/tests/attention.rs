use super::*;

#[test]
fn whole_graph_swish_admission_preserves_the_typed_execution_boundary() {
    for (dtype, accepted) in [
        (DataType::Float32, true),
        (DataType::Float16, true),
        (DataType::BFloat16, true),
        (DataType::Int32, false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 24);
        let input = graph.create_named_value("x", dtype, nxrt_ir::static_shape([5]));
        let output = graph.create_named_value("y", dtype, nxrt_ir::static_shape([5]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(input)],
            vec![output],
        ));
        graph.validate().unwrap();
        assert_eq!(admits_source(&graph), accepted, "{dtype:?} Swish");
    }
}

#[test]
fn whole_graph_recurrence_admission_preserves_typed_singletons_and_fusion() {
    use nxrt_ir::{Attribute, Dim, static_shape};

    for (tokens, state_type, fused, accepted) in [
        (None, DataType::Float32, false, false),
        (Some(0), DataType::Float32, false, false),
        (Some(2), DataType::BFloat16, false, false),
        (Some(2), DataType::Float32, false, true),
        (None, DataType::Float32, true, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let time = match tokens {
            Some(count) => Dim::Static(count),
            None => Dim::Symbolic(graph.intern_symbol("time")),
        };
        let token_shape = vec![Dim::Static(1), time, Dim::Static(2)];
        let [q, k, v, y] =
            [(); 4].map(|()| graph.create_value(DataType::Float32, token_shape.clone()));
        let [past, present] =
            [(); 2].map(|()| graph.create_value(state_type, static_shape([1, 1, 2, 2])));
        graph.set_inputs(vec![q, k, v, past]);
        let mut node = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(q), Some(k), Some(v), Some(past)],
            vec![y, present],
        );
        for name in ["q_num_heads", "kv_num_heads"] {
            node.attributes.insert(name.into(), Attribute::Int(1));
        }
        node.attributes
            .insert("update_rule".into(), Attribute::String(b"linear".to_vec()));
        graph.insert_node(node);
        let output = if fused {
            let output = graph.create_value(DataType::Float32, token_shape);
            graph.insert_node(Node::new(NodeId(1), "Neg", vec![Some(y)], vec![output]));
            output
        } else {
            y
        };
        graph.set_outputs(vec![output, present]);
        graph.validate().unwrap();
        assert_eq!(
            admits_source(&graph),
            accepted,
            "{tokens:?} tokens, {state_type:?} state, adjacent compute={fused}"
        );
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_rms_accepts_intermediate_rank_resolved_by_shape_specialization() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, Dim, TensorData, static_shape};
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 23);
    let rank_cut = Dim::Symbolic(graph.intern_symbol("rank_cut"));
    let x = graph.create_value(DataType::Float32, static_shape([1, 1, 3]));
    let control = graph.create_value(DataType::Float32, vec![rank_cut]);
    let scale = graph.create_value(DataType::Float32, static_shape([3]));
    let complete = graph.create_value(DataType::Int64, static_shape([3]));
    let start = graph.create_value(DataType::Int64, static_shape([1]));
    let tail_rank = Dim::Symbolic(graph.intern_symbol("tail_rank"));
    let tail = graph.create_value(DataType::Int64, vec![tail_rank]);
    let end = graph.create_value(DataType::Int64, static_shape([1]));
    let compact = graph.create_value(DataType::Float32, Vec::new());
    let normalized = graph.create_value(DataType::Undefined, Vec::new());
    graph.mark_value_shape_unknown(compact);
    graph.mark_value_shape_unknown(normalized);
    let final_shape = graph.create_value(DataType::Int64, static_shape([1]));
    for id in [end, final_shape] {
        graph.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 3_i64.to_le_bytes().to_vec()).into(),
            ),
        );
    }
    let output = graph.create_value(DataType::Float32, static_shape([3]));
    graph.set_inputs(vec![x, control, scale]);
    graph.set_outputs(vec![output]);
    for (op, input, out) in [
        ("Shape", vec![x], complete),
        ("Shape", vec![control], start),
        ("Slice", vec![complete, start, end], tail),
        ("Reshape", vec![x, tail], compact),
        ("RMSNormalization", vec![compact, scale], normalized),
        ("Reshape", vec![normalized, final_shape], output),
    ] {
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            input.into_iter().map(Some).collect(),
            vec![out],
        ));
    }
    assert!(admits_source(&graph));
    let kernel = prepare(backend.primitive_api.clone(), &graph)?;
    let data = [1_f32, 2., 3.];
    let control = [0_f32; 2];
    let gains = [1_f32; 3];
    let cpu = DeviceId::cpu();
    let d = (14_f32 / 3. + 1e-5).sqrt();
    for cut in [1, 2, 1] {
        let mut out = [f32::NAN; 3];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(data.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 1, 3],
                    &[3, 3, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(control.as_ptr().cast()),
                    DataType::Float32,
                    &[cut],
                    &[1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(gains.as_ptr().cast()),
                    DataType::Float32,
                    &[3],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &[3],
                &[1],
                cpu,
            )],
        )?;
        assert!(
            out.into_iter()
                .zip(data)
                .all(|(actual, x)| (actual - x / d).abs() < 1e-6),
            "{out:?}"
        );
    }
    Ok(())
}

fn channel_product(rhs: [usize; 4]) -> Graph {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, n] = [(); 2].map(|_| g.create_value(DataType::Float32, static_shape([2, 3, 2, 4])));
    let [s, b] = [(); 2].map(|_| g.create_value(DataType::Float32, static_shape([3])));
    let w = g.create_value(DataType::Float32, static_shape(rhs));
    let y = g.create_value(DataType::Float32, static_shape([2, 3, 2, 1]));
    g.set_inputs(vec![x, s, b, w]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "InstanceNormalization",
        vec![Some(x), Some(s), Some(b)],
        vec![n],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(n), Some(w)],
        vec![y],
    ));
    g
}

#[test]
fn whole_graph_instance_statistics_reject_invalid_attributes() {
    for (name, value) in [
        ("epsilon", nxrt_ir::Attribute::Float(-1.)),
        ("axis", nxrt_ir::Attribute::Int(0)),
    ] {
        let mut g = channel_product([2, 3, 4, 1]);
        let norm = g
            .nodes()
            .values()
            .find(|n| n.op_type == "InstanceNormalization")
            .unwrap()
            .id();
        g.node_mut(norm).attributes_mut().insert(name.into(), value);
        assert!(!admits_source(&g));
    }
}

#[test]
fn whole_graph_requires_matching_outer_product_axes() {
    assert!(admits_source(&channel_product([2, 3, 4, 1])));
    for rhs in [[3, 2, 4, 1], [2, 1, 4, 1], [2, 3, 5, 1]] {
        assert!(!admits_source(&channel_product(rhs)));
    }
}

fn mask_cast_graph(n: usize) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Bool, nxrt_ir::static_shape([1, n]));
    let y = g.create_value(DataType::Float32, nxrt_ir::static_shape([1, n]));
    g.add_input(x);
    g.add_output(y);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
    cast.attributes.insert(
        "to".into(),
        nxrt_ir::Attribute::Int(DataType::Float32.to_onnx().into()),
    );
    g.insert_node(cast);
    g
}

#[test]
fn attention_length_must_be_immutable_and_uniform_across_the_batch() {
    use nxrt_ir::{TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let lengths = g.create_value(DataType::Int64, static_shape([2]));
    let mut ports = vec![None; 7];
    ports[6] = Some(lengths);
    let node = Node::new(NodeId(0), "Attention", ports, vec![]);
    for (values, expected) in [([7i64, 6], None), ([7, 7], Some(7))] {
        let data = TensorData::from_raw(
            DataType::Int64,
            vec![2],
            values.into_iter().flat_map(i64::to_le_bytes).collect(),
        );
        g.set_initializer(lengths, WeightRef::Inline(data.into()));
        assert_eq!(uniform_attention_length(&g, &node), expected);
    }
    g.add_input(lengths);
    assert_eq!(uniform_attention_length(&g, &node), None);
}

#[test]
fn high_rank_bool_selection_preserves_broadcast_axes() {
    let mut g = Graph::new();
    let shape = [1, 2, 1, 3, 4, 5];
    let mask = g.create_value(DataType::Bool, nxrt_ir::static_shape(shape));
    assert_eq!(tensor(&g, mask).unwrap().shape(), [2, 3, 4, 5]);
    assert_eq!(
        aligned_wire(&[1, 2, 1, 1, 4, 1], &shape),
        Some([2, 1, 4, 1])
    );
    assert_eq!(aligned_wire(&[3, 1, 5], &shape), Some([1, 3, 1, 5]));
    assert_eq!(aligned_wire(&[1], &[2, 3, 4, 5, 6]), None);
}

#[test]
fn bool_feeds_use_words_only_inside_the_graph() {
    let mut g = mask_cast_graph(3);
    assert!(admits_source(&g));
    assert_eq!(
        [0, 1, 255].map(bool_word).map(i32::from_le_bytes),
        [0, 1, 1]
    );
    g.add_output(g.inputs()[0]);
    assert!(!admits_source(&g));
}

#[test]
#[ignore = "requires the Metal backend"]
fn metal_bool_feed_tracks_packed_and_odd_views() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let path =
        std::env::var_os(crate::BACKEND_PATH).ok_or_else(|| anyhow::anyhow!("select Metal"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for n in [3, 4, 12, 68, 262148] {
        let kernel = prepare_graph_kernel(
            Device::open_device(backend.primitive_api.clone(), 0)?,
            &mask_cast_graph(n),
            crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
            &[],
            None,
        )?;
        let staged = n % 4 != 0;
        assert_eq!(kernel.staged_inputs, [staged]);
        assert_eq!(kernel.bindings[0].1.len(), if staged { n * 4 } else { n });
        let shape = [1, n];
        let strides = [n as i64, 1];
        let mut data = vec![0u8; n + 1];
        for (pass, offset) in [0, 1, 0].into_iter().enumerate() {
            for (i, x) in data.iter_mut().enumerate() {
                *x = [0, 1, 255, 128, 0, 0, 17][(i + pass) % 7];
            }
            let feed = TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                DataType::Bool,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(offset);
            let mut y = vec![-1f32; n + 1];
            kernel.execute(
                &[feed],
                &mut [TensorMut::new(
                    DevicePtrMut(y.as_mut_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                )],
            )?;
            for (i, value) in y[..n].iter().enumerate() {
                assert_eq!(
                    *value,
                    f32::from(data[i + offset] != 0),
                    "offset {offset} index {i} of {n}"
                );
            }
            assert_eq!(y[n], -1.);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_coalesced_prefill_preserves_kv_heads_and_partial_stripes() -> anyhow::Result<()> {
    check_coalesced_prefill(1, 1026, 1030, 132, 156)?;
    // Complete query tiles, a partial last key tile and grouped KV heads.
    for width in (64..=128).step_by(8) {
        check_coalesced_prefill(1, 1024, 1030, width, width)?;
    }
    // Slide the last group by 31, 30 and one row. The odd lengths
    // also exercise the single-row fallback on devices without tiles.
    check_coalesced_prefill(1, 257, 258, 64, 64)?;
    check_coalesced_prefill(1, 1186, 1186, 64, 64)?;
    check_coalesced_prefill(2, 319, 386, 72, 72)?;
    check_coalesced_prefill(2, 1025, 130, 64, 64)?;
    check_coalesced_prefill(2, 1024, 1030, 72, 72)?;
    check_coalesced_prefill(3, 1024, 1030, 128, 128)?;
    Ok(())
}

#[cfg(test)]
fn check_coalesced_prefill(
    batch: usize,
    n: usize,
    m: usize,
    d: usize,
    v: usize,
) -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [q, k, value, y] = [
        [batch, 4, n, d],
        [batch, 2, m, d],
        [batch, 2, m, v],
        [batch, 4, n, v],
    ]
    .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
    g.set_inputs(vec![q, k, value]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(value)],
        vec![y],
    ));
    // The final Q/K channel sets the logit. Each value lane carries
    // the key sign scaled by a distinct factor within its own KV head.
    let sign = |row: usize| if row.is_multiple_of(2) { 1.0f32 } else { -1.0 };
    let mut q = vec![0.; batch * 4 * n * d];
    let mut k = vec![0.; batch * 2 * m * d];
    for (i, row) in q.chunks_exact_mut(d).enumerate() {
        row[d - 1] = sign(i + i / n / 4) * (d as f32).sqrt();
    }
    for (i, row) in k.chunks_exact_mut(d).enumerate() {
        row[d - 1] = sign(i) * sign(i / m);
    }
    let factor = |h: usize, c: usize| (h * v + c + 1) as f32 / (batch * 2 * v) as f32;
    let values = (0..batch * 2 * m * v)
        .map(|i| sign(i / v) * factor(i / v / m, i % v))
        .collect::<Vec<_>>();
    let out = run_static_metal(&g, &[&q, &k, &values])?;
    for (i, actual) in out.into_iter().enumerate() {
        let h = i / v / n / 2;
        let expected = sign(i / v + h / 2) * sign(h) * factor(h, i % v) * 1.0f32.tanh();
        assert!(
            (actual - expected).abs() < 1e-4,
            "lane {i}: {actual} vs {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_batched_attention_keeps_query_pairs_and_kv_groups() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let (n, m, d, v) = (1026, 1028, 12, 20);
    let [q, k, value, y] = [[2, 4, n, d], [2, 2, m, d], [2, 2, m, v], [2, 4, n, v]]
        .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
    g.set_inputs(vec![q, k, value]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(value)],
        vec![y],
    ));
    let sign = |i: usize| if i.is_multiple_of(2) { 1.0f32 } else { -1.0 };
    let mut query = vec![0.; 8 * n * d];
    let mut key = vec![0.; 4 * m * d];
    for (i, row) in query.chunks_exact_mut(d).enumerate() {
        row[d - 1] = if i / n < 4 {
            sign(i + i / n) * (d as f32).sqrt()
        } else {
            1e30
        };
    }
    for (i, row) in key.chunks_exact_mut(d).enumerate() {
        row[d - 1] = match i / m {
            0 | 1 => sign(i),
            2 => sign(i) * 1e30,
            _ => -1e30,
        };
    }
    // Batch two has tied positive infinities or a fully blocked row.
    // Zero probability must suppress NaN values at the other positions.
    let factor = |h: usize, c: usize| (h * v + c + 1) as f32 / 128.;
    let values = (0..4 * m * v)
        .map(|i| {
            let h = i / v / m;
            if h == 3 || (h == 2 && sign(i / v) < 0.) {
                f32::NAN
            } else {
                sign(i / v) * factor(h, i % v)
            }
        })
        .collect::<Vec<_>>();
    let result = run_static_metal(&g, &[&query, &key, &values])?;
    for (i, actual) in result.into_iter().enumerate() {
        let row = i / v;
        let h = row / n / 2;
        let expected = factor(h, i % v)
            * match h {
                0 | 1 => sign(row + row / n) * 1.0f32.tanh(),
                2 => 1.,
                _ => 0.,
            };
        assert!(
            (actual - expected).abs() < 1e-5,
            "lane {i}: {actual} vs {expected}"
        );
    }
    Ok(())
}

pub(in super::super) fn run_static_metal(g: &Graph, data: &[&[f32]]) -> anyhow::Result<Vec<f32>> {
    run_typed_metal(g, data, DataType::Float32, f32::NAN)
}

pub(in super::super) fn run_typed_metal<T: Copy + 'static>(
    g: &Graph,
    data: &[&[T]],
    dtype: DataType,
    sentinel: T,
) -> anyhow::Result<Vec<T>> {
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    run_on_api(backend.primitive_api.clone(), g, data, dtype, sentinel)
}

pub(super) fn run_on_api<T: Copy + 'static>(
    api: Api,
    g: &Graph,
    data: &[&[T]],
    dtype: DataType,
    sentinel: T,
) -> anyhow::Result<Vec<T>> {
    assert!(
        g.inputs()
            .iter()
            .chain(g.outputs())
            .all(|&id| g.value(id).dtype() == dtype)
    );
    use std::any::TypeId;
    let storage = match dtype {
        DataType::Float32 => TypeId::of::<f32>(),
        DataType::Int64 => TypeId::of::<i64>(),
        DataType::Float16 | DataType::BFloat16 => TypeId::of::<u16>(),
        _ => panic!("unsupported Metal test dtype {dtype:?}"),
    };
    assert_eq!(TypeId::of::<T>(), storage);
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    assert!(admits_source(g));
    let kernel = prepare(api, g)?;
    let layout = |&id: &ValueId| {
        let dims = logical_shape(g, id).unwrap();
        let strides = compute_contiguous_strides(&dims).unwrap();
        (dims, strides)
    };
    assert_eq!(data.len(), g.inputs().len());
    let inputs = g.inputs().iter().map(layout).collect::<Vec<_>>();
    let feeds = inputs
        .iter()
        .zip(data)
        .map(|((dims, strides), values)| {
            assert_eq!(values.len(), dims.iter().product::<usize>());
            TensorView::new(
                DevicePtr(values.as_ptr().cast()),
                dtype,
                dims,
                strides,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let (dims, strides) = layout(&g.outputs()[0]);
    let mut result = vec![sentinel; dims.iter().product()];
    kernel.execute(
        &feeds,
        &mut [TensorMut::new(
            DevicePtrMut(result.as_mut_ptr().cast()),
            dtype,
            &dims,
            &strides,
            DeviceId::cpu(),
        )],
    )?;
    Ok(result)
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_channel_statistics_and_independent_products() -> anyhow::Result<()> {
    let graph = channel_product([2, 3, 4, 1]);
    let data = [
        (0..48).map(|i| i as f32).collect::<Vec<_>>(),
        vec![1., 2., -1.],
        vec![3., -1., 2.],
        (0..24).map(|i| (i / 4 + 1) as f32).collect(),
    ];
    let result = run_static_metal(&graph, &data.each_ref().map(Vec::as_slice))?;
    for (i, y) in result.iter().enumerate() {
        let c = i / 2 % 3;
        let z = if i % 2 == 0 { -2. } else { 2. };
        let expected =
            4. * (i / 2 + 1) as f32 * (z / (5.25f32 + 1e-5).sqrt() * data[1][c] + data[2][c]);
        assert!(
            (y - expected).abs() < 1e-3,
            "{i}: got {y}, expected {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_channel_statistics_reduce_only_the_spatial_suffix() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, y] = [(); 2].map(|_| g.create_value(DataType::Float32, static_shape([2, 2, 3])));
    let [s, b] = [(); 2].map(|_| g.create_value(DataType::Float32, static_shape([2])));
    g.set_inputs(vec![x, s, b]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "InstanceNormalization",
        vec![Some(x), Some(s), Some(b)],
        vec![y],
    ));
    let data = [1f32, 2., 3., 0., 0., 0., 10., 9., 8., -3., -2., -1.];
    let gain = [1f32, 2.];
    let bias = [0f32, 1.];
    let out = run_static_metal(&g, &[&data, &gain, &bias])?;
    let d = 1. / (2f32 / 3. + 1e-5).sqrt();
    for (actual, expected) in out.into_iter().zip([
        -d,
        0.,
        d,
        1.,
        1.,
        1.,
        d,
        0.,
        -d,
        1. - 2. * d,
        1.,
        1. + 2. * d,
    ]) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "got {actual}, expected {expected}"
        );
    }
    Ok(())
}
