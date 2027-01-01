#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_visibility_large_width_zero_sram_matches_reference() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    let (_path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;

    // Width > 65_536 forces the zero-SRAM direct device-memory visibility path
    // used for 128K..1M fixed-capacity sparse attention masks.
    let rows = 2usize;
    let width = 131_072usize;
    let count = 6usize;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let indices = graph.create_value(DataType::Int64, static_shape([1, rows, count]));
    graph.add_input(indices);

    let add_i64_scalar = |g: &mut Graph, val: i64| {
        let id = g.create_value(DataType::Int64, static_shape([]));
        g.set_initializer(
            id,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![],
                val.to_le_bytes().to_vec(),
            ))),
        );
        id
    };
    let zero = add_i64_scalar(&mut graph, 0);
    let width_c = add_i64_scalar(&mut graph, width as i64);
    let last_c = add_i64_scalar(&mut graph, (width - 1) as i64);

    let shape_val = graph.create_value(DataType::Int64, static_shape([3]));
    graph.set_initializer(
        shape_val,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![3],
            [1i64, rows as i64, width as i64]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    let empty = graph.create_value(DataType::Int64, static_shape([1, rows, width]));
    let mut cos = Node::new(
        NodeId(0),
        "ConstantOfShape",
        vec![Some(shape_val)],
        vec![empty],
    );
    cos.attributes.insert(
        "value".into(),
        Attribute::Tensor(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            0i64.to_le_bytes().to_vec(),
        )),
    );
    graph.insert_node(cos);

    let low = graph.create_value(DataType::Bool, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(1),
        "GreaterOrEqual",
        vec![Some(indices), Some(zero)],
        vec![low],
    ));
    let high = graph.create_value(DataType::Bool, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Less",
        vec![Some(indices), Some(width_c)],
        vec![high],
    ));
    let valid = graph.create_value(DataType::Bool, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(3),
        "And",
        vec![Some(low), Some(high)],
        vec![valid],
    ));
    let updates = graph.create_value(DataType::Int64, static_shape([1, rows, count]));
    let mut cast = Node::new(NodeId(4), "Cast", vec![Some(valid)], vec![updates]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Int64 as i64));
    graph.insert_node(cast);

    let clamped_lo = graph.create_value(DataType::Int64, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(5),
        "Max",
        vec![Some(indices), Some(zero)],
        vec![clamped_lo],
    ));
    let safe = graph.create_value(DataType::Int64, static_shape([1, rows, count]));
    graph.insert_node(Node::new(
        NodeId(6),
        "Min",
        vec![Some(clamped_lo), Some(last_c)],
        vec![safe],
    ));
    let counts = graph.create_value(DataType::Int64, static_shape([1, rows, width]));
    let mut scatter = Node::new(
        NodeId(7),
        "ScatterElements",
        vec![Some(empty), Some(safe), Some(updates)],
        vec![counts],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(-1));
    scatter
        .attributes
        .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    graph.insert_node(scatter);

    let mask_bool = graph.create_value(DataType::Bool, static_shape([1, rows, width]));
    graph.insert_node(Node::new(
        NodeId(8),
        "Greater",
        vec![Some(counts), Some(zero)],
        vec![mask_bool],
    ));
    let output = graph.create_value(DataType::Float32, static_shape([1, rows, width]));
    let mut out_cast = Node::new(NodeId(9), "Cast", vec![Some(mask_bool)], vec![output]);
    out_cast
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(out_cast);
    graph.add_output(output);

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    // Row 0: boundary indices (0, 65535, 65536, 131071) + negative & OOB.
    // Row 1: duplicate indices + 1 + 99999 + OOB.
    let host_indices: Vec<i64> = vec![
        0, -1, 65_535, 65_536, 131_071, 131_072, // row 0
        1, 99_999, 99_999, 131_070, -42, 200_000, // row 1
    ];
    let mut actual = vec![0.0f32; rows * width];
    let cpu = DeviceId::cpu();
    kernel.execute(
        &[TensorView::new(
            DevicePtr(host_indices.as_ptr().cast()),
            DataType::Int64,
            &[1, rows, count],
            &[(rows * count) as i64, count as i64, 1],
            cpu,
        )],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, rows, width],
            &[(rows * width) as i64, width as i64, 1],
            cpu,
        )],
    )?;

    let mut expected = vec![0.0f32; rows * width];
    for r in 0..rows {
        for c in 0..count {
            let idx = host_indices[r * count + c];
            if idx >= 0 && (idx as usize) < width {
                expected[r * width + idx as usize] = 1.0;
            }
        }
    }
    assert_eq!(
        actual, expected,
        "large-width zero-SRAM visibility mismatch"
    );
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_scatter_in_place_host_alias_single_and_multi_row_matches_reference()
-> anyhow::Result<()> {
    use nxrt_ep_api::float8_cast::{CastAttributes, Float8};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Dim, Graph, Node, NodeId, TensorData, WeightRef,
        static_shape,
    };

    let (path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    // SAFETY: test-configured Drift Metal backend library.
    let shared = unsafe { crate::shared_tensor::SharedBackend::load(&path) }?;
    let opts =
        CastAttributes::defaults(19).resolve("Cast", DataType::Float32, DataType::Float8E4M3FN)?;

    // Use 2 * 64 * 64 = 8192 bytes (>= 4 KiB kMinBorrowableInputBytes) so
    // Metal registers both FP8 caches as zero-copy external mutable ports.
    let heads = 2usize;
    let capacity = 64usize;
    let width = 64usize;

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let seq_sym = graph.intern_symbol("seq");
    let past_k = graph.create_named_value(
        "past_key",
        DataType::Float8E4M3FN,
        static_shape([1, heads, capacity, width]),
    );
    let past_v = graph.create_named_value(
        "past_value",
        DataType::Float8E4M3FN,
        static_shape([1, heads, capacity, width]),
    );
    let positions = graph.create_named_value(
        "positions",
        DataType::Int64,
        vec![Dim::Static(1), Dim::Symbolic(seq_sym)],
    );
    let upd_k_f32 = graph.create_named_value(
        "upd_k",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let upd_v_f32 = graph.create_named_value(
        "upd_v",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    graph.add_input(past_k);
    graph.add_input(past_v);
    graph.add_input(positions);
    graph.add_input(upd_k_f32);
    graph.add_input(upd_v_f32);

    let axes = graph.create_value(DataType::Int64, static_shape([2]));
    graph.set_initializer(
        axes,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2],
            [1i64, 3i64]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    let unsq = graph.create_value(
        DataType::Int64,
        vec![
            Dim::Static(1),
            Dim::Static(1),
            Dim::Symbolic(seq_sym),
            Dim::Static(1),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(positions), Some(axes)],
        vec![unsq],
    ));
    let shape_k = graph.create_value(DataType::Int64, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Shape",
        vec![Some(upd_k_f32)],
        vec![shape_k],
    ));
    let indices = graph.create_value(
        DataType::Int64,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    graph.insert_node(Node::new(
        NodeId(2),
        "Expand",
        vec![Some(unsq), Some(shape_k)],
        vec![indices],
    ));
    let upd_k = graph.create_value(
        DataType::Float8E4M3FN,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let mut cast_k = Node::new(NodeId(3), "Cast", vec![Some(upd_k_f32)], vec![upd_k]);
    cast_k
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float8E4M3FN as i64));
    graph.insert_node(cast_k);

    let upd_v = graph.create_value(
        DataType::Float8E4M3FN,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let mut cast_v = Node::new(NodeId(4), "Cast", vec![Some(upd_v_f32)], vec![upd_v]);
    cast_v
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float8E4M3FN as i64));
    graph.insert_node(cast_v);

    let present_k = graph.create_named_value(
        "present_key",
        DataType::Float8E4M3FN,
        static_shape([1, heads, capacity, width]),
    );
    let mut sc_k = Node::new(
        NodeId(5),
        "ScatterElements",
        vec![Some(past_k), Some(indices), Some(upd_k)],
        vec![present_k],
    );
    sc_k.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(sc_k);

    let present_v = graph.create_named_value(
        "present_value",
        DataType::Float8E4M3FN,
        static_shape([1, heads, capacity, width]),
    );
    let mut sc_v = Node::new(
        NodeId(6),
        "ScatterElements",
        vec![Some(past_v), Some(indices), Some(upd_v)],
        vec![present_v],
    );
    sc_v.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(sc_v);

    graph.add_output(present_k);
    graph.add_output(present_v);

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let symbolic = kernel
        .as_any()
        .downcast_ref::<crate::drift::graph::SymbolicGraph>()
        .expect("prepare returns SymbolicGraph for symbolic input dims");
    assert!(symbolic.supports_host_alias("past_key", "present_key", "positions", 2, 1));
    assert!(symbolic.supports_host_alias("past_value", "present_value", "positions", 2, 4));
    assert!(!symbolic.supports_host_alias("past_key", "present_key", "positions", 2, 0));
    assert!(!symbolic.supports_host_alias("past_key", "present_key", "positions", 1, 1));
    assert!(!symbolic.supports_host_alias("past_key", "present_key", "other", 2, 1));

    let numel = heads * capacity * width;
    let alloc_k = shared.allocate(vec![numel / 4])?;
    let alloc_v = shared.allocate(vec![numel / 4])?;
    let ptr_k = alloc_k.as_ptr().cast::<u8>();
    let ptr_v = alloc_v.as_ptr().cast::<u8>();
    let _scratch_k = crate::shared_tensor::SharedScratch::new(alloc_k);
    let _scratch_v = crate::shared_tensor::SharedScratch::new(alloc_v);

    // Seed sentinel bytes in both aliased MetalSharedTensor buffers.
    let mut expected_k: Vec<u8> = (0..numel).map(|i| ((i * 7 + 3) % 120) as u8).collect();
    let mut expected_v: Vec<u8> = (0..numel).map(|i| ((i * 11 + 5) % 120) as u8).collect();
    // SAFETY: exclusive test ownership of live MetalSharedTensor buffers.
    unsafe {
        std::ptr::copy_nonoverlapping(expected_k.as_ptr(), ptr_k, numel);
        std::ptr::copy_nonoverlapping(expected_v.as_ptr(), ptr_v, numel);
    }

    let cpu = DeviceId::cpu();
    let cache_shape = [1, heads, capacity, width];
    let cache_strides = [
        (heads * capacity * width) as i64,
        (capacity * width) as i64,
        width as i64,
        1,
    ];
    let run_step = |pos: &[i64], uk: &[f32], uv: &[f32]| -> anyhow::Result<()> {
        let seq = pos.len();
        let upd_shape = [1, heads, seq, width];
        let upd_strides = [
            (heads * seq * width) as i64,
            (seq * width) as i64,
            width as i64,
            1,
        ];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(ptr_k.cast()),
                    DataType::Float8E4M3FN,
                    &cache_shape,
                    &cache_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(ptr_v.cast()),
                    DataType::Float8E4M3FN,
                    &cache_shape,
                    &cache_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(pos.as_ptr().cast()),
                    DataType::Int64,
                    &[1, seq],
                    &[seq as i64, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(uk.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(uv.as_ptr().cast()),
                    DataType::Float32,
                    &upd_shape,
                    &upd_strides,
                    cpu,
                ),
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(ptr_k.cast()),
                    DataType::Float8E4M3FN,
                    &cache_shape,
                    &cache_strides,
                    cpu,
                ),
                TensorMut::new(
                    DevicePtrMut(ptr_v.cast()),
                    DataType::Float8E4M3FN,
                    &cache_shape,
                    &cache_strides,
                    cpu,
                ),
            ],
        )?;
        Ok(())
    };

    // 1) Multi-row prefill (S = 4) at rows [2, 3, 4, 5].
    let prefill_pos = [2i64, 3, 4, 5];
    let prefill_uk: Vec<f32> = (0..heads * 4 * width)
        .map(|i| ((i as f32 * 0.13).sin()) * 6.0)
        .collect();
    let prefill_uv: Vec<f32> = (0..heads * 4 * width)
        .map(|i| ((i as f32 * 0.17).cos()) * 4.0)
        .collect();
    run_step(&prefill_pos, &prefill_uk, &prefill_uv)?;
    for h in 0..heads {
        for (u, &row) in prefill_pos.iter().enumerate() {
            for d in 0..width {
                let src = (h * 4 + u) * width + d;
                let dst = (h * capacity + row as usize) * width + d;
                expected_k[dst] = Float8::E4M3FN.encode(f64::from(prefill_uk[src]), opts);
                expected_v[dst] = Float8::E4M3FN.encode(f64::from(prefill_uv[src]), opts);
            }
        }
    }
    // SAFETY: synchronous execution finished; compare full buffers including untouched rows.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_k, numel) },
        expected_k
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_v, numel) },
        expected_v
    );

    // 2) Single-row decode (S = 1) at row 6.
    let decode_pos = [6i64];
    let decode_uk: Vec<f32> = (0..heads * width)
        .map(|i| ((i as f32 * 0.29).sin()) * 3.5)
        .collect();
    let decode_uv: Vec<f32> = (0..heads * width)
        .map(|i| ((i as f32 * 0.31).cos()) * 2.5)
        .collect();
    run_step(&decode_pos, &decode_uk, &decode_uv)?;
    for h in 0..heads {
        for d in 0..width {
            let src = h * width + d;
            let dst = (h * capacity + 6) * width + d;
            expected_k[dst] = Float8::E4M3FN.encode(f64::from(decode_uk[src]), opts);
            expected_v[dst] = Float8::E4M3FN.encode(f64::from(decode_uv[src]), opts);
        }
    }
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_k, numel) },
        expected_k
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_v, numel) },
        expected_v
    );

    // 3) Out-of-bounds single-row index must error and leave every byte untouched.
    assert!(run_step(&[capacity as i64], &decode_uk, &decode_uv).is_err());
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_k, numel) },
        expected_k
    );
    assert_eq!(
        unsafe { std::slice::from_raw_parts(ptr_v, numel) },
        expected_v
    );
    Ok(())
}
