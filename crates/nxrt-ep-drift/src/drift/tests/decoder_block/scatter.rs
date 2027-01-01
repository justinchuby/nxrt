use super::*;

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_tensor_scatter_whole_graph_linear_circular_and_in_place_kv() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, static_shape};

    let (path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    // SAFETY: test-configured Drift Metal backend library.
    let shared = unsafe { crate::shared_tensor::SharedBackend::load(&path) }?;
    let cpu = nxrt_ep_api::DeviceId::cpu();

    // 1. Out-of-place linear & circular with batch=2, sequence=3, capacity=8 (FP32) + OOB rejection.
    for circular in [false, true] {
        let (batch, heads, capacity, seq, width) = (2usize, 2usize, 8usize, 3usize, 4usize);
        let mut graph = ir();
        graph.set_opset_import(String::new(), 24);
        let past = graph.create_value(
            DataType::Float32,
            static_shape([batch, heads, capacity, width]),
        );
        let upd = graph.create_value(DataType::Float32, static_shape([batch, heads, seq, width]));
        let idx = graph.create_value(DataType::Int64, static_shape([batch]));
        let present = graph.create_value(
            DataType::Float32,
            static_shape([batch, heads, capacity, width]),
        );
        for id in [past, upd, idx] {
            graph.add_input(id);
        }
        graph.add_output(present);
        let mut ts = Node::new(
            NodeId(0),
            "TensorScatter",
            vec![Some(past), Some(upd), Some(idx)],
            vec![present],
        );
        ts.attributes.insert("axis".into(), Attribute::Int(-2));
        ts.attributes.insert(
            "mode".into(),
            Attribute::String(if circular { "circular" } else { "linear" }.into()),
        );
        graph.insert_node(ts);

        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
        let past_data: Vec<f32> = (0..batch * heads * capacity * width)
            .map(|i| i as f32 * 0.25)
            .collect();
        let upd_data: Vec<f32> = (0..batch * heads * seq * width)
            .map(|i| 100.0 + i as f32)
            .collect();
        let write_idx: [i64; 2] = if circular { [6, 17] } else { [2, 5] };
        let mut out_data = vec![f32::NAN; past_data.len()];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(past_data.as_ptr().cast()),
                    DataType::Float32,
                    &[batch, heads, capacity, width],
                    &[
                        (heads * capacity * width) as i64,
                        (capacity * width) as i64,
                        width as i64,
                        1,
                    ],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(upd_data.as_ptr().cast()),
                    DataType::Float32,
                    &[batch, heads, seq, width],
                    &[
                        (heads * seq * width) as i64,
                        (seq * width) as i64,
                        width as i64,
                        1,
                    ],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(write_idx.as_ptr().cast()),
                    DataType::Int64,
                    &[batch],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out_data.as_mut_ptr().cast()),
                DataType::Float32,
                &[batch, heads, capacity, width],
                &[
                    (heads * capacity * width) as i64,
                    (capacity * width) as i64,
                    width as i64,
                    1,
                ],
                cpu,
            )],
        )?;
        let mut expected = past_data.clone();
        for (b, &w_idx) in write_idx.iter().enumerate() {
            let start = (w_idx as usize) % capacity;
            for h in 0..heads {
                for u in 0..seq {
                    let pos = if circular {
                        (start + u) % capacity
                    } else {
                        start + u
                    };
                    for d in 0..width {
                        let dst = (((b * heads + h) * capacity + pos) * width) + d;
                        let src = (((b * heads + h) * seq + u) * width) + d;
                        expected[dst] = upd_data[src];
                    }
                }
            }
        }
        assert_eq!(
            out_data, expected,
            "TensorScatter mismatch (circular={circular})"
        );

        // A failed checked graph must recover the full-width index diagnostic
        // from the original host input without publishing staged output.
        let invalid_linear = [(capacity - seq + 1) as i64, i64::MAX];
        let invalid_indices: &[i64] = if circular {
            &[i64::MIN]
        } else {
            &invalid_linear
        };
        let committed = out_data.clone();
        for &invalid in invalid_indices {
            let bad_idx = [0_i64, invalid];
            let err = kernel.execute(
                &[
                    TensorView::new(
                        DevicePtr(past_data.as_ptr().cast()),
                        DataType::Float32,
                        &[batch, heads, capacity, width],
                        &[
                            (heads * capacity * width) as i64,
                            (capacity * width) as i64,
                            width as i64,
                            1,
                        ],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(upd_data.as_ptr().cast()),
                        DataType::Float32,
                        &[batch, heads, seq, width],
                        &[
                            (heads * seq * width) as i64,
                            (seq * width) as i64,
                            width as i64,
                            1,
                        ],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(bad_idx.as_ptr().cast()),
                        DataType::Int64,
                        &[batch],
                        &[1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(out_data.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[batch, heads, capacity, width],
                    &[
                        (heads * capacity * width) as i64,
                        (capacity * width) as i64,
                        width as i64,
                        1,
                    ],
                    cpu,
                )],
            );
            let error = err.expect_err("invalid TensorScatter index must fail");
            assert!(
                error
                    .to_string()
                    .contains(&format!("write_indices[1]={invalid}")),
                "expected the full write index {invalid} for circular={circular}: {error}"
            );
            assert_eq!(
                out_data, committed,
                "invalid write index {invalid} published output (circular={circular})"
            );
        }
    }

    // 2. Symbolic paired FP16 K+V TensorScatter with Cast(FP32->FP16) fusion
    //    and zero-copy in-place MetalSharedTensor host aliasing (prefill S=4 + decode S=1).
    let (heads, capacity, width) = (2usize, 64usize, 64usize);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let seq_sym = graph.intern_symbol("seq");
    let past_k = graph.create_named_value(
        "past_key",
        DataType::Float16,
        static_shape([1, heads, capacity, width]),
    );
    let past_v = graph.create_named_value(
        "past_value",
        DataType::Float16,
        static_shape([1, heads, capacity, width]),
    );
    let upd_k_f32 = graph.create_value(
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let upd_v_f32 = graph.create_value(
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let write_pos = graph.create_named_value("write_indices", DataType::Int64, static_shape([1]));
    let upd_k_f16 = graph.create_value(
        DataType::Float16,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let upd_v_f16 = graph.create_value(
        DataType::Float16,
        vec![
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Symbolic(seq_sym),
            Dim::Static(width),
        ],
    );
    let present_k = graph.create_named_value(
        "present_key",
        DataType::Float16,
        static_shape([1, heads, capacity, width]),
    );
    let present_v = graph.create_named_value(
        "present_value",
        DataType::Float16,
        static_shape([1, heads, capacity, width]),
    );
    for id in [past_k, past_v, upd_k_f32, upd_v_f32, write_pos] {
        graph.add_input(id);
    }
    graph.set_outputs(vec![present_k, present_v]);

    let mut ck = Node::new(NodeId(0), "Cast", vec![Some(upd_k_f32)], vec![upd_k_f16]);
    ck.attributes
        .insert("to".into(), Attribute::Int(DataType::Float16 as i64));
    graph.insert_node(ck);
    let mut cv = Node::new(NodeId(1), "Cast", vec![Some(upd_v_f32)], vec![upd_v_f16]);
    cv.attributes
        .insert("to".into(), Attribute::Int(DataType::Float16 as i64));
    graph.insert_node(cv);
    let mut tsk = Node::new(
        NodeId(2),
        "TensorScatter",
        vec![Some(past_k), Some(upd_k_f16), Some(write_pos)],
        vec![present_k],
    );
    tsk.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(tsk);
    let mut tsv = Node::new(
        NodeId(3),
        "TensorScatter",
        vec![Some(past_v), Some(upd_v_f16), Some(write_pos)],
        vec![present_v],
    );
    tsv.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(tsv);

    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let symbolic = kernel
        .as_any()
        .downcast_ref::<crate::drift::graph::SymbolicGraph>()
        .expect("prepare returns SymbolicGraph");
    assert!(symbolic.supports_host_alias("past_key", "present_key", "write_indices", 2, 1));
    assert!(symbolic.supports_host_alias("past_value", "present_value", "write_indices", 2, 4));

    let numel = heads * capacity * width;
    let alloc_k = shared.allocate(vec![numel / 2])?; // FP16 words in u32 -> 2 f16 per u32
    let alloc_v = shared.allocate(vec![numel / 2])?;
    let ptr_k = alloc_k.as_ptr().cast::<u8>();
    let ptr_v = alloc_v.as_ptr().cast::<u8>();
    let _scratch_k = crate::shared_tensor::SharedScratch::new(alloc_k);
    let _scratch_v = crate::shared_tensor::SharedScratch::new(alloc_v);
    // SAFETY: newly allocated host-visible MetalSharedTensor buffers cover `numel * 2` bytes.
    let (buf_k, buf_v) = unsafe {
        (
            std::slice::from_raw_parts_mut(ptr_k.cast::<u16>(), numel),
            std::slice::from_raw_parts_mut(ptr_v.cast::<u16>(), numel),
        )
    };
    buf_k.fill(half::f16::from_f32(-1.0).to_bits());
    buf_v.fill(half::f16::from_f32(-2.0).to_bits());

    let kv_strides = [
        (heads * capacity * width) as i64,
        (capacity * width) as i64,
        width as i64,
        1,
    ];
    for (seq, start) in [(4usize, 0i64), (1usize, 4i64)] {
        let uk: Vec<f32> = (0..heads * seq * width)
            .map(|i| (i as f32) * 0.01 + start as f32)
            .collect();
        let uv: Vec<f32> = (0..heads * seq * width)
            .map(|i| (i as f32) * 0.02 + 10.0 + start as f32)
            .collect();
        let u_strides = [
            (heads * seq * width) as i64,
            (seq * width) as i64,
            width as i64,
            1,
        ];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(ptr_k.cast()),
                    DataType::Float16,
                    &[1, heads, capacity, width],
                    &kv_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(ptr_v.cast()),
                    DataType::Float16,
                    &[1, heads, capacity, width],
                    &kv_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(uk.as_ptr().cast()),
                    DataType::Float32,
                    &[1, heads, seq, width],
                    &u_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(uv.as_ptr().cast()),
                    DataType::Float32,
                    &[1, heads, seq, width],
                    &u_strides,
                    cpu,
                ),
                TensorView::new(
                    DevicePtr((&start as *const i64).cast()),
                    DataType::Int64,
                    &[1],
                    &[1],
                    cpu,
                ),
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(ptr_k.cast()),
                    DataType::Float16,
                    &[1, heads, capacity, width],
                    &kv_strides,
                    cpu,
                ),
                TensorMut::new(
                    DevicePtrMut(ptr_v.cast()),
                    DataType::Float16,
                    &[1, heads, capacity, width],
                    &kv_strides,
                    cpu,
                ),
            ],
        )?;
        for h in 0..heads {
            for u in 0..seq {
                for d in 0..width {
                    let dst = (h * capacity + start as usize + u) * width + d;
                    let src = (h * seq + u) * width + d;
                    assert_eq!(buf_k[dst], half::f16::from_f32(uk[src]).to_bits());
                    assert_eq!(buf_v[dst], half::f16::from_f32(uv[src]).to_bits());
                }
            }
            // Untouched slot 5 must retain its sentinel.
            assert_eq!(
                buf_k[(h * capacity + 5) * width],
                half::f16::from_f32(-1.0).to_bits()
            );
            assert_eq!(
                buf_v[(h * capacity + 5) * width],
                half::f16::from_f32(-2.0).to_bits()
            );
        }
    }

    // 3. Chained TensorScatter (second consumes first's output) must not be
    //    incorrectly paired and must produce the second overwrite cleanly.
    {
        let mut chain = Graph::new();
        chain.set_opset_import(String::new(), 24);
        let past = chain.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
        let u1 = chain.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
        let u2 = chain.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
        let idx = chain.create_value(DataType::Int64, static_shape([1]));
        let mid = chain.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
        let out = chain.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
        for id in [past, u1, u2, idx] {
            chain.add_input(id);
        }
        chain.add_output(out);
        let mut n0 = Node::new(
            NodeId(0),
            "TensorScatter",
            vec![Some(past), Some(u1), Some(idx)],
            vec![mid],
        );
        n0.attributes.insert("axis".into(), Attribute::Int(2));
        chain.insert_node(n0);
        let mut n1 = Node::new(
            NodeId(1),
            "TensorScatter",
            vec![Some(mid), Some(u2), Some(idx)],
            vec![out],
        );
        n1.attributes.insert("axis".into(), Attribute::Int(2));
        chain.insert_node(n1);
        let k = crate::drift::graph::prepare(backend.primitive_api.clone(), &chain)?;
        let past_v = [1.0f32; 64];
        let u1_v = [2.0f32; 8];
        let u2_v = [3.0f32; 8];
        let idx_v = [2i64];
        let mut out_v = vec![f32::NAN; 64];
        k.execute(
            &[
                TensorView::new(
                    DevicePtr(past_v.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2, 8, 4],
                    &[64, 32, 4, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(u1_v.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2, 1, 4],
                    &[8, 4, 4, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(u2_v.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2, 1, 4],
                    &[8, 4, 4, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(idx_v.as_ptr().cast()),
                    DataType::Int64,
                    &[1],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out_v.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 2, 8, 4],
                &[64, 32, 4, 1],
                cpu,
            )],
        )?;
        for h in 0..2 {
            for pos in 0..8 {
                let want = if pos == 2 { 3.0f32 } else { 1.0f32 };
                for d in 0..4 {
                    assert_eq!(out_v[(h * 8 + pos) * 4 + d], want);
                }
            }
        }
    }
    Ok(())
}
