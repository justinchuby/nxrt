//! Fixed FP32 cache alias admission and physical execution.
use super::*;
use nxrt_ir::{Attribute, Dim, static_shape};

fn cache_graph() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let rows = g.intern_symbol("rows");
    let block = vec![
        Dim::Static(1),
        Dim::Static(2),
        Dim::Symbolic(rows),
        Dim::Static(16),
    ];
    let [q, k, v, result] = ["query", "k", "v", "result"]
        .map(|name| g.create_named_value(name, DataType::Float32, block.clone()));
    let [past_k, past_v, present_k, present_v] = ["old_k", "old_v", "new_k", "new_v"]
        .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 2, 32, 16])));
    let [offset, lengths] = ["offset", "lengths"]
        .map(|name| g.create_named_value(name, DataType::Int64, static_shape([1])));
    g.set_inputs(vec![past_k, past_v, q, k, v, offset, lengths]);
    g.set_outputs(vec![present_k, present_v, result]);
    for (id, past, update, present) in [(0, past_k, k, present_k), (1, past_v, v, present_v)] {
        g.insert_node(Node::new(
            NodeId(id),
            "TensorScatter",
            vec![Some(past), Some(update), Some(offset)],
            vec![present],
        ));
    }
    let mut attention = Node::new(
        NodeId(2),
        "Attention",
        vec![
            Some(q),
            Some(present_k),
            Some(present_v),
            None,
            None,
            None,
            Some(lengths),
        ],
        vec![result],
    );
    attention
        .attributes
        .insert("is_causal".into(), Attribute::Int(1));
    g.insert_node(attention);
    g
}

#[test]
fn fixed_cache_requires_consistent_alias_and_reader_layout() -> anyhow::Result<()> {
    let mut g = cache_graph();
    let k = g.outputs()[0];
    let attn = NodeId(2);
    let check = |g: &Graph, count| -> anyhow::Result<()> {
        assert_eq!(discover_host_alias_pairs(g).len(), count);
        assert_eq!(flat_scatter_cache_layouts(g)?.len(), 2 * count);
        Ok(())
    };
    check(&g, 2)?;
    g.set_opset_import("", 23);
    check(&g, 0)?;
    g.set_opset_import("", 29);
    g.replace_input(attn, 6, None);
    check(&g, 2)?;
    let mut appended = g.clone();
    for slot in [4, 5] {
        appended.replace_input(attn, slot, Some(k));
    }
    check(&appended, 0)?;
    for slot in [0, 3, 6] {
        let mut reused = g.clone();
        reused.replace_input(attn, slot, Some(k));
        check(&reused, 1)?;
    }
    let other = g.create_value(DataType::Float32, static_shape([1, 2, 32, 16]));
    g.insert_node(Node::new(NodeId(3), "Identity", vec![Some(k)], vec![other]));
    check(&g, 1)
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_fp32_tensor_scatter_alias_with_external_attention_lengths() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    let (path, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    // SAFETY: the test uses the explicitly configured Drift Metal backend.
    let shared = unsafe { crate::shared_tensor::SharedBackend::load(&path) }?;
    let kernel = prepare(backend.primitive_api.clone(), &cache_graph())?;
    let symbolic = kernel.as_any().downcast_ref::<SymbolicGraph>().unwrap();
    let cpu = nxrt_ir::DeviceId::cpu();
    const WORDS: usize = 2 * 32 * 16;
    let [key, value] = [shared.allocate(vec![WORDS])?, shared.allocate(vec![WORDS])?];
    let k = key.as_ptr().cast::<f32>();
    let v = value.as_ptr().cast::<f32>();
    let _owners = [key, value].map(crate::shared_tensor::SharedScratch::new);
    // SAFETY: both allocations contain WORDS host-visible FP32 elements.
    unsafe {
        std::slice::from_raw_parts_mut(k, WORDS).fill(-1.);
        std::slice::from_raw_parts_mut(v, WORDS).fill(-2.);
    }
    let cache_shape = [1, 2, 32, 16];
    let cache_stride = [1024, 512, 16, 1];
    let ty = DataType::Float32;
    for (start, rows) in [(0usize, 3usize), (3, 1)] {
        assert!(symbolic.supports_host_alias("old_k", "new_k", "offset", 2, rows as u32));
        assert!(symbolic.supports_host_alias("old_v", "new_v", "offset", 2, rows as u32));
        let shape = [1, 2, rows, 16];
        let stride = [(32 * rows) as i64, (16 * rows) as i64, 16, 1];
        let offsets = [start as i64, (start + rows) as i64];
        let query = vec![0f32; 32 * rows];
        let updates: Vec<_> = (0..32 * rows)
            .map(|i| (start + i / 16 % rows) as f32)
            .collect();
        let mut result = vec![f32::NAN; 32 * rows];
        let cache = |ptr: *mut f32| {
            TensorView::new(DevicePtr(ptr.cast()), ty, &cache_shape, &cache_stride, cpu)
        };
        let block =
            |ptr: *const f32| TensorView::new(DevicePtr(ptr.cast()), ty, &shape, &stride, cpu);
        let index = |i: usize| {
            TensorView::new(
                DevicePtr(offsets[i..].as_ptr().cast()),
                DataType::Int64,
                &[1],
                &[1],
                cpu,
            )
        };
        let output = |ptr: *mut f32| {
            TensorMut::new(
                DevicePtrMut(ptr.cast()),
                ty,
                &cache_shape,
                &cache_stride,
                cpu,
            )
        };
        kernel.execute(
            &[
                cache(k),
                cache(v),
                block(query.as_ptr()),
                block(query.as_ptr()),
                block(updates.as_ptr()),
                index(0),
                index(1),
            ],
            &mut [
                output(k),
                output(v),
                TensorMut::new(
                    DevicePtrMut(result.as_mut_ptr().cast()),
                    ty,
                    &shape,
                    &stride,
                    cpu,
                ),
            ],
        )?;
        // Zero queries give the mean over each visible causal prefix.
        for (i, x) in result.iter().enumerate() {
            assert!((*x - (start + i / 16 % rows) as f32 * 0.5).abs() < 1e-5);
        }
        for i in 0..WORDS {
            let pos = i / 16 % 32;
            // SAFETY: the synchronous dispatch has completed. Owners remain live.
            let actual = unsafe { (*k.add(i), *v.add(i)) };
            assert_eq!(
                actual,
                if pos < start + rows {
                    (0., pos as f32)
                } else {
                    (-1., -2.)
                }
            );
        }
    }
    Ok(())
}
