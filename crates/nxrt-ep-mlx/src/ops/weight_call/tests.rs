use super::*;
use crate::engine::{OutRef, Plan, TensorRef};
use crate::mlx::Stream;
use crate::plan_builder::replay_fixture;
use nxrt_ir::{Attribute, Graph, Node, NodeId};
use nxrt_loader::{Model, encode_model, load_model_ir_bytes};

/// Copy only boundary tensors named by the selected call. No producer,
/// certificate, generated kernel or session artifact crosses this boundary.
fn selected_model(op: &str, bank: weight_cases::Bank) -> anyhow::Result<Vec<u8>> {
    let source = weight_cases::graph(op, false, bank);
    let plan = replay_fixture(&source, "x", "y");
    let node = plan.last().unwrap();
    let spec = node.binding.unwrap().weight(node).unwrap();
    assert_eq!(spec.name, op);
    let mut changed = node.clone();
    changed.qdq = None;
    changed.packed_weight = None;
    assert!(!changed.binding.unwrap().current(&changed));
    let call = lower(node, spec).unwrap_or_else(|| panic!("{op} was not selected"));
    assert_eq!(call.op_type, op);
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(&call.domain, call.since_version as u64);
    let mut inputs = Vec::new();
    for port in &call.inputs {
        if port.source == Src::Absent {
            inputs.push(None);
            continue;
        }
        let value = source
            .values()
            .values()
            .find(|v| v.name.as_deref() == Some(&port.name))
            .unwrap();
        let id = g.create_named_value(&port.name, value.dtype(), value.shape().to_vec());
        if let Some(weight) = source.initializers().get(&value.id()) {
            g.set_initializer(id, weight.clone());
        } else {
            assert!(source.inputs().contains(&value.id()));
            g.add_input(id);
        }
        inputs.push(Some(id));
    }
    let output = source.value(source.outputs()[0]);
    let y = g.create_named_value(
        &call.outputs[0].name,
        output.dtype(),
        output.shape().to_vec(),
    );
    g.add_output(y);
    let mut node = Node::new(NodeId(0), call.op_type, inputs, vec![y]).with_domain(&call.domain);
    for (k, v) in call.ints {
        node.attributes.insert(k, Attribute::Int(v));
    }
    for (k, v) in call.floats {
        node.attributes.insert(k, Attribute::Float(v));
    }
    for (k, v) in call.strings {
        node.attributes.insert(k, Attribute::String(v.into()));
    }
    for (k, v) in call.int_arrays {
        node.attributes.insert(k, Attribute::Ints(v));
    }
    g.insert_node(node);
    Ok(encode_model(&Model::new(&g))?)
}

#[test]
fn all_weight_selections_run_after_source_destruction() -> anyhow::Result<()> {
    for (op, bank) in weight_cases::cases() {
        let side = bank.side();
        let mut call = {
            let bytes = selected_model(op, bank)?;
            let restored = load_model_ir_bytes(&bytes, &Default::default())?;
            assert_eq!(restored.num_nodes(), 1);
            let mut nodes = replay_fixture(&restored, "x", "y");
            assert_eq!(nodes.len(), 1);
            nodes.pop().unwrap()
        };
        assert_eq!(call.op_type, op);
        assert_eq!(call.domain, DOMAIN);
        assert_eq!(selected_name(&call), None);
        assert_eq!(call.binding.unwrap().weight(&call).unwrap().name, op);
        let stream = Stream::new_default_gpu();
        let mut plan = Plan::new(vec![]);
        let mut ctx = TranslationContext::new(
            &mut plan,
            std::ptr::null(),
            std::ptr::null_mut(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        let input = call.inputs.iter_mut().find(|v| v.name == "x").unwrap();
        call.outputs[0].external = false;
        if let Some((dtype, bytes, _)) = bank.activation() {
            // Packed inputs retain their logical dtype and shape across replay.
            let owned = std::sync::Arc::new(crate::host_bytes::HostBytes::from(bytes));
            let init = crate::engine::InitData {
                data: owned.as_ptr().cast(),
                shape: vec![1, side as i64],
                dtype: dtype as _,
                count: side,
                owned: Some(owned),
            };
            // Bind both the logical port and its decoded QDQ operand. This
            // standalone context has no ORT kernel context to service a feed.
            call.visit_runtime_dependencies_mut(&mut |port| {
                if port.name == "x" {
                    port.source = Src::Initializer;
                    port.init = Some(init.clone());
                }
            });
        } else {
            input.source = Src::Intermediate;

            let mut data = vec![0f32; side];
            data[0] = 1.;
            let idx = [-1i64];
            let (x, otype) = if op == "PackedGather" {
                (
                    ctx.from_host_i64(&idx, &[1]),
                    ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                )
            } else {
                let side = side as i32;
                let shape: &[i32] = if op == "PackedConv" {
                    &[1, side, 1, 1]
                } else {
                    &[1, side]
                };
                (
                    ctx.from_host(
                        data.as_ptr().cast(),
                        shape,
                        crate::sys::mlx::mlx_dtype__MLX_FLOAT32,
                    ),
                    ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                )
            };
            ctx.bind(
                &OutRef {
                    name: "x".into(),
                    external: false,
                    ctx_index: 0,
                    otype,
                },
                x,
            );
        }
        crate::registry::translate(&mut ctx, &call).unwrap_or_else(|e| panic!("{op}: {e}"));
        let mut out = TensorRef::absent();
        out.source = Src::Intermediate;
        out.name = "y".into();
        let y = ctx.resolve(&out).unwrap();
        let y = ctx.contiguous_eval(y).unwrap();
        let expected = weight_cases::expected(op, bank)?;
        assert_eq!(ctx.size_of(y), expected.len());
        assert_eq!(ctx.dtype_of(y), crate::sys::mlx::mlx_dtype__MLX_FLOAT32);
        // SAFETY: evaluated contiguous FP32 with the checked extent above.
        let actual = unsafe {
            std::slice::from_raw_parts(crate::sys::mlx::mlx_array_data_float32(y), expected.len())
        };
        assert_eq!(actual, expected, "{op} {bank:?}");
    }
    Ok(())
}
