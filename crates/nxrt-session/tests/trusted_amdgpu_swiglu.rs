#![cfg(target_os = "linux")]

use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
use nxrt_ir::{DataType, DeviceType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_fuses_closed_swish_mul_with_owned_projection()
-> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let mut value = |name| graph.create_named_value(name, DataType::Float32, static_shape([3, 3]));
    let x = value("x");
    let up = value("up");
    let w = value("weight");
    let gate = value("gate");
    let swish = value("swish");
    let y = value("y");
    graph.set_inputs(vec![x, up]);
    graph.set_outputs(vec![y]);
    graph.set_initializer(
        w,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![3, 3],
                [1f32, 0., 0., 0., 2., 0., 0., 0., -1.]
                    .map(f32::to_le_bytes)
                    .concat(),
            )
            .into(),
        ),
    );
    for (op, inputs, output) in [
        ("MatMul", vec![Some(x), Some(w)], gate),
        ("Swish", vec![Some(gate)], swish),
        ("Mul", vec![Some(up), Some(swish)], y),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
    }
    let build = || {
        InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .option("optimization", "none")
    };
    let mut cpu = build().device(DevicePreference::Cpu).build()?;
    let amd = build()
        .device(DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index: 0,
        })
        .build()?;
    assert!(amd.execution_provider_fallback_report().is_none());
    let plan = amd.heterogeneous_plan().expect("complete SwiGLU placement");
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(
        plan.partitions[0].device,
        nxrt_ir::DeviceId::new(DeviceType::Rocm, 0)
    );
    assert_eq!(plan.partitions[0].nodes.len(), 3);
    assert!(plan.transfers.is_empty());
    assert_eq!(amd.inputs().len(), 2);
    let resident = amd.prepare_resident_invocation(&[PluginOutputDisposition::Resident])?;
    let readback = amd.prepare_resident_invocation(&[PluginOutputDisposition::Host])?;
    let x = Tensor::from_f32(&[3, 3], &[-1., 0.5, 0.25, 1., 2., 3., -2., -4., 7.])?;
    let up = Tensor::from_f32(&[3, 3], &[0.25, -2., 5., -4., 1., -1., 2., 8., -3.])?;
    let expected = cpu.run(&[("x", &x), ("up", &up)])?[0].to_vec_f32();
    let x = resident.upload_input(0, x.as_bytes(), None)?;
    let up = resident.upload_input(1, up.as_bytes(), None)?;
    let inputs = || {
        vec![
            PluginDeviceInput::Resident(&x),
            PluginDeviceInput::Resident(&up),
        ]
    };
    assert!(matches!(
        resident.run(inputs(), None)?.as_slice(),
        [PluginDeviceOutput::Resident(_)]
    ));
    let output = readback.run(inputs(), None)?;
    let [PluginDeviceOutput::Host(actual)] = output.as_slice() else {
        panic!("expected an explicit readback of the SwiGLU result");
    };
    assert_eq!(actual.len(), 9 * size_of::<f32>());
    for (lane, (x, y)) in actual
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_ne_bytes)
        .zip(expected)
        .enumerate()
    {
        assert!(
            (x - y).abs() <= 2e-6 * (1.0 + y.abs()),
            "lane {lane}: GPU {x} vs CPU {y}"
        );
    }
    Ok(())
}
