#![cfg(target_os = "linux")]

use nxrt_ep_api::abi::{
    PLUGIN_FUSED_OP, PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
    PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition, PluginPartitionArtifact,
    StrictDevicePluginSpec,
};
use nxrt_ir::{Attribute, DataType, DeviceType, Dim, Graph, Node, NodeId};
use nxrt_session::plugin_interop::amdgpu::{AMDGPU_PROVIDER_NAME, discover_amdgpu_plugin_library};
use nxrt_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::{collections::HashMap, sync::Arc};

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_add_reuses_resident_output_and_recovers_bad_extents()
-> Result<(), Box<dyn std::error::Error>> {
    check_resident_add(None)
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_add_broadcasts_one_trailing_vector() -> Result<(), Box<dyn std::error::Error>> {
    for vector_on_left in [false, true] {
        check_resident_add(Some(vector_on_left))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_cast_binary16_preserves_rounding_and_values()
-> Result<(), Box<dyn std::error::Error>> {
    let provider = strict_rocm_provider()?;
    let cast = |from: DataType, to: DataType, len, bytes: &[u8]| {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let count = graph.intern_symbol("count");
        let x = graph.create_named_value("x", from, vec![Dim::Symbolic(count)]);
        let y = graph.create_named_value("y", to, vec![Dim::Symbolic(count)]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
        node.attributes
            .insert("to".into(), Attribute::Int(i64::from(to.to_onnx())));
        graph.insert_node(node);
        let session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(provider.clone())
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()?;
        assert!(session.execution_provider_fallback_report().is_none());
        assert_eq!(session.graph().num_nodes(), 1);
        assert_eq!(
            session.graph().nodes().values().next().unwrap().op_type,
            PLUGIN_FUSED_OP
        );
        let read =
            provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])?;
        let extents = HashMap::from([(count, len)]);
        let input = read.upload_input(0, bytes, Some(&extents))?;
        let results = read.run(vec![PluginDeviceInput::Resident(&input)], Some(&extents))?;
        let [PluginDeviceOutput::Host(out)] = results.as_slice() else {
            panic!("strict Cast must publish its requested Host output");
        };
        assert_eq!(out.len(), len * to.byte_size());
        Ok::<_, Box<dyn std::error::Error>>(out.clone())
    };
    let midpoint = 1.0_f32 + 2.0_f32.powi(-11);
    let tiny = 2.0_f32.powi(-25);
    let narrowing = [
        0.0,
        -0.0,
        midpoint.next_down(),
        midpoint,
        midpoint.next_up(),
        1.0 + 3.0 * 2.0_f32.powi(-11),
        tiny,
        -tiny,
        tiny.next_up(),
        2.0_f32.powi(-14).next_down(),
        65504.0,
        65519.0,
        65520.0,
        -65520.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let bytes = narrowing
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let out = cast(
        DataType::Float32,
        DataType::Float16,
        narrowing.len(),
        &bytes,
    )?;
    for (x, lane) in narrowing.into_iter().zip(out.chunks_exact(2)) {
        let got = half::f16::from_bits(u16::from_ne_bytes(lane.try_into()?));
        if x.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(
                got.to_bits(),
                half::f16::from_f32(x).to_bits(),
                "Cast f32→f16 at {x:?}"
            );
        }
    }

    let bytes = (0..=u16::MAX)
        .flat_map(u16::to_ne_bytes)
        .collect::<Vec<_>>();
    let out = cast(
        DataType::Float16,
        DataType::Float32,
        usize::from(u16::MAX) + 1,
        &bytes,
    )?;
    for (bits, lane) in (0..=u16::MAX).zip(out.chunks_exact(4)) {
        let x = half::f16::from_bits(bits);
        let got = f32::from_ne_bytes(lane.try_into()?);
        if x.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(
                got.to_bits(),
                x.to_f32().to_bits(),
                "Cast f16→f32 at {bits:#06x}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm/HIPRTC and the AMD GPU plugin cdylib built in the same Cargo profile"]
fn strict_rocm_pointwise_device_math_preserves_domains() -> Result<(), Box<dyn std::error::Error>> {
    let provider = strict_rocm_provider()?;
    for (name, f32_math, f64_math) in [
        ("Log", f32::ln as fn(f32) -> f32, f64::ln as fn(f64) -> f64),
        ("Sqrt", f32::sqrt, f64::sqrt),
        (
            "Sigmoid",
            |x: f32| {
                if x < 0.0 {
                    x.exp() / (1.0 + x.exp())
                } else {
                    1.0 / (1.0 + (-x).exp())
                }
            },
            |x: f64| {
                if x < 0.0 {
                    x.exp() / (1.0 + x.exp())
                } else {
                    1.0 / (1.0 + (-x).exp())
                }
            },
        ),
    ] {
        for dtype in [DataType::Float32, DataType::Float64] {
            let values = [
                f64::NEG_INFINITY,
                if dtype == DataType::Float32 {
                    -90.0
                } else {
                    -710.0
                },
                -4.0,
                -0.0,
                0.0,
                if dtype == DataType::Float32 {
                    f64::from(f32::from_bits(1))
                } else {
                    f64::from_bits(1)
                },
                0.125,
                0.9,
                1.0,
                1.1,
                4.0,
                f64::INFINITY,
                f64::NAN,
            ];
            let mut graph = Graph::new();
            graph.set_opset_import("", 29);
            let count = graph.intern_symbol("count");
            let shape = vec![Dim::Symbolic(count)];
            let x = graph.create_named_value("x", dtype, shape.clone());
            let y = graph.create_named_value("y", dtype, shape);
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![y]);
            graph.insert_node(Node::new(NodeId(0), name, vec![Some(x)], vec![y]));
            let session = InferenceSession::builder()
                .model_graph(graph, Default::default())
                .execution_provider(provider.clone())
                .option("optimization", "none")
                .option("opset_conversion", "none")
                .build()?;
            assert!(session.execution_provider_fallback_report().is_none());
            assert_eq!(session.graph().num_nodes(), 1);
            assert_eq!(
                session.graph().nodes().values().next().unwrap().op_type,
                PLUGIN_FUSED_OP
            );
            let read =
                provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])?;
            let (bytes, expected, epsilon, least_nonzero) = if dtype == DataType::Float32 {
                let values = values.map(|x| x as f32);
                (
                    values
                        .into_iter()
                        .flat_map(f32::to_ne_bytes)
                        .collect::<Vec<_>>(),
                    values.map(|x| f64::from(f32_math(x))),
                    f64::from(f32::EPSILON),
                    f64::from(f32::from_bits(1)),
                )
            } else {
                (
                    values.into_iter().flat_map(f64::to_ne_bytes).collect(),
                    values.map(f64_math),
                    f64::EPSILON,
                    f64::from_bits(1),
                )
            };
            let extents = HashMap::from([(count, values.len())]);
            let input = read.upload_input(0, &bytes, Some(&extents))?;
            let result = read.run(vec![PluginDeviceInput::Resident(&input)], Some(&extents))?;
            let [PluginDeviceOutput::Host(actual)] = result.as_slice() else {
                panic!("{name} must return its requested output");
            };
            assert_eq!(actual.len(), bytes.len());
            for (i, (lane, want)) in actual
                .chunks_exact(dtype.byte_size())
                .zip(expected)
                .enumerate()
            {
                let got = if dtype == DataType::Float32 {
                    f64::from(f32::from_ne_bytes(lane.try_into()?))
                } else {
                    f64::from_ne_bytes(lane.try_into()?)
                };
                let matches = if want.is_nan() {
                    got.is_nan()
                } else if want == 0.0 || want.is_infinite() {
                    got.to_bits() == want.to_bits()
                } else {
                    got != 0.0
                        && (got - want).abs() <= 8.0 * (epsilon * want.abs()).max(least_nonzero)
                };
                assert!(
                    matches,
                    "{name} {dtype:?} at {:?}: expected {want:?}, got {got:?}",
                    values[i]
                );
            }
        }
    }
    Ok(())
}

fn strict_rocm_provider() -> Result<Arc<PluginExecutionProvider>, Box<dyn std::error::Error>> {
    // SAFETY: Load the trusted bundled plugin; each call explicitly binds any
    // symbolic dimensions declared by the test graph.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            discover_amdgpu_plugin_library()?,
            None,
            AMDGPU_PROVIDER_NAME,
            DeviceType::Rocm,
            Default::default(),
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )
    }?;
    Ok(Arc::new(PluginExecutionProvider::new(
        spec,
        Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
    )?))
}

fn check_resident_add(vector_on_left: Option<bool>) -> Result<(), Box<dyn std::error::Error>> {
    const WIDTH: usize = 37;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let shape = vec![
        Dim::Symbolic(batch),
        Dim::Symbolic(sequence),
        Dim::Static(WIDTH),
    ];
    let other_shape = if vector_on_left.is_some() {
        nxrt_ir::static_shape([WIDTH])
    } else {
        shape.clone()
    };
    let x = graph.create_named_value("x", DataType::Float32, shape.clone());
    let other = graph.create_named_value("other", DataType::Float32, other_shape);
    let y = graph.create_named_value("y", DataType::Float32, shape);
    graph.set_inputs(vec![x, other]);
    graph.set_outputs(vec![y]);
    let add_inputs = if vector_on_left == Some(true) {
        vec![Some(other), Some(x)]
    } else {
        vec![Some(x), Some(other)]
    };
    graph.insert_node(Node::new(NodeId(0), "Add", add_inputs, vec![y]));
    let provider = strict_rocm_provider()?;
    let session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(provider.clone())
        .option("optimization", "none")
        .option("opset_conversion", "none")
        .build()?;
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.graph().nodes().len(), 1);
    let node = session.graph().nodes().values().next().unwrap();
    assert_eq!(node.op_type, PLUGIN_FUSED_OP);
    let artifact = node.runtime_artifact::<PluginPartitionArtifact>().unwrap();
    assert_eq!(artifact.kernel().registered_device_ordinal(), Some(0));
    let resident =
        provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Resident])?;
    let read = provider.prepare_resident_invocation(&session, &[PluginOutputDisposition::Host])?;
    for (b, s) in [(1, 1), (2, 5)] {
        let shape = [b, s, WIDTH];
        let other_shape = if vector_on_left.is_some() {
            &shape[2..]
        } else {
            &shape
        };
        let lhs: Vec<_> = (0..b * s * WIDTH).map(|i| (i as f32 - 40.) / 13.).collect();
        let rhs: Vec<_> = (0..other_shape.iter().product())
            .map(|i| (((i * 3 + i / WIDTH) % 29) as f32 - 11.) / 7.)
            .collect();
        let a = Tensor::from_f32(&shape, &lhs)?;
        let b_tensor = Tensor::from_f32(other_shape, &rhs)?;
        let extents = HashMap::from([(batch, b), (sequence, s)]);
        let a = resident.upload_input(0, a.as_bytes(), Some(&extents))?;
        let b_tensor = resident.upload_input(1, b_tensor.as_bytes(), Some(&extents))?;
        let args = || {
            vec![
                PluginDeviceInput::Resident(&a),
                PluginDeviceInput::Resident(&b_tensor),
            ]
        };
        let wrong = HashMap::from([(batch, b), (sequence, s + 1)]);
        let Err(error) = resident.run(args(), Some(&wrong)) else {
            panic!("wrong extents must not publish an output");
        };
        assert!(
            error
                .to_string()
                .contains("resident input must be a distinct completed"),
            "{error}"
        );
        let output = resident.run(args(), Some(&extents))?;
        let [PluginDeviceOutput::Resident(sum)] = output.as_slice() else {
            panic!("Add must produce resident device output");
        };
        let result = read.run(
            vec![
                PluginDeviceInput::Resident(sum),
                PluginDeviceInput::Resident(&b_tensor),
            ],
            Some(&extents),
        )?;
        let [PluginDeviceOutput::Host(actual)] = result.as_slice() else {
            panic!("expected only the final explicit readback");
        };
        let expected: Vec<_> = lhs
            .into_iter()
            .zip(rhs.into_iter().cycle())
            .flat_map(|(a, b)| ((a + b) + b).to_ne_bytes())
            .collect();
        assert_eq!(*actual, expected);
    }
    Ok(())
}
