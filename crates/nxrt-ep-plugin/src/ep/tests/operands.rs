use super::*;

#[test]
fn recording_zero_operand_proves_the_exact_owned_value_and_weight_slot() {
    use super::super::OwnedZeroOperand;
    use crate::compute::{NodeInputSource, NodeOutputSink, SubgraphRouting};
    use crate::graph_reader::BorrowedWeight;
    use nxrt_ir::{DataType, ValueId};

    let positions = ValueId(0);
    let zero = ValueId(1);
    let one = ValueId(2);
    let owned = [one, zero];
    let inputs = [Some(positions), Some(zero), Some(one)];
    let operand = OwnedZeroOperand::new(0, 1, &inputs, &owned).unwrap();
    let zero_bytes = 0i64.to_ne_bytes();
    let one_bytes = 1i64.to_ne_bytes();
    let weights = [
        BorrowedWeight {
            id: one,
            dtype: DataType::Int64,
            dims: vec![],
            bytes: &one_bytes,
        },
        BorrowedWeight {
            id: zero,
            dtype: DataType::Int64,
            dims: vec![],
            bytes: &zero_bytes,
        },
    ];
    let slot = operand.verify(&weights).unwrap();
    assert_eq!(slot, 1, "same shape/dtype does not identify an initializer");
    let mut routing = SubgraphRouting {
        input_sources: vec![vec![
            NodeInputSource::Ort(0),
            NodeInputSource::Weight(1),
            NodeInputSource::Weight(0),
        ]],
        output_sinks: vec![vec![NodeOutputSink::Ort(0)]],
        num_intermediate_buffers: 0,
    };
    operand.verify_route(&routing, slot).unwrap();
    for wrong in [NodeInputSource::Weight(0), NodeInputSource::Ort(1)] {
        routing.input_sources[0][1] = wrong;
        assert!(operand.verify_route(&routing, slot).is_err());
    }
    let wrong_operand = OwnedZeroOperand::new(0, 2, &inputs, &owned).unwrap();
    assert!(
        wrong_operand.verify(&weights).is_err(),
        "nonzero must refuse"
    );
    assert!(OwnedZeroOperand::new(0, 0, &inputs, &owned).is_err());
    assert!(
        OwnedZeroOperand::new(0, 1, &inputs, &[one]).is_err(),
        "overridable is not owned"
    );
    assert!(OwnedZeroOperand::new(0, 3, &inputs, &owned).is_err());
    assert!(
        operand.verify(&weights[..1]).is_err(),
        "missing bytes must refuse"
    );
    for (dtype, dims, bytes) in [
        (DataType::Int64, vec![1], &zero_bytes[..]),
        (DataType::Float64, vec![], &zero_bytes[..]),
        (DataType::Int64, vec![], &zero_bytes[..7]),
        (DataType::Int64, vec![], &[]),
    ] {
        assert!(
            operand
                .verify(&[BorrowedWeight {
                    id: zero,
                    dtype,
                    dims,
                    bytes
                }])
                .is_err()
        );
    }
}

#[test]
fn recorder_shape_requires_exact_ordinal_value_and_immutable_weight_route() {
    use super::super::OwnedShapeOperand;
    use crate::compute::{NodeInputSource, NodeOutputSink, SubgraphRouting};
    use crate::graph_reader::BorrowedWeight;
    use nxrt_ep_api::device_recording::{
        OWNED_I64_SHAPE_ELEMENT_LIMIT, OWNED_I64_SHAPE_OPERAND_LIMIT, OwnedI64Shape,
    };
    use nxrt_ir::ValueId;

    let expected = OwnedI64Shape {
        input: 1,
        value: ValueId(4),
        expected: vec![-1],
    };
    let twin = ValueId(5);
    let inputs = [Some(ValueId(0)), Some(expected.value), Some(twin)];
    let owned = [twin, expected.value];
    let require = |checks: &[OwnedI64Shape], owned: &[ValueId]| {
        OwnedShapeOperand::collect(0, checks, &inputs, owned)
    };
    let mut valid = require(std::slice::from_ref(&expected), &owned).unwrap();
    let operand = valid.pop().unwrap();
    let bytes = (-1_i64).to_ne_bytes();
    let mut weights = [
        BorrowedWeight {
            id: twin,
            dtype: DataType::Int64,
            dims: vec![1],
            bytes: &bytes,
        },
        BorrowedWeight {
            id: expected.value,
            dtype: DataType::Int64,
            dims: vec![1],
            bytes: &bytes,
        },
    ];
    let slot = operand.verify(&weights).unwrap();
    assert_eq!(slot, 1);
    assert!(operand.verify(&weights[..1]).is_err());
    let mut routing = SubgraphRouting {
        input_sources: vec![vec![
            NodeInputSource::Ort(0),
            NodeInputSource::Weight(1),
            NodeInputSource::Weight(0),
        ]],
        output_sinks: vec![vec![NodeOutputSink::Ort(0)]],
        num_intermediate_buffers: 0,
    };
    operand.target.verify_route(&routing, slot).unwrap();
    for source in [NodeInputSource::Weight(0), NodeInputSource::Ort(1)] {
        routing.input_sources[0][1] = source;
        assert!(operand.target.verify_route(&routing, slot).is_err());
    }
    assert!(
        require(
            &[OwnedI64Shape {
                value: twin,
                ..expected.clone()
            }],
            &owned
        )
        .is_err()
    );
    assert!(
        require(
            &[OwnedI64Shape {
                input: 2,
                ..expected.clone()
            }],
            &owned
        )
        .is_err()
    );
    assert!(require(std::slice::from_ref(&expected), &[twin]).is_err());
    assert!(require(&[expected.clone(), expected.clone()], &owned).is_err());
    assert!(
        require(
            &vec![expected.clone(); OWNED_I64_SHAPE_OPERAND_LIMIT + 1],
            &owned
        )
        .is_err()
    );
    for (dtype, dims, bytes) in [
        (DataType::Int64, vec![], bytes.as_slice()),
        (DataType::Int64, vec![1], &[0; 8][..]),
        (DataType::Int64, vec![1], &bytes[..7]),
        (DataType::Uint64, vec![1], bytes.as_slice()),
    ] {
        weights[1] = BorrowedWeight {
            id: expected.value,
            dtype,
            dims,
            bytes,
        };
        assert!(operand.verify(&weights).is_err());
    }
    let vector = OwnedI64Shape {
        expected: vec![0, 0, 3, 5],
        ..expected.clone()
    };
    let check = require(&[vector], &owned).unwrap().pop().unwrap();
    for (contents, valid) in [([0_i64, 0, 3, 5], true), ([0, 0, 5, 3], false)] {
        let bytes = contents
            .into_iter()
            .flat_map(i64::to_ne_bytes)
            .collect::<Vec<_>>();
        let weight = BorrowedWeight {
            id: expected.value,
            dtype: DataType::Int64,
            dims: vec![4],
            bytes: &bytes,
        };
        assert_eq!(check.verify(&[weight]).is_ok(), valid);
    }
    assert!(
        require(
            &[OwnedI64Shape {
                expected: vec![0; OWNED_I64_SHAPE_ELEMENT_LIMIT + 1],
                ..expected
            }],
            &owned
        )
        .is_err()
    );
}

#[test]
fn ordinary_gather_compile_keeps_an_owned_nonzero_index() {
    use super::super::*;
    use nxrt_ir::{Graph, Node, NodeId, TensorData, WeightRef, static_shape};

    let mut graph = Graph::new();
    graph.ensure_opset_import("", 13);
    let positions = graph.create_named_value("positions", DataType::Int64, static_shape([1, 2]));
    let index = graph.create_named_value("index", DataType::Int64, static_shape([]));
    let start = graph.create_named_value("start", DataType::Int64, static_shape([1]));
    graph.add_input(positions);
    graph.add_output(start);
    graph.set_initializer(
        index,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![],
            1i64.to_le_bytes().to_vec(),
        ))),
    );
    let mut gather = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(positions), Some(index)],
        vec![start],
    );
    gather.version = Some(13);
    gather
        .attributes
        .insert("axis".into(), nxrt_ir::Attribute::Int(1));
    graph.insert_node(gather);
    nxrt_ep_api::abi::with_ort_graph(&graph, |api, mut projected| {
        // SAFETY: this Native host API is process-static and the graph is live
        // throughout Compile. Release only this invocation's returned info.
        unsafe {
            crate::status::set_host_api(api);
            let mut ep = ExportedEp::new(Box::new(
                nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
            ));
            ep.device_initializer_ownership = crate::factory::DeviceInitializerOwnership::Provider;
            let raw = ptr::from_mut(&mut ep).cast::<ort::OrtEp>();
            let mut info = ptr::null_mut();
            let status = ep_compile(
                raw,
                &mut projected,
                ptr::null_mut(),
                1,
                &mut info,
                ptr::null_mut(),
            );
            nxrt_ep_api::abi::check_host_status(
                std::path::Path::new("ordinary Gather"),
                "Compile",
                status,
            )
            .unwrap();
            let compiled = ExportedComputeInfo::from_callback(info).unwrap();
            assert!(!compiled.device_recording);
            assert_eq!(compiled.entries.len(), 1);
            let constant = compiled.weights.view(0).unwrap();
            assert_eq!(*constant.data_ptr::<i64>(), 1);
            ep_release_node_compute_infos(raw, &mut info, 1);
        }
    })
    .unwrap();
}
