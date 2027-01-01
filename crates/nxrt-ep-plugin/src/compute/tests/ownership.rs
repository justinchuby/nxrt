use super::*;

#[test]
fn ordered_compute_requires_live_direct_bindings_and_the_kernel_stream() {
    use nxrt_ep_api::kernel::OrderedDeviceKernel;
    use std::num::NonZeroUsize;

    struct Direct {
        workspace: bool,
    }

    impl Kernel for Direct {
        fn uses_workspace(&self) -> bool {
            self.workspace
        }
        fn ordered_device_dispatch(&self) -> Option<&dyn OrderedDeviceKernel> {
            Some(self)
        }
        fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
            panic!("admission must not execute")
        }
    }

    impl OrderedDeviceKernel for Direct {
        fn orders_on(&self, stream: NonZeroUsize) -> bool {
            stream.get() == 17
        }
        unsafe fn enqueue(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
            panic!("admission must not enqueue")
        }
    }

    let mut info = ExportedComputeInfo::new(
        vec![CompiledKernelEntry {
            kernel: Box::new(Direct { workspace: false }),
            num_inputs: 1,
            num_outputs: 1,
            output_dtypes: vec![DataType::Float32],
            absent_output_slots: Default::default(),
            shape_inference: ShapeInference::StaticOutputs(vec![vec![1]]),
            input_slots: vec![Some(0)],
        }],
        None,
    );
    // SAFETY: The live adapter owns its vtable. A null pointer is declined.
    let query = |info: &ExportedComputeInfo, stream| unsafe {
        ordered_device_compute(&info.vtable, stream)
    };
    assert_eq!(unsafe { ordered_device_compute(std::ptr::null(), 17) }, 0);
    assert_eq!(query(&info, 17), 0);
    info.inventory_node_run_state();
    assert_eq!(query(&info, 0), 0);
    assert_eq!(query(&info, 18), 0);
    assert_eq!(query(&info, 17), 1);
    assert!(info.ordered_device_kernel(|| None).is_none());
    assert!(!info.supports_fixed_device_graph_on(NonZeroUsize::new(17).unwrap()));
    {
        let _busy = info.execution.lock().unwrap();
        assert_eq!(query(&info, 17), 0);
    }
    info.set_host_accessible(true);
    assert!(
        info.ordered_device_kernel(|| panic!("host must skip discovery"))
            .is_none()
    );
    info.set_host_accessible(false);
    info.entries[0].input_slots[0] = None;
    assert_eq!(query(&info, 17), 0);
    info.entries[0].input_slots[0] = Some(0);
    info.entries[0].absent_output_slots.insert(0);
    assert_eq!(query(&info, 17), 0);
    info.entries[0].absent_output_slots.clear();
    info.entries[0].kernel = Box::new(Direct { workspace: true });
    assert_eq!(query(&info, 17), 0);
}

#[test]
fn aggregate_recording_refuses_mixed_or_ordinary_compute_entries() {
    use nxrt_ep_api::device_recording::{DeviceRecording, DeviceRecordingKernel};

    struct Recordable;
    impl Kernel for Recordable {
        fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
            panic!("compile-time admission must not execute")
        }

        fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
            Some(self)
        }
    }
    impl DeviceRecordingKernel for Recordable {
        fn begin_recording(
            &self,
            _: std::num::NonZeroUsize,
        ) -> nxrt_ep_api::Result<Box<dyn DeviceRecording>> {
            panic!("compile-time admission must not record")
        }

        unsafe fn record(
            &self,
            _: &mut dyn DeviceRecording,
            _: &[TensorView<'_>],
            _: &mut [TensorMut<'_>],
        ) -> nxrt_ep_api::Result<()> {
            panic!("compile-time admission must not record")
        }
    }
    let entry = |kernel: Box<dyn Kernel>| CompiledKernelEntry {
        kernel,
        num_inputs: 1,
        num_outputs: 1,
        output_dtypes: vec![DataType::Float32],
        absent_output_slots: Default::default(),
        shape_inference: ShapeInference::StaticOutputs(vec![vec![1]]),
        input_slots: Vec::new(),
    };
    let mut compiled = ExportedComputeInfo::new(vec![entry(Box::new(Recordable))], None);
    assert!(compiled.configure_device_recording(false).is_err());
    compiled.set_host_accessible(true);
    assert!(compiled.configure_device_recording(true).is_err());
    compiled.set_host_accessible(false);
    compiled.entries[0].absent_output_slots.insert(0);
    let error = compiled.configure_device_recording(true).unwrap_err();
    assert!(error.contains("entry 0 cannot participate"), "{error}");
    compiled.entries[0].absent_output_slots.clear();
    compiled.entries.push(entry(Box::new(DeviceKernelSizedMock {
        prepares: Arc::new(AtomicUsize::new(0)),
        materializes: Arc::new(AtomicUsize::new(0)),
    })));
    let error = compiled.configure_device_recording(true).unwrap_err();
    assert!(error.contains("entry 1 cannot participate"), "{error}");
    assert!(!compiled.device_recording);
    compiled.entries.pop();
    compiled.configure_device_recording(true).unwrap();
    assert!(compiled.device_recording);
}

#[test]
fn retained_pair_result_requires_distinct_equal_prior_geometry() {
    use nxrt_ep_api::device_recording::ReplayScratchSpec;
    let mut compiled = ExportedComputeInfo::new(
        vec![CompiledKernelEntry {
            kernel: Box::new(DeviceKernelSizedMock {
                prepares: Arc::new(AtomicUsize::new(0)),
                materializes: Arc::new(AtomicUsize::new(0)),
            }),
            num_inputs: 2,
            num_outputs: 1,
            output_dtypes: vec![DataType::Float32],
            absent_output_slots: Default::default(),
            shape_inference: ShapeInference::StaticOutputs(Vec::new()),
            input_slots: Vec::new(),
        }],
        None,
    );
    let routing = |rhs, output| SubgraphRouting {
        input_sources: vec![vec![NodeInputSource::Buffer(0), rhs]],
        output_sinks: vec![vec![output]],
        num_intermediate_buffers: 3,
    };
    compiled.set_routing(routing(
        NodeInputSource::Buffer(1),
        NodeOutputSink::Buffer(2),
    ));
    let gate = ReplayScratchSpec {
        slot: 0,
        source_input: 4,
        onnx_dtype: DataType::Float32.to_onnx(),
        trailing_width: 96,
    };
    let up = ReplayScratchSpec { slot: 1, ..gate };
    assert_eq!(
        compiled.replay_scratch_from_equal_prior_pair(0, &[gate, up], 96),
        Some(ReplayScratchSpec { slot: 2, ..gate })
    );
    for bad in [
        ReplayScratchSpec {
            source_input: 5,
            ..up
        },
        ReplayScratchSpec {
            trailing_width: 64,
            ..up
        },
        ReplayScratchSpec {
            onnx_dtype: DataType::Bool.to_onnx(),
            ..up
        },
    ] {
        assert!(
            compiled
                .replay_scratch_from_equal_prior_pair(0, &[gate, bad], 96)
                .is_none()
        );
    }
    for (rhs, output) in [
        (NodeInputSource::Buffer(0), NodeOutputSink::Buffer(2)),
        (NodeInputSource::Ort(1), NodeOutputSink::Buffer(2)),
        (NodeInputSource::Buffer(1), NodeOutputSink::Buffer(1)),
        (NodeInputSource::Buffer(1), NodeOutputSink::Ort(0)),
    ] {
        compiled.set_routing(routing(rhs, output));
        assert!(
            compiled
                .replay_scratch_from_equal_prior_pair(0, &[gate, up], 96)
                .is_none()
        );
    }
}

#[test]
fn retained_residual_pair_rejects_foreign_shapes_weights_and_output_aliases() {
    use nxrt_ep_api::device_recording::ReplayScratchSpec;
    let mut compiled = ExportedComputeInfo::new(
        vec![CompiledKernelEntry {
            kernel: Box::new(DeviceKernelSizedMock {
                prepares: Arc::new(AtomicUsize::new(0)),
                materializes: Arc::new(AtomicUsize::new(0)),
            }),
            num_inputs: 3,
            num_outputs: 2,
            output_dtypes: vec![DataType::Float32; 2],
            absent_output_slots: Default::default(),
            shape_inference: ShapeInference::StaticOutputs(Vec::new()),
            input_slots: Vec::new(),
        }],
        None,
    );
    let routing = |inputs, outputs| SubgraphRouting {
        input_sources: vec![inputs],
        output_sinks: vec![outputs],
        num_intermediate_buffers: 4,
    };
    let inputs = vec![
        NodeInputSource::Buffer(0),
        NodeInputSource::Buffer(1),
        NodeInputSource::Weight(0),
    ];
    let outputs = vec![NodeOutputSink::Buffer(2), NodeOutputSink::Buffer(3)];
    compiled.set_routing(routing(inputs.clone(), outputs.clone()));
    let lhs = ReplayScratchSpec {
        slot: 0,
        source_input: 4,
        onnx_dtype: DataType::Float32.to_onnx(),
        trailing_width: 64,
    };
    let rhs = ReplayScratchSpec { slot: 1, ..lhs };
    assert_eq!(
        compiled.replay_scratch_pair_from_two_prior_and_weight(0, &[lhs, rhs], 64),
        Some([2, 3].map(|slot| ReplayScratchSpec { slot, ..lhs }))
    );
    for foreign in [
        ReplayScratchSpec {
            source_input: 5,
            ..rhs
        },
        ReplayScratchSpec {
            trailing_width: 96,
            ..rhs
        },
        ReplayScratchSpec { slot: 0, ..rhs },
    ] {
        assert!(
            compiled
                .replay_scratch_pair_from_two_prior_and_weight(0, &[lhs, foreign], 64)
                .is_none()
        );
    }
    for foreign in [
        vec![
            NodeInputSource::Buffer(0),
            NodeInputSource::Buffer(0),
            NodeInputSource::Weight(0),
        ],
        vec![
            NodeInputSource::Buffer(0),
            NodeInputSource::Buffer(1),
            NodeInputSource::Ort(0),
        ],
    ] {
        compiled.set_routing(routing(foreign, outputs.clone()));
        assert!(
            compiled
                .replay_scratch_pair_from_two_prior_and_weight(0, &[lhs, rhs], 64)
                .is_none()
        );
    }
    for foreign in [
        vec![NodeOutputSink::Buffer(3), NodeOutputSink::Buffer(2)],
        vec![NodeOutputSink::Buffer(2), NodeOutputSink::Buffer(2)],
        vec![NodeOutputSink::Buffer(2), NodeOutputSink::Ort(0)],
    ] {
        compiled.set_routing(routing(inputs.clone(), foreign));
        assert!(
            compiled
                .replay_scratch_pair_from_two_prior_and_weight(0, &[lhs, rhs], 64)
                .is_none()
        );
    }
}

#[test]
fn retained_context_preserves_query_geometry_without_reusing_carry_sinks() {
    use nxrt_ep_api::device_recording::ReplayScratchSpec;
    let entry = |num_inputs, output_dtypes: Vec<DataType>| CompiledKernelEntry {
        kernel: Box::new(DeviceKernelSizedMock {
            prepares: Arc::new(AtomicUsize::new(0)),
            materializes: Arc::new(AtomicUsize::new(0)),
        }),
        num_inputs,
        num_outputs: output_dtypes.len(),
        output_dtypes,
        absent_output_slots: Default::default(),
        shape_inference: ShapeInference::StaticOutputs(Vec::new()),
        input_slots: Vec::new(),
    };
    let mut compiled = ExportedComputeInfo::new(
        vec![
            entry(
                6,
                vec![DataType::Float32, DataType::Float16, DataType::Float16],
            ),
            entry(2, vec![DataType::Float32]),
            entry(1, vec![DataType::Float32]),
        ],
        None,
    );
    let mut routing = SubgraphRouting {
        input_sources: vec![
            vec![
                NodeInputSource::Buffer(1),
                NodeInputSource::Ort(1),
                NodeInputSource::Ort(2),
                NodeInputSource::Buffer(0),
                NodeInputSource::Ort(3),
                NodeInputSource::Ort(4),
            ],
            vec![NodeInputSource::Buffer(2), NodeInputSource::Weight(0)],
            vec![NodeInputSource::Ort(5)],
        ],
        output_sinks: vec![
            vec![
                NodeOutputSink::Buffer(2),
                NodeOutputSink::Ort(1),
                NodeOutputSink::Ort(2),
            ],
            vec![NodeOutputSink::Ort(0)],
            vec![NodeOutputSink::Ort(3)],
        ],
        num_intermediate_buffers: 3,
    };
    compiled.set_routing(routing.clone());
    let mask = ReplayScratchSpec {
        slot: 0,
        source_input: 6,
        onnx_dtype: DataType::Bool.to_onnx(),
        trailing_width: 0,
    };
    let query = ReplayScratchSpec {
        slot: 1,
        source_input: 5,
        onnx_dtype: DataType::Float32.to_onnx(),
        trailing_width: 128,
    };
    let context = compiled
        .replay_scratch_before_carries(0, &[mask, query])
        .unwrap();
    assert_eq!(context, ReplayScratchSpec { slot: 2, ..query });
    assert_eq!(compiled.replay_boundary_pair(0, 4, 1), Some((3, 1)));
    assert_eq!(compiled.replay_boundary_pair(0, 5, 2), Some((4, 2)));
    assert_eq!(
        compiled.replay_boundary_source_for_weighted_result(1, &[mask, query, context]),
        Some(context)
    );
    assert_eq!(
        compiled.replay_terminal_weighted_result(1, &[mask, query, context]),
        Some((context, 0))
    );
    for bad_route in [
        {
            let mut bad = routing.clone();
            bad.input_sources[2][0] = NodeInputSource::OrtOutput(0);
            bad
        },
        {
            let mut bad = routing.clone();
            bad.output_sinks[0][1] = NodeOutputSink::Ort(0);
            bad
        },
    ] {
        compiled.set_routing(bad_route);
        assert!(
            compiled
                .replay_terminal_weighted_result(1, &[mask, query, context])
                .is_none()
        );
    }
    compiled.set_routing(routing.clone());
    assert!(
        compiled
            .replay_boundary_source_for_weighted_result(1, &[mask, query])
            .is_none()
    );
    routing.output_sinks[1] = vec![NodeOutputSink::Buffer(3)];
    routing.num_intermediate_buffers = 4;
    compiled.set_routing(routing.clone());
    assert_eq!(
        compiled.replay_scratch_from_prior(1, &[mask, query, context], Some((128, 64))),
        Some(ReplayScratchSpec {
            slot: 3,
            trailing_width: 64,
            ..context
        })
    );
    routing.output_sinks[1] = vec![NodeOutputSink::Ort(0)];
    routing.num_intermediate_buffers = 3;
    for bad in [
        vec![
            NodeOutputSink::Buffer(1),
            NodeOutputSink::Ort(1),
            NodeOutputSink::Ort(2),
        ],
        vec![
            NodeOutputSink::Buffer(2),
            NodeOutputSink::Ort(2),
            NodeOutputSink::Ort(2),
        ],
        vec![
            NodeOutputSink::Ort(0),
            NodeOutputSink::Ort(1),
            NodeOutputSink::Ort(2),
        ],
    ] {
        routing.output_sinks[0] = bad;
        compiled.set_routing(routing.clone());
        assert!(
            compiled
                .replay_scratch_before_carries(0, &[mask, query])
                .is_none()
        );
    }
    routing.input_sources[1][1] = NodeInputSource::Ort(0);
    compiled.set_routing(routing);
    assert!(
        compiled
            .replay_boundary_source_for_weighted_result(1, &[mask, query, context])
            .is_none()
    );
    assert!(
        compiled
            .replay_terminal_weighted_result(1, &[mask, query, context])
            .is_none()
    );
}

#[test]
fn retained_pair_and_consumer_require_exact_routed_scratch() {
    use nxrt_ep_api::device_recording::ReplayScratchSpec;
    let entry = |num_inputs, num_outputs| CompiledKernelEntry {
        kernel: Box::new(DeviceKernelSizedMock {
            prepares: Arc::new(AtomicUsize::new(0)),
            materializes: Arc::new(AtomicUsize::new(0)),
        }),
        num_inputs,
        num_outputs,
        output_dtypes: vec![DataType::Float32; num_outputs],
        absent_output_slots: Default::default(),
        shape_inference: ShapeInference::StaticOutputs(Vec::new()),
        input_slots: Vec::new(),
    };
    let mut compiled = ExportedComputeInfo::new(vec![entry(2, 2), entry(3, 1)], None);
    let mut routing = SubgraphRouting {
        input_sources: vec![
            vec![NodeInputSource::Ort(4), NodeInputSource::Weight(0)],
            vec![
                NodeInputSource::Buffer(0),
                NodeInputSource::Buffer(1),
                NodeInputSource::Buffer(2),
            ],
        ],
        output_sinks: vec![
            vec![NodeOutputSink::Buffer(1), NodeOutputSink::Buffer(2)],
            vec![NodeOutputSink::Buffer(3)],
        ],
        num_intermediate_buffers: 4,
    };
    compiled.set_routing(routing.clone());
    let [a, b] = compiled
        .replay_scratch_pair_from_weighted_input(0, 32)
        .unwrap();
    assert_eq!(
        [a, b],
        [1, 2].map(|slot| ReplayScratchSpec {
            slot,
            source_input: 4,
            onnx_dtype: DataType::Float32.to_onnx(),
            trailing_width: 32,
        })
    );
    let activation = ReplayScratchSpec {
        slot: 0,
        source_input: 1,
        trailing_width: 64,
        ..a
    };
    let prior = [activation, a, b];
    assert_eq!(
        compiled.replay_scratch_from_three_prior(1, &prior),
        Some((
            prior,
            ReplayScratchSpec {
                slot: 3,
                ..activation
            }
        ))
    );
    assert!(
        compiled
            .replay_scratch_from_three_prior(1, &prior[..2])
            .is_none()
    );
    for bad in [
        vec![NodeOutputSink::Buffer(2), NodeOutputSink::Buffer(1)],
        vec![NodeOutputSink::Buffer(1), NodeOutputSink::Ort(2)],
        vec![
            NodeOutputSink::Buffer(1),
            NodeOutputSink::Buffer(2),
            NodeOutputSink::Buffer(3),
        ],
    ] {
        routing.output_sinks[0] = bad;
        compiled.set_routing(routing.clone());
        assert!(
            compiled
                .replay_scratch_pair_from_weighted_input(0, 32)
                .is_none()
        );
    }
    routing.input_sources[1][2] = NodeInputSource::Buffer(1);
    compiled.set_routing(routing);
    assert!(
        compiled
            .replay_scratch_from_three_prior(1, &prior)
            .is_none()
    );
}

#[test]
fn retained_scratch_geometry_needs_certified_source_and_owned_weight() {
    use nxrt_ep_api::device_recording::ReplayScratchSpec;
    let entry = CompiledKernelEntry {
        kernel: Box::new(DeviceKernelSizedMock {
            prepares: Arc::new(AtomicUsize::new(0)),
            materializes: Arc::new(AtomicUsize::new(0)),
        }),
        num_inputs: 2,
        num_outputs: 1,
        output_dtypes: vec![DataType::Float32],
        absent_output_slots: Default::default(),
        shape_inference: ShapeInference::StaticOutputs(vec![vec![1, 2, 64]]),
        input_slots: Vec::new(),
    };
    let mut compiled = ExportedComputeInfo::new(vec![entry], None);
    let route = |source, scale| SubgraphRouting {
        input_sources: vec![vec![source, scale]],
        output_sinks: vec![vec![NodeOutputSink::Buffer(1)]],
        num_intermediate_buffers: 2,
    };
    let prior = ReplayScratchSpec {
        slot: 0,
        source_input: 10,
        onnx_dtype: DataType::Float32.to_onnx(),
        trailing_width: 64,
    };
    compiled.set_routing(route(
        NodeInputSource::Buffer(0),
        NodeInputSource::Weight(0),
    ));
    assert_eq!(
        compiled.replay_scratch_from_prior(0, &[prior], None),
        Some(ReplayScratchSpec { slot: 1, ..prior }),
    );
    assert_eq!(compiled.replay_scratch_from_prior(0, &[], None), None);
    assert_eq!(
        compiled.replay_scratch_from_prior(0, &[prior], Some((64, 96))),
        Some(ReplayScratchSpec {
            slot: 1,
            trailing_width: 96,
            ..prior
        }),
    );
    for widths in [(32, 96), (64, 0), (0, 96)] {
        assert_eq!(
            compiled.replay_scratch_from_prior(0, &[prior], Some(widths)),
            None
        );
    }
    for invalid in [
        ReplayScratchSpec { slot: 1, ..prior },
        ReplayScratchSpec {
            onnx_dtype: DataType::Bool.to_onnx(),
            ..prior
        },
    ] {
        assert_eq!(
            compiled.replay_scratch_from_prior(0, &[invalid], None),
            None
        );
    }
    compiled.set_routing(route(NodeInputSource::Buffer(0), NodeInputSource::Ort(1)));
    assert_eq!(compiled.replay_scratch_from_prior(0, &[prior], None), None);
    compiled.set_routing(route(
        NodeInputSource::OrtOutput(0),
        NodeInputSource::Weight(0),
    ));
    assert_eq!(compiled.replay_scratch_from_prior(0, &[prior], None), None);
}
