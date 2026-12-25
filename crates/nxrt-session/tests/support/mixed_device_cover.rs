use std::sync::Arc;

use nxrt_ep_api::SourceRegionClaim;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{
    Attribute, DataType, DeviceType, Dim, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
};
use nxrt_memory_api::Tier;
use nxrt_memory_governor::LeaseLedger;
use nxrt_session::{
    ExecutionProviderOrder, InferenceSession, PluginExecutionProvider, SessionError, Tensor,
};

#[allow(
    dead_code,
    reason = "The CUDA and ROCm test targets use different cover cases"
)]
pub enum CoverDiscovery {
    Selected,
    SelectedWithPrivateSymbol,
    Automatic,
    AutomaticWithPrivateSymbol,
}

/// # Safety
/// The test runner must supply the matching first-party Device plugin, whose
/// separate Compile calls retain independent compute infos on the same EP.
pub unsafe fn check(
    provider: Arc<PluginExecutionProvider>,
    ledger: Arc<LeaseLedger>,
    discovery: CoverDiscovery,
) -> Result<(), Box<dyn std::error::Error>> {
    let automatic = matches!(
        discovery,
        CoverDiscovery::Automatic | CoverDiscovery::AutomaticWithPrivateSymbol
    );
    let device_type = provider.spec().device_type();
    let mut source = Graph::new();
    source.set_opset_import("", 11);
    let x = source.create_named_value("x", DataType::Float32, static_shape([2]));
    let [expanded, a, root, difference, y, scale] =
        ["expanded", "a", "root", "difference", "y", "scale"]
            .map(|name| source.create_named_value(name, DataType::Float32, static_shape([1, 2])));
    source.set_initializer(
        scale,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![1, 2],
            [3_f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
        ))),
    );
    source.set_inputs(vec![x]);
    // Keep the Host-produced value public as well as an input to Device.
    source.set_outputs(if automatic {
        vec![y, root, x]
    } else {
        vec![y, root]
    });
    let mut unsqueeze = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    unsqueeze
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![0]));
    let first = [
        source.insert_node(unsqueeze),
        source.insert_node(Node::new(NodeId(0), "Abs", vec![Some(expanded)], vec![a])),
    ];
    let retained = source.insert_node(Node::new(
        NodeId(0),
        if automatic { "Neg" } else { "Sqrt" },
        vec![Some(a)],
        vec![root],
    ));
    let second = [
        source.insert_node(Node::new(
            NodeId(0),
            "Sub",
            vec![Some(a), Some(root)],
            vec![difference],
        )),
        source.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(difference), Some(scale)],
            vec![y],
        )),
    ];

    let limits = nxrt_loader::OnnxLoadLimits::default();
    let weights = Arc::new(nxrt_loader::WeightStore::new());
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let certified = Arc::new(provider.with_mixed_device_placement(64 << 10)?);
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())?
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let mut symbolic = source.clone();
    let extent = symbolic.intern_symbol("dynamic_width");
    // An exposed symbolic value cannot be transferred. Automatic discovery
    // can still admit a different cut that keeps the value private.
    symbolic
        .value_mut(a)
        .set_shape(vec![Dim::Static(1), Dim::Symbolic(extent)]);
    if automatic {
        // SAFETY: the hardware runner supplied the first-party plugin certified by the caller.
        if let Some(mut alternative) = unsafe {
            InferenceSession::try_from_device_regions(
                &symbolic,
                &weights,
                host.clone(),
                provider.clone(),
                64 << 10,
                &limits,
            )
        }? {
            let plan = alternative.heterogeneous_plan().unwrap();
            let owner = plan
                .partitions
                .iter()
                .find(|region| region.nodes.contains(&first[1]))
                .unwrap();
            assert!(owner.nodes.contains(&retained) && owner.nodes.contains(&second[0]));
            assert!(!plan.transfers.iter().any(|edge| edge.value == a));
            let input = Tensor::from_f32(&[2], &[-1., 4.])?;
            let outputs = alternative.run(&[("x", &input)])?;
            assert_eq!(outputs[0].to_vec_f32(), [6., 16.]);
            assert_eq!(outputs[1].to_vec_f32(), [-1., -4.]);
            assert_eq!(outputs[2].to_vec_f32(), input.to_vec_f32());
        }
    } else {
        let host_offers = SourceRegionClaim::query_with_retained_regions(
            host.as_ref(),
            &source,
            &resolver,
            None,
            &[&first, &second],
        )?;
        assert_eq!(host_offers.len(), 1);
        assert_eq!(host_offers[0].node_ids, [retained]);
        // SAFETY: the hardware runner supplied the first-party plugin certified by the caller.
        assert!(matches!(
            unsafe {
                InferenceSession::from_selected_device_regions(
                    &symbolic,
                    &weights,
                    host.clone(),
                    host_offers,
                    provider.clone(),
                    None,
                    64 << 10,
                    &limits,
                )
            },
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                if placement_summary.contains("(a)")
        ));
    }

    let private_extent = if matches!(
        discovery,
        CoverDiscovery::SelectedWithPrivateSymbol | CoverDiscovery::AutomaticWithPrivateSymbol
    ) {
        let extent = Dim::Symbolic(source.intern_symbol("private_expanded_width"));
        source
            .value_mut(expanded)
            .set_shape(vec![Dim::Static(1), extent]);
        Some(extent)
    } else {
        None
    };
    let mut cover = if automatic {
        let library = provider.library()?;
        let proposals = nxrt_ep_api::abi::StrictDeviceProbe::source_candidates(
            &source,
            Some(&resolver),
            library,
            provider.spec().registration(),
            None,
            None,
        )?;
        assert!(
            proposals
                .iter()
                .any(|claim| second.iter().all(|id| claim.node_ids.contains(id))),
            "proposal discovery should expose the weighted Device group"
        );
        if private_extent.is_none() {
            let proposal = proposals
                .iter()
                .find(|claim| claim.node_ids == [first[0]])
                .expect("provider discovery should offer the source Unsqueeze-11 before compatibility probing");
            assert_eq!(proposal.input_values, [x]);
            assert_eq!(proposal.output_values, [expanded]);
            assert!(
                !proposals
                    .iter()
                    .any(|claim| claim.node_ids.contains(&retained))
            );
            assert_eq!(ledger.used(Tier::Device), 0);
        }
        let cache = nxrt_ir::GraphViewCache::build(&source)?;
        let view = nxrt_ir::GraphView::new(&source, &cache);
        assert!(
            nxrt_ep_api::abi::OrtGraphView::new(&view)
                .query_plugin_capabilities(
                    library,
                    provider.spec().registration(),
                    Some(&resolver),
                    None,
                    None,
                )?
                .is_empty(),
            "ordinary strict GetCapability still declines the partially covered source"
        );
        // SAFETY: the hardware runner supplied the first-party plugin certified by the caller.
        unsafe {
            InferenceSession::try_from_device_regions(
                &source,
                &weights,
                host,
                provider.clone(),
                64 << 10,
                &limits,
            )
        }?
        .expect("the unsupported Host node requires a mixed Device cover")
    } else {
        let host_offers = SourceRegionClaim::query_with_retained_regions(
            host.as_ref(),
            &source,
            &resolver,
            None,
            &[&first, &second],
        )?;
        assert_eq!(host_offers.len(), 1);
        assert_eq!(host_offers[0].node_ids, [retained]);
        // SAFETY: the hardware runner supplied the first-party plugin certified by the caller.
        unsafe {
            InferenceSession::from_selected_device_regions(
                &source,
                &weights,
                host,
                host_offers,
                provider.clone(),
                None,
                64 << 10,
                &limits,
            )
        }?
    };
    let plan = cover.heterogeneous_plan().expect("mixed Device placement");
    if let Some(extent) = private_extent {
        assert_eq!(
            cover.graph().value(expanded).shape(),
            [Dim::Static(1), extent]
        );
    }
    assert_eq!(plan.node_placement[&retained], nxrt_ep_api::EpId(0));
    let prefix_on_host = plan.node_placement[&first[0]] == nxrt_ep_api::EpId(0);
    if automatic && private_extent.is_some() {
        let prefix = plan
            .partitions
            .iter()
            .find(|region| region.nodes.contains(&first[0]))
            .unwrap();
        assert!(prefix.nodes.contains(&first[1]));
        assert!(!plan.transfers.iter().any(|edge| edge.value == expanded));
    } else {
        assert_eq!(plan.partitions.len(), 3);
        assert!(
            first
                .into_iter()
                .all(|id| plan.node_placement[&id] == nxrt_ep_api::EpId(1))
        );
    }
    assert!(
        second
            .into_iter()
            .all(|id| plan.node_placement[&id] == nxrt_ep_api::EpId(1))
    );
    assert_eq!(plan.transfers.len(), 2);
    assert!(
        ledger.used(Tier::Device) > 0,
        "the governor owns the compiled Device weights"
    );
    let (a_from, a_to) = if prefix_on_host {
        (DeviceType::Cpu, device_type)
    } else {
        (device_type, DeviceType::Cpu)
    };
    assert!(plan.transfers.iter().any(|edge| edge.value == a
        && edge.from.device_type == a_from
        && edge.to.device_type == a_to));
    assert!(plan.transfers.iter().any(|edge| edge.value == root
        && edge.from.device_type == DeviceType::Cpu
        && edge.to.device_type == device_type));
    {
        let mut lane = cover.execution_lane();
        let cases = if automatic {
            [
                ([-1., 4.], [6., 16.], [-1., -4.]),
                ([9., -1.], [54., 4.], [-9., -1.]),
            ]
        } else {
            [
                ([-1., 4.], [0., 4.], [1., 2.]),
                ([9., -1.], [18., 0.], [3., 1.]),
            ]
        };
        for (input, expected, host_root) in cases {
            let input = Tensor::from_f32(&[2], &input)?;
            let outputs = lane.run(&[("x", &input)])?;
            assert_eq!(outputs.len(), if automatic { 3 } else { 2 });
            assert_eq!(outputs[0].shape, [1, 2]);
            assert_eq!(outputs[1].shape, [1, 2]);
            assert_eq!(outputs[0].to_vec_f32(), expected);
            assert_eq!(outputs[1].to_vec_f32(), host_root);
            if automatic {
                assert_eq!(outputs[2].shape, [2]);
                assert_eq!(outputs[2].to_vec_f32(), input.to_vec_f32());
            }
        }
    }
    drop(cover);
    if automatic {
        let builder = |provider: Arc<dyn nxrt_ep_api::ExecutionProvider>| {
            InferenceSession::builder()
                .model_graph(source.clone(), weights.clone())
                .execution_providers(ExecutionProviderOrder::new(provider))
        };
        assert!(
            builder(provider.clone()).build().is_err(),
            "a strict registration alone must not permit Host fallback"
        );
        let hetero_enabled = match std::env::var("NXRT_HETERO") {
            Ok(value) => matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on"
            ),
            Err(std::env::VarError::NotPresent) => true,
            Err(std::env::VarError::NotUnicode(_)) => false,
        };
        if private_extent.is_none() && hetero_enabled {
            let mut extended = source.clone();
            let rows = extended.intern_symbol("unused_rows");
            let unused =
                extended.create_named_value("unused", DataType::Float32, vec![rows.into()]);
            extended.add_input(unused);
            let mut mixed = builder(certified.clone())
                .model_graph(extended, weights.clone())
                .build()?;
            let plan = mixed
                .heterogeneous_plan()
                .expect("governed mixed placement");
            assert_eq!(mixed.graph().inputs(), [x, unused]);
            assert_eq!(plan.node_placement[&retained], nxrt_ep_api::EpId(0));
            assert_eq!(plan.node_placement[&second[1]], nxrt_ep_api::EpId(1));
            assert_eq!(plan.transfers.len(), 2);
            assert!(plan.transfers.iter().any(|edge| edge.value == a));
            assert!(plan.transfers.iter().any(|edge| edge.value == root));
            assert!(
                plan.partitions
                    .iter()
                    .all(|region| !region.inputs.contains(&unused))
            );
            let x = Tensor::from_f32(&[2], &[-1., 4.])?;
            assert!(
                mixed
                    .run(&[("x", &x)])
                    .unwrap_err()
                    .to_string()
                    .contains("missing required graph input 'unused'")
            );
            for rows in [2, 3] {
                let extra = Tensor::from_f32(&[rows], &vec![7.; rows])?;
                let outputs = mixed.run(&[("x", &x), ("unused", &extra)])?;
                assert_eq!(outputs[0].to_vec_f32(), [6., 16.]);
                assert_eq!(outputs[1].to_vec_f32(), [-1., -4.]);
                assert_eq!(outputs[2].to_vec_f32(), x.to_vec_f32());
            }
        }
        for preference in [Some(certified), None] {
            let needs_replacement_factory = preference.is_none();
            let ordinary = match preference {
                Some(certified) => builder(certified).build(),
                None => InferenceSession::builder()
                    .model_graph(source.clone(), weights.clone())
                    .device(nxrt_session::DevicePreference::Explicit {
                        device_type,
                        index: 0,
                    })
                    .build(),
            };
            if !hetero_enabled {
                assert!(ordinary.is_err(), "opt-out must keep strict placement");
                continue;
            }
            if needs_replacement_factory && private_extent.is_some() {
                assert!(
                    ordinary.is_err(),
                    "private symbols cannot authorize a replacement factory"
                );
                continue;
            }
            let mut mixed = ordinary?;
            let report = mixed
                .heterogeneous_placement_report()
                .expect("the ordinary session should adopt the complete compiled mixed cover");
            assert!(report.contains("2 cross-provider transfer(s)"), "{report}");
            assert_eq!(mixed.graph().opset_import(""), Some(11));
            // Device streams are opened on the run thread, not stored in the session.
            std::thread::spawn(move || {
                let x = Tensor::from_f32(&[2], &[-1., 4.]).unwrap();
                let ordinary = mixed.run(&[("x", &x)]).unwrap();
                assert_eq!(ordinary[0].to_vec_f32(), [6., 16.]);
                drop(ordinary);
                let mut lane = mixed.execution_lane();
                assert!(lane.run(&[]).is_err());
                let scoped = lane
                    .run_scoped_host_inputs(&[("x", x.borrow_host().unwrap())])
                    .unwrap();
                assert_eq!(scoped[0].to_vec_f32(), [6., 16.]);
                assert_eq!(scoped[1].to_vec_f32(), [-1., -4.]);
                assert_eq!(scoped[2].to_vec_f32(), x.to_vec_f32());
                assert_ne!(scoped[2].device_ptr(), x.device_ptr());
                drop(x);
                for (index, (input, expected, root)) in [
                    ([-1., 4.], [6., 16.], [-1., -4.]),
                    ([9., -1.], [54., 4.], [-9., -1.]),
                ]
                .into_iter()
                .enumerate()
                {
                    let input = Tensor::from_f32(&[2], &input).unwrap();
                    let outputs = if index == 0 {
                        lane.run(&[("x", &input)]).unwrap()
                    } else {
                        lane.run_host_inputs(&[("x", input.borrow_host().unwrap())])
                            .unwrap()
                    };
                    assert_eq!(lane.captured_device_sequence_count(), 0);
                    let [y, host, passthrough] = outputs.as_slice() else {
                        panic!("expected Device, Host, and passthrough outputs in source order");
                    };
                    assert_eq!(y.shape, [1, 2]);
                    assert_eq!(y.to_vec_f32(), expected);
                    assert_eq!(host.shape, [1, 2]);
                    assert_eq!(host.to_vec_f32(), root);
                    assert_eq!(passthrough.shape, [2]);
                    assert_eq!(passthrough.to_vec_f32(), input.to_vec_f32());
                    assert_eq!(scoped[2].to_vec_f32(), [-1., 4.]);
                }
            })
            .join()
            .unwrap();
        }
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while ledger.used(Tier::Device) != 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        ledger.used(Tier::Device),
        0,
        "Device cover owners must retire"
    );
    Ok(())
}
