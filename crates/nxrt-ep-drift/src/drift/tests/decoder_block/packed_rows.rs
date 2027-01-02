use super::*;

pub(super) fn packed_grouped_graph(
    tokens: usize,
    swiglu: bool,
    local_topk: bool,
    format: nxrt_ir::dequantize_packed::Format,
    [groups, columns, depth]: [usize; 3],
) -> nxrt_ir::Graph {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let selections = 4 / tokens;
    let (block, bytes) = format.block();
    let packed_shape = [groups * columns * (depth / block) * bytes];
    let bank_shape = [groups, columns, depth];
    let output_shape = [tokens, selections, columns];
    let x = graph.create_value(DataType::Float32, static_shape([tokens, depth]));
    let bank = graph.create_value(DataType::Uint8, static_shape(packed_shape));
    let routes = graph.create_value(DataType::Int64, static_shape([tokens, selections]));
    let decoded = graph.create_value(DataType::Float32, static_shape(bank_shape));
    let output = graph.create_value(DataType::Float32, static_shape(output_shape));
    for id in [x, bank] {
        graph.add_input(id);
    }
    let route_input = if local_topk {
        assert_eq!((tokens, selections), (2, 2));
        let scores = graph.create_value(DataType::Float32, static_shape([tokens, groups]));
        let selected = graph.create_value(DataType::Float32, static_shape([tokens, selections]));
        let k = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            k,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    (selections as i64).to_le_bytes().to_vec(),
                )
                .into(),
            ),
        );
        graph.insert_node(Node::new(
            NodeId(6),
            "TopK",
            vec![Some(scores), Some(k)],
            vec![selected, routes],
        ));
        scores
    } else {
        routes
    };
    graph.add_input(route_input);
    graph.add_output(output);
    let gate = if swiglu {
        graph.create_value(DataType::Float32, static_shape(output_shape))
    } else {
        output
    };
    let mut decode = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(bank)],
        vec![decoded],
    );
    decode
        .attributes
        .insert("format".into(), Attribute::String(format.name().into()));
    decode.attributes.insert(
        "shape".into(),
        Attribute::Ints(bank_shape.map(|dim| dim as i64).to_vec()),
    );
    graph.insert_node(decode.clone());
    let mut project = Node::new(
        NodeId(1),
        "GroupedMatMul",
        vec![Some(x), Some(decoded), Some(routes)],
        vec![gate],
    );
    project
        .attributes
        .insert("transB".into(), Attribute::Int(1));
    graph.insert_node(project.clone());
    if swiglu {
        let up_bank = graph.create_value(DataType::Uint8, static_shape(packed_shape));
        let up_decoded = graph.create_value(DataType::Float32, static_shape(bank_shape));
        let up = graph.create_value(DataType::Float32, static_shape(output_shape));
        let activated = graph.create_value(DataType::Float32, static_shape(output_shape));
        graph.add_input(up_bank);
        decode.set_id(NodeId(2));
        decode.set_inputs(vec![Some(up_bank)]);
        decode.set_outputs(vec![Some(up_decoded)]);
        graph.insert_node(decode);
        project.set_id(NodeId(3));
        project.set_inputs(vec![Some(x), Some(up_decoded), Some(routes)]);
        project.set_outputs(vec![Some(up)]);
        graph.insert_node(project);
        if local_topk {
            graph.insert_node(Node::new(
                NodeId(4),
                "SwiGLU",
                vec![Some(gate), Some(up)],
                vec![output],
            ));
        } else {
            graph.insert_node(Node::new(
                NodeId(4),
                "Swish",
                vec![Some(gate)],
                vec![activated],
            ));
            graph.insert_node(Node::new(
                NodeId(5),
                "Mul",
                vec![Some(activated), Some(up)],
                vec![output],
            ));
        }
    }
    graph
}

pub(super) fn retain_expert_dequantize(graph: &mut nxrt_ir::Graph) -> anyhow::Result<()> {
    use anyhow::Context;
    use nxrt_ir::{NodeId, dequantize_packed::Metadata, gguf_functions::PackedDequantize};

    let mut call = graph.node(NodeId(0)).clone();
    let metadata = Metadata::from_node(&call).map_err(anyhow::Error::msg)?;
    let declaration = PackedDequantize {
        format: metadata.format(),
        shape: call.attr("shape").unwrap().as_ints().unwrap().to_vec(),
        output_dtype: metadata.dtype(),
    }
    .function()
    .context("build the canonical retained expert dequantization")?;
    let function = nxrt_loader::build_model_function(&declaration, None, Default::default())?;
    call.set_domain(&declaration.domain);
    call.op_type = declaration.name;
    call.overload = declaration.overload;
    call.attributes.clear();
    graph.set_opset_import(call.domain(), 1);
    graph.replace_node(call.id(), call);
    graph.model_functions.insert(function.key(), function);
    graph.refresh_model_function_specializations();
    assert!(
        graph
            .node(NodeId(0))
            .verified_function_specialization()
            .is_some()
    );
    Ok(())
}

pub(super) fn check_whole_graph_packed_expert_routes(
    graph: &nxrt_ir::Graph,
    tokens: usize,
    swiglu: bool,
    local_topk: bool,
) -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), graph)?;

    assert!(
        crate::drift::graph::admits_source(graph),
        "{}",
        crate::drift::graph::diagnose_source_rejection(graph)
    );
    let selections = 4 / tokens;
    let mut packed = [0u8; 576];
    for (block, first_code) in packed.chunks_exact_mut(144).zip([2, 3, 5, 7]) {
        block[..2].copy_from_slice(&[0, 0x3c]); // FP16 delta = 1.
        block[2..4].copy_from_slice(&[0, 0x3c]); // FP16 minimum = 1.
        block[4] = 1; // First sub-block scale.
        block[12] = 0x13; // Sub-block four has scale 3 and offset 1.
        block[16] = first_code;
        block[80] = first_code;
    }
    let mut up_weights = packed;
    for block in up_weights.chunks_exact_mut(144) {
        block[16] = 1;
        block[80] = 1;
    }
    let mut activation = [0_f32; 512];
    activation[0] = 1.0;
    activation[128] = 1.0;
    activation[256] = 2.0;
    activation[384] = 2.0;
    let activation_shape = [tokens, 256];
    let route_shape = [tokens, selections];
    let route_strides = [selections as i64, 1];
    let scores = [0_f32, 1., 1., 0.];
    let run = |indices: &[i64; 4], result: &mut [f32; 8]| {
        let cpu = DeviceId::cpu();
        let mut inputs = vec![
            TensorView::new(
                DevicePtr(activation.as_ptr().cast()),
                DataType::Float32,
                &activation_shape,
                &[256, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(packed.as_ptr().cast()),
                DataType::Uint8,
                &[576],
                &[1],
                cpu,
            ),
            TensorView::new(
                if local_topk {
                    DevicePtr(scores.as_ptr().cast())
                } else {
                    DevicePtr(indices.as_ptr().cast())
                },
                if local_topk {
                    DataType::Float32
                } else {
                    DataType::Int64
                },
                &route_shape,
                &route_strides,
                cpu,
            ),
        ];
        if swiglu {
            inputs.push(TensorView::new(
                DevicePtr(up_weights.as_ptr().cast()),
                DataType::Uint8,
                &[576],
                &[1],
                cpu,
            ));
        }
        kernel.execute(
            &inputs,
            &mut [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &[tokens, selections, 2],
                &[(selections * 2) as i64, 2, 1],
                cpu,
            )],
        )
    };
    let mut result = [0_f32; 8];
    if !local_topk {
        for invalid in [2, -1, 1_i64 << 32] {
            let error = run(&[1, 0, 0, invalid], &mut result).unwrap_err();
            assert!(error.to_string().contains("expert bank"), "{error}");
            assert_eq!(result, [0.; 8]);
        }
    }
    run(&[1, 0, 0, 1], &mut result)?;
    for (i, (actual, gate)) in result
        .into_iter()
        .zip([5_f32, 7., 2., 3., 2., 3., 5., 7.])
        .enumerate()
    {
        let input = (1 + i / (2 * selections)) as f32;
        let gate = (4. * gate - 1.) * input;
        let expected = if swiglu {
            gate / (1. + (-gate).exp()) * (3. * input)
        } else {
            gate
        };
        assert!(
            (actual - expected).abs() < 2e-5,
            "SwiGLU={swiglu}, lane {i}: {actual} != {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_packed_row_gather() -> anyhow::Result<()> {
    use std::sync::Arc;

    use crate::drift::row_host::{RowHost, test_storage::GovernedHost};
    use nxrt_ep_api::{
        DevicePtr, DevicePtrMut, ExecutionProvider, GraphKernelScope, Kernel, TensorMut,
        TensorView,
        resources::{
            ExecutionResources, KernelExecutionContext, NativeResourceLease, ResourceBinding,
            ResourceClass, ResourceGrant, ResourceScope,
        },
    };
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Dim, Node, NodeId, RUNTIME_DOMAIN, TensorData, WeightRef,
        static_shape,
    };
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{AllocationRegistry, LeaseLedger, MemoryLedger};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    graph.set_opset_import(RUNTIME_DOMAIN, 1);
    let bank = graph.create_value(DataType::Uint8, static_shape([288]));
    let indices = graph.create_value(DataType::Int64, static_shape([2]));
    let rows = graph.create_value(DataType::Float32, static_shape([2, 32]));
    let repeated = graph.create_value(DataType::Float32, static_shape([4, 32]));
    let output = graph.create_value(DataType::Float32, static_shape([4, 32]));
    let repeats = graph.create_value(DataType::Int64, static_shape([2]));
    graph.set_initializer(
        repeats,
        nxrt_ir::WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Int64,
            vec![2],
            [2_i64, 1].into_iter().flat_map(i64::to_le_bytes).collect(),
        ))),
    );
    graph.add_input(bank);
    graph.add_input(indices);
    graph.add_output(output);
    let mut gather = Node::new(
        NodeId(0),
        "DequantizePackedGather",
        vec![Some(bank), Some(indices)],
        vec![rows],
    );
    gather.set_domain(RUNTIME_DOMAIN);
    gather.version = Some(1);
    gather.attributes.insert(
        "format".into(),
        Attribute::String(nxrt_ir::dequantize_packed::Format::Q4_0.name().into()),
    );
    gather
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![16, 32]));
    let gather = graph.insert_node(gather);
    graph.insert_node(Node::new(
        NodeId(2),
        "Tile",
        vec![Some(rows), Some(repeats)],
        vec![repeated],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(repeated)],
        vec![output],
    ));
    let prepare = |graph: &nxrt_ir::Graph, compiler| {
        crate::drift::graph::prepare_partition(backend.primitive_api.clone(), graph, 144, compiler)
    };
    let direct = prepare(&graph, None)?;

    let mut packed = [0u8; 288];
    for (row, code) in packed
        .chunks_exact_mut(18)
        .zip([0x99; 15].into_iter().chain([0xBB]))
    {
        row[..2].copy_from_slice(&[0, 0x3c]); // FP16 scale = 1.
        row[2..].fill(code);
    }
    let cpu = DeviceId::cpu();
    let run = |kernel: &dyn Kernel,
               routes: Option<&[i64; 2]>,
               result: &mut [f32; 128],
               resources: Option<&ExecutionResources>| {
        let mut inputs = vec![TensorView::new(
            DevicePtr(packed.as_ptr().cast()),
            DataType::Uint8,
            &[288],
            &[1],
            cpu,
        )];
        if let Some(routes) = routes {
            inputs.push(TensorView::new(
                DevicePtr(routes.as_ptr().cast()),
                DataType::Int64,
                &[2],
                &[1],
                cpu,
            ));
        }
        kernel.execute_in_context(
            &inputs,
            &mut [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &[4, 32],
                &[32, 1],
                cpu,
            )],
            KernelExecutionContext::new(None, resources),
        )
    };
    let check = |kernel: &dyn Kernel, offset: i64, resources: Option<&ExecutionResources>| {
        let mut result = [f32::NAN; 128];
        for invalid in [-17, 16, 1_i64 << 32] {
            let error = run(
                kernel,
                Some(&[-offset, invalid - offset]),
                &mut result,
                resources,
            )
            .unwrap_err();
            // Only compact host selection reports the actual offending index.
            assert!(
                error
                    .to_string()
                    .contains(&format!("index {invalid} is outside the packed row table")),
                "{error}"
            );
            assert!(result.iter().all(|lane| lane.is_nan()));
        }
        for (routes, [first, second]) in [([-1, 0], [-3., -1.]), ([0, -1], [-1., -3.])] {
            run(
                kernel,
                Some(&routes.map(|index| index - offset)),
                &mut result,
                resources,
            )?;
            assert_eq!(&result[..32], &[first; 32]);
            assert_eq!(&result[32..64], &[second; 32]);
            assert_eq!(&result[..64], &result[64..]);
        }
        Ok::<_, nxrt_ep_api::EpError>(())
    };
    check(direct.as_ref(), 0, None)?;
    let mut derived = graph.clone();
    let offset = derived.create_value(DataType::Int64, static_shape([]));
    derived.set_initializer(
        offset,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 1_i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let computed = derived.create_value(DataType::Int64, static_shape([2]));
    derived.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(indices), Some(offset)],
        vec![computed],
    ));
    let changed = derived
        .node(gather)
        .clone()
        .with_inputs(vec![Some(bank), Some(computed)]);
    derived.replace_node(gather, changed);
    let manager = AllocationRegistry::new()?;
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let host = Arc::new(RowHost::new(Arc::new(GovernedHost::new(&manager, books)?)));
    let domain = host.resource_domain().expect("governed host");
    struct ReadOnlyRowScope {
        marker: Box<u8>,
        grant: ResourceGrant,
    }
    // SAFETY: this test binding only reads its immutable marker, whose
    // allocation is owned by the lease and drops before its exact grant.
    unsafe impl NativeResourceLease for ReadOnlyRowScope {
        fn binding(&self) -> ResourceBinding {
            ResourceBinding([89; 16])
        }
        fn target_device(&self) -> DeviceId {
            DeviceId::cpu()
        }
        fn funding(&self) -> &ResourceGrant {
            &self.grant
        }
        fn native_handle(&self) -> std::ptr::NonNull<std::ffi::c_void> {
            std::ptr::NonNull::from(self.marker.as_ref()).cast()
        }
    }
    let scope = ResourceScope::new(Box::new(ReadOnlyRowScope {
        marker: Box::new(19),
        grant: domain
            .funding(DeviceKey::HOST)?
            .reserve(ResourceClass::StepWorkspace, 1)?,
    }))?;
    let binding = scope.slot();
    let identity = scope.identity();
    let resources = Arc::new(ExecutionResources::new(domain.clone(), vec![scope])?);
    let make_compiler = || crate::drift::RowIndexCompiler {
        compiler: Arc::new(nxrt_executor::NativeGraphCompiler::default()),
        host: host.clone(),
        execution_resources: Some(resources.clone()),
        scope: GraphKernelScope::Unscoped,
    };
    let concrete = prepare(&derived, Some(make_compiler()))?;
    let another_envelope = resources
        .with_initializer_sources(nxrt_loader::WeightStore::new().retained_external_mappings())?;
    assert_eq!(another_envelope.require(binding)?.identity(), identity);
    let mut untouched = [f32::NAN; 128];
    let error = run(
        concrete.as_ref(),
        Some(&[-2, -1]),
        &mut untouched,
        Some(&another_envelope),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("resource envelope differs"),
        "{error}"
    );
    assert!(untouched.iter().all(|value| value.is_nan()));
    check(concrete.as_ref(), 1, Some(&resources))?;
    let route_count = derived.intern_symbol("route_count");
    derived
        .value_mut(indices)
        .set_shape(vec![Dim::Symbolic(route_count)]);
    let symbolic = prepare(&derived, Some(make_compiler()))?;
    check(symbolic.as_ref(), 1, Some(&resources))?;
    assert_eq!(resources.require(binding)?.identity(), identity);
    assert_eq!(manager.snapshot()?.external_capacities.len(), 1);
    drop(symbolic);
    drop(concrete);
    assert!(manager.snapshot()?.allocations.is_empty());

    graph.remove_input(1);
    for (constant, window) in [([-1_i64, 14], Some((144..288, 8))), ([-1, 0], None)] {
        graph.set_initializer(
            indices,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![2],
                    constant.into_iter().flat_map(i64::to_le_bytes).collect(),
                )
                .into(),
            ),
        );
        assert_eq!(
            crate::drift::graph::static_packed_gather_window(&graph, bank, 144),
            window
        );
        let kernel = prepare(&graph, None)?;
        let mut result = [f32::NAN; 128];
        run(kernel.as_ref(), None, &mut result, None)?;
        assert_eq!(&result[..32], &[-3.; 32]);
        assert_eq!(&result[32..64], &[-1.; 32]);
        assert_eq!(&result[..64], &result[64..]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_causal_conv_normalizes_two_parts_and_preserves_history() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, Node, NodeId, ValueId};

    let device = metal_device()?;
    let mut builder = device.builder()?;
    let width = crate::causal_conv::NORMALIZATION_HEAD_WIDTH as usize;
    let channels = 4 * width + 4;
    let flat = |count| Tensor::new([1, 1, 1, count as i32], Scalar::F32);
    let x = builder.input(flat(channels)?)?;
    let weights = builder.input(Tensor::new([1, 1, channels as i32, 4], Scalar::F32)?)?;
    let past = builder.input(flat(3 * channels)?)?;
    let mut node = Node::new(
        NodeId(0),
        "CausalConvWithState",
        vec![Some(ValueId(0)), Some(ValueId(1)), None, Some(ValueId(2))],
        vec![ValueId(3), ValueId(4)],
    );
    node.attributes
        .insert("activation".into(), Attribute::String(b"silu".to_vec()));
    let spec = crate::causal_conv::Spec::parse(&node, 29)?;
    let outputs = spec.emit_graph(
        &mut builder,
        &[Some(x), Some(weights), None, Some(past)],
        &[
            vec![1, channels, 1],
            vec![channels, 1, 4],
            vec![],
            vec![1, channels, 3],
        ],
        Some([[2, width as i32], [2, width as i32], [1, 4]]),
        false,
        Some([0.25_f32.to_bits(), 0.5_f32.to_bits()]),
    )?;
    let executable = builder.compile(&outputs)?;
    let x: Vec<_> = (0..channels)
        .map(|i| (i % 19) as f32 / 16.0 - 0.5)
        .collect();
    let history: Vec<_> = (0..3 * channels)
        .map(|i| (i % 11) as f32 / 24.0 - 0.1)
        .collect();
    let mut buffers = vec![
        x,
        [0.25, -0.5, 0.75, 1.0].repeat(channels),
        history,
        vec![0.0; 2 * width],
        vec![0.0; 2 * width],
        vec![0.0; 4],
        vec![0.0; channels * 3],
    ];
    host_run(&executable, &mut buffers, &[0, 1, 2], &[3, 4, 5, 6])?;
    let convolved: Vec<_> = buffers[2]
        .chunks_exact(3)
        .zip(&buffers[0])
        .map(|(past, x)| {
            let total = 0.25 * past[0] - 0.5 * past[1] + 0.75 * past[2] + x;
            total / (1.0 + (-total).exp())
        })
        .collect();
    for (head, row) in convolved[..4 * width].chunks_exact(width).enumerate() {
        let epsilon = if head < 2 { 0.25 } else { 0.5 };
        let divisor = (row.iter().map(|x| x * x).sum::<f32>() + epsilon).sqrt();
        let offset = (head % 2) * width;
        let actual = &buffers[3 + head / 2][offset..offset + width];
        for (&value, &result) in row.iter().zip(actual) {
            assert!((value / divisor - result).abs() < 2e-6);
        }
    }
    for (&expected, &actual) in convolved[4 * width..].iter().zip(&buffers[5]) {
        assert!((expected - actual).abs() < 2e-6);
    }
    for (channel, result) in buffers[6].chunks_exact(3).enumerate() {
        let start = channel * 3;
        assert_eq!(
            result,
            [
                buffers[2][start + 1],
                buffers[2][start + 2],
                buffers[0][channel]
            ]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_causal_conv_state_stays_on_device() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    for (length, has_initial_state) in [(1, false), (1, true), (2, false), (2, true)] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_value(DataType::Float32, static_shape([1, 1, length]));
        let next = graph.create_value(DataType::Float32, static_shape([1, 1, length]));
        let weight = graph.create_value(DataType::Float32, static_shape([1, 1, 3]));
        let with_prefix = length == 1 && has_initial_state;
        let x_input = if with_prefix {
            let wide = graph.create_value(DataType::Float32, static_shape([1, 1, 3]));
            let sliced = graph.create_value(DataType::Float32, static_shape([1, 1, 1]));
            let mut inputs = vec![Some(wide)];
            for item in [0_i64, 1, -1] {
                let id = graph.create_value(DataType::Int64, static_shape([1]));
                graph.set_initializer(
                    id,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        vec![1],
                        item.to_le_bytes().to_vec(),
                    ))),
                );
                inputs.push(Some(id));
            }
            graph.insert_node(Node::new(NodeId(2), "Slice", inputs, vec![sliced]));
            let mut transpose = Node::new(NodeId(3), "Transpose", vec![Some(sliced)], vec![x]);
            transpose
                .attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
            graph.insert_node(transpose);
            wide
        } else {
            x
        };
        for id in [x_input, next, weight] {
            graph.add_input(id);
        }
        let past = has_initial_state.then(|| {
            let id = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
            graph.add_input(id);
            id
        });
        let y = graph.create_value(DataType::Float32, static_shape([1, 1, length]));
        let state = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let y_next = graph.create_value(DataType::Float32, static_shape([1, 1, length]));
        let state_next = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
        for (index, (chunk, prior, output, present)) in
            [(x, past, y, state), (next, Some(state), y_next, state_next)]
                .into_iter()
                .enumerate()
        {
            let mut node = Node::new(
                NodeId(index as u32),
                "CausalConvWithState",
                vec![Some(chunk), Some(weight), None, prior],
                vec![output, present],
            );
            node.attributes.insert("dilation".into(), Attribute::Int(2));
            graph.insert_node(node);
        }
        for id in [y, y_next, state_next] {
            graph.add_output(id);
        }
        #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
        let graph = if with_prefix {
            crate::drift::graph::replay::planned(graph, "ConvInputPrefix")?
        } else {
            graph
        };
        let mut values = vec![
            if with_prefix {
                vec![1., 1000., -1000.]
            } else {
                [1., 2.][..length].to_vec()
            },
            [3., 4.][..length].to_vec(),
            vec![1., 2., 3.],
            vec![10., 20., 30., 40.],
            vec![0.; length],
            vec![0.; length],
            vec![0.; 4],
            vec![0.; 4],
        ];
        let inputs = if has_initial_state {
            &[0, 1, 2, 3][..]
        } else {
            &[0, 1, 2][..]
        };
        let mut graph = graph;
        for publish in [false, true] {
            let ports = if publish {
                // Reload assigns fresh value IDs. Publish the first convolution's
                // state from this graph, even when the source IDs were compacted.
                let first = graph.value(graph.outputs()[0]).producer().unwrap();
                let middle = graph.node(first).outputs()[1].unwrap();
                assert_ne!(middle, graph.outputs()[2]);
                graph.add_output(middle);
                &[4, 5, 6, 7][..]
            } else {
                &[4, 5, 6][..]
            };
            for v in &mut values[4..] {
                v.fill(f32::NAN);
            }
            let executable = crate::drift::graph::compile(&device, &graph)?;
            host_run(&executable, &mut values, inputs, ports)?;
            let (first, second, history): (&[f32], &[f32], [f32; 4]) =
                match (length, has_initial_state) {
                    (1, false) => (&[3.], &[9.], [0., 0., 1., 3.]),
                    (1, true) => (&[73.], &[109.], [30., 40., 1., 3.]),
                    (2, false) => (&[3., 6.], &[11., 16.], [1., 2., 3., 4.]),
                    (2, true) => (&[73., 106.], &[41., 56.], [1., 2., 3., 4.]),
                    _ => unreachable!(),
                };
            assert_eq!(values[4], first);
            assert_eq!(values[5], second);
            assert_eq!(values[6], history);
            if publish {
                let mut middle = if has_initial_state {
                    vec![10., 20., 30., 40.]
                } else {
                    vec![0.; 4]
                };
                middle.extend_from_slice(&[1., 2.][..length]);
                assert_eq!(values[7], middle[length..]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_paired_projection_reads_flat_weight_rows() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    for rows in [1, 3] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_value(DataType::Float32, static_shape([rows, 8]));
        let wide = graph.create_value(DataType::Float32, static_shape([4, 8]));
        let gate = graph.create_value(DataType::Float32, static_shape([1, 8]));
        for input in [x, wide, gate] {
            graph.add_input(input);
        }
        let wide_out = graph.create_value(DataType::Float32, static_shape([rows, 4]));
        let gate_raw = graph.create_value(DataType::Float32, static_shape([rows, 1]));
        let gate_out = graph.create_value(DataType::Float32, static_shape([rows, 1]));
        for (weight, output) in [(gate, gate_raw), (wide, wide_out)] {
            let mut gemm = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(weight)], vec![output]);
            gemm.attributes.insert("transB".into(), Attribute::Int(1));
            graph.insert_node(gemm);
        }
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(gate_raw)],
            vec![gate_out],
        ));
        graph.add_output(wide_out);
        graph.add_output(gate_out);
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut weights = vec![0.0; 32];
        for row in 0..4 {
            weights[row * 8 + row * 2] = 1.0;
        }
        let mut values = vec![
            (1..=rows * 8).map(|value| value as f32).collect(),
            weights,
            vec![0.0; 8],
            vec![0.0; rows * 4],
            vec![0.0; rows],
        ];
        host_run(&executable, &mut values, &[0, 1, 2], &[3, 4])?;
        let expected: Vec<_> = (0..rows)
            .flat_map(|row| [1, 3, 5, 7].map(|value| (row * 8 + value) as f32))
            .collect();
        assert_eq!(values[3], expected);
        assert_eq!(values[4], vec![0.5; rows]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_stream_writeback_fuses_exclusive_block_add() -> anyhow::Result<()> {
    check_stream_writeback_add(Some(metal_device()?))
}

#[test]
fn stream_writeback_fuses_only_private_block_add() -> anyhow::Result<()> {
    check_stream_writeback_add(None)
}

fn check_stream_writeback_add(device: Option<Device>) -> anyhow::Result<()> {
    use nxrt_ir::{
        DataType, Node, NodeId, TensorData, WeightRef, graph_rewrite::OptimizationPass,
        static_shape,
    };
    use std::sync::Arc;

    for expose_block in [false, true] {
        let mut graph = ir();
        let original = graph.create_value(DataType::Float32, static_shape([1, 16]));
        let left = graph.create_value(DataType::Float32, static_shape([1, 4]));
        let right = graph.create_value(DataType::Float32, static_shape([1, 4]));
        let gate = graph.create_value(DataType::Float32, static_shape([1, 4]));
        for input in [original, left, right, gate] {
            graph.add_input(input);
        }
        let mut param = |values: &[i64]| {
            let id = graph.create_value(DataType::Int64, static_shape([values.len()]));
            let bytes = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            graph.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![values.len()],
                    bytes,
                ))),
            );
            id
        };
        let block_axis = param(&[-2]);
        let gate_axis = param(&[-1]);
        let flatten = param(&[0, 16]);
        let block = graph.create_value(DataType::Float32, static_shape([1, 4]));
        let wide_block = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
        let wide_gate = graph.create_value(DataType::Float32, static_shape([1, 4, 1]));
        let product = graph.create_value(DataType::Float32, static_shape([1, 4, 4]));
        let flat = graph.create_value(DataType::Float32, static_shape([1, 16]));
        let output = graph.create_value(DataType::Float32, static_shape([1, 16]));
        for (id, op, a, b, y) in [
            (0, "Add", left, right, block),
            (1, "Unsqueeze", block, block_axis, wide_block),
            (2, "Unsqueeze", gate, gate_axis, wide_gate),
            (3, "Mul", wide_block, wide_gate, product),
            (4, "Reshape", product, flatten, flat),
            (5, "Add", original, flat, output),
        ] {
            graph.insert_node(Node::new(NodeId(id), op, vec![Some(a), Some(b)], vec![y]));
        }
        graph.add_output(output);
        if expose_block {
            graph.add_output(block);
        }
        let replacements = crate::drift::stream_writeback::Fuse.closed_replacements(&graph)?;
        assert_eq!(replacements.len(), 1);
        assert_eq!(
            replacements[0].source_nodes.contains(&NodeId(0)),
            !expose_block
        );

        let Some(device) = &device else {
            if !expose_block {
                super::super::assert_single_shader(&graph)?;
            }
            continue;
        };
        let executable = crate::drift::graph::compile(device, &graph)?;
        let mut values = vec![
            vec![1.0; 16],
            vec![1.0, 2.0, 3.0, 4.0],
            vec![2.0, 1.0, 0.0, -1.0],
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.0; 16],
            vec![0.0; 4],
        ];
        let outputs = if expose_block { &[4, 5][..] } else { &[4][..] };
        host_run(&executable, &mut values, &[0, 1, 2, 3], outputs)?;
        let expected = [1.0, 4.0, 7.0, 10.0]
            .into_iter()
            .flat_map(|x| [x; 4])
            .collect::<Vec<_>>();
        assert_eq!(values[4], expected);
        if expose_block {
            assert_eq!(values[5], [3.0; 4]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_softplus() -> anyhow::Result<()> {
    use nxrt_ir::{Node, NodeId};

    let device = metal_device()?;
    let mut graph = ir();
    let x = value(&mut graph, 0, [1, 1, 1, 5]);
    let y = value(&mut graph, 1, [1, 1, 1, 5]);
    let root = value(&mut graph, 2, [1, 1, 1, 5]);
    graph.add_input(x);
    graph.add_output(y);
    graph.add_output(root);
    graph.insert_node(Node::new(NodeId(0), "Softplus", vec![Some(x)], vec![y]));
    graph.insert_node(Node::new(NodeId(1), "Sqrt", vec![Some(y)], vec![root]));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![-100., -20., 0., 20., 100.], vec![0.; 5], vec![0.; 5]];
    host_run(&executable, &mut values, &[0], &[1, 2])?;
    for (&x, &actual) in values[0].iter().zip(&values[1]) {
        let expected = x.max(0.) + (-x.abs()).exp().ln_1p();
        let tolerance = 1e-6 * expected.abs().max(1e-20);
        assert!(
            (actual - expected).abs() <= tolerance,
            "Softplus({x}): {actual} vs {expected}"
        );
    }
    for (&input, &actual) in values[1].iter().zip(&values[2]) {
        assert!((actual - input.sqrt()).abs() <= 1e-6);
    }
    Ok(())
}
