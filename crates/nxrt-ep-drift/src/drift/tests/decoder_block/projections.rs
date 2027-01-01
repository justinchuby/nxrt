use super::*;

pub(super) fn gguf_grouped_norm(
    graph: &mut nxrt_ir::Graph,
    input: nxrt_ir::ValueId,
    width: usize,
    epsilon: f32,
    scale: &[f32],
) -> anyhow::Result<nxrt_ir::ValueId> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let depth = scale.len();
    let groups = depth / width;
    let mut initializer = |dtype, shape: Vec<usize>, bytes| {
        let value = graph.create_value(dtype, static_shape(shape.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, bytes))),
        );
        value
    };
    let scale = initializer(
        DataType::Float32,
        vec![depth],
        scale.iter().flat_map(|n| n.to_le_bytes()).collect(),
    );
    let mut shape = |dims: &[i64]| {
        initializer(
            DataType::Int64,
            vec![dims.len()],
            dims.iter().flat_map(|n| n.to_le_bytes()).collect(),
        )
    };
    let input_shape = shape(&[0, 0, groups as i64, width as i64]);
    let scale_shape = shape(&[groups as i64, width as i64]);
    let flat = shape(&[0, 0, depth as i64]);
    let grouped = graph.create_value(DataType::Float32, static_shape([1, 1, groups, width]));
    let grouped_scale = graph.create_value(DataType::Float32, static_shape([groups, width]));
    let normalized = graph.create_value(DataType::Float32, static_shape([1, 1, groups, width]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 1, depth]));
    graph.insert_node(Node::new(
        NodeId(20),
        "Reshape",
        vec![Some(input), Some(input_shape)],
        vec![grouped],
    ));
    graph.insert_node(Node::new(
        NodeId(21),
        "Reshape",
        vec![Some(scale), Some(scale_shape)],
        vec![grouped_scale],
    ));
    let mut rms = Node::new(
        NodeId(22),
        "RMSNormalization",
        vec![Some(grouped), Some(grouped_scale)],
        vec![normalized],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-1));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(epsilon));
    graph.insert_node(rms);
    graph.insert_node(Node::new(
        NodeId(23),
        "Reshape",
        vec![Some(normalized), Some(flat)],
        vec![output],
    ));
    Ok(output)
}

pub(super) fn q8_reference(bytes: &[u8], input: &[f32]) -> Vec<f32> {
    bytes
        .chunks_exact(input.len() / 32 * 34)
        .map(|row| {
            row.chunks_exact(34)
                .zip(input.chunks_exact(32))
                .map(|(block, input)| {
                    let scale =
                        half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                    scale
                        * block[2..]
                            .iter()
                            .zip(input)
                            .map(|(&q, x)| (q as i8 as f32) * x)
                            .sum::<f32>()
                })
                .sum()
        })
        .collect()
}

pub(super) fn max_abs_difference(actual: &[u8], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len() * 4);
    actual
        .chunks_exact(4)
        .zip(expected)
        .map(|(actual, &expected)| {
            let actual = f32::from_ne_bytes(actual.try_into().unwrap());
            assert!(actual.is_finite() && expected.is_finite());
            (actual - expected).abs()
        })
        .fold(0., f32::max)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn add_gguf_mixer(
    graph: &mut nxrt_ir::Graph,
    normalized: nxrt_ir::ValueId,
    projected: nxrt_ir::ValueId,
    up_name: &str,
    up_bytes: usize,
    streams: usize,
    width: usize,
    lowrank: usize,
) {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let depth = width * streams;
    let weights = graph.create_named_value(up_name, DataType::Uint8, static_shape([up_bytes]));
    graph.add_input(weights);
    let mut id = 40;
    let mut emit = |op: &str,
                    inputs: &[nxrt_ir::ValueId],
                    dims: &[usize],
                    attributes: &[(&str, Attribute)]| {
        let output = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
        let mut node = Node::new(
            NodeId(id),
            op,
            inputs.iter().copied().map(Some).collect(),
            vec![output],
        );
        id += 1;
        node.attributes
            .extend(attributes.iter().map(|(k, v)| (k.to_string(), v.clone())));
        graph.insert_node(node);
        output
    };
    let decoded = emit(
        "DequantizePacked",
        &[weights],
        &[depth, lowrank],
        &[
            ("format", Attribute::String(b"gguf:q8_0".to_vec())),
            ("shape", Attribute::Ints(vec![depth as i64, lowrank as i64])),
        ],
    );
    let transposed = emit("Transpose", &[decoded], &[lowrank, depth], &[]);

    let mut initializer = |dtype, shape: Vec<usize>, data| {
        let value = graph.create_value(dtype, static_shape(shape.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, data))),
        );
        value
    };
    let divisor = initializer(
        DataType::Float32,
        vec![],
        (streams as f32).to_le_bytes().to_vec(),
    );
    let two = initializer(DataType::Float32, vec![], 2_f32.to_le_bytes().to_vec());
    let mut vector = |ints: &[i64]| {
        initializer(
            DataType::Int64,
            vec![ints.len()],
            ints.iter().flat_map(|i| i.to_le_bytes()).collect(),
        )
    };
    let zero = vector(&[0]);
    let middle = vector(&[lowrank as i64]);
    let end = vector(&[(lowrank + streams) as i64]);
    let last = vector(&[-1]);
    let reduce_axis = vector(&[-2]);
    let grouped_shape = vector(&[0, 0, streams as i64, width as i64]);

    let mut emit = |op: &str,
                    inputs: &[nxrt_ir::ValueId],
                    dims: &[usize],
                    attributes: &[(&str, Attribute)]| {
        let output = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
        let mut node = Node::new(
            NodeId(id),
            op,
            inputs.iter().copied().map(Some).collect(),
            vec![output],
        );
        id += 1;
        node.attributes
            .extend(attributes.iter().map(|(k, v)| (k.to_string(), v.clone())));
        graph.insert_node(node);
        output
    };
    let narrow = [1, 1, lowrank];
    let full = [1, 1, depth];
    let inject = [1, 1, streams];
    let down = emit("Slice", &[projected, zero, middle, last], &narrow, &[]);
    let down = emit("Div", &[down, divisor], &narrow, &[]);
    let down = emit("Swish", &[down], &narrow, &[]);
    let up = emit("MatMul", &[down, transposed], &full, &[]);
    let gate = emit("Sigmoid", &[up], &full, &[]);
    let product = emit("Mul", &[gate, normalized], &full, &[]);
    let shaped = emit(
        "Reshape",
        &[product, grouped_shape],
        &[1, 1, streams, width],
        &[],
    );
    let mixed = emit(
        "ReduceMean",
        &[shaped, reduce_axis],
        &[1, 1, width],
        &[("keepdims", Attribute::Int(0))],
    );
    let injection = emit("Slice", &[projected, middle, end, last], &inject, &[]);
    let injection = emit("Div", &[injection, divisor], &inject, &[]);
    let injection = emit("Sigmoid", &[injection], &inject, &[]);
    let injection = emit("Mul", &[injection, two], &inject, &[]);
    graph.add_output(mixed);
    graph.add_output(injection);
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_half_projection() -> anyhow::Result<()> {
    for dtype in [nxrt_ir::DataType::Float16, nxrt_ir::DataType::BFloat16] {
        check_whole_graph_half_projection(dtype)?;
    }
    Ok(())
}

fn check_whole_graph_half_projection(dtype: nxrt_ir::DataType) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let (depth, columns) = (2048, 12);
    let weights: Vec<_> = (0..columns * depth)
        .map(|i| ((i * 11 % 37) as f32 - 18.) / 16.)
        .collect();
    let weight_bytes: Vec<_> = weights
        .iter()
        .flat_map(|&v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_bits().to_le_bytes()
            } else {
                half::bf16::from_f32(v).to_bits().to_le_bytes()
            }
        })
        .collect();
    let mut weight_buffer = device.allocate(weight_bytes.len(), true)?;
    weight_buffer.host_bytes()?.copy_from_slice(&weight_bytes);

    for rows in [1, 2, 3, 4, 17] {
        let mut graph = ir();
        let x = graph.create_value(DataType::Float32, static_shape([1, rows, depth]));
        let w = graph.create_value(dtype, static_shape([columns, depth]));
        let cast = graph.create_value(DataType::Float32, static_shape([columns, depth]));
        let rhs = graph.create_value(DataType::Float32, static_shape([depth, columns]));
        let projection = graph.create_value(DataType::Float32, static_shape([1, rows, columns]));
        let y = graph.create_value(DataType::Float32, static_shape([1, rows, columns]));
        graph.add_input(x);
        graph.add_input(w);
        graph.add_output(y);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(w)], vec![cast]);
        node.attributes.insert("to".into(), Attribute::Int(1));
        graph.insert_node(node);
        graph.insert_node(Node::new(
            NodeId(1),
            "Transpose",
            vec![Some(cast)],
            vec![rhs],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "MatMul",
            vec![Some(x), Some(rhs)],
            vec![projection],
        ));
        graph.insert_node(Node::new(NodeId(3), "Neg", vec![Some(projection)], vec![y]));
        let executable = crate::drift::graph::compile(&device, &graph)?;

        let input: Vec<_> = (0..rows * depth)
            .map(|i| ((i * 13 % 23) as f32 - 11.) / 64.)
            .collect();
        let x_buffer = shared(&device, &input)?;
        let mut output = device.allocate(rows * columns * 4, true)?;
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                x_buffer.span(0..input.len() * 4)?,
                weight_buffer.span(0..weight_bytes.len())?,
            ],
            outputs: &[output.span(0..rows * columns * 4)?],
        }])?;
        let expected: Vec<_> = input
            .chunks_exact(depth)
            .flat_map(|x| {
                weights
                    .chunks_exact(depth)
                    .map(move |row| -x.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
            })
            .collect();
        assert!(
            max_abs_difference(output.host_bytes()?, &expected) < 1e-5,
            "{dtype:?} projection differs for {rows} input rows"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_expand_and_bidirectional_broadcast() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    let a = graph.create_value(DataType::Float32, static_shape([1, 2, 1]));
    let b = graph.create_value(DataType::Float32, static_shape([1, 1, 4]));
    let target = graph.create_value(DataType::Int64, static_shape([3]));
    graph.set_initializer(
        target,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![3],
            [1_i64, 2, 4]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    let expanded = graph.create_value(DataType::Float32, static_shape([1, 2, 4]));
    let difference = graph.create_value(DataType::Float32, static_shape([1, 2, 4]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 2, 4]));
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(b), Some(target)],
        vec![expanded],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Sub",
        vec![Some(a), Some(b)],
        vec![difference],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Mul",
        vec![Some(difference), Some(expanded)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![6., 12.], vec![1., 2., 4., 8.], vec![0.; 8]];
    host_run(&executable, &mut values, &[0, 1], &[2])?;
    assert_eq!(values[2], [5., 8., 8., -16., 11., 20., 32., 32.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_omits_unused_boundaries() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let a = graph.create_value(DataType::Float32, static_shape([4]));
    let unused = graph.create_value(DataType::Float32, static_shape([4]));
    let b = graph.create_value(DataType::Float32, static_shape([4]));
    let output = graph.create_value(DataType::Float32, static_shape([4]));
    for input in [a, unused, b] {
        graph.add_input(input);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![output],
    ));

    let executable = crate::drift::graph::compile(&device, &graph)?;
    assert_eq!(executable.inputs.len(), 2);
    let kernel = crate::drift::graph::prepare(device.0.api.clone(), &graph)?;
    let values = [[1.0_f32; 4], [100.0; 4], [2.0; 4]];
    let inputs = values
        .iter()
        .map(|data| {
            TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                DataType::Float32,
                &[4],
                &[1],
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let mut data = [0.0_f32; 4];
    let output = TensorMut::new(
        DevicePtrMut(data.as_mut_ptr().cast()),
        DataType::Float32,
        &[4],
        &[1],
        DeviceId::cpu(),
    );
    kernel.execute(&inputs, &mut [output])?;
    assert_eq!(data, [3.0; 4]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_index_arithmetic() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    let input = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let scalar = graph.create_value(DataType::Int64, static_shape([]));
    let quotient = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let difference = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 4]));
    let output = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let joined = graph.create_value(DataType::Int64, static_shape([1, 4]));
    let reversed = graph.create_value(DataType::Int64, static_shape([1, 2]));
    let contiguous = graph.create_value(DataType::Int64, static_shape([1, 2]));
    let mut scalar_vector = |value: i64| {
        let id = graph.create_value(DataType::Int64, static_shape([1]));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                value.to_le_bytes().to_vec(),
            ))),
        );
        id
    };
    let axis = scalar_vector(-1);
    let start = scalar_vector(3);
    let end = scalar_vector(i64::MIN);
    let step = scalar_vector(-2);
    let zero = scalar_vector(0);
    let two = scalar_vector(2);
    graph.add_input(input);
    graph.add_input(scalar);
    graph.add_output(joined);
    graph.insert_node(Node::new(
        NodeId(0),
        "Div",
        vec![Some(input), Some(scalar)],
        vec![quotient],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Sub",
        vec![Some(quotient), Some(scalar)],
        vec![difference],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Greater",
        vec![Some(quotient), Some(scalar)],
        vec![mask],
    ));
    graph.insert_node(Node::new(
        NodeId(3),
        "Where",
        vec![Some(mask), Some(difference), Some(input)],
        vec![output],
    ));
    graph.insert_node(Node::new(
        NodeId(4),
        "Slice",
        vec![Some(output), Some(start), Some(end), Some(axis), Some(step)],
        vec![reversed],
    ));
    graph.insert_node(Node::new(
        NodeId(5),
        "Slice",
        vec![Some(output), Some(zero), Some(two), Some(axis)],
        vec![contiguous],
    ));
    let mut concat = Node::new(
        NodeId(6),
        "Concat",
        vec![Some(reversed), Some(contiguous)],
        vec![joined],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(-1));
    graph.insert_node(concat);
    let executable = crate::drift::graph::compile(&device, &graph)?;

    let values = [-(1_i64 << 50) - 7, -1, 0, (1_i64 << 54) + 31];
    let divisor = 7_i64;
    let mut x = device.allocate(32, true)?;
    let mut d = device.allocate(8, true)?;
    let mut y = device.allocate(32, true)?;
    for (bytes, value) in x.host_bytes()?.chunks_exact_mut(8).zip(values) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    d.host_bytes()?.copy_from_slice(&divisor.to_le_bytes());
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[x.span(0..32)?, d.span(0..8)?],
        outputs: &[y.span(0..32)?],
    }])?;
    for (actual, index) in y.host_bytes()?.chunks_exact(8).zip([3, 1, 0, 1]) {
        let value = values[index];
        assert_eq!(
            i64::from_le_bytes(actual.try_into().unwrap()),
            if value / divisor > divisor {
                value / divisor - divisor
            } else {
                value
            }
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_checked_gather_elements() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    let data = graph.create_value(DataType::Float32, static_shape([1, 3, 2]));
    let indices = graph.create_value(DataType::Int64, static_shape([1, 2, 2]));
    let updates = graph.create_value(DataType::Float32, static_shape([1, 2, 2]));
    let next_state = graph.create_value(DataType::Float32, static_shape([1, 3, 2]));
    let gathered = graph.create_value(DataType::Float32, static_shape([1, 2, 2]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 2, 2]));
    graph.add_input(data);
    graph.add_input(indices);
    graph.add_input(updates);
    graph.add_output(output);
    let mut scatter = Node::new(
        NodeId(3),
        "ScatterElements",
        vec![Some(data), Some(indices), Some(updates)],
        vec![next_state],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(scatter);
    let mut gather = Node::new(
        NodeId(0),
        "GatherElements",
        vec![Some(next_state), Some(indices)],
        vec![gathered],
    );
    gather.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(gather);
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(gathered)],
        vec![output],
    ));
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

    let x = [1_f32, 2., 3., 4., 5., 6.];
    let update_values = [10_f32, 20., 30., 40.];
    let run = |positions: &[i64; 4], result: *mut f32| {
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(x.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 3, 2],
                    &[6, 2, 1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(positions.as_ptr().cast()),
                    DataType::Int64,
                    &[1, 2, 2],
                    &[4, 2, 1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(update_values.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 2, 2],
                    &[4, 2, 1],
                    DeviceId::cpu(),
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(result.cast()),
                DataType::Float32,
                &[1, 2, 2],
                &[4, 2, 1],
                DeviceId::cpu(),
            )],
        )
    };
    let mut result = [0.; 4];
    for invalid in [i64::MAX, 3, -4] {
        let error = run(&[2, -2, 0, invalid], result.as_mut_ptr()).unwrap_err();
        assert!(
            error.to_string().contains("outside the selected axis"),
            "{error}"
        );
        assert_eq!(
            result, [0.; 4],
            "invalid indices must not publish model outputs"
        );
    }
    run(&[2, -2, 0, -3], result.as_mut_ptr())?;
    assert_eq!(result, [-10., -20., -30., -40.]);
    // SAFETY: the same configured backend implements the shared Metal allocator.
    let shared = unsafe { crate::shared_tensor::SharedBackend::load(std::path::Path::new(&path)) }?;
    let allocation = shared.allocate(vec![1, 2, 2])?;
    let address = allocation.as_ptr();
    let _scratch = crate::shared_tensor::SharedScratch::new(allocation);
    run(&[2, -2, 0, -3], address)?;
    // SAFETY: the synchronous execution initialized all four elements.
    assert_eq!(unsafe { std::slice::from_raw_parts(address, 4) }, result);
    assert!(run(&[2, -2, 0, 3], address).is_err());
    run(&[2, -2, 0, -3], address)?;
    // SAFETY: the successful retry initialized the complete scratch buffer again.
    assert_eq!(unsafe { std::slice::from_raw_parts(address, 4) }, result);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_rank_five_singletons() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let x = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 3, 4]));
    let y = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 1, 4]));
    let scale = graph.create_value(DataType::Float32, static_shape([4]));
    let normalized = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 3, 4]));
    let product = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 3, 4]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 3, 1, 2, 4]));
    graph.add_input(x);
    graph.add_input(y);
    graph.add_input(scale);
    graph.set_opset_import(String::new(), 23);
    let mut rms = Node::new(
        NodeId(2),
        "RMSNormalization",
        vec![Some(x), Some(scale)],
        vec![normalized],
    );
    rms.attributes.insert("axis".into(), Attribute::Int(-2));
    rms.attributes
        .insert("epsilon".into(), Attribute::Float(0.25));
    graph.insert_node(rms);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(normalized), Some(y)],
        vec![product],
    ));
    let mut transpose = Node::new(NodeId(1), "Transpose", vec![Some(product)], vec![output]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 3, 2, 1, 4]));
    graph.insert_node(transpose);
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![
        (1..=24).map(|v| v as f32).collect(),
        vec![1., 2., 3., 4., 5., 6., 7., 8.],
        vec![1., 2., 1., 2.],
        vec![0.; 24],
    ];
    host_run(&executable, &mut values, &[0, 1, 2], &[3])?;
    for row in 0..3 {
        for batch in 0..2 {
            for channel in 0..4 {
                let block = &values[0][batch * 12..(batch + 1) * 12];
                let rms = (block.iter().map(|x| x * x).sum::<f32>() / 12. + 0.25).sqrt();
                let expected = block[row * 4 + channel] / rms
                    * values[2][channel]
                    * values[1][batch * 4 + channel];
                let actual = values[3][(row * 2 + batch) * 4 + channel];
                assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_casts_internal_bool_mask() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    let mut graph = ir();
    let x = graph.create_value(DataType::Int64, static_shape([5]));
    let zero = graph.create_value(DataType::Int64, static_shape([]));
    let positive = graph.create_value(DataType::Bool, static_shape([5]));
    let nonnegative = graph.create_value(DataType::Bool, static_shape([5]));
    let mask = graph.create_value(DataType::Bool, static_shape([5]));
    let counts = graph.create_value(DataType::Int64, static_shape([5]));
    let float_mask = graph.create_value(DataType::Float32, static_shape([5]));
    graph.add_input(x);
    graph.add_input(zero);
    graph.add_output(counts);
    graph.add_output(float_mask);
    let index = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        index,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            (-1_i64).to_le_bytes().to_vec(),
        ))),
    );
    let last_count = graph.create_value(DataType::Int64, static_shape([]));
    graph.insert_node(Node::new(
        NodeId(5),
        "GatherND",
        vec![Some(counts), Some(index)],
        vec![last_count],
    ));
    graph.add_output(last_count);
    for (id, op, out) in [(0, "Greater", positive), (1, "GreaterOrEqual", nonnegative)] {
        graph.insert_node(Node::new(
            NodeId(id),
            op,
            vec![Some(x), Some(zero)],
            vec![out],
        ));
    }
    graph.insert_node(Node::new(
        NodeId(2),
        "And",
        vec![Some(positive), Some(nonnegative)],
        vec![mask],
    ));
    for (id, (out, dtype)) in [(counts, DataType::Int64), (float_mask, DataType::Float32)]
        .into_iter()
        .enumerate()
    {
        let mut cast = Node::new(NodeId(id as u32 + 3), "Cast", vec![Some(mask)], vec![out]);
        cast.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        graph.insert_node(cast);
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut words = device.allocate(40, true)?;
    for (bytes, value) in words
        .host_bytes()?
        .chunks_exact_mut(8)
        .zip([-5_i64, 9, 0, -1, 1 << 48])
    {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    let mut threshold = device.allocate(8, true)?;
    threshold
        .host_bytes()?
        .copy_from_slice(&0_i64.to_le_bytes());
    let mut counts = device.allocate(40, true)?;
    let mut floats = device.allocate(20, true)?;
    let mut last = device.allocate(8, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[words.span(0..40)?, threshold.span(0..8)?],
        outputs: &[counts.span(0..40)?, floats.span(0..20)?, last.span(0..8)?],
    }])?;
    assert_eq!(
        i64::from_le_bytes(last.host_bytes()?.try_into().unwrap()),
        1
    );
    for (slot, want) in [0_i64, 1, 0, 0, 1].into_iter().enumerate() {
        let actual = i64::from_le_bytes(
            counts.host_bytes()?[slot * 8..slot * 8 + 8]
                .try_into()
                .unwrap(),
        );
        let float = f32::from_le_bytes(
            floats.host_bytes()?[slot * 4..slot * 4 + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(actual, want);
        assert_eq!(float, want as f32);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_constant_pad() -> anyhow::Result<()> {
    check_whole_graph_constant_pad(2)?;
    check_whole_graph_constant_pad(0)
}

fn check_whole_graph_constant_pad(width: usize) -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;
    let device = metal_device()?;
    let mut graph = ir();
    let input = graph.create_value(DataType::Float32, static_shape([2, width]));
    let padded = graph.create_value(DataType::Float32, static_shape([2, width + 3]));
    let output = graph.create_value(DataType::Float32, static_shape([2, width + 3]));
    let pads = graph.create_value(DataType::Int64, static_shape([4]));
    let fill = graph.create_value(DataType::Float32, static_shape([]));
    graph.set_initializer(
        pads,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![4],
            [0_i64, 1, 0, 2]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))),
    );
    graph.set_initializer(
        fill,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            f32::NEG_INFINITY.to_le_bytes().to_vec(),
        ))),
    );
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Pad",
        vec![Some(input), Some(pads), Some(fill)],
        vec![padded],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Neg",
        vec![Some(padded)],
        vec![output],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![1., 2., 3., 4.], vec![0.; 2 * (width + 3)]];
    let inputs = if width == 0 { &[][..] } else { &[0][..] };
    host_run(&executable, &mut values, inputs, &[1])?;
    let inf = f32::INFINITY;
    if width == 0 {
        assert_eq!(values[1], [inf; 6]);
    } else {
        assert_eq!(
            values[1],
            [inf, -1., -2., inf, inf, inf, -3., -4., inf, inf]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_relu_topk() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    let scores = graph.create_value(DataType::Float32, static_shape([1, 8]));
    let activated = graph.create_value(DataType::Float32, static_shape([1, 8]));
    let k = graph.create_value(DataType::Int64, static_shape([1]));
    let selected = graph.create_value(DataType::Float32, static_shape([1, 5]));
    let indices = graph.create_value(DataType::Int64, static_shape([1, 5]));
    graph.set_initializer(
        k,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![1],
            5_i64.to_le_bytes().to_vec(),
        ))),
    );
    graph.add_input(scores);
    graph.add_output(selected);
    graph.add_output(indices);
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(scores)],
        vec![activated],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "TopK",
        vec![Some(activated), Some(k)],
        vec![selected, indices],
    ));
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let x = shared(&device, &[-2., 3., 3., -4., 6., 0., 2., -8.])?;
    let mut selected = device.allocate(20, true)?;
    let mut indices = device.allocate(40, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[x.span(0..32)?],
        outputs: &[selected.span(0..20)?, indices.span(0..40)?],
    }])?;
    assert_eq!(
        max_abs_difference(selected.host_bytes()?, &[6., 3., 3., 2., 0.]),
        0.
    );
    for (actual, expected) in indices.host_bytes()?.chunks_exact(8).zip([4, 1, 2, 6, 0]) {
        assert_eq!(i64::from_le_bytes(actual.try_into().unwrap()), expected);
    }
    Ok(())
}
