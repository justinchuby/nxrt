use super::*;

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_pairs_query_and_key_l2() -> anyhow::Result<()> {
    for rows in [1, 3] {
        check_paired_l2(rows, 1, [false, false])?;
        check_paired_l2(rows, 3, [true, false])?;
        check_paired_l2(rows, 6, [true, true])?;
    }
    Ok(())
}

fn check_paired_l2(rows: usize, heads: usize, flat: [bool; 2]) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 29);
    let [q, k] = flat.map(|flat| {
        if flat {
            graph.create_value(DataType::Float32, static_shape([1, rows, heads * 128]))
        } else {
            graph.create_value(DataType::Float32, static_shape([1, rows, heads, 128]))
        }
    });
    let v = graph.create_value(DataType::Float32, static_shape([1, rows, heads * 4]));
    let beta = graph.create_value(DataType::Float32, static_shape([1, rows, heads]));
    let decay = graph.create_value(DataType::Float32, static_shape([1, rows, heads]));
    let past = graph.create_value(DataType::Float32, static_shape([1, heads, 128, 4]));
    for id in [q, k, v, beta, decay, past] {
        graph.add_input(id);
    }
    let constant = |graph: &mut nxrt_ir::Graph, dtype, shape: Vec<usize>, bytes| {
        let id = graph.create_value(dtype, static_shape(shape.iter().copied()));
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, bytes))),
        );
        id
    };
    let reshape = |graph: &mut nxrt_ir::Graph, input, dims: &[usize]| {
        let shape = constant(
            graph,
            DataType::Int64,
            vec![dims.len()],
            dims.iter()
                .flat_map(|&dim| (dim as i64).to_le_bytes())
                .collect(),
        );
        let output = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(input), Some(shape)],
            vec![output],
        ));
        output
    };
    // Exercise a non-square head permutation to distinguish it from its inverse.
    let permute_value = heads == 6;
    let v = if permute_value {
        let source = reshape(&mut graph, v, &[1, rows, 2, 3, 4]);
        let target = graph.create_value(DataType::Float32, static_shape([1, rows, 3, 2, 4]));
        let mut node = Node::new(NodeId(0), "Transpose", vec![Some(source)], vec![target]);
        node.attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
        graph.insert_node(node);
        reshape(&mut graph, target, &[1, rows, heads * 4])
    } else {
        v
    };
    let mut normalize = |input, epsilon: f32, flat: bool| {
        let input = if flat {
            reshape(&mut graph, input, &[1, rows, heads, 128])
        } else {
            input
        };
        let axes = constant(
            &mut graph,
            DataType::Int64,
            vec![1],
            (-1_i64).to_le_bytes().to_vec(),
        );
        let epsilon = constant(
            &mut graph,
            DataType::Float32,
            vec![],
            epsilon.to_le_bytes().to_vec(),
        );
        let shape = constant(
            &mut graph,
            DataType::Int64,
            vec![3],
            [1_i64, rows as i64, (heads * 128) as i64]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
        );
        let square = graph.create_value(DataType::Float32, static_shape([1, rows, heads, 128]));
        let sum = graph.create_value(DataType::Float32, static_shape([1, rows, heads, 1]));
        let shifted = graph.create_value(DataType::Float32, static_shape([1, rows, heads, 1]));
        let norm = graph.create_value(DataType::Float32, static_shape([1, rows, heads, 1]));
        let divided = graph.create_value(DataType::Float32, static_shape([1, rows, heads, 128]));
        let output = graph.create_value(DataType::Float32, static_shape([1, rows, heads * 128]));
        for (op, inputs, output) in [
            ("Mul", vec![input, input], square),
            ("ReduceSum", vec![square, axes], sum),
            ("Add", vec![sum, epsilon], shifted),
            ("Sqrt", vec![shifted], norm),
            ("Div", vec![input, norm], divided),
            ("Reshape", vec![divided, shape], output),
        ] {
            graph.insert_node(Node::new(
                NodeId(0),
                op,
                inputs.into_iter().map(Some).collect(),
                vec![output],
            ));
        }
        output
    };
    let query = normalize(q, 0.25, flat[0]);
    let key = normalize(k, 0.50, flat[1]);
    let output = graph.create_value(DataType::Float32, static_shape([1, rows, heads * 4]));
    let present = graph.create_value(DataType::Float32, static_shape([1, heads, 128, 4]));
    let mut recurrence = Node::new(
        NodeId(0),
        "LinearAttention",
        vec![
            Some(query),
            Some(key),
            Some(v),
            Some(past),
            Some(decay),
            Some(beta),
        ],
        vec![output, present],
    );
    for head in ["q_num_heads", "kv_num_heads"] {
        recurrence
            .attributes
            .insert(head.into(), Attribute::Int(heads as i64));
    }
    recurrence
        .attributes
        .insert("scale".into(), Attribute::Float(1.0));
    recurrence.attributes.insert(
        "update_rule".into(),
        Attribute::String(b"gated_delta".to_vec()),
    );
    graph.insert_node(recurrence);
    graph.add_output(output);
    graph.add_output(present);

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let count = rows * heads;
    let mut values = vec![
        vec![0.; count * 128],
        vec![0.; count * 128],
        (0..count * 4).map(|i| (i + 1) as f32 / 16.).collect(),
        vec![0.5; count],
        vec![0.0; count],
        vec![0.; heads * 128 * 4],
        vec![f32::NAN; count * 4],
        vec![f32::NAN; heads * 128 * 4],
    ];
    // Orthogonal keys write independent state rows. Reading the first
    // token again would change both the update and its readout.
    for row in 0..count {
        let at = row * 128 + 127 - row;
        values[0][at] = 2.0 + row as f32;
        values[1][at] = -3.0 - row as f32;
    }
    host_run(&executable, &mut values, &[0, 1, 2, 3, 4, 5], &[6, 7])?;
    for row in 0..count {
        let q = 2.0 + row as f32;
        let k = -3.0 - row as f32;
        let query = q / (q * q + 0.25).sqrt();
        let key = k / (k * k + 0.5).sqrt();
        let source = if permute_value {
            let head = row % heads;
            row - head + (head % 2) * 3 + head / 2
        } else {
            row
        };
        for lane in 0..4 {
            let state = key * 0.5 * values[2][source * 4 + lane];
            assert!((values[6][row * 4 + lane] - query * state).abs() < 1e-6);
            assert!((values[7][((row % heads) * 128 + 127 - row) * 4 + lane] - state).abs() < 1e-6);
        }
    }
    assert!(values[7][..(128 - count) * 4].iter().all(|&x| x == 0.0));
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_linear_attention_passes_state_between_nodes() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    for (width, key_width) in [(3, 1), (4, 1), (4, 4), (36, 80), (36, 128), (36, 132)] {
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let scalar = |graph: &mut nxrt_ir::Graph| {
            graph.create_value(DataType::Float32, static_shape([1, 1, 1]))
        };
        let vector = |graph: &mut nxrt_ir::Graph| {
            graph.create_value(DataType::Float32, static_shape([1, 1, width]))
        };
        let state = |graph: &mut nxrt_ir::Graph| {
            graph.create_value(DataType::Float32, static_shape([1, 1, key_width, width]))
        };
        let qk = graph.create_value(DataType::Float32, static_shape([1, 1, key_width]));
        let v = vector(&mut graph);
        let past = state(&mut graph);
        let decay = scalar(&mut graph);
        let beta = scalar(&mut graph);
        for id in [qk, v, past, decay, beta] {
            graph.add_input(id);
        }
        let y = vector(&mut graph);
        let middle = state(&mut graph);
        let next_y = vector(&mut graph);
        let next_state = state(&mut graph);
        for (index, (prior, output, present)) in [(past, y, middle), (middle, next_y, next_state)]
            .into_iter()
            .enumerate()
        {
            let mut node = Node::new(
                NodeId(index as u32),
                "LinearAttention",
                vec![
                    Some(qk),
                    Some(qk),
                    Some(v),
                    Some(prior),
                    Some(decay),
                    Some(beta),
                ],
                vec![output, present],
            );
            for head in ["q_num_heads", "kv_num_heads"] {
                node.attributes.insert(head.into(), Attribute::Int(1));
            }
            node.attributes
                .insert("scale".into(), Attribute::Float(1.0));
            node.attributes.insert(
                "update_rule".into(),
                Attribute::String(b"gated_delta".to_vec()),
            );
            graph.insert_node(node);
        }
        for id in [y, next_y, next_state] {
            graph.add_output(id);
        }

        let mut qk_values = vec![0.0; key_width];
        qk_values[key_width - 1] = 1.0;
        let mut values = vec![
            qk_values,
            (1..=width).map(|lane| 2.0 * lane as f32).collect(),
            vec![4.; width * key_width],
            vec![0.5_f32.ln()],
            vec![0.5],
            vec![0.; width],
            vec![0.; width],
            vec![0.; width * key_width],
        ];
        for publish in [false, true] {
            let mut outputs = vec![5, 6, 7];
            if publish {
                graph.add_output(middle);
                values.push(vec![0.; width * key_width]);
                outputs.push(8);
            }
            for v in &mut values[5..] {
                v.fill(f32::NAN);
            }
            let executable = crate::drift::graph::compile(&device, &graph)?;
            host_run(&executable, &mut values, &[0, 1, 2, 3, 4], &outputs)?;
            for lane in 0..width {
                let first = 1. + values[1][lane] * 0.5;
                let second = first * 0.25 + values[1][lane] * 0.5;
                if publish {
                    assert!((values[8][(key_width - 1) * width + lane] - first).abs() < 1e-6);
                }
                assert!((values[5][lane] - first).abs() < 1e-6);
                assert!((values[6][lane] - second).abs() < 1e-6);
                assert!((values[7][(key_width - 1) * width + lane] - second).abs() < 1e-6);
            }
            assert!(
                values[7][..(key_width - 1) * width]
                    .iter()
                    .all(|value| *value == 1.0)
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_unit_range_checks_extent() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for stride in [1_i64, -1] {
        let mut graph = ir();
        let start = graph.create_value(DataType::Int64, static_shape([]));
        let end = graph.create_value(DataType::Int64, static_shape([]));
        let delta = graph.create_value(DataType::Int64, static_shape([]));
        graph.set_initializer(
            delta,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![],
                stride.to_le_bytes().to_vec(),
            ))),
        );
        let output = graph.create_value(DataType::Int64, static_shape([3]));
        graph.add_input(start);
        graph.add_input(end);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Range",
            vec![Some(start), Some(end), Some(delta)],
            vec![output],
        ));
        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
        for lower in [
            -1_i64,
            0,
            (1_i64 << 32) - 1,
            1_i64 << 32,
            i64::MAX - 3,
            i64::MIN + 3,
            if stride > 0 {
                i64::MAX - 1
            } else {
                i64::MIN + 1
            },
        ] {
            let mut actual = [0_i64; 3];
            let step = |end, actual: &mut [i64; 3]| {
                let scalar = |value: &i64| {
                    TensorView::new(
                        DevicePtr(std::ptr::from_ref(value).cast()),
                        DataType::Int64,
                        &[],
                        &[],
                        DeviceId::cpu(),
                    )
                };
                kernel.execute(
                    &[scalar(&lower), scalar(&end)],
                    &mut [TensorMut::new(
                        DevicePtrMut(actual.as_mut_ptr().cast()),
                        DataType::Int64,
                        &[3],
                        &[1],
                        DeviceId::cpu(),
                    )],
                )
            };
            let Some(bound) = lower.checked_add(3 * stride) else {
                assert!(step(lower.wrapping_add(3 * stride), &mut actual).is_err());
                continue;
            };
            step(bound, &mut actual)?;
            assert_eq!(actual, [lower, lower + stride, lower + 2 * stride]);
            assert!(step(lower + 2 * stride, &mut actual).is_err());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_xor_and_mod() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = ir();
    let x = graph.create_value(DataType::Int64, static_shape([3]));
    let salt = graph.create_value(DataType::Int64, static_shape([1]));
    let divisor = graph.create_value(DataType::Int64, static_shape([1]));
    let mixed = graph.create_value(DataType::Int64, static_shape([3]));
    let output = graph.create_value(DataType::Int64, static_shape([3]));
    for id in [x, salt, divisor] {
        graph.add_input(id);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "BitwiseXor",
        vec![Some(x), Some(salt)],
        vec![mixed],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Mod",
        vec![Some(mixed), Some(divisor)],
        vec![output],
    ));
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;

    let ids = [i64::MIN + 5, -65, (1_i64 << 50) + 123];
    let salt = [(1_i64 << 42) + 13];
    let divisor = [31_i64];
    let mut actual = [0_i64; 3];
    let bind = |data: &[i64], shape: &'static [usize]| {
        TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Int64,
            shape,
            &[1],
            DeviceId::cpu(),
        )
    };
    kernel.execute(
        &[bind(&ids, &[3]), bind(&salt, &[1]), bind(&divisor, &[1])],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Int64,
            &[3],
            &[1],
            DeviceId::cpu(),
        )],
    )?;
    assert_eq!(actual, ids.map(|id| (id ^ salt[0]).rem_euclid(divisor[0])));
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_int64_cast_rounds_once() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut values = vec![
        i64::MIN,
        i64::MAX,
        i32::MIN as i64,
        i32::MAX as i64,
        -1,
        0,
        1,
    ];
    for shift in 1..40 {
        let midpoint = (0x800000_i64 << shift) + (1 << (shift - 1));
        for center in [midpoint, midpoint + (1 << shift)] {
            for nearby in [center - 1, center, center + 1] {
                values.extend([nearby, -nearby]);
            }
        }
    }
    let shape = [values.len()];
    let mut graph = ir();
    let x = graph.create_value(DataType::Int64, static_shape(shape));
    let output = graph.create_value(DataType::Float32, static_shape(shape));
    graph.add_input(x);
    graph.add_output(output);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![output]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let mut actual = vec![0_f32; values.len()];
    kernel.execute(
        &[TensorView::new(
            DevicePtr(values.as_ptr().cast()),
            DataType::Int64,
            &shape,
            &[1],
            DeviceId::cpu(),
        )],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        )],
    )?;
    for (x, y) in values.into_iter().zip(actual) {
        assert_eq!(y.to_bits(), (x as f32).to_bits(), "INT64 Cast for {x}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_rotary_trigonometry() -> anyhow::Result<()> {
    use nxrt_ir::{Node, NodeId};

    let device = metal_device()?;
    let mut graph = ir();
    let data = value(&mut graph, 0, [1, 1, 1, 5]);
    graph.add_input(data);
    for (index, op) in ["Sin", "Cos"].into_iter().enumerate() {
        let output = value(&mut graph, index + 1, [1, 1, 1, 5]);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(index as u32),
            op,
            vec![Some(data)],
            vec![output],
        ));
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![0., 0.25, 1., -2., 8192.], vec![0.; 5], vec![0.; 5]];
    host_run(&executable, &mut values, &[0], &[1, 2])?;
    for (&x, (&sin, &cos)) in values[0].iter().zip(values[1].iter().zip(&values[2])) {
        assert!((sin - x.sin()).abs() < 2e-6, "sin({x}) = {sin}");
        assert!((cos - x.cos()).abs() < 2e-6, "cos({x}) = {cos}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_rotary_read_preserves_partial_tail_and_row_broadcast() -> anyhow::Result<()>
{
    use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    fn scalar(graph: &mut Graph, value: i64) -> nxrt_ir::ValueId {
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
    }

    let device = metal_device()?;
    for width in [8, 12] {
        let mut graph = ir();
        let data = graph.create_value(DataType::Float32, static_shape([1, 2, 2, width]));
        let cos = graph.create_value(DataType::Float32, static_shape([1, 2, 8]));
        let sin = graph.create_value(DataType::Float32, static_shape([1, 2, 8]));
        for input in [data, cos, sin] {
            graph.add_input(input);
        }
        let axis = scalar(&mut graph, -1);
        let expand = scalar(&mut graph, 2);
        let zero = scalar(&mut graph, 0);
        let half = scalar(&mut graph, 4);
        let rotary = scalar(&mut graph, 8);
        let end = scalar(&mut graph, width as i64);
        let mut op = |name, inputs: &[nxrt_ir::ValueId], shape: &[usize]| {
            let output = graph.create_value(DataType::Float32, static_shape(shape.iter().copied()));
            let mut node = Node::new(
                NodeId(0),
                name,
                inputs.iter().copied().map(Some).collect(),
                vec![output],
            );
            if name == "Concat" {
                node.attributes.insert("axis".into(), Attribute::Int(-1));
            }
            graph.insert_node(node);
            output
        };
        let full = [1, 2, 2, 8];
        let a = op("Slice", &[data, zero, rotary, axis], &full);
        let front = op("Slice", &[a, zero, half, axis], &[1, 2, 2, 4]);
        let back = op("Slice", &[a, half, rotary, axis], &[1, 2, 2, 4]);
        let neg = op("Neg", &[back], &[1, 2, 2, 4]);
        let swap = op("Concat", &[neg, front], &full);
        let c = op("Unsqueeze", &[cos, expand], &[1, 2, 1, 8]);
        let s = op("Unsqueeze", &[sin, expand], &[1, 2, 1, 8]);
        let same = op("Mul", &[a, c], &full);
        let cross = op("Mul", &[swap, s], &full);
        let rotation = op("Add", &[same, cross], &full);
        let output = if width == 8 {
            rotation
        } else {
            let tail = op("Slice", &[data, rotary, end, axis], &[1, 2, 2, width - 8]);
            op("Concat", &[rotation, tail], &[1, 2, 2, width])
        };
        graph.add_output(output);
        let executable = crate::drift::graph::compile(&device, &graph)?;
        let mut values = vec![
            (1..=4 * width).map(|v| v as f32).collect(),
            [vec![0.0; 8], vec![1.0; 8]].concat(),
            [vec![1.0; 8], vec![0.0; 8]].concat(),
            vec![0.0; 4 * width],
        ];
        host_run(&executable, &mut values, &[0, 1, 2], &[3])?;
        let mut expected = values[0].clone();
        for head in 0..2 {
            let start = head * width;
            for lane in 0..4 {
                expected[start + lane] = -values[0][start + 4 + lane];
                expected[start + 4 + lane] = values[0][start + lane];
            }
        }
        assert_eq!(values[3], expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_folds_shape_after_inference() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Dim, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let reference = graph.create_value(DataType::Float32, static_shape([2, 3]));
    let data = graph.create_value(DataType::Float32, static_shape([6]));
    let requested = graph.create_value(DataType::Int64, static_shape([2]));
    let actual = graph.create_value(DataType::Int64, static_shape([2]));
    let rows = graph.intern_symbol("reshaped_rows");
    let cols = graph.intern_symbol("reshaped_cols");
    let reshaped = graph.create_value(
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Symbolic(cols)],
    );
    let output = graph.create_value(DataType::Float32, static_shape([2, 3]));
    graph.add_input(reference);
    graph.add_input(data);
    graph.add_output(output);
    for (index, (op, ids, out)) in [
        ("Shape", vec![reference], requested),
        ("Reshape", vec![data, requested], reshaped),
        ("Shape", vec![reshaped], actual),
        ("ConstantOfShape", vec![actual], output),
    ]
    .into_iter()
    .enumerate()
    {
        graph.insert_node(Node::new(
            NodeId(index as u32),
            op,
            ids.into_iter().map(Some).collect(),
            vec![out],
        ));
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let mut values = vec![vec![-1.; 6]];
    host_run(&executable, &mut values, &[], &[0])?;
    assert_eq!(values[0], [0.; 6]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_half_cast_and_normalized_sign() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for (dtype, half, rounded_negative_floor) in [
        (
            DataType::BFloat16,
            [0xc080_u16, 0xbe80, 0x3f80, 0x4080],
            0xbf00,
        ),
        (
            DataType::Float16,
            [0xc400_u16, 0xb400, 0x3c00, 0x4400],
            0xb800,
        ),
    ] {
        let mut graph = ir();
        let input = graph.create_value(dtype, static_shape([4]));
        let floor = graph.create_value(DataType::Float32, static_shape([1]));
        let x = graph.create_value(DataType::Float32, static_shape([4]));
        let mag = graph.create_value(DataType::Float32, static_shape([4]));
        let clamped = graph.create_value(DataType::Float32, static_shape([4]));
        let sign = graph.create_value(DataType::Float32, static_shape([4]));
        let output = graph.create_value(DataType::Float32, static_shape([4]));
        let narrowed = graph.create_value(dtype, static_shape([4]));
        graph.add_input(input);
        graph.add_input(floor);
        graph.add_output(output);
        graph.add_output(narrowed);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![x]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        for (i, (op, inputs, out)) in [
            ("Abs", vec![x], mag),
            ("Max", vec![mag, floor], clamped),
            ("Sign", vec![x], sign),
            ("Mul", vec![clamped, sign], output),
        ]
        .into_iter()
        .enumerate()
        {
            graph.insert_node(Node::new(
                NodeId(i as u32 + 1),
                op,
                inputs.into_iter().map(Some).collect(),
                vec![out],
            ));
        }
        let mut narrow = Node::new(NodeId(5), "Cast", vec![Some(output)], vec![narrowed]);
        narrow
            .attributes
            .insert("to".into(), Attribute::Int(dtype as i64));
        graph.insert_node(narrow);
        let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
        let floor = [0.500_122_1_f32];
        let mut actual = [0_f32; 4];
        let mut narrowed = [0_u16; 4];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(half.as_ptr().cast()),
                    dtype,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                ),
                TensorView::new(
                    DevicePtr(floor.as_ptr().cast()),
                    DataType::Float32,
                    &[1],
                    &[1],
                    DeviceId::cpu(),
                ),
            ],
            &mut [
                TensorMut::new(
                    DevicePtrMut(actual.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                ),
                TensorMut::new(
                    DevicePtrMut(narrowed.as_mut_ptr().cast()),
                    dtype,
                    &[4],
                    &[1],
                    DeviceId::cpu(),
                ),
            ],
        )?;
        assert_eq!(actual, [-4., -floor[0], 1., 4.]);
        assert_eq!(
            narrowed,
            [half[0], rounded_negative_floor, half[2], half[3]]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_layout_reuse_preserves_real_transposes() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let input = builder.input(Tensor::new([1, 2, 1, 3], Scalar::F32)?)?;
    let moved_singleton = builder.transpose(&input, [0, 2, 1, 3])?;
    let flat = builder.reshape(&moved_singleton, [1, 1, 1, 6])?;
    let original = builder.reshape(&flat, input.shape())?;
    let unchanged = builder.slice(&original, [0; 4], input.shape(), [1; 4])?;
    let unchanged = builder.concat(&[unchanged], 3)?;
    let transposed = builder.transpose(&original, [0, 3, 2, 1])?;
    let executable = builder.compile(&[unchanged, transposed])?;
    let mut data = vec![vec![1., 2., 3., 4., 5., 6.], vec![0.; 6], vec![0.; 6]];
    host_run(&executable, &mut data, &[0], &[1, 2])?;
    assert_eq!(data[1], data[0]);
    assert_eq!(data[2], [1., 4., 2., 5., 3., 6.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_paired_projection_preserves_small_accumulated_terms() -> anyhow::Result<()> {
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let depth = 2048;
    let columns = 4;
    let mut graph = ir();
    let x = graph.create_value(DataType::Float32, static_shape([1, depth]));
    let w = graph.create_value(DataType::Float32, static_shape([columns, depth]));
    let wt = graph.create_value(DataType::Float32, static_shape([depth, columns]));
    let y = graph.create_value(DataType::Float32, static_shape([1, columns]));
    let gate = graph.create_value(DataType::Float32, static_shape([1, depth]));
    let gate_t = graph.create_value(DataType::Float32, static_shape([depth, 1]));
    let gate_logit = graph.create_value(DataType::Float32, static_shape([1, 1]));
    let gate_out = graph.create_value(DataType::Float32, static_shape([1, 1]));
    for input in [x, w, gate] {
        graph.add_input(input);
    }
    for output in [y, gate_out] {
        graph.add_output(output);
    }
    for (i, (op, inputs, output)) in [
        ("Transpose", vec![Some(w)], wt),
        ("MatMul", vec![Some(x), Some(wt)], y),
        ("Transpose", vec![Some(gate)], gate_t),
        ("MatMul", vec![Some(x), Some(gate_t)], gate_logit),
        ("Sigmoid", vec![Some(gate_logit)], gate_out),
    ]
    .into_iter()
    .enumerate()
    {
        graph.insert_node(Node::new(NodeId(i as u32), op, inputs, vec![output]));
    }

    // Each nonzero small slice contributes half an ulp at 1.0. Adding
    // these slices serially after the leading 1.0 rounds each one away.
    let small = 2_f32.powi(-26);
    let mut weights: Vec<_> = (0..depth)
        .map(|i| if i / 4 % 8 == 0 { 0.0 } else { small })
        .collect();
    weights[0] = 1.0;
    let expected = weights.iter().map(|&weight| f64::from(weight)).sum::<f64>() as f32;

    let executable = crate::drift::graph::compile(&device, &graph)?;
    let activation = shared(&device, &vec![1.0; depth])?;
    let wide = shared(&device, &weights.repeat(columns))?;
    // The scalar branch must still add each dot in K order. The
    // leading one absorbs the half-ulp terms, then cancels exactly.
    // Reassociating across lanes would leave a visible sigmoid error.
    let mut gate_weights = weights.clone();
    gate_weights[depth - 4..].copy_from_slice(&[-1.0, 0.0, 0.0, 0.0]);
    let scalar = shared(&device, &gate_weights)?;
    let mut output = device.allocate(columns * 4, true)?;
    let mut emitted_gate = device.allocate(4, true)?;
    device.execute(&[Dispatch {
        executable: &executable,
        inputs: &[
            activation.span(0..depth * 4)?,
            wide.span(0..columns * depth * 4)?,
            scalar.span(0..depth * 4)?,
        ],
        outputs: &[output.span(0..columns * 4)?, emitted_gate.span(0..4)?],
    }])?;
    assert_eq!(
        max_abs_difference(output.host_bytes()?, &[expected; 4]),
        0.0
    );
    assert_eq!(emitted_gate.host_bytes()?, 0.5_f32.to_ne_bytes());
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_whole_graph_q8_short_and_multirow_projection() -> anyhow::Result<()> {
    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    #[cfg(feature = "fusion-ablation")]
    {
        use nxrt_optimizer::ablation::{Ablation, Fusion};
        let path =
            std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).ok_or_else(|| {
                anyhow::anyhow!("set {} to the built Metal backend", crate::BACKEND_PATH)
            })?);
        for (policy, enabled) in [
            (Ablation::default(), true),
            (Ablation::default().without([Fusion::PackedMatMul]), false),
        ] {
            // SAFETY: same trusted test backend as metal_device below.
            let provider = unsafe { crate::open_provider_with_ablation(&path, "metal", policy)? };
            let passes = provider.custom_passes();
            assert_eq!(
                passes.iter().any(|p| p.name() == "PackedMatMulFusion"),
                enabled
            );
            assert!(passes.iter().any(|p| p.name() == "QuantizedGroupedFusion"));
        }
    }
    let device = metal_device()?;
    for (rows, depth, columns) in [
        (1, 64, 6),
        (3, 64, 6),
        (3, 512, 6),
        // Single row tile with two and four subgroups per output slice.
        // Cover an incomplete K iteration and both sides of the width limit.
        (1, 4128, 2046),
        (2, 1056, 1026),
        (3, 4128, 2048),
        (4, 4128, 2050),
        (17, 64, 6),
        // Split K over eight subgroups. Cover complete and partial K
        // iterations, then a padded output slice with a linked bias.
        (1, 8192, 260),
        (1, 8224, 12),
        (1, 8224, 14),
    ] {
        let mut packed = vec![0_u8; columns * (depth / 32) * 34];
        for (i, block) in packed.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() {
                *q = ((i + 2 * j) % 17) as u8;
            }
        }
        let mut graph = ir();
        graph.set_opset_import(String::new(), 29);
        let x = graph.create_value(DataType::Float32, static_shape([rows, depth]));
        let p = graph.create_value(DataType::Uint8, static_shape([packed.len()]));
        let w = graph.create_value(DataType::Float32, static_shape([columns, depth]));
        let y = graph.create_value(DataType::Float32, static_shape([rows, columns]));
        for id in [x, p] {
            graph.add_input(id);
        }
        graph.add_output(y);
        let mut decode = Node::new(NodeId(0), "DequantizePacked", vec![Some(p)], vec![w]);
        decode.attributes.insert(
            "format".into(),
            Attribute::String(nxrt_ir::dequantize_packed::Format::Q8_0.name().into()),
        );
        decode.attributes.insert(
            "shape".into(),
            Attribute::Ints(vec![columns as i64, depth as i64]),
        );
        graph.insert_node(decode);
        for (gemm, biased) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut graph = graph.clone();
            if gemm {
                let mut projection = Node::new(NodeId(1), "Gemm", vec![Some(x), Some(w)], vec![y]);
                if biased {
                    let c = graph.create_value(DataType::Float32, static_shape([columns]));
                    graph.add_input(c);
                    projection.push_input(Some(c));
                }
                projection
                    .attributes
                    .insert("transB".into(), Attribute::Int(1));
                graph.insert_node(projection);
            } else {
                let rhs = graph.create_value(DataType::Float32, static_shape([depth, columns]));
                graph.insert_node(Node::new(NodeId(1), "Transpose", vec![Some(w)], vec![rhs]));
                graph.insert_node(Node::new(
                    NodeId(2),
                    "MatMul",
                    vec![Some(x), Some(rhs)],
                    vec![y],
                ));
            }
            if !gemm && biased {
                let out = channel_add(&mut graph, y, true);
                graph.set_outputs(vec![out]);
                nxrt_optimizer::standard_fusion::ChannelBiasFusion
                    .run(&mut graph, &PassContext::new())?;
                let projection = graph.node(graph.value(out).producer().unwrap());
                assert!(nxrt_ir::packed_matmul::channel_product(&graph, projection).is_some());
            }
            let mut plan = graph.clone();
            #[cfg(feature = "fusion-ablation")]
            {
                let mut control = device.api().clone();
                control.ablation = control
                    .ablation
                    .without([nxrt_optimizer::ablation::Fusion::PackedMatMul]);
                crate::drift::graph::rewrite_packed(&control, &mut plan, &PassContext::new())?;
                assert_eq!(plan.num_nodes(), graph.num_nodes());
                assert!(
                    plan.nodes()
                        .values()
                        .any(|n| n.op_type == "DequantizePacked")
                );
            }
            crate::drift::graph::rewrite_packed(device.api(), &mut plan, &PassContext::new())?;
            assert_eq!(plan.num_nodes(), 1 + usize::from(biased));
            assert_eq!(
                plan.nodes()
                    .values()
                    .filter(|n| crate::packed_matmul::accepts_graph(n))
                    .count(),
                1
            );
            let executable = crate::drift::graph::compile(&device, &graph)?;
            let input: Vec<_> = (0..rows * depth)
                .map(|i| ((i * 13 % 23) as f32 - 11.) / 64.)
                .collect();
            let activation = shared(&device, &input)?;
            let mut weights = device.allocate(packed.len(), true)?;
            weights.host_bytes()?.copy_from_slice(&packed);
            let mut result = device.allocate(rows * columns * 4, true)?;
            let c: Vec<_> = (0..columns).map(|j| j as f32 * 0.25 - 0.5).collect();
            let bias = shared(&device, &c)?;
            let mut inputs = vec![
                activation.span(0..input.len() * 4)?,
                weights.span(0..packed.len())?,
            ];
            if biased {
                inputs.push(bias.span(0..columns * 4)?);
            }
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &inputs,
                outputs: &[result.span(0..rows * columns * 4)?],
            }])?;
            let original = result.host_bytes()?.to_vec();
            let executable = crate::drift::graph::replay_runtime(plan.clone(), |g| {
                crate::drift::graph::compile(&device, g)
            })?;
            result.host_bytes()?.fill(0);
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &inputs,
                outputs: &[result.span(0..rows * columns * 4)?],
            }])?;
            assert_eq!(result.host_bytes()?, original);

            if rows == 1 {
                use nxrt_ir::{RUNTIME_DOMAIN, sample_logits};
                let logits = plan.outputs()[0];
                let params =
                    plan.create_value(DataType::Float32, static_shape([sample_logits::PARAMS_LEN]));
                let token =
                    plan.create_value(DataType::Int32, static_shape([sample_logits::RESULT_LEN]));
                plan.add_input(params);
                plan.insert_node(
                    Node::new(
                        NodeId(0),
                        sample_logits::OP,
                        vec![Some(logits), Some(params)],
                        vec![token],
                    )
                    .with_domain(RUNTIME_DOMAIN),
                );
                plan.set_outputs(vec![logits, token]);
                let executable = crate::drift::graph::replay_runtime(plan, |g| {
                    crate::drift::graph::compile(&device, g)
                })?;
                let params = shared(
                    &device,
                    &sample_logits::encode_params(0., 0, 1., 0., true, 0.5, false),
                )?;
                let mut sample = device.allocate(sample_logits::RESULT_LEN * 4, true)?;
                inputs.push(params.span(0..sample_logits::PARAMS_LEN * 4)?);
                result.host_bytes()?.fill(0);
                device.execute(&[Dispatch {
                    executable: &executable,
                    inputs: &inputs,
                    outputs: &[
                        result.span(0..columns * 4)?,
                        sample.span(0..sample_logits::RESULT_LEN * 4)?,
                    ],
                }])?;
                assert_eq!(result.host_bytes()?, original);
                let scores = original
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>();
                let winner = (0..columns)
                    .min_by(|&a, &b| scores[b].total_cmp(&scores[a]))
                    .unwrap();
                assert_eq!(
                    sample.host_bytes()?,
                    [winner as i32, 0].map(i32::to_le_bytes).concat()
                );
            }
            let expected: Vec<_> = input
                .chunks_exact(depth)
                .flat_map(|row| q8_reference(&packed, row))
                .enumerate()
                .map(|(i, x)| if biased { x + c[i % columns] } else { x })
                .collect();
            assert!(
                max_abs_difference(result.host_bytes()?, &expected) < 1e-5,
                "gemm={gemm}, biased={biased}, rows={rows}, depth={depth}, columns={columns}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_q8_swiglu_and_scalar_gate() -> anyhow::Result<()> {
    check_packed_swiglu(
        [nxrt_ir::dequantize_packed::Format::Q8_0; 2],
        512,
        12,
        Some(metal_device()?),
    )
}
