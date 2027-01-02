use super::*;

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_matrix_input_rebinds_shared_rows() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let a = builder.input(Tensor::new([1, 1, 2, 32], Scalar::F32)?)?;
    let b = builder.matrix_input(Tensor::new([1, 1, 32, 512], Scalar::F32)?)?;
    let product = builder.matmul(&a, &b)?;
    let executable = builder.compile(&[product])?;
    // Select two distant rows. Changing the binding must invalidate both.
    let mut selectors = [0.; 64];
    selectors[1] = 1.;
    selectors[63] = 1.;
    let left = shared(&device, &selectors)?;
    let weights: Vec<_> = (0..32 * 512).map(|i| i as f32).collect();
    let first = shared(&device, &weights)?;
    let second = shared(&device, &weights.iter().map(|x| -x).collect::<Vec<_>>())?;
    let mut output = device.allocate(1024 * size_of::<f32>(), true)?;
    for (rhs, sign) in [(&first, 1.), (&second, -1.), (&first, 1.)] {
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[
                left.span(0..std::mem::size_of_val(&selectors))?,
                rhs.span(0..std::mem::size_of_val(weights.as_slice()))?,
            ],
            outputs: &[output.span(0..1024 * size_of::<f32>())?],
        }])?;
        let expected: Vec<_> = weights[512..1024]
            .iter()
            .chain(&weights[31 * 512..])
            .map(|x| x * sign)
            .collect();
        assert_eq!(max_abs_difference(output.host_bytes()?, &expected), 0.);
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_v5_whole_graph_rebinds_flat_shared_input() -> anyhow::Result<()> {
    use crate::drift::builder::Unary;

    let device = metal_device()?;
    let elements = 16_384;
    let bytes = elements * size_of::<f32>();
    let mut builder = device.builder()?;
    let input = builder.input(Tensor::new([1, 1, 1, elements as i32], Scalar::F32)?)?;
    let negative = builder.unary(Unary::Neg, &input)?;
    let executable = builder.compile(&[negative])?;
    let first = shared(&device, &vec![7.; elements])?;
    let second = shared(&device, &vec![-3.; elements])?;
    let mut output = device.allocate(bytes, true)?;
    for (input, expected) in [(&first, -7.), (&second, 3.), (&first, -7.)] {
        device.execute(&[Dispatch {
            executable: &executable,
            inputs: &[input.span(0..bytes)?],
            outputs: &[output.span(0..bytes)?],
        }])?;
        assert_eq!(
            max_abs_difference(output.host_bytes()?, &vec![expected; elements]),
            0.
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_host_plane_packing_preserves_rows_and_channel_tails() -> anyhow::Result<()> {
    let device = metal_device()?;
    // Swap H and W to make every row and channel observable. Cross the
    // staging threshold with single-channel planes with and without a batch
    // stride, plus channel-aligned and partial slices.
    for (scalar, batch, height, width, channels) in [
        (Scalar::F32, 1, 3, 7, 1),
        (Scalar::I32, 1, 3, 7, 6),
        (Scalar::F32, 1, 3, 7, 11),
        (Scalar::F32, 1, 3, 7, 128),
        (Scalar::I32, 3, 1, 5, 1),
        (Scalar::F32, 3, 3, 1, 4),
        (Scalar::I32, 3, 3, 7, 9),
        (Scalar::F32, 2, 4, 24, 40),
        (Scalar::F32, 2, 3, 7, 7),
        (Scalar::F32, 1, 3, 7, 1024),
        (Scalar::I32, 1, 8, 17, 128),
        (Scalar::F32, 1, 7, 19, 132),
        (Scalar::F32, 1, 129, 131, 1),
        (Scalar::I32, 2, 91, 97, 1),
    ] {
        let mut builder = device.builder()?;
        let input = builder.input(Tensor::new([batch, height, width, channels], scalar)?)?;
        let output = builder.transpose(&input, [0, 2, 1, 3])?;
        let executable = builder.compile(&[output])?;
        let count = (batch * height * width * channels) as usize;
        let mut values = vec![vec![0.; count], vec![0.; count]];
        for sign in [1., -1.] {
            for (i, x) in values[0].iter_mut().enumerate() {
                *x = sign * (i + 1) as f32;
            }
            host_run(&executable, &mut values, &[0], &[1])?;
            for b in 0..batch {
                for y in 0..height {
                    for x in 0..width {
                        let src = ((b * height + y) * width + x) * channels;
                        let dst = ((b * width + x) * height + y) * channels;
                        assert_eq!(
                            &values[1][dst as usize..(dst + channels) as usize],
                            &values[0][src as usize..(src + channels) as usize]
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_whole_graph_groups_index_statuses() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let tensor = Tensor::new([1; 4], Scalar::F32)?;
    let slots = (0..17).collect::<Vec<_>>();
    let flags = slots
        .iter()
        .map(|_| builder.input(tensor))
        .collect::<crate::drift::Result<Vec<_>>>()?;
    // Force multiple groups and a one-flag remainder independently of the GPU.
    let result = crate::drift::graph::combine_index_status(&mut builder, flags, 5)?
        .expect("the graph produces an index status");
    let executable = builder.compile(&[result])?;
    let mut words = vec![vec![0.0]; 18];
    host_run(&executable, &mut words, &slots, &[17])?;
    assert_eq!(words[17], [0.0]);
    for invalid in [0, 4, 16] {
        words[invalid][0] = 1.0;
        host_run(&executable, &mut words, &slots, &[17])?;
        assert_eq!(words[17], [1.0]);
        words[invalid][0] = 0.0;
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_transpose_reads_pending_row_view() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let input = builder.input(Tensor::new([1, 1, 2, 6], Scalar::F32)?)?;
    let view = builder.reshape(&input, [1, 2, 2, 3])?;
    let output = builder.transpose(&view, [0, 1, 3, 2])?;
    let executable = builder.compile(&[output])?;
    let mut words = vec![(0..12).map(|word| word as f32).collect(), vec![0.; 12]];
    host_run(&executable, &mut words, &[0], &[1])?;
    assert_eq!(words[1], [0., 3., 1., 4., 2., 5., 6., 9., 7., 10., 8., 11.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_visibility_bitmap_handles_duplicate_invalid_and_padded_ranks() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let indices = builder.input(Tensor::new([1, 1, 2, 14], Scalar::I32)?)?;
    let output = crate::drift::visibility::emit(
        &mut builder,
        &indices,
        Tensor::new([1, 1, 2, 35], Scalar::I32)?,
    )?;
    let executable = builder.compile(&[output])?;
    let ranks = [
        0_i64,
        31,
        32,
        34,
        34,
        -1,
        (1 << 32) + 2, // First row
        -1,
        -5,
        35,
        i64::MAX,
        i64::MIN,
        36,
        99, // Second row
    ];
    let indices = ranks
        .into_iter()
        .flat_map(|index| {
            [
                f32::from_bits(index as u32),
                f32::from_bits((index >> 32) as u32),
            ]
        })
        .collect();
    let mut values = vec![indices, vec![0.0; 70]];
    host_run(&executable, &mut values, &[0], &[1])?;
    let present: Vec<_> = values[1]
        .iter()
        .enumerate()
        .filter_map(|(position, mask)| (mask.to_bits() != 0).then_some(position))
        .collect();
    assert_eq!(present, [0, 31, 32, 34]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_visibility_publishes_last_visible_block() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    if !builder.supports_x_workgroup(128)? {
        return Ok(());
    }
    let indices = builder.input(Tensor::new([1, 1, 1, 10], Scalar::I32)?)?;
    let (mask, limit) = crate::drift::visibility::emit_mask(
        &mut builder,
        &indices,
        Tensor::new([1, 1, 1, 4096], Scalar::I32)?,
        true,
    )?;
    let executable = builder.compile(&[mask, limit.expect("visibility limit")])?;
    for (ranks, expected) in [
        ([0_i64, 33, 33, 4096, -1], 9),
        ([0, 33, 4095, 4096, (1 << 32) + 1], 1024),
        ([-1, -1, -1, -1, -1], 0),
    ] {
        let ranks = ranks
            .into_iter()
            .flat_map(|index| {
                [
                    f32::from_bits(index as u32),
                    f32::from_bits((index >> 32) as u32),
                ]
            })
            .collect();
        let mut values = vec![ranks, vec![0.; 4096], vec![0.]];
        host_run(&executable, &mut values, &[0], &[1, 2])?;
        assert_eq!(values[2][0].to_bits(), expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_broadcast_matmul_reads_packed_f16_rows() -> anyhow::Result<()> {
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let left = builder.input(Tensor::new([1, 2, 3, 16], Scalar::F32)?)?;
    let right = builder.input(Tensor::new([1, 1, 1, 72], Scalar::I32)?)?;
    let descriptor = Tensor::new([1, 2, 3, 9], Scalar::F32)?;
    let output = crate::drift::packed_rhs_matmul::emit(
        &mut builder,
        &left,
        &right,
        nxrt_ir::DataType::Float16,
        descriptor,
        false,
        false,
        None,
    )?;
    let activated = crate::drift::packed_rhs_matmul::emit(
        &mut builder,
        &left,
        &right,
        nxrt_ir::DataType::Float16,
        descriptor,
        true,
        false,
        None,
    )?;
    let reduced = crate::drift::packed_rhs_matmul::emit(
        &mut builder,
        &left,
        &right,
        nxrt_ir::DataType::Float16,
        Tensor::new([1, 1, 2, 9], Scalar::F32)?,
        true,
        true,
        None,
    )?;
    let mask = builder.input(Tensor::new([1, 1, 2, 9], Scalar::I32)?)?;
    let masked = crate::drift::packed_rhs_matmul::emit(
        &mut builder,
        &left,
        &right,
        nxrt_ir::DataType::Float16,
        Tensor::new([1, 1, 2, 9], Scalar::F32)?,
        true,
        true,
        Some((&mask, 2.)),
    )?;
    let executable = builder.compile(&[output, activated, reduced, masked])?;
    let queries: Vec<f32> = (0..96).map(|index| (index % 13) as f32 - 6.).collect();
    let keys: Vec<_> = (0..144)
        .map(|index| {
            [
                (0x3c00_u16, 1.),
                (0x4000, 2.),
                (0xbc00, -1.),
                (0x3800, 0.5),
                (0, 0.),
            ][(3 * index + index / 16) % 5]
        })
        .collect();
    let packed = keys
        .chunks_exact(2)
        .map(|pair| f32::from_bits(u32::from(pair[0].0) | (u32::from(pair[1].0) << 16)))
        .collect();
    let expected: Vec<f32> = queries
        .chunks_exact(16)
        .flat_map(|query| {
            keys.chunks_exact(16)
                .map(move |key| query.iter().zip(key).map(|(x, (_, y))| x * y).sum::<f32>())
        })
        .collect();
    let mask: Vec<_> = (0..18).map(|index| index < 9 && index % 3 != 1).collect();
    let mask_bits = mask
        .iter()
        .map(|&active| f32::from_bits(u32::from(active)))
        .collect();
    let mut values = vec![
        queries,
        packed,
        mask_bits,
        vec![0.; 54],
        vec![0.; 54],
        vec![0.; 18],
        vec![0.; 18],
    ];
    host_run(&executable, &mut values, &[0, 1, 2], &[3, 4, 5, 6])?;
    assert_eq!(values[3], expected);
    let activated: Vec<_> = expected.into_iter().map(|x| x.max(0.)).collect();
    assert_eq!(values[4], activated);
    let reduced: Vec<_> = activated
        .chunks_exact(27)
        .flat_map(|query| (0..9).map(move |key| query[key] + query[9 + key] + query[18 + key]))
        .collect();
    assert_eq!(values[5], reduced);
    let masked: Vec<_> = reduced
        .into_iter()
        .zip(mask)
        .map(|(score, active)| {
            if active {
                score / 2.
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    assert_eq!(values[6], masked);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_attention_reads_packed_f16_cache() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    graph.set_opset_import(String::new(), 23);
    let query = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 8]));
    let key = graph.create_value(DataType::Float16, static_shape([1, 1, 2, 8]));
    let value = graph.create_value(DataType::Float16, static_shape([1, 1, 2, 8]));
    let widened = [key, value].map(|source| {
        let out = graph.create_value(DataType::Float32, static_shape([1, 1, 2, 8]));
        let mut cast = Node::new(
            NodeId(graph.nodes().len() as u32),
            "Cast",
            vec![Some(source)],
            vec![out],
        );
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        out
    });
    let output = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 8]));
    for input in [query, key, value] {
        graph.add_input(input);
    }
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(2),
        "Attention",
        vec![Some(query), Some(widened[0]), Some(widened[1])],
        vec![output],
    ));
    let packed = [0x4000_3c00, 0x4400_4200, 0xc000_bc00, 0xc400_c200].map(f32::from_bits);
    let mut inputs_and_output = vec![vec![0.; 8], vec![0.; 8], packed.repeat(2), vec![0.; 8]];
    let executable = crate::drift::graph::compile(&device, &graph)?;
    host_run(&executable, &mut inputs_and_output, &[0, 1, 2], &[3])?;
    assert_eq!(inputs_and_output[3], [1., 2., 3., 4., -1., -2., -3., -4.]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_packed_half_scatter_preserves_cache_words() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};

    let device = metal_device()?;
    let mut builder = device.builder()?;
    let cache = Tensor::new([1, 1, 1, 24], Scalar::I32)?;
    let inputs = [
        builder.input(cache)?,
        builder.input(Tensor::new([1, 1, 1, 2], Scalar::I32)?)?,
        builder.input(Tensor::new([1, 1, 1, 8], Scalar::I32)?)?,
    ];
    let float_updates = builder.input(Tensor::new([1, 1, 1, 16], Scalar::F32)?)?;
    let mut scatter = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    let (output, status) = crate::scatter::emit_checked(
        &mut builder,
        &scatter,
        18,
        &inputs,
        &[vec![1, 2, 3, 8], vec![1, 1, 1, 1], vec![1, 2, 1, 8]],
        DataType::Float16,
        cache,
        true,
        false,
    )?;
    let (fused, _) = crate::scatter::emit_checked(
        &mut builder,
        &scatter,
        18,
        &[inputs[0].clone(), inputs[1].clone(), float_updates],
        &[vec![1, 2, 3, 8], vec![1, 1, 1, 1], vec![1, 2, 1, 8]],
        DataType::Float16,
        cache,
        false,
        true,
    )?;
    let executable = builder.compile(&[
        output,
        status.expect("checked scatter reports status"),
        fused,
    ])?;
    let mut values = vec![
        vec![f32::from_bits(0x3c00_8000); 24],
        vec![f32::from_bits(u32::MAX); 2],
        (0..8)
            .map(|word| f32::from_bits(0x4200_4000 + word))
            .collect(),
        (0..8)
            .flat_map(|word| [2. + word as f32 / 512. + 1. / 2048., 3.])
            .collect(),
        vec![0.; 24],
        vec![0.],
        vec![0.; 24],
    ];
    host_run(&executable, &mut values, &[0, 1, 2, 3], &[4, 5, 6])?;
    let mut expected = values[0].clone();
    expected[8..12].copy_from_slice(&values[2][..4]);
    expected[20..24].copy_from_slice(&values[2][4..]);
    assert_eq!(values[4], expected);
    assert_eq!(values[5], [0.]);
    assert_eq!(values[6], expected);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_scalar_scatter_updates_each_row_and_checks_signed_index() -> anyhow::Result<()> {
    check_scalar_scatter(false)?;
    check_scalar_scatter(true)
}

fn check_scalar_scatter(add: bool) -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};

    let device = metal_device()?;
    let mut builder = device.builder()?;
    let data = Tensor::new([1, 2, 3, 4], Scalar::F32)?;
    let inputs = [
        builder.input(data)?,
        builder.input(Tensor::new([1, 1, 1, 2], Scalar::I32)?)?,
        builder.input(Tensor::new([1, 2, 1, 4], Scalar::F32)?)?,
    ];
    let mut scatter = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    if add {
        scatter
            .attributes
            .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    }
    let (updated, status) = crate::scatter::emit_checked(
        &mut builder,
        &scatter,
        18,
        &inputs,
        &[vec![1, 2, 3, 4], vec![1, 1, 1, 1], vec![1, 2, 1, 4]],
        DataType::Float32,
        data,
        true,
        false,
    )?;
    let executable =
        builder.compile(&[updated, status.expect("checked scatter reports status")])?;
    let mut values = vec![
        vec![5.0; 24],
        vec![f32::from_bits(u32::MAX); 2],
        vec![1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0],
        vec![0.0; 24],
        vec![0.0],
    ];
    host_run(&executable, &mut values, &[0, 1, 2], &[3, 4])?;
    let mut expected = values[0].clone();
    for (index, update) in (8..12).chain(20..24).zip(&values[2]) {
        let destination = &mut expected[index];
        *destination = if add { *destination + *update } else { *update };
    }
    assert_eq!(values[3], expected);
    assert_eq!(values[4], [0.0]);

    values[1] = vec![0.0, f32::from_bits(1)];
    host_run(&executable, &mut values, &[0, 1, 2], &[3, 4])?;
    assert_eq!(values[3], values[0]);
    assert_eq!(values[4], [1.0]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_static_fill_preserves_signed_words_and_batch_geometry() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    let device = metal_device()?;
    let mut graph = ir();
    let shape = [2_i64, 3, 2, 3];
    let literal = -4_294_967_293_i64;
    let shape_id = graph.create_value(DataType::Int64, static_shape([4]));
    graph.set_initializer(
        shape_id,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![4],
                shape
                    .iter()
                    .flat_map(|extent| extent.to_le_bytes())
                    .collect(),
            )
            .into(),
        ),
    );
    for (id, dtype) in [(0, DataType::Int64), (1, DataType::Float32)] {
        let output = graph.create_value(dtype, static_shape(shape.map(|extent| extent as usize)));
        let mut node = Node::new(
            NodeId(id),
            "ConstantOfShape",
            vec![Some(shape_id)],
            vec![output],
        );
        if dtype == DataType::Int64 {
            node.attributes.insert(
                "value".into(),
                Attribute::Tensor(TensorData::from_raw(
                    dtype,
                    vec![1],
                    literal.to_le_bytes().to_vec(),
                )),
            );
        }
        graph.insert_node(node);
        graph.add_output(output);
    }
    let executable = crate::drift::graph::compile(&device, &graph)?;
    let low = literal as u32;
    let high = (literal >> 32) as u32;
    let mut values = vec![vec![0.0; 72], vec![1.0; 36]];
    host_run(&executable, &mut values, &[], &[0, 1])?;
    assert!(
        values[0]
            .chunks_exact(2)
            .all(|words| { [words[0].to_bits(), words[1].to_bits()] == [low, high] })
    );
    assert_eq!(values[1], vec![0.0; 36]);
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_v5_packed_expert_mixture_preserves_token_routes() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, static_shape};
    use nxrt_ir::{RUNTIME_DOMAIN, quantized_grouped::PACKED_EXPERT_MLP_OP};

    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut bank = vec![0_u8; 2 * 256 * 144];
    for (row, block) in bank.chunks_exact_mut(144).enumerate() {
        block[..2].copy_from_slice(&[0, 0x3c]);
        block[4] = 1;
        block[16] = if row < 256 { 1 } else { 2 };
    }
    let mut activation = [0_f32; 512];
    activation[0] = 1.;
    activation[256] = 2.;
    let routes = [0_i64, 1, 1, 0];
    let coefficients = [0.25_f32, 0.75, 0.125, 0.875];
    let run = |tokens: usize, first: usize| -> anyhow::Result<Vec<f32>> {
        let mut graph = ir();
        graph.set_opset_import(RUNTIME_DOMAIN, 1);
        let x = graph.create_value(DataType::Float32, static_shape([tokens, 256]));
        let gate = graph.create_value(DataType::Uint8, static_shape([bank.len()]));
        let indices = graph.create_value(DataType::Int64, static_shape([tokens, 2]));
        let up = graph.create_value(DataType::Uint8, static_shape([bank.len()]));
        let down = graph.create_value(DataType::Uint8, static_shape([bank.len()]));
        let weights = graph.create_value(DataType::Float32, static_shape([tokens, 2]));
        let output = graph.create_value(DataType::Float32, static_shape([tokens, 256]));
        let ids = [x, gate, indices, up, down, weights];
        for id in ids {
            graph.add_input(id);
        }
        graph.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            PACKED_EXPERT_MLP_OP,
            ids.map(Some).to_vec(),
            vec![output],
        );
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        for name in ["format", "up_format", "down_format"] {
            let format = nxrt_ir::dequantize_packed::Format::Q4K.name();
            node.attributes
                .insert(name.into(), Attribute::String(format.into()));
        }
        for name in ["shape", "down_shape"] {
            node.attributes
                .insert(name.into(), Attribute::Ints(vec![2, 256, 256]));
        }
        node.attributes
            .insert("mixture_selections".into(), Attribute::Int(2));
        graph.insert_node(node);
        let kernel = crate::drift::graph::replay_runtime(graph, |g| {
            crate::drift::graph::prepare(backend.primitive_api.clone(), g)
        })?;

        let activations = [tokens, 256];
        let selections = [tokens, 2];
        let bytes = [bank.len()];
        let cpu = DeviceId::cpu();
        let bank_view = || {
            TensorView::new(
                DevicePtr(bank.as_ptr().cast()),
                DataType::Uint8,
                &bytes,
                &[1],
                cpu,
            )
        };
        let inputs = [
            TensorView::new(
                DevicePtr(activation[first * 256..].as_ptr().cast()),
                DataType::Float32,
                &activations,
                &[256, 1],
                cpu,
            ),
            bank_view(),
            TensorView::new(
                DevicePtr(routes[first * 2..].as_ptr().cast()),
                DataType::Int64,
                &selections,
                &[2, 1],
                cpu,
            ),
            bank_view(),
            bank_view(),
            TensorView::new(
                DevicePtr(coefficients[first * 2..].as_ptr().cast()),
                DataType::Float32,
                &selections,
                &[2, 1],
                cpu,
            ),
        ];
        let mut result = vec![0_f32; tokens * 256];
        kernel.execute(
            &inputs,
            &mut [TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &activations,
                &[256, 1],
                cpu,
            )],
        )?;
        Ok(result)
    };
    let batched = run(2, 0)?;
    assert!(batched[0] > 0. && batched[0] != batched[256]);
    for (row, batched) in batched.chunks_exact(256).enumerate() {
        assert_eq!(batched, run(1, row)?);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_attention_prefix_replays_causal_and_full_rows() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, static_shape};
    let device = metal_device()?;
    // Exercise both the single-workgroup and split-K paths with the
    // same executable replayed across empty, partial and full prefixes.
    for (rows, causal, capacity) in [
        (1usize, true, 8usize),
        (3, true, 8),
        (3, false, 8),
        (1, true, 9),
        (3, false, 11),
        (1, true, 260),
        (3, true, 261),
        (1, false, 262),
        (1, true, 2051),
        (4, true, 1152),
        (3, false, 260),
    ] {
        let mut graph = ir();
        graph.set_opset_import("", 29);
        let q = graph.create_value(DataType::Float32, static_shape([1, 2, rows, 8]));
        let k = graph.create_value(DataType::Float32, static_shape([1, 1, capacity, 8]));
        let v = graph.create_value(DataType::Float32, static_shape([1, 1, capacity, 4]));
        let length = graph.create_value(DataType::Int64, static_shape([1]));
        let y = graph.create_value(DataType::Float32, static_shape([1, 2, rows, 4]));
        graph.set_inputs(vec![q, k, v, length]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), None, None, None, Some(length)],
            vec![y],
        );
        node.attributes
            .insert("is_causal".into(), Attribute::Int(i64::from(causal)));
        node.attributes.insert("scale".into(), Attribute::Float(1.));
        graph.insert_node(node);
        let executable = crate::drift::graph::compile(&device, &graph)?;
        for valid in [5usize, 0, 1, capacity - 1, capacity] {
            let mut data = vec![
                (0..16 * rows)
                    .map(|i| {
                        if i % 8 == 0 {
                            (i / 8 + 1) as f32 / 8.
                        } else {
                            0.
                        }
                    })
                    .collect(),
                (0..8 * capacity)
                    .map(|i| if i % 8 == 0 { (i / 8 % 13) as f32 } else { 0. })
                    .collect(),
                (0..4 * capacity)
                    .map(|i| {
                        if i / 4 < valid {
                            (i / 4 % 7 + 1) as f32
                        } else {
                            f32::NAN
                        }
                    })
                    .collect(),
                vec![f32::from_bits(valid as u32), 0.],
                vec![f32::NAN; 8 * rows],
            ];
            host_run(&executable, &mut data, &[0, 1, 2, 3], &[4])?;
            for (i, &value) in data[4].iter().enumerate() {
                let visible = if causal {
                    valid.saturating_sub(rows - 1 - (i / 4) % rows)
                } else {
                    valid
                };
                let expected = if visible == 0 {
                    0.
                } else {
                    let q = (i / 4 + 1) as f64 / 8.;
                    let mut sum = 0.;
                    let mut total = 0.;
                    for token in 0..visible {
                        let weight = (q * (token % 13) as f64).exp();
                        sum += weight * (token % 7 + 1) as f64;
                        total += weight;
                    }
                    (sum / total) as f32
                };
                assert!(
                    (value - expected).abs() < 1e-5,
                    "{capacity} keys, {rows} rows, causal={causal}, valid={valid}, i={i}: {value} vs {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_channel_scatter_keeps_row_boundaries_duplicates_and_status() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};
    let device = metal_device()?;
    for reduction in ["none", "add", "mul", "min", "max"] {
        let mut builder = device.builder()?;
        let data = Tensor::new([1, 1, 2, 8], Scalar::F32)?;
        let inputs = [
            builder.input(data)?,
            builder.input(Tensor::new([1, 1, 1, 12], Scalar::I32)?)?,
            builder.input(Tensor::new([1, 1, 2, 3], Scalar::F32)?)?,
        ];
        let mut node = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
        node.attributes.insert("axis".into(), Attribute::Int(-1));
        node.attributes.insert(
            "reduction".into(),
            Attribute::String(reduction.as_bytes().to_vec()),
        );
        let (out, status) = crate::scatter::emit_checked(
            &mut builder,
            &node,
            18,
            &inputs,
            &[vec![2, 8], vec![2, 3], vec![2, 3]],
            DataType::Float32,
            data,
            true,
            false,
        )?;
        let exec = builder.compile(&[out, status.unwrap()])?;
        let indices = if reduction == "none" {
            [0i64, 4, -1, -8, 3, 7]
        } else {
            [0i64, 4, -4, -8, 7, -1]
        };
        let mut values = vec![
            vec![2.; 16],
            indices
                .iter()
                .flat_map(|&id| [f32::from_bits(id as u32), f32::from_bits((id >> 32) as u32)])
                .collect(),
            vec![1., 2., 3., 4., 5., 6.],
            vec![0.; 16],
            vec![0.],
        ];
        for invalid in [false, true] {
            if invalid {
                values[1][11] = f32::from_bits(1);
            }
            host_run(&exec, &mut values, &[0, 1, 2], &[3, 4])?;
            let mut expected = values[0].clone();
            for (i, &id) in indices.iter().enumerate().take(6 - usize::from(invalid)) {
                let dst = &mut expected[i / 3 * 8 + id.rem_euclid(8) as usize];
                let x = values[2][i];
                *dst = match reduction {
                    "add" => *dst + x,
                    "mul" => *dst * x,
                    "min" => dst.min(x),
                    "max" => dst.max(x),
                    _ => x,
                };
            }
            assert_eq!(values[3], expected);
            assert_eq!(values[4], [if invalid { 1. } else { 0. }]);
        }
        if matches!(reduction, "min" | "max") {
            values[1][11] = f32::from_bits(u32::MAX);
            values[0][0] = f32::NAN;
            values[2][1] = f32::NAN;
            host_run(&exec, &mut values, &[0, 1, 2], &[3, 4])?;
            assert!(values[3][0].is_nan() && values[3][4].is_nan());
            assert_eq!(values[4], [0.]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_channel_scatter_reads_shared_indices_and_distinct_updates() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};
    let device = metal_device()?;
    let mut builder = device.builder()?;
    let data = Tensor::new([1, 1, 2, 8], Scalar::F32)?;
    let inputs = [
        builder.input(data)?,
        builder.input(Tensor::new([1, 1, 1, 6], Scalar::I32)?)?,
        builder.input(Tensor::new([1, 1, 2, 3], Scalar::F32)?)?,
    ];
    let mut node = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
    node.attributes.insert("axis".into(), Attribute::Int(-1));
    node.attributes
        .insert("reduction".into(), Attribute::String(b"add".to_vec()));
    let (out, status) = crate::scatter::emit_checked(
        &mut builder,
        &node,
        18,
        &inputs,
        &[vec![2, 8], vec![1, 3], vec![2, 3]],
        DataType::Float32,
        data,
        true,
        false,
    )?;
    let exec = builder.compile(&[out, status.unwrap()])?;
    let mut values = vec![
        vec![0.; 16],
        [0i64, 7, -1]
            .iter()
            .flat_map(|&id| [f32::from_bits(id as u32), f32::from_bits((id >> 32) as u32)])
            .collect(),
        vec![1., 2., 3., 4., 5., 6.],
        vec![0.; 16],
        vec![0.],
    ];
    for invalid in [false, true] {
        if invalid {
            values[1][5] = f32::from_bits(1);
        }
        host_run(&exec, &mut values, &[0, 1, 2], &[3, 4])?;
        let mut expected = vec![0.; 16];
        expected[0] = 1.;
        expected[7] = if invalid { 2. } else { 5. };
        expected[8] = 4.;
        expected[15] = if invalid { 5. } else { 11. };
        assert_eq!(values[3], expected);
        assert_eq!(values[4], [if invalid { 1. } else { 0. }]);
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_channel_scatter_scans_sparse_tiles_in_index_order() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId};
    let device = metal_device()?;
    let len = 67;
    // The narrower row uses the regular scan. The wider one spans the
    // grid boundary and ends with a partially occupied grid row.
    for width in [512, 2176] {
        for reduction in ["none", "add", "mul", "min", "max"] {
            for rows in [1, 2] {
                let mut builder = device.builder()?;
                let data = Tensor::new([1, 1, 2, width as i32], Scalar::F32)?;
                let inputs = [
                    builder.input(data)?,
                    builder.input(Tensor::new(
                        [1, 1, 1, (2 * rows * len) as i32],
                        Scalar::I32,
                    )?)?,
                    builder.input(Tensor::new([1, 1, 2, len as i32], Scalar::F32)?)?,
                ];
                let mut node = Node::new(NodeId(0), "ScatterElements", Vec::new(), Vec::new());
                node.attributes.insert("axis".into(), Attribute::Int(-1));
                node.attributes.insert(
                    "reduction".into(),
                    Attribute::String(reduction.as_bytes().to_vec()),
                );
                let (out, status) = crate::scatter::emit_checked(
                    &mut builder,
                    &node,
                    18,
                    &inputs,
                    &[vec![2, width], vec![rows, len], vec![2, len]],
                    DataType::Float32,
                    data,
                    true,
                    false,
                )?;
                let exec = builder.compile(&[out, status.unwrap()])?;
                let mut ids = (0..rows * len)
                    .map(|i| {
                        // Exercise a full 32-bit mask before moving to other tiles.
                        if i < 32 {
                            i as i64
                        } else {
                            (i * 7) as i64 % width as i64
                        }
                    })
                    .collect::<Vec<_>>();
                let mut updates = (0..2 * len).map(|i| (i % 3 + 1) as f32).collect::<Vec<_>>();
                // Lane 31, a second chunk and a partial final chunk all hit
                // the final channel. Reordering the additions loses the unit.
                if reduction != "none" {
                    for (i, x) in [(31, 1e20), (32, -1e20), (66, 1.)] {
                        ids[i] = -1;
                        if reduction == "add" {
                            updates[i] = x;
                        }
                    }
                }
                for invalid in [false, true] {
                    if invalid {
                        ids[63] = 1i64 << 32;
                    }
                    let mut values = vec![
                        vec![2.; width * 2],
                        ids.iter()
                            .flat_map(|&id| {
                                [f32::from_bits(id as u32), f32::from_bits((id >> 32) as u32)]
                            })
                            .collect(),
                        updates.clone(),
                        vec![0.; width * 2],
                        vec![0.],
                    ];
                    host_run(&exec, &mut values, &[0, 1, 2], &[3, 4])?;
                    let mut expected = values[0].clone();
                    for (i, &x) in updates.iter().enumerate() {
                        let id = ids[i % ids.len()];
                        if id >= width as i64 {
                            continue;
                        }
                        let dst =
                            &mut expected[i / len * width + id.rem_euclid(width as i64) as usize];
                        *dst = match reduction {
                            "add" => *dst + x,
                            "mul" => *dst * x,
                            "min" => dst.min(x),
                            "max" => dst.max(x),
                            _ => x,
                        };
                    }
                    assert_eq!(values[3], expected);
                    assert_eq!(values[4], [if invalid { 1. } else { 0. }]);
                }
            }
        }
    }
    Ok(())
}
