use super::*;

#[test]
#[ignore = "requires built Drift plugin and native Metal backend libraries"]
fn division_rounds_before_linked_affine_consumers() -> anyhow::Result<()> {
    let build = strict_test_builder()?;
    for region in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        graph.set_opset_import("pkg.nxrt._private.drift", 1);
        let shape = [2, 3, 5, 37];
        let x = graph.create_named_value("x", DataType::Float32, static_shape(shape));
        let d = graph.create_named_value("d", DataType::Float32, static_shape([2, 1, 1, 1]));
        let half = graph.create_named_value("half", DataType::Float32, vec![]);
        let two = graph.create_named_value("two", DataType::Float32, vec![]);
        let y = graph.create_named_value("y", DataType::Float32, static_shape(shape));
        for id in [x, d, half, two] {
            graph.add_input(id);
        }
        graph.add_output(y);
        if region {
            // Reload the existing wire format to exercise the region builder,
            // independently of whole-graph source admission and fusion.
            let mut code = Vec::new();
            for (op, a, b) in [(2, 0, 1), (29, 4, 2), (1, 5, 3)] {
                code.extend([op, a, b]);
                code.extend(shape.map(|n| n as i64));
                code.extend([0; 8]);
            }
            let mut node = Node::new(
                NodeId(0),
                "Region",
                vec![Some(x), Some(d), Some(half), Some(two)],
                vec![y],
            );
            node.set_domain("pkg.nxrt._private.drift");
            node.attributes
                .insert("instructions".into(), Attribute::Ints(code));
            node.attributes
                .insert("output_slots".into(), Attribute::Ints(vec![6]));
            graph.insert_node(node);
        } else {
            let q = graph.create_named_value("q", DataType::Float32, static_shape(shape));
            let shifted =
                graph.create_named_value("shifted", DataType::Float32, static_shape(shape));
            for (i, op, a, b, out) in [
                (0, "Div", x, d, q),
                (1, "Sub", q, half, shifted),
                (2, "Mul", shifted, two, y),
            ] {
                graph.insert_node(Node::new(NodeId(i), op, vec![Some(a), Some(b)], vec![out]));
            }
        }
        let mut session = build(graph)?;
        // A non-power-of-two divisor and values on both sides of cancellation
        // distinguish rounded division from a linked reassociated expression.
        let row = 3 * 5 * 37;
        let values: Vec<_> = (0..2 * row)
            .map(|i| 2. * (i % row) as f32 / (row - 1) as f32)
            .collect();
        let divisors = [2.000001_f32, 2.000003_f32];
        let x = Tensor::from_f32(&shape, &values)?;
        let d = Tensor::from_f32(&[2, 1, 1, 1], &divisors)?;
        let half = Tensor::from_f32(&[], &[0.5])?;
        let two = Tensor::from_f32(&[], &[2.])?;
        for _ in 0..2 {
            let actual = session.run(&[("x", &x), ("d", &d), ("half", &half), ("two", &two)])?;
            for (i, actual) in actual[0].to_vec_f32().into_iter().enumerate() {
                let quotient = values[i] / divisors[i / row];
                let expected = (quotient - 0.5) * 2.;
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "region={region} element={i}: {actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built Drift plugin and native Metal backend libraries"]
fn convolution_regions_preserve_bias_groups_and_shared_outputs() -> anyhow::Result<()> {
    let build = strict_test_builder()?;
    for bias in [false, true] {
        for (((group, mode), standalone), activation) in [1, 2]
            .into_iter()
            .flat_map(|g| ["NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"].map(|m| (g, m)))
            .flat_map(|spec| [false, true].map(|standalone| (spec, standalone)))
            .flat_map(|spec| ["Relu", "Swish"].map(|activation| (spec, activation)))
        {
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 29);
            let x_shape = [2, 4, 8, 9];
            let w_shape = [6, 4 / group, 3, 3];
            let out_shape = if mode == "VALID" {
                [2, 6, 3, 4]
            } else {
                [2, 6, 4, 5]
            };
            let x = graph.create_named_value("x", DataType::Float32, static_shape(x_shape));
            let w = graph.create_named_value("w", DataType::Float32, static_shape(w_shape));
            graph.add_input(x);
            graph.add_input(w);
            let mut ports = vec![Some(x), Some(w)];
            if bias {
                let b = graph.create_named_value("b", DataType::Float32, static_shape([6]));
                graph.add_input(b);
                ports.push(Some(b));
            }
            let c = graph.create_named_value("c", DataType::Float32, static_shape(out_shape));
            let y = graph.create_named_value("y", DataType::Float32, static_shape(out_shape));
            let mut conv = Node::new(NodeId(0), "Conv", ports, vec![c]);
            if mode == "NOTSET" {
                conv.attributes
                    .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
            } else {
                conv.attributes
                    .insert("auto_pad".into(), Attribute::String(mode.into()));
            }
            conv.attributes
                .insert("strides".into(), Attribute::Ints(vec![2, 2]));
            conv.attributes
                .insert("group".into(), Attribute::Int(group as i64));
            graph.insert_node(conv);
            graph.add_output(c);
            if !standalone {
                graph.insert_node(Node::new(NodeId(1), activation, vec![Some(c)], vec![y]));
                graph.add_output(y);
            }
            let mut cpu = InferenceSession::from_graph(graph.clone())?;
            let mut metal = build(graph)?;
            let mut data: Vec<_> = (0..x_shape.iter().product())
                .map(|i| ((i * 13 % 31) as f32 - 15.) / 16.)
                .collect();
            let weights: Vec<_> = (0..w_shape.iter().product())
                .map(|i| ((i * 7 % 17) as f32 - 8.) / 32.)
                .collect();
            let w = Tensor::from_f32(&w_shape, &weights)?;
            let b = Tensor::from_f32(&[6], &[-1., 0., 0.5, 2., -0.25, 1.])?;
            for _ in 0..2 {
                let x = Tensor::from_f32(&x_shape, &data)?;
                let mut feeds = vec![("x", &x), ("w", &w)];
                if bias {
                    feeds.push(("b", &b));
                }
                let expected = cpu.run(&feeds)?;
                let actual = metal.run(&feeds)?;
                for (a, e) in actual.iter().zip(expected.iter()) {
                    assert_eq!(a.shape, e.shape);
                    for (i, (a, e)) in a.to_vec_f32().into_iter().zip(e.to_vec_f32()).enumerate() {
                        assert!(
                            (a - e).abs() <= 2e-5 * e.abs().max(1.),
                            "bias={bias} group={group} element={i}: {a} != {e}"
                        );
                    }
                }
                data.iter_mut().for_each(|x| *x = -*x);
            }
        }
    }
    Ok(())
}
