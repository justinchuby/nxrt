use super::*;

fn graph(shape: Option<&[usize]>, distribution: RngDistribution) -> Graph {
    let mut g = builder();
    let state = g.rng_input("state").unwrap();
    let (samples, next) = match shape {
        Some(dims) => g.ops().rng_draw(&state, dims, distribution),
        None => {
            let (h, w) = (g.symbol("h").unwrap(), g.symbol("w").unwrap());
            let like = g.input("like", DataType::Float32, vec![h, w]).unwrap();
            g.ops().rng_draw_like(&state, &like, distribution)
        }
    }
    .unwrap();
    g.output("samples", &samples).unwrap();
    g.rng_output("next", &next).unwrap();
    rng_projection(g)
}

fn optimized(graph: Graph) -> InferenceSession {
    InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .device(DevicePreference::Cpu)
        .build()
        .unwrap()
}

fn stream(words: [u32; 6]) -> Tensor {
    Tensor::from_raw(
        DataType::Uint32,
        vec![6],
        &words.map(u32::to_le_bytes).concat(),
    )
    .unwrap()
}

#[test]
fn one_symbolic_graph_matches_consecutive_blocks_across_empty_and_odd_shapes() {
    for distribution in [
        RngDistribution::Raw,
        RngDistribution::Uniform,
        RngDistribution::Normal,
    ] {
        let mut oracle = session(graph(Some(&[4]), distribution));
        let mut dynamic = optimized(graph(None, distribution));
        // Cross a low-word carry with a nontrivial key and stream label.
        let mut committed = stream([u32::MAX, 83, 31, 73, 79, 17]);
        for shape in [[3, 3], [2, 0], [1, 1], [2, 4], [0, 3], [3, 5]] {
            let like = Tensor::zeros(DataType::Float32, shape.to_vec()).unwrap();
            let inputs = [("state", &committed), ("like", &like)];
            let result = dynamic.run(&inputs).unwrap();
            let retry = dynamic.run(&inputs).unwrap();
            let mut fixed = optimized(graph(Some(&shape), distribution));
            let direct = fixed.run(&[("state", &committed)]).unwrap();
            let n = shape.iter().product::<usize>();
            let mut expected = Vec::new();
            let mut cursor = committed;
            for _ in 0..n.div_ceil(4) {
                let mut block = oracle.run(&[("state", &cursor)]).unwrap();
                expected.extend_from_slice(block[0].as_bytes());
                cursor = block.pop().unwrap();
            }
            for outputs in [&result, &retry, &direct] {
                assert_eq!(outputs[0].shape, shape);
                assert_eq!(outputs[1].as_bytes(), cursor.as_bytes());
                assert_eq!(
                    outputs[0].as_bytes(),
                    &expected[..n * 4],
                    "{distribution:?} {shape:?}"
                );
            }
            committed = cursor;
        }
    }
}

#[test]
fn scalar_consumes_one_block_and_partial_tail_never_changes_the_label() {
    for (dims, next) in [(&[][..], 0), (&[5][..], 1)] {
        let mut s = optimized(graph(Some(dims), RngDistribution::Raw));
        let input = stream([u32::MAX, u32::MAX, 2, 3, 4, 5]);
        let out = s.run(&[("state", &input)]).unwrap();
        assert_eq!(out[0].shape, dims);
        assert_eq!(out[1].as_bytes(), stream([next, 0, 2, 3, 4, 5]).as_bytes());
    }
}

#[test]
fn denoising_tensor_uses_one_round_sequence_regardless_of_resolution() {
    let small = graph(Some(&[1, 4, 2, 2]), RngDistribution::Normal);
    let large = graph(Some(&[1, 4, 64, 64]), RngDistribution::Normal);
    assert_eq!(small.num_nodes(), large.num_nodes());
    let mut s = optimized(large);
    let input = stream(PhiloxSeed::new(0).root());
    let out = s.run(&[("state", &input)]).unwrap();
    assert_eq!(out[0].shape, [1, 4, 64, 64]);
    assert_eq!(out[1].as_bytes(), stream([4096, 0, 0, 0, 0, 0]).as_bytes());
    let noise = out[0].to_vec_f32();
    let n = noise.len() as f32;
    assert!((noise.iter().sum::<f32>() / n).abs() < 0.05);
    assert!((noise.iter().map(|x| x * x).sum::<f32>() / n - 1.).abs() < 0.05);
}

#[test]
fn invalid_sizes_and_foreign_shapes_fail_before_a_valid_draw() {
    let mut g = builder();
    let state = g.rng_input("state").unwrap();
    let mut foreign = builder();
    let like = foreign
        .input("like", DataType::Float32, vec![2.into()])
        .unwrap();
    let mut op = g.ops();
    assert!(
        op.rng_draw(&state, &[usize::MAX, 2], RngDistribution::Uniform)
            .is_err()
    );
    assert!(
        op.rng_draw(&state, &[isize::MAX as usize], RngDistribution::Uniform)
            .is_err()
    );
    assert!(
        op.rng_draw_like(&state, &like, RngDistribution::Normal)
            .is_err()
    );
    let (_, next) = op.rng_draw(&state, &[9], RngDistribution::Uniform).unwrap();
    g.rng_output("next", &next).unwrap();
    let graph = g.finish().unwrap();
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "StateRead")
            .count(),
        1
    );
    let mut s = optimized(project_stream(graph));
    let input = stream([0; 6]);
    let out = s.run(&[("state", &input)]).unwrap();
    assert_eq!(out[0].as_bytes(), stream([3, 0, 0, 0, 0, 0]).as_bytes());
}

#[test]
fn live_successor_counts_two_separate_partial_draws_even_with_unused_samples() {
    let mut g = builder();
    let noise = g.rng_input("state").unwrap();
    let jobs = g.symbol("jobs").unwrap();
    let like = g
        .input("like", DataType::Float32, vec![jobs, 1.into(), 5.into()])
        .unwrap();
    let mut op = g.ops();
    let (_, first) = op
        .rng_draw_like(&noise, &like, RngDistribution::Normal)
        .unwrap();
    let (sample, next) = op.rng_draw(&first, &[], RngDistribution::Raw).unwrap();
    g.output("sample", &sample).unwrap();
    g.rng_output("next", &next).unwrap();
    let mut s = optimized(rng_projection(g));
    let seed = Tensor::zeros(DataType::Uint32, vec![6]).unwrap();
    let mut oracle = session(graph(Some(&[4]), RngDistribution::Raw));
    for (jobs, blocks) in [(1, 2_u32), (0, 0), (2, 3)] {
        let shape = [jobs, 1, 5];
        let like = float(&shape, &vec![f32::NAN; jobs * 5]);
        let result = s.run(&[("state", &seed), ("like", &like)]).unwrap();
        let state = stream([blocks, 0, 0, 0, 0, 0]);
        let expected = oracle.run(&[("state", &state)]).unwrap();
        assert_eq!(result[0].as_bytes(), &expected[0].as_bytes()[..4]);
        assert_eq!(result[1].as_bytes(), expected[1].as_bytes());
    }
}
