use super::*;

#[test]
fn gathered_dense_fallback_matches_scalar_sink_oracle() {
    let shapes = vec![
        vec![1, 2, 2, 2],
        vec![1, 1, 3, 2],
        vec![1, 1, 2, 3],
        vec![2],
    ];
    let kernel = kernel(128, None, &shapes).unwrap();
    let query = Owned::f32(&shapes[0], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0]);
    let cache = Owned::f32(&shapes[1], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let indices = Owned::i32(&shapes[2], &[0, 1, -1, 2, 0, 1]);
    let sink = Owned::f32(&shapes[3], &[0.25, -0.5]);
    let mut output = Owned::zeros_f32(&shapes[0]);
    kernel
        .execute(
            &[query.view(), cache.view(), indices.view(), sink.view()],
            &mut [output.view_mut()],
        )
        .unwrap();

    let q = query.to_f32();
    let kv = cache.to_f32();
    let idx = indices.to_i32();
    let sinks = sink.to_f32();
    let scale = 1.0 / 2.0f32.sqrt();
    let mut expected = vec![0.0f32; 8];
    for s in 0..2 {
        for h in 0..2 {
            let mut scores = Vec::new();
            for k in 0..3 {
                let selected = idx[s * 3 + k];
                if selected < 0 {
                    continue;
                }
                let selected = selected as usize;
                let dot = q[(s * 2 + h) * 2] * kv[selected * 2]
                    + q[(s * 2 + h) * 2 + 1] * kv[selected * 2 + 1];
                scores.push((selected, dot * scale));
            }
            let maximum = scores
                .iter()
                .map(|(_, score)| *score)
                .fold(f32::NEG_INFINITY, f32::max);
            let denominator = scores
                .iter()
                .map(|(_, score)| (*score - maximum).exp())
                .sum::<f32>()
                + (sinks[h] - maximum).exp();
            for (selected, score) in scores {
                let probability = (score - maximum).exp() / denominator;
                expected[(s * 2 + h) * 2] += probability * kv[selected * 2];
                expected[(s * 2 + h) * 2 + 1] += probability * kv[selected * 2 + 1];
            }
        }
    }
    for (actual, expected) in output.to_f32().iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn sink_mode_error_distinguishes_learned_logit_sink_from_sink_tokens() {
    let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
    node.attributes
        .insert("num_heads".into(), Attribute::Int(1));
    node.attributes.insert("head_dim".into(), Attribute::Int(2));
    node.attributes
        .insert("compression_ratio".into(), Attribute::Int(128));
    node.attributes
        .insert("sink_mode".into(), Attribute::String("sink_tokens".into()));

    let message =
        match CompressedSparseAttentionFactory.create_assembled_cache_reference(&node, &[]) {
            Ok(_) => panic!("sink_tokens must not be accepted as a learned-logit sink mode"),
            Err(error) => error.to_string(),
        };
    assert!(message.contains("learned per-head logit input `head_sink`"));
    assert!(message.contains("Metadata `sink_tokens`"));
    assert!(message.contains("retained prefix tokens"));
    assert!(message.contains("unrelated"));
}

#[test]
fn claim_queries_parse_attributes_without_constructing_a_kernel() {
    let mut graph = Graph::new();
    let mut node = stateful_node(&mut graph, 128, 11, 3);
    let (shapes, dtypes) = ratio128_f32_claim_metadata();
    let before = CSA_FACTORY_CREATES.with(std::cell::Cell::get);
    let reason = CompressedSparseAttentionFactory.unsupported_reason(&node, 1, &shapes, &dtypes);
    assert!(reason.is_none(), "valid metadata was rejected: {reason:?}");
    assert_eq!(CSA_FACTORY_CREATES.with(std::cell::Cell::get), before);
    // Positive control proves that the constructor observer is live.
    drop(CompressedSparseAttentionFactory.create(&node, &[]).unwrap());
    assert_eq!(CSA_FACTORY_CREATES.with(std::cell::Cell::get), before + 1);
    node.attributes
        .insert("compression_ratio".into(), Attribute::Int(7));
    let reason = CompressedSparseAttentionFactory
        .unsupported_reason(&node, 1, &shapes, &dtypes)
        .expect("invalid attributes must be rejected without a constructor dry-run");
    assert!(
        reason.contains("compression_ratio must be exactly 4 or 128"),
        "{reason}"
    );
    assert_eq!(CSA_FACTORY_CREATES.with(std::cell::Cell::get), before + 1);
}

#[test]
fn claim_can_defer_an_unknown_bias_dtype_but_checks_a_known_bias() {
    let mut graph = Graph::new();
    let mut node = stateful_node(&mut graph, 128, 11, 3);
    let (mut shapes, mut dtypes) = ratio128_f32_claim_metadata();
    let mut slots = node.inputs().to_vec();
    slots.resize(19, None);
    let bias = graph.create_named_value("bias", DataType::Undefined, static_shape([]));
    slots.push(Some(bias));
    node.set_inputs(slots);
    shapes.resize_with(20, Vec::new);
    dtypes.resize(20, DataType::Undefined);
    let attributes = CsaAttributes::parse(&node).unwrap();
    let check = |dtypes: &[DataType], policy| {
        attributes.validate_claim_inputs(&shapes, dtypes, policy, || Ok(()))
    };
    assert!(check(&dtypes, ClaimBiasDtype::AllowUndefined).is_ok());
    let error = check(&dtypes, ClaimBiasDtype::RequireKnown).unwrap_err();
    assert!(
        error.contains("input 19 ('attention_bias') dtype Undefined"),
        "{error}"
    );

    dtypes[19] = DataType::Bool;
    let error = check(&dtypes, ClaimBiasDtype::AllowUndefined).unwrap_err();
    assert!(
        error.contains("input 19 ('attention_bias') dtype Bool"),
        "{error}"
    );
    dtypes[19] = DataType::Float32;
    assert!(check(&dtypes, ClaimBiasDtype::RequireKnown).is_ok());
}
