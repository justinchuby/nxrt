use super::*;
fn causal(layer: &mut DenseLayerDefinition) -> &mut CausalAttentionDefinition {
    let AttentionDefinition::Causal(causal) = &mut layer.attention else {
        panic!("fixture requires an actual causal payload")
    };
    causal
}
fn tensor(tensors: &mut BTreeMap<String, TensorBinding>, key: &str, dims: &[usize]) -> String {
    tensors.insert(
        key.into(),
        TensorBinding {
            name: key.into(),
            storage_dtype: DataType::Float32,
            storage_shape: dims.into(),
            logical_shape: dims.into(),
            packed_format: None,
        },
    );
    key.into()
}
fn projection(
    tensors: &mut BTreeMap<String, TensorBinding>,
    key: &str,
    rows: usize,
    cols: usize,
) -> LinearWeights {
    LinearWeights {
        weight: tensor(tensors, key, &[rows, cols]),
        bias: None,
        scale: None,
    }
}
fn definition() -> DenseDefinition {
    let mut tensors = BTreeMap::new();
    let embedding = tensor(&mut tensors, "checkpoint token table", &[13, 16]);
    let output_norm = tensor(&mut tensors, "final scale", &[16]);
    let output = projection(&mut tensors, "language projection", 7, 16);

    DenseDefinition {
        attention_softcap: None,
        final_softcap: None,
        normalization: crate::models::dense::NormalizationKind::Rms,
        embedding_gain: 1.,
        residual_gain: 1.,
        logits_gain: 1.,
        activation: Activation::Silu,
        hidden: 16,
        max_sequence_length: 64,
        declared_input_vocab: Some(13),
        epsilon: 1e-5,
        position: PositionEncoding::Rotary {
            base: 10000.,
            scale: 1.,
            layout: RotaryLayout::AdjacentPairs,
            factors: RotaryFactors::None,
            cos_sin_scale: 1.,
        },
        attention_scale: None,
        weights: DenseWeights {
            embedding,
            output_norm: crate::models::dense::NormalizationWeights::Affine {
                scale: output_norm,
                bias: None,
            },
            output,
        },
        layers: vec![DenseLayerDefinition {
            residual: crate::models::dense::ResidualKind::Sequential,
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: None,
                norm: Some(NormalizationWeights::Affine {
                    scale: tensor(&mut tensors, "attention scale", &[16]),
                    bias: None,
                }),
                post_norm: None,
                qkv: crate::models::dense::QkvWeights::Separate {
                    query: projection(&mut tensors, "query matrix", 16, 16),
                    key: projection(&mut tensors, "key matrix", 8, 16),
                    value: projection(&mut tensors, "value matrix", 8, 16),
                },
                output: projection(&mut tensors, "mix heads", 16, 16),
                query_key_norm: QueryKeyNorm::None,
                mask: crate::models::dense::CausalMaskPolicy::AppendOrder { window: None },
                query_heads: 4,
                kv_heads: 2,
                rotary_width: None,
                declared_key_width: None,
                declared_value_width: None,
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Gated {
                    gate_up: GateUpWeights::Separate {
                        gate: projection(&mut tensors, "gate matrix", 24, 16),
                        up: projection(&mut tensors, "expand matrix", 24, 16),
                    },
                    down: projection(&mut tensors, "contract matrix", 16, 24),
                }),
                norm: Some(NormalizationWeights::Affine {
                    scale: tensor(&mut tensors, "ff scale", &[16]),
                    bias: None,
                }),
                post_norm: None,
                declared_width: Some(24),
            },
        }],
        tensors,
    }
}
#[test]
fn split_experts_with_a_shared_branch_are_not_a_dense_speculative_trunk() -> Result<()> {
    let mut def = definition();
    let tensors = &mut def.tensors;
    for key in ["gate matrix", "expand matrix", "contract matrix"] {
        tensors.remove(key);
    }
    let experts = (0..2)
        .map(|index| SplitExpertWeights {
            gate: tensor(tensors, &format!("expert {index} gate"), &[24, 16]),
            up: tensor(tensors, &format!("expert {index} up"), &[24, 16]),
            down: tensor(tensors, &format!("expert {index} down"), &[16, 24]),
        })
        .collect();
    let FinishDefinition::FeedForward { weights, .. } = &mut def.layers[0].finish else {
        panic!("fixture requires a feed-forward block");
    };
    **weights = FeedForwardWeights::RoutedSplit {
        router: projection(tensors, "router", 2, 16),
        experts,
        routing: Routing {
            selected: 1,
            normalization: nn::SelectedNormalization::None,
            output_scale: 1.,
        },
        shared: Some(Box::new(DenseSharedWeights {
            gate: None,
            up: projection(tensors, "shared fused gate and up", 48, 16),
            down: projection(tensors, "shared down", 16, 24),
            scalar_gate: None,
            activation: Activation::Silu,
            sum_scale: 1.,
            swiglu_clamp: None,
        })),
    };
    let decoder = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
    assert!(decoder.supports_attention_mask());
    assert!(!decoder.is_dense_causal());
    assert_eq!(decoder.speculative_trunk_layers(), None);
    Ok(())
}

fn lower(
    config: &ResolvedDenseModel,
    max_nodes: usize,
    max_inline_bytes: usize,
) -> Result<BuiltModel> {
    let module = DenseDecoder::new(config.clone(), max_inline_bytes)?;
    CausalLMTask::default().build(
        &module,
        Limits {
            max_nodes,
            max_inline_bytes,
        },
    )
}
#[test]
fn dense_actual_gains_reject_nonfinite_and_nonunit_parallel_policies() {
    for (field, bad) in [
        ("embedding", f32::NAN),
        ("residual", f32::INFINITY),
        ("logits", f32::NEG_INFINITY),
    ] {
        let mut def = definition();
        match field {
            "embedding" => def.embedding_gain = bad,
            "residual" => def.residual_gain = bad,
            _ => def.logits_gain = bad,
        }
        let error = resolve(def, 4, 64).unwrap_err().to_string();
        assert!(
            error.contains(field) && error.contains("must be finite"),
            "{error}"
        );
    }
    for policy in [
        ResidualKind::ParallelSharedNorm,
        ResidualKind::ParallelDualNorm,
    ] {
        let mut def = definition();
        def.residual_gain = -0.75;
        def.layers[0].residual = policy;
        let error = resolve(def, 4, 64).unwrap_err().to_string();
        assert!(
            error.contains("-0.75") && error.contains(&format!("{policy:?}")),
            "{error}"
        );
    }
}
#[test]
fn causal_taps_are_ordered_block_inputs_and_admit_prefix_verification() -> Result<()> {
    let mut module = DenseDecoder::new(resolve(definition(), 4, 64)?, 4096)?;
    module.blocks.resize(3, module.blocks[0].clone());
    module.cache_layers = vec![0, 1, 2];
    let limits = Limits {
        max_nodes: 4096,
        max_inline_bytes: 4096,
    };
    let task = CausalLMTask::default();
    for fixed in [false, true] {
        let (built, edges) =
            task.build_profile_with_taps(&module, limits, None, None, fixed, &[1, 2])?;
        assert_eq!(edges.len(), if fixed { 3 } else { 0 });
        assert_eq!(module.speculative_trunk_layers(), Some(3));
        let graph = &built.graph;
        let tap = graph
            .outputs()
            .iter()
            .copied()
            .find(|&id| graph.value(id).name.as_deref() == Some("hidden_tap_features"))
            .unwrap();
        let producer = graph.value(tap).producer().unwrap();
        assert_eq!(graph.node(producer).op_type, "Concat");
        let inputs = graph.node(producer).inputs();
        assert_eq!(inputs.len(), 2);
        for (layer, value) in inputs.iter().enumerate() {
            let residual = graph.node(graph.value(value.unwrap()).producer().unwrap());
            assert_eq!(residual.op_type, "Add");
            assert!(
                residual.name.contains(&format!("layers.{layer}")),
                "{}",
                residual.name
            );
        }
        assert!(
            task.build_profile_with_taps(&module, limits, None, None, fixed, &[0])
                .is_err()
        );
        assert!(
            task.build_profile_with_taps(&module, limits, None, None, fixed, &[2, 1])
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn fixed_attention_checks_positions_before_emitting_nodes() -> Result<()> {
    let module = DenseDecoder::new(resolve(definition(), 4, 64)?, 4096)?;
    let lowered = module.lower(NonZeroUsize::new(64).unwrap())?;
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    });
    let tokens = graph.symbol("tokens")?;
    let embeddings = graph.input(
        "embeddings",
        DataType::Float32,
        vec![1.into(), tokens, 16.into()],
    )?;
    let wrong = graph.input("wrong", DataType::Int64, vec![1.into(), 1.into()])?;
    let correct = graph.input("positions", DataType::Int64, vec![1.into(), tokens])?;
    let (layer, spec) = lowered.cache_specs(1.into()).next().unwrap()?;
    let cache =
        graph.indexed_kv_input("self", layer, spec, nxrt_metadata::StateAliasing::Permitted)?;
    let inputs = |positions| DenseInputs {
        embeddings: embeddings.clone(),
        positions,
        caches: vec![cache.clone()],
        position_history: None,
    };
    let error = lowered
        .forward(&mut graph.ops(), inputs(wrong))
        .err()
        .expect("mismatched token dimension");
    assert!(error.to_string().contains("fixed KV positions"), "{error}");
    let result = lowered.forward(&mut graph.ops(), inputs(correct))?;
    graph.output("logits", &result.logits)?;
    graph.kv_output(&cache, &result.caches[0])?;
    let artifact = graph.finish_component()?;
    assert_eq!(
        artifact
            .graph()
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "TensorScatter")
            .count(),
        2
    );
    Ok(())
}

#[test]
fn chunk_membership_uses_the_observed_version_in_both_decoder_graphs() -> Result<()> {
    let mut def = definition();
    let AttentionDefinition::Causal(layer) = &mut def.layers[0].attention else {
        unreachable!()
    };
    layer.mask = CausalMaskPolicy::Chunked { chunk_size: 3 };
    let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
    assert!(module.supports_attention_mask());
    assert!(module.validate_attention_inputs(true, false).is_err());
    let limits = Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    };
    for keep in [None, Some("keep")] {
        let flat = CausalLMTask::default().build_with_inputs(&module, limits, None, keep)?;
        let native = CausalLMTask::default().build_with_history(
            &module,
            limits,
            DenseHistoryOptions {
                attention_mask_input: keep,
                ..Default::default()
            },
        )?;
        for (g, kind, slot) in [(&flat.graph, "Attention", 3), (&native, "KVAttention", 2)] {
            let reader = g.nodes().values().find(|n| n.op_type == kind).unwrap();
            assert_eq!(
                reader.attr("is_causal").and_then(Attribute::as_int),
                Some(1)
            );
            let mask = g.value(reader.inputs()[slot].unwrap());
            assert_eq!(mask.tensor_dtype(), Some(DataType::Bool));
            if keep.is_some() {
                assert_eq!(g.node(mask.producer().unwrap()).op_type, "And");
            }
        }
        let read = native
            .nodes()
            .values()
            .find(|n| n.op_type == "KVRead")
            .unwrap();
        let reader = native
            .nodes()
            .values()
            .find(|n| n.op_type == "KVAttention")
            .unwrap();
        assert_eq!(read.inputs()[0], reader.inputs()[1]);
    }
    Ok(())
}

#[test]
fn chronological_bias_intersects_padding_in_both_decoder_graphs() -> Result<()> {
    let mut def = definition();
    let AttentionDefinition::Causal(layer) = &mut def.layers[0].attention else {
        unreachable!()
    };
    layer.mask = CausalMaskPolicy::AppendLinearBias {
        slopes: vec![0.125; layer.query_heads],
    };
    let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
    assert!(module.validate_attention_inputs(true, false).is_err());
    let limits = Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    };
    let flat = CausalLMTask::default().build_with_inputs(&module, limits, None, Some("keep"))?;
    let native = CausalLMTask::default().build_with_history(
        &module,
        limits,
        DenseHistoryOptions {
            attention_mask_input: Some("keep"),
            ..Default::default()
        },
    )?;
    for (g, kind, slot) in [(&flat.graph, "Attention", 3), (&native, "KVAttention", 2)] {
        let attention = g.nodes().values().find(|n| n.op_type == kind).unwrap();
        let mask = g.value(attention.inputs()[slot].unwrap());
        assert_eq!(&mask.tensor_shape().unwrap()[1..3], &[4.into(), 1.into()]);
        let select = g.node(mask.producer().unwrap());
        assert_eq!(select.op_type, "Where");
        let keep = g.value(select.inputs()[0].unwrap());
        assert_eq!(&keep.tensor_shape().unwrap()[1..3], &[1.into(), 1.into()]);
    }
    Ok(())
}

#[test]
fn native_sink_only_requests_masked_logits_for_the_gate() -> Result<()> {
    let mut def = definition();
    let sinks = tensor(&mut def.tensors, "sink logits", &[4]);
    let ext = LayerAttentionExtensions {
        sinks: Some(sinks),
        ..Default::default()
    };
    let model = resolve_with_extensions(def, 4, 64, BTreeMap::new(), BTreeMap::from([(0, ext)]))?;
    let module = DenseDecoder::new(model, 4096)?;
    assert!(module.validate_attention_inputs(true, false).is_err());
    assert!(module.supports_attention_mask());
    let g = CausalLMTask::default().build_with_history(
        &module,
        Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        },
        DenseHistoryOptions {
            attention_mask_input: Some("valid"),
            ..Default::default()
        },
    )?;
    nxrt_ir::state::validate_native_schema(&g).unwrap();
    let reader = g
        .nodes()
        .values()
        .find(|n| n.op_type == "KVAttention")
        .unwrap();
    assert_eq!(
        reader
            .attr("qk_matmul_output_mode")
            .and_then(Attribute::as_int),
        Some(2)
    );
    assert_eq!(reader.outputs().len(), 2);
    assert!(
        g.nodes()
            .values()
            .any(|n| n.op_type == "ReduceLogSumExp" && n.inputs()[0] == reader.outputs()[1])
    );
    Ok(())
}

#[test]
fn native_history_preserves_each_layers_attention_options() -> Result<()> {
    let limits = Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    };
    let mut scaled = definition();
    scaled.attention_scale = Some(0.25);
    let mut zero = definition();
    zero.attention_scale = Some(0.);
    let mut negative = definition();
    negative.attention_scale = Some(-0.5);
    let mut capped = definition();
    capped.attention_softcap = Some(3.);
    let mut windowed = definition();
    let AttentionDefinition::Causal(layer) = &mut windowed.layers[0].attention else {
        unreachable!()
    };
    layer.mask = CausalMaskPolicy::AppendOrder { window: Some(4) };
    let module = DenseDecoder::new(resolve(windowed, 4, 64)?, 4096)?;
    let graph = CausalLMTask::default().build_with_history(&module, limits, Default::default())?;
    assert!(graph.nodes().values().any(|n| n.op_type == "KVAttention"
        && n.attr("left_window_size").and_then(Attribute::as_int) == Some(3)));
    let (fixed, _) = CausalLMTask::default().build_fixed_with_residuals(&module, limits, None)?;
    assert!(
        fixed
            .graph
            .nodes()
            .values()
            .any(|n| n.op_type == "Attention"
                && n.attr("left_window_size").and_then(Attribute::as_int) == Some(3))
    );
    for (def, attr, expected) in [
        (scaled, "scale", 0.25),
        (zero, "scale", 1.),
        (negative, "scale", 0.5),
        (capped, "softcap", 3.),
    ] {
        let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
        let graph =
            CausalLMTask::default().build_with_history(&module, limits, Default::default())?;
        assert!(graph.nodes().values().any(|n| n.op_type == "KVAttention"
            && n.attr(attr).and_then(Attribute::as_float) == Some(expected)));
        let (fixed, _) =
            CausalLMTask::default().build_fixed_with_residuals(&module, limits, None)?;
        assert!(
            fixed
                .graph
                .nodes()
                .values()
                .any(|n| n.op_type == "Attention"
                    && n.attr(attr).and_then(Attribute::as_float) == Some(expected))
        );
    }
    Ok(())
}

#[test]
fn indexed_stack_intersects_padding_without_expanding_query_rows() -> Result<()> {
    let mut def = definition();
    causal(&mut def.layers[0]).mask = CausalMaskPolicy::AppendOrder { window: Some(4) };
    let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
    let lowered = module.lower(NonZeroUsize::new(32).unwrap())?;
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    });
    let tokens = graph.symbol("tokens")?;
    let embeddings = graph.input("x", DataType::Float32, vec![1.into(), tokens, 16.into()])?;
    let positions = graph.input("pos", DataType::Int64, vec![1.into(), tokens])?;
    let short = graph.input("short", DataType::Bool, vec![1.into(), tokens])?;
    let padding = graph.input("keep", DataType::Int64, vec![1.into(), 32.into()])?;
    let (layer, spec) = lowered.cache_specs(1.into()).next().unwrap()?;
    let cache =
        graph.indexed_kv_input("self", layer, spec, nxrt_metadata::StateAliasing::Permitted)?;
    let inputs = || DenseInputs {
        embeddings: embeddings.clone(),
        positions: positions.clone(),
        caches: vec![cache.clone()],
        position_history: None,
    };
    let error = lowered
        .forward_with_padding(&mut graph.ops(), inputs(), &short)
        .err()
        .unwrap();
    assert!(error.to_string().contains("[batch, 32]"), "{error}");
    let result = lowered.forward_with_padding(&mut graph.ops(), inputs(), &padding)?;
    graph.output("logits", &result.logits)?;
    graph.kv_output(&cache, &result.caches[0])?;
    let mut g = graph.finish_component()?.into_parts().0;
    let reader = g
        .nodes()
        .values()
        .find(|n| n.op_type == "Attention")
        .unwrap();
    assert_eq!(
        reader.attr("left_window_size").and_then(Attribute::as_int),
        Some(3)
    );
    let mask = reader.inputs()[3].unwrap();
    assert_eq!(g.value(mask).dtype(), DataType::Bool);
    assert_eq!(
        g.value(mask).shape(),
        &[1.into(), 1.into(), 1.into(), 32.into()]
    );
    let id = reader.id();
    nxrt_ir::state::lower_fixed_attention_prefix(&mut g, 32).unwrap();
    let reader = g.node(id);
    let keys = g.value(reader.inputs()[1].unwrap()).shape()[2];
    assert!(matches!(keys, nxrt_ir::Dim::Symbolic(_)));
    assert_eq!(
        g.value(reader.inputs()[3].unwrap()).shape(),
        &[1.into(), 1.into(), 1.into(), keys]
    );
    Ok(())
}

#[test]
fn fixed_attention_declares_replacement_state_and_rejects_append_width_masks() -> Result<()> {
    use nxrt_metadata::{StateAliasing, StateUpdate, TensorDimension::Fixed};
    let module = DenseDecoder::new(resolve(definition(), 4, 64)?, 4096)?;
    let build = |fixed, mask| {
        CausalLMTask::default().build_profile(
            &module,
            Limits {
                max_nodes: 1024,
                max_inline_bytes: 4096,
            },
            Some("indices"),
            mask,
            fixed,
        )
    };
    let (built, edges) = build(true, None)?;
    assert_eq!(edges.len(), module.blocks.len());
    assert!(
        edges
            .iter()
            .all(|id| built.graph.value(*id).producer().is_some())
    );
    let count = |op| {
        built
            .graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == op)
            .count()
    };
    assert_eq!(count("TensorScatter"), 2);
    assert_eq!(count("LessOrEqual"), 0);
    let group = &built.decoder.state_groups[0];
    assert_eq!(group.update, Some(StateUpdate::Replace));
    assert_eq!(group.aliasing, StateAliasing::Permitted);
    assert_eq!(group.sequence_axis, None);
    assert_eq!(group.ports.len(), 2);
    let graph = &built.graph;
    let attention = graph
        .nodes()
        .values()
        .find(|n| n.op_type == "Attention")
        .unwrap();
    assert_eq!(
        attention.attr("is_causal").and_then(Attribute::as_int),
        Some(1)
    );
    assert_eq!(attention.inputs()[3..6], [None; 3]);
    let lengths = attention.inputs()[6].unwrap();
    assert_eq!(graph.value(lengths).shape(), &[nxrt_ir::Dim::Static(1)]);
    for (port, read_slot) in group.ports.iter().zip([1, 2]) {
        assert_eq!(
            port.contract.shape,
            [Fixed(1), Fixed(2), Fixed(64), Fixed(4)]
        );
        let present = attention.inputs()[read_slot].unwrap();
        assert!(graph.outputs().contains(&present));
        assert_eq!(
            graph.value(present).name.as_deref(),
            Some(port.output.as_str())
        );
        let write = graph.node(graph.value(present).producer().unwrap());
        assert_eq!(write.op_type, "TensorScatter");
        assert_eq!(write.attr("axis").and_then(Attribute::as_int), Some(2));
        let past = write.inputs()[0].unwrap();
        assert!(graph.inputs().contains(&past));
        assert_eq!(graph.value(past).name.as_deref(), Some(port.input.as_str()));
    }
    // The capacity lowering slices only reads. A circular write or
    // mismatched slot count must decline before any reader changes.
    let lower = nxrt_ir::state::lower_fixed_attention_prefix;
    let mut lowered = graph.clone();
    assert!(lower(&mut lowered, 63).is_err());
    assert_eq!(lowered.num_nodes(), graph.num_nodes());
    let v = attention.inputs()[2].unwrap();
    let writer = graph.value(v).producer().unwrap();
    lowered
        .node_mut(writer)
        .attributes_mut()
        .insert("mode".into(), Attribute::String(b"circular".to_vec()));
    assert!(lower(&mut lowered, 64).is_err());
    assert_eq!(lowered.num_nodes(), graph.num_nodes());
    assert_eq!(lowered.node(attention.id()).inputs(), attention.inputs());
    let mut lowered = graph.clone();
    let sum = graph.value(lengths).producer().unwrap();
    let count = graph.node(sum).inputs()[1].unwrap();
    let shape = graph.value(count).producer().unwrap();
    lowered
        .node_mut(shape)
        .attributes_mut()
        .insert("start".into(), Attribute::Int(0));
    assert!(
        lower(&mut lowered, 64)
            .unwrap_err()
            .contains("position count")
    );
    assert_eq!(lowered.num_nodes(), graph.num_nodes());
    assert_eq!(lowered.node(attention.id()).inputs(), attention.inputs());
    let mut lowered = graph.clone();
    lower(&mut lowered, 64).unwrap();
    assert_eq!(lowered.outputs(), graph.outputs());
    assert_eq!(lowered.node(attention.id()).inputs()[6], Some(lengths));
    for i in [1, 2] {
        let old = attention.inputs()[i].unwrap();
        let read = lowered.node(attention.id()).inputs()[i].unwrap();
        let slice = lowered.node(lowered.value(read).producer().unwrap());
        assert_eq!(slice.op_type, "Slice");
        assert_eq!(slice.inputs()[0], Some(old));
        assert_eq!(slice.inputs()[2], Some(lengths));
        assert_eq!(lowered.value(old).shape(), graph.value(old).shape());
    }
    let error = build(true, Some("mask")).err().unwrap();
    assert!(
        error.to_string().contains("forward_with_padding"),
        "{error}"
    );
    assert!(
        !build(false, None)?
            .0
            .graph
            .nodes()
            .iter()
            .any(|(_, n)| n.op_type == "TensorScatter")
    );
    Ok(())
}
#[test]
fn dense_full_attention_declares_only_its_actual_bounded_append_ports() -> Result<()> {
    use nxrt_metadata::{ShapeRecurrence, StatePortRole, StateUpdate, TensorDimension};

    let build = |definition: DenseDefinition| {
        let module = DenseDecoder::new(resolve(definition, 4, 64)?, 4096)?;
        CausalLMTask {
            options: crate::models::decoder::TaskOptions {
                context_limit: std::num::NonZeroUsize::new(17),
                ..Default::default()
            },
        }
        .build_with_inputs(
            &module,
            Limits {
                max_nodes: 1024,
                max_inline_bytes: 4096,
            },
            Some("indices"),
            Some("visible"),
        )
    };
    let model = build(definition())?;
    let metadata = crate::metadata::declare_decoder_metadata(
        model.decoder_abi(),
        0,
        &model.graph_info()?,
        nxrt_metadata::ComponentImplementation::Graph,
        model.metadata_facts(),
        &nxrt_metadata::TokenFacts {
            eos_token_id: vec![2],
            ..Default::default()
        },
    )?;
    let group = &metadata
        .decoder_io()
        .expect("authored decoder workflow")
        .state_groups[0];
    assert_eq!(group.update, Some(StateUpdate::Append));
    assert_eq!(group.sequence_axis, Some(2));
    assert_eq!(group.ports.len(), 2);
    for (port, role, input_slot, output_slot) in [
        (&group.ports[0], StatePortRole::Key, 4, 1),
        (&group.ports[1], StatePortRole::Value, 5, 2),
    ] {
        assert_eq!(port.role, Some(role));
        assert!(matches!(
            port.recurrence,
            ShapeRecurrence::Bounded { axis: 2, .. }
        ));
        assert_eq!(port.maximum_extent, Some(17));
        let seed = port
            .initializer
            .as_ref()
            .expect("authored zero-history seed");
        assert_eq!(seed.contract.dtype, "float32");
        assert_eq!(
            seed.contract.shape,
            [
                TensorDimension::Symbol("batch".into()),
                TensorDimension::Fixed(2),
                TensorDimension::Fixed(0),
                TensorDimension::Fixed(4),
            ]
        );
        let graph = &model.graph;
        let present = graph
            .outputs()
            .iter()
            .copied()
            .find(|&id| graph.value(id).name.as_deref() == Some(port.output.as_str()))
            .expect("present port");
        let attention = graph.node(graph.value(present).producer().expect("cache producer"));
        assert_eq!(attention.op_type, "Attention");
        assert_eq!(attention.outputs()[output_slot], Some(present));
        let mask = attention.inputs()[3].expect("external mask is an Attention operand");
        let unsqueeze = graph.node(graph.value(mask).producer().expect("broadcast mask"));
        assert_eq!(unsqueeze.op_type, "Unsqueeze");
        let cast = unsqueeze.inputs()[0].expect("cast mask");
        let cast = graph.node(graph.value(cast).producer().expect("mask cast node"));
        assert_eq!(cast.op_type, "Cast");
        assert_eq!(
            graph
                .value(cast.inputs()[0].expect("public mask port"))
                .name
                .as_deref(),
            Some("visible")
        );
        assert!(matches!(
            attention.attr("is_causal"),
            Some(Attribute::Int(1))
        ));
        assert!(attention.attr("left_window_size").is_none());
        let past = graph.value(attention.inputs()[input_slot].expect("corresponding past"));
        assert_eq!(past.name.as_deref(), Some(port.input.as_str()));
        assert_eq!(past.dtype(), DataType::Float32);
    }
    let mut windowed = definition();
    causal(&mut windowed.layers[0]).mask = CausalMaskPolicy::AppendOrder { window: Some(8) };
    let windowed = build(windowed)?;
    let group = &windowed.decoder.state_groups[0];
    assert!(group.update.is_none());
    let (_, attention) = windowed
        .graph
        .nodes()
        .iter()
        .find(|(_, node)| node.op_type == "Attention")
        .expect("windowed Attention");
    assert!(attention.inputs()[3].is_some());
    assert!(matches!(
        attention.attr("is_causal"),
        Some(Attribute::Int(1))
    ));
    assert!(matches!(
        attention.attr("left_window_size"),
        Some(Attribute::Int(7))
    ));
    assert!(group.ports.iter().all(|port| {
        port.recurrence == ShapeRecurrence::Invariant
            && port.maximum_extent.is_none()
            && port
                .initializer
                .as_ref()
                .is_some_and(|seed| seed.contract.shape[2] == TensorDimension::Fixed(0))
    }));
    // A windowed history is unbounded but still starts empty, so it
    // publishes through the same decoder metadata product as the CLI import.
    crate::metadata::declare_decoder_metadata(
        windowed.decoder_abi(),
        0,
        &windowed.graph_info()?,
        nxrt_metadata::ComponentImplementation::Graph,
        windowed.metadata_facts(),
        &nxrt_metadata::TokenFacts {
            eos_token_id: vec![2],
            ..Default::default()
        },
    )?;
    Ok(())
}

#[test]
fn shared_dense_semantic_roles_build_without_container_naming() -> Result<()> {
    let model = resolve(definition(), 4, 64)?;
    let built = lower(&model, 1024, 4096)?;
    assert_eq!((built.input_vocab, built.output_vocab), (13, 7));
    assert!(
        built
            .source_bindings
            .iter()
            .any(|t| t.name == "checkpoint token table")
    );
    assert_eq!(
        built
            .source_bindings
            .iter()
            .map(|t| t.name.clone())
            .collect::<Vec<_>>(),
        model.tensors.keys().cloned().collect::<Vec<_>>()
    );
    assert_eq!(built.decoder.kv_inputs.as_ref().unwrap().len(), 2);
    assert!(
        built
            .graph
            .nodes()
            .iter()
            .any(|(_, node)| node.op_type == "Attention")
    );
    Ok(())
}
#[test]
fn normalization_after_position_requires_a_learned_position_table() {
    let mut def = definition();
    let scale = tensor(&mut def.tensors, "embedding scale", &[16]);
    let extensions = DenseModelExtensions {
        embedding_norm: Some(EmbeddingNormalization::WeightsAfterPosition(
            NormalizationWeights::Affine { scale, bias: None },
        )),
        ..Default::default()
    };
    let Err(error) =
        resolve_with_model_extensions(def, 4, 64, BTreeMap::new(), BTreeMap::new(), extensions)
    else {
        panic!("post-position normalization requires an absolute position table");
    };
    assert!(
        error
            .to_string()
            .contains("requires a learned absolute position table")
    );
}

#[test]
fn learned_position_policy_preserves_source_table_and_rejects_rotary_prefix() -> Result<()> {
    let mut def = definition();
    let embedding = tensor(&mut def.tensors, "original absolute table", &[64, 16]);
    def.position = PositionEncoding::LearnedAbsolute {
        embedding,
        index_offset: 0,
    };
    def.embedding_gain = 2.;
    let resolved = resolve(def.clone(), 4, 64)?;
    // No frequency constants and no RotaryEmbedding for absolute positions.
    let module = DenseDecoder::new(resolved, 0)?;
    let mut probe = GraphBuilder::new(Limits {
        max_nodes: 1024,
        max_inline_bytes: 4096,
    });
    let embeddings = probe.input(
        "embeddings",
        DataType::Float32,
        vec![1.into(), 1.into(), 16.into()],
    )?;
    let positions = probe.input(
        "wrong positions",
        DataType::Float32,
        vec![1.into(), 1.into()],
    )?;
    assert!(
        module
            .lower(std::num::NonZeroUsize::new(module.source_context()).unwrap())?
            .forward(
                &mut probe.ops(),
                DenseInputs {
                    embeddings: embeddings.clone(),
                    positions,
                    caches: vec![],
                    position_history: None,
                }
            )
            .is_err()
    );
    probe.output("probe", &embeddings)?;
    let rejected = probe.finish()?;
    assert_eq!(
        rejected.num_nodes(),
        1,
        "learned ID dtype must be checked before non-unit gain nodes"
    );
    assert!(rejected.initializers().is_empty());
    let built = CausalLMTask {
        options: crate::models::decoder::TaskOptions {
            context_limit: std::num::NonZeroUsize::new(4),
            ..Default::default()
        },
    }
    .build(
        &module,
        Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        },
    )?;
    assert!(
        !built
            .graph
            .nodes()
            .iter()
            .any(|(_, n)| n.op_type == "RotaryEmbedding")
    );
    assert_eq!(
        built
            .source_bindings
            .iter()
            .find(|t| t.name == "original absolute table")
            .unwrap()
            .logical_shape,
        [64, 16]
    );
    let mut wrong = def.clone();
    causal(&mut wrong.layers[0]).rotary_width = Some(4);
    assert!(
        resolve(wrong, 4, 64)
            .err()
            .unwrap()
            .to_string()
            .contains("cannot declare a rotary prefix")
    );
    let table = def.tensors.get_mut("original absolute table").unwrap();
    table.logical_shape[0] = 4;
    table.storage_shape[0] = 4;
    assert!(
        resolve(def, 4, 64)
            .err()
            .unwrap()
            .to_string()
            .contains("full original")
    );
    Ok(())
}
#[test]
fn optional_pre_norm_slots_are_explicit_identity_and_parallel_contracts_stay_strict() -> Result<()>
{
    let mut def = definition();
    let attention = causal(&mut def.layers[0]);
    attention.post_norm = attention.norm.take();
    let FinishDefinition::FeedForward {
        norm, post_norm, ..
    } = &mut def.layers[0].finish
    else {
        panic!("fixture requires the actual FFN finish")
    };
    *post_norm = norm.take();
    let count = def.tensors.len();
    let resolved = resolve(def.clone(), 4, 64)?;
    let module = DenseDecoder::new(resolved.clone(), 4096)?;
    let mut probe = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 64,
    });
    let embeddings = probe.input(
        "wrong embeddings",
        DataType::Float16,
        vec![1.into(), 1.into(), 16.into()],
    )?;
    let positions = probe.input("positions", DataType::Int64, vec![1.into(), 1.into()])?;
    let error = module
        .lower(std::num::NonZeroUsize::new(module.source_context()).unwrap())?
        .forward(
            &mut probe.ops(),
            DenseInputs {
                embeddings: embeddings.clone(),
                positions,
                caches: vec![],
                position_history: None,
            },
        )
        .err()
        .expect("incompatible embedding dtype must fail before cache or operator construction");
    assert!(error.to_string().contains("dense computation is Float32"));
    probe.output("probe", &embeddings)?;
    let rejected = probe.finish()?;
    assert_eq!(rejected.num_nodes(), 1);
    assert!(rejected.initializers().is_empty());
    let built = lower(&resolved, 2048, 4096)?;
    assert_eq!(built.source_bindings.len(), count);
    assert_eq!(
        built
            .graph
            .initializers()
            .values()
            .filter(|w| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
            .count(),
        count,
        "identity normalization must not invent source parameters"
    );
    for residual in [
        ResidualKind::ParallelSharedNorm,
        ResidualKind::ParallelDualNorm,
    ] {
        let mut wrong = def.clone();
        wrong.layers[0].residual = residual;
        assert!(
            resolve(wrong, 4, 64)
                .err()
                .unwrap()
                .to_string()
                .contains("residual normalization")
        );
    }
    Ok(())
}
#[test]
fn full_projection_query_key_norm_uses_distinct_q_and_k_widths() -> Result<()> {
    let mut def = definition();
    let query = tensor(&mut def.tensors, "original whole Q scale", &[16]);
    let key = tensor(&mut def.tensors, "original whole K scale", &[8]);
    causal(&mut def.layers[0]).query_key_norm = QueryKeyNorm::FullRms {
        query: query.clone(),
        key,
        epsilon: 1e-5,
    };
    let resolved = resolve(def.clone(), 4, 64)?;
    lower(&resolved, 2048, 4096)?;
    let scale = def.tensors.get_mut(&query).unwrap();
    scale.logical_shape = vec![4];
    scale.storage_shape = vec![4];
    assert!(
        resolve(def, 4, 64)
            .err()
            .unwrap()
            .to_string()
            .contains("entire actual projection width")
    );
    Ok(())
}
#[test]
fn single_head_layer_normalization_requires_a_valid_epsilon() {
    let norms = BTreeMap::from([(
        0,
        SingleHeadLayerNorm::Key {
            scale: "key norm".into(),
            epsilon: 0.,
        },
    )]);
    let error = resolve_with_single_head_layer_norms(definition(), 4, 64, norms)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("centered per-head normalization requires finite positive epsilon"),
        "{error}"
    );
}
#[test]
fn shared_dense_geometry_is_validated_before_build_and_retries() -> Result<()> {
    let mut wrong = definition();
    wrong.tensors.get_mut("query matrix").unwrap().logical_shape[0] = 15;
    wrong.tensors.get_mut("query matrix").unwrap().storage_shape[0] = 15;
    assert!(resolve(wrong, 4, 64).is_err());
    let mut wrong = definition();
    if let QkvWeights::Separate { key, .. } = &mut causal(&mut wrong.layers[0]).qkv {
        key.bias = Some("missing scale".into());
    } else {
        panic!("fixture uses separate projections");
    }
    assert!(resolve(wrong, 4, 64).is_err());
    let mut wrong = definition();
    tensor(&mut wrong.tensors, "unclaimed semantic branch", &[16]);
    assert!(resolve(wrong, 4, 64).is_err());
    let model = resolve(definition(), 4, 64)?;
    assert!(lower(&model, 1024, 1).is_err());
    assert!(lower(&model, 1, 4096).is_err());
    assert!(lower(&model, 1024, 4096).is_ok());
    Ok(())
}
#[test]
fn context_selected_rotary_is_cold_lowered_from_effective_capacity_and_keeps_original_roles()
-> Result<()> {
    let mut def = definition();
    causal(&mut def.layers[0]).rotary_width = Some(2);
    let short = tensor(&mut def.tensors, "original short factors", &[1]);
    let long = tensor(&mut def.tensors, "original long factors", &[1]);
    def.position = PositionEncoding::Rotary {
        base: 10000.,
        scale: 1.,
        layout: RotaryLayout::SplitHalves,
        factors: RotaryFactors::ContextSelected {
            short: short.clone(),
            long: long.clone(),
            original_context: std::num::NonZeroUsize::new(8).unwrap(),
        },
        cos_sin_scale: 1.7,
    };
    let module = DenseDecoder::new(resolve(def, 4, 64)?, 4096)?;
    assert_eq!(
        module
            .rotary_factor_bindings()
            .iter()
            .map(|b| b.name.as_str())
            .collect::<Vec<_>>(),
        [short.as_str(), long.as_str()]
    );
    for (cap, expected, unused) in [(6, &short, &long), (8, &short, &long), (12, &long, &short)] {
        let lowered = module.lower(std::num::NonZeroUsize::new(cap).unwrap())?;
        let rotary = lowered.rotaries[0].as_ref().unwrap();
        assert_eq!(rotary.factors.as_ref().unwrap().binding().name, *expected);
        assert_eq!(rotary.cos_sin_scale, 1.7);
        let product = CausalLMTask {
            options: crate::models::decoder::TaskOptions {
                context_limit: std::num::NonZeroUsize::new(cap),
                ..Default::default()
            },
        }
        .build(
            &module,
            Limits {
                max_nodes: 1024,
                max_inline_bytes: 4096,
            },
        )?;
        assert_eq!(product.max_sequence_length, cap);
        assert!(product.source_bindings.iter().any(|b| b.name == *unused));
        let emitted = product
            .graph
            .initializers()
            .iter()
            .filter(|(_, w)| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
            .map(|(id, _)| product.graph.value(*id).name.as_deref().unwrap())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(emitted.contains(expected.as_str()) && !emitted.contains(unused.as_str()));
    }
    let error = module
        .lower(std::num::NonZeroUsize::new(65).unwrap())
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("effective capacity 65") && error.contains("source_context 64"),
        "{error}"
    );
    Ok(())
}
include!("../dense/position_history_tests.rs");
