//! Finish graph mutation before building any index or ownership proof.
//! An unchanged graph stays borrowed. Never publish a partial rewrite.
use super::*;

pub(super) fn prepare<'g>(
    device: &Device,
    device_info: &ffi::NxrtDriftDeviceInfo,
    subgroup: bool,
    graph: &'g Graph,
) -> Result<std::borrow::Cow<'g, Graph>> {
    // A concrete whole graph can reach the compiler without having
    // passed through the partition optimizer. Avoid cloning an already
    // fused graph or a graph containing only standalone normalization.
    let swish = nxrt_optimizer::standard_fusion::LocalSwish::applicable(graph);
    let fuse_groups = subgroup
        && (swish
            || graph.nodes().values().any(|n| {
                n.op_type == "Swish"
                    && n.is_default_domain()
                    && n.input_values()
                        .next()
                        .and_then(|x| graph.value(x).producer())
                        .is_some_and(|id| graph.node(id).op_type == "GroupNormalization")
            }));
    let fuse_stream_slices = subgroup
        && graph
            .nodes()
            .values()
            .any(|node| node.op_type == "Slice" && node.is_default_domain());
    let fold_shapes = needs_shape_folding(graph);
    let normalize_cast_like = graph
        .nodes()
        .values()
        .any(|node| node.is_default_domain() && node.op_type == "CastLike");
    let retained_projection = graph
        .outputs()
        .first()
        .and_then(|&id| graph.value(id).producer())
        .and_then(|id| retained_grouped_replacement(graph, graph.node(id), &OnceCell::new()));
    let gguf_rewrites: Vec<(NodeId, Node)> = graph
        .nodes()
        .iter()
        .filter(|(id, _)| {
            retained_projection
                .as_ref()
                .is_none_or(|(producer, _)| id != producer)
        })
        .filter_map(|(node_id, node)| specialize_gguf_for_graph(node).map(|n| (node_id, n)))
        .collect();
    let fuse_packed = graph.nodes().values().any(|node| {
        node.is_default_domain()
            && matches!(
                node.op_type.as_str(),
                "DequantizePacked" | "Cast" | "CastLike"
            )
    });
    let fuse_writeback = graph
        .nodes()
        .values()
        .any(|node| node.is_default_domain() && node.op_type == "Reshape");
    let projection_gemms: Vec<_> = graph
        .nodes()
        .values()
        .filter(|node| {
            !half_projection::is_product(graph, node)
                && (direct_gemm(graph, node)
                    || nxrt_ir::packed_matmul::is_transposed_gemm(graph, node))
        })
        .map(|node| node.id())
        .collect();
    if swish
        || fold_shapes
        || normalize_cast_like
        || retained_projection.is_some()
        || !gguf_rewrites.is_empty()
        || fuse_packed
        || fuse_writeback
        || fuse_groups
        || fuse_stream_slices
        || !projection_gemms.is_empty()
    {
        let mut candidate = graph.clone();
        let context = PassContext::new();
        if let Some((producer, replacement)) = retained_projection {
            candidate.replace_node(replacement.id(), replacement);
            candidate.remove_nodes(&[producer]);
            candidate.ensure_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        }
        for (node_id, specialized) in gguf_rewrites {
            candidate.replace_node(node_id, specialized);
        }
        if normalize_cast_like {
            let cast_like_rewrites: Vec<(NodeId, Node)> = candidate
                .nodes()
                .iter()
                .filter_map(|(node_id, node)| {
                    let opset = candidate.effective_opset(node).unwrap_or(0);
                    if !crate::cast::is_cast_like(node, opset) {
                        return None;
                    }
                    nxrt_optimizer::expression::resolve_cast_like(&candidate, node)
                        .map(|updated| (node_id, updated))
                })
                .collect();
            for (node_id, updated) in cast_like_rewrites {
                candidate.replace_node(node_id, updated);
            }
        }
        if swish {
            rewrite(
                device.api(),
                &nxrt_optimizer::standard_fusion::LocalSwish,
                &mut candidate,
                &context,
            )
            .map_err(|e| invalid(format!("normalizing Drift Swish: {e}")))?;
        }
        if fuse_packed {
            #[cfg(feature = "fusion-ablation")]
            if device
                .api()
                .ablation
                .enter(crate::fusion::Rules::DriftGatedCasts)
            {
                let before = candidate.num_nodes();
                math29::fuse_gated_casts(&mut candidate);
                if before != candidate.num_nodes() {
                    device
                        .api()
                        .ablation
                        .changed(crate::fusion::Rules::DriftGatedCasts)
                }
            }
            #[cfg(not(feature = "fusion-ablation"))]
            math29::fuse_gated_casts(&mut candidate);
            rewrite_packed(device.api(), &mut candidate, &context)?;
        }
        // Express unclaimed Gemm projections in the shared internal MatMul
        // representation so the existing ordered projection and pairing passes
        // can bind the original RHS storage.
        for id in projection_gemms {
            let mut node = candidate.node(id).clone();
            if direct_gemm(&candidate, &node) {
                node.op_type = "MatMul".into();
                node.version = None;
                node.attributes.clear();
                candidate.replace_node(id, node);
                continue;
            }
            if !nxrt_ir::packed_matmul::is_transposed_gemm(&candidate, &node) {
                continue;
            }
            let right = node.inputs()[1].expect("validated Gemm right input");
            let info = candidate.value(right);
            let mut shape = info.shape().to_vec();
            if shape.len() != 2 {
                return Err(unsupported(
                    &node,
                    "Gemm transB requires a rank-two weight matrix",
                ));
            }
            shape.swap(0, 1);
            let transposed = candidate.create_value(info.dtype(), shape);
            let transpose = Node::new(id, "Transpose", vec![Some(right)], vec![transposed]);
            candidate.insert_node(transpose);
            node.op_type = "MatMul".into();
            node.version = None;
            node.attributes.clear();
            node.set_input(1, Some(transposed));
            candidate.replace_node(id, node);
        }

        rewrite(
            device.api(),
            &PackedGroupedSwiGluFusion::selecting(crate::packed_grouped::accepts_graph),
            &mut candidate,
            &context,
        )
        .map_err(|error| invalid(format!("rewriting packed Drift expert SwiGLU: {error}")))?;

        if fold_shapes {
            // Folding can expose layout parameters. Infer the resulting layouts
            // before folding Shape consumers in the next round.
            loop {
                let before = candidate.nodes().len();
                ConstantFolding
                    .run(&mut candidate, &context)
                    .map_err(|error| {
                        invalid(format!("folding concrete Drift graph constants: {error}"))
                    })?;
                if candidate.nodes().len() == before || !has_symbolic_shapes(&candidate) {
                    break;
                }
                infer_shapes(&mut candidate)?;
            }
        }
        rewrite(
            device.api(),
            &nxrt_optimizer::rank_histogram::RankHistogramLookup,
            &mut candidate,
            &context,
        )
        .map_err(|error| invalid(format!("rewriting Drift rank lookup: {error}")))?;
        rewrite(
            device.api(),
            &super::super::visibility::Fuse,
            &mut candidate,
            &context,
        )
        .map_err(|error| invalid(format!("rewriting Drift index visibility: {error}")))?;
        rewrite(
            device.api(),
            &super::super::share_indices::ShareIndexExpressions,
            &mut candidate,
            &context,
        )
        .map_err(|error| invalid(format!("sharing Drift index expressions: {error}")))?;
        simplify_single_token_valid_prefix(&mut candidate);
        elide_terminal_trajectory_slices(&mut candidate);
        DeadNodeElimination
            .run(&mut candidate, &context)
            .map_err(|error| invalid(format!("pruning the concrete Drift graph: {error}")))?;
        if fold_shapes && has_symbolic_shapes(&candidate) {
            infer_shapes(&mut candidate)?;
        }
        if fuse_groups {
            rewrite(
                device.api(),
                &crate::layer_normalization::FuseSwish {
                    tensor_ops: device_info.capabilities
                        & u64::from(ffi::NXRT_DRIFT_FFI_TENSOR_OPS)
                        != 0,
                },
                &mut candidate,
                &context,
            )
            .map_err(|error| invalid(format!("rewriting Drift group normalization: {error}")))?;
        }
        if fuse_writeback {
            rewrite(
                device.api(),
                &super::super::stream_writeback::Fuse,
                &mut candidate,
                &context,
            )
            .map_err(|error| invalid(format!("rewriting Drift stream writeback: {error}")))?;
        }
        if std::env::var_os("NXRT_DRIFT_FUSE_STREAM_MIX").is_some() {
            rewrite(
                device.api(),
                &super::super::stream_writeback::FuseMix,
                &mut candidate,
                &context,
            )
            .map_err(|error| invalid(format!("rewriting Drift stream mix: {error}")))?;
            DeadNodeElimination
                .run(&mut candidate, &context)
                .map_err(|error| invalid(format!("pruning Drift stream mix: {error}")))?;
        }
        if fuse_stream_slices {
            rewrite(
                device.api(),
                &super::super::stream_writeback::FuseProjectionSlices,
                &mut candidate,
                &context,
            )
            .map_err(|error| invalid(format!("pairing Drift stream projection slices: {error}")))?;
            DeadNodeElimination
                .run(&mut candidate, &context)
                .map_err(|error| {
                    invalid(format!(
                        "pruning paired Drift stream projection slices: {error}"
                    ))
                })?;
        }
        candidate
            .validate()
            .map_err(|errors| invalid(format!("invalid prepared Drift graph: {errors:?}")))?;
        Ok(std::borrow::Cow::Owned(candidate))
    } else {
        Ok(std::borrow::Cow::Borrowed(graph))
    }
}
