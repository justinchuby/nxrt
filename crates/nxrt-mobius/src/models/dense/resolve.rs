use super::*;

pub fn resolve(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
) -> Result<ResolvedDenseModel> {
    resolve_with_extensions(
        def,
        max_layers,
        max_tensors,
        BTreeMap::new(),
        BTreeMap::new(),
    )
}

pub fn resolve_with_single_head_layer_norms(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
) -> Result<ResolvedDenseModel> {
    resolve_with_extensions(
        def,
        max_layers,
        max_tensors,
        single_head_layer_norms,
        BTreeMap::new(),
    )
}

pub fn resolve_with_extensions(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
    attention_extensions: BTreeMap<usize, LayerAttentionExtensions>,
) -> Result<ResolvedDenseModel> {
    resolve_with_model_extensions(
        def,
        max_layers,
        max_tensors,
        single_head_layer_norms,
        attention_extensions,
        DenseModelExtensions::default(),
    )
}

pub fn resolve_with_model_extensions(
    def: DenseDefinition,
    max_layers: usize,
    max_tensors: usize,
    mut single_head_layer_norms: BTreeMap<usize, SingleHeadLayerNorm>,
    mut attention_extensions: BTreeMap<usize, LayerAttentionExtensions>,
    model_extensions: DenseModelExtensions,
) -> Result<ResolvedDenseModel> {
    require(
        "layers",
        !def.layers.is_empty() && def.layers.len() <= max_layers,
        "layer count must be positive and within the configured construction bound",
    )?;
    require(
        "tensor inventory",
        def.tensors.len() <= max_tensors,
        "tensor inventory exceeds configured construction bound",
    )?;
    require(
        "hidden/context",
        def.hidden > 0 && def.max_sequence_length > 0,
        "hidden width and context length must be positive",
    )?;
    for (field, gain) in [
        ("embedding gain", def.embedding_gain),
        ("residual gain", def.residual_gain),
        ("logits gain", def.logits_gain),
    ] {
        if !gain.is_finite() {
            return Err(invalid(
                field,
                format!(
                    "actual gain {gain:?} must be finite; zero and signed finite gains are valid"
                ),
            ));
        }
    }
    for (layer, definition) in def.layers.iter().enumerate() {
        if def.residual_gain != 1. && definition.residual != ResidualKind::Sequential {
            return Err(invalid(
                "residual gain",
                format!(
                    "layer {layer} policy {:?} does not support actual gain {:?}; use identity gain or Sequential residuals",
                    definition.residual, def.residual_gain
                ),
            ));
        }
    }
    require(
        "norm epsilon",
        def.epsilon.is_finite() && def.epsilon > 0.,
        "normalization epsilon must be finite and positive",
    )?;
    if let PositionEncoding::Rotary {
        base,
        scale,
        cos_sin_scale,
        ..
    } = &def.position
        && !(base.is_finite()
            && *base > 0.
            && scale.is_finite()
            && *scale > 0.
            && cos_sin_scale.is_finite()
            && *cos_sin_scale > 0.)
    {
        return Err(invalid(
            "rotary parameters",
            format!(
                "base {base:?}, frequency scale {scale:?}, cos/sin amplitude {cos_sin_scale:?}: all must be finite and positive"
            ),
        ));
    }
    require(
        "attention scale",
        def.attention_scale.is_none_or(f32::is_finite),
        "attention scale must be finite",
    )?;
    for (field, cap) in [
        ("attention softcap", def.attention_softcap),
        ("final softcap", def.final_softcap),
    ] {
        if let Some(cap) = cap {
            Softcap::new(cap).map_err(|error| invalid(field, error))?;
        }
    }

    for (name, t) in &def.tensors {
        require(
            name,
            *name == t.name,
            "map key must identify its exact initializer binding",
        )?;
        require(
            name,
            t.logical_shape
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok()),
            "logical weight dimensions must be positive and fit graph dimension representation",
        )?;
        require(
            name,
            t.storage_shape
                .iter()
                .all(|&n| n > 0 && i64::try_from(n).is_ok()),
            "physical weight dimensions must be positive and fit graph dimension representation",
        )?;
        require(
            name,
            t.logical_shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .is_some()
                && t.storage_shape
                    .iter()
                    .try_fold(1usize, |n, &d| n.checked_mul(d))
                    .is_some(),
            "logical or physical weight element count overflows the host representation",
        )?;
        require(
            name,
            t.packed_format.is_some()
                || t.logical_shape == t.storage_shape
                || t.has_redundant_storage_axes(),
            "unpacked logical and physical weight geometry must agree up to leading unit storage axes",
        )?;
    }
    let mut used = BTreeSet::new();
    let embedding = shape(&def.tensors, &def.weights.embedding)?;
    require(
        &def.weights.embedding,
        embedding.len() == 2,
        &format!(
            "embedding logical shape {embedding:?} must be [vocab, embedding_width]; retain the original table"
        ),
    )?;
    let input_vocab = embedding[0];
    let embedding_width = embedding[1];
    let embedding_gain_rounding = if model_extensions.round_embedding_gain_to_storage {
        let source = &def.tensors[&def.weights.embedding];
        require(
            &def.weights.embedding,
            source.packed_format.is_none()
                && matches!(
                    source.storage_dtype,
                    DataType::Float16 | DataType::BFloat16 | DataType::Float32
                ),
            "embedding gain rounding requires original unpacked Float16, BFloat16 or Float32 embeddings",
        )?;
        (source.storage_dtype != DataType::Float32).then_some(source.storage_dtype)
    } else {
        None
    };
    used.insert(def.weights.embedding.clone());
    require(
        "input vocabulary",
        def.declared_input_vocab.is_none_or(|v| v == input_vocab),
        "declared vocabulary differs from actual embedding rows",
    )?;
    validate_normalization_slot(
        &def.tensors,
        def.normalization,
        &def.weights.output_norm,
        def.hidden,
        &mut used,
    )?;
    if let Some(norm) = &model_extensions.embedding_norm {
        let slot = match norm {
            EmbeddingNormalization::Weights(slot) => Some(slot),
            EmbeddingNormalization::WeightsAfterPosition(slot) => {
                require(
                    "embedding normalization",
                    matches!(def.position, PositionEncoding::LearnedAbsolute { .. }),
                    "normalization after position addition requires a learned absolute position table",
                )?;
                Some(slot)
            }
            EmbeddingNormalization::UnitRms => None,
        };
        if let Some(slot) = slot {
            validate_normalization_slot(
                &def.tensors,
                def.normalization,
                slot,
                def.hidden,
                &mut used,
            )?;
        }
    }
    let post_norm_epsilon = model_extensions.post_norm_epsilon.unwrap_or(def.epsilon);
    require(
        "post-sublayer normalization epsilon",
        post_norm_epsilon.is_finite() && post_norm_epsilon > 0.0,
        &format!("expected a finite positive epsilon, got {post_norm_epsilon}"),
    )?;
    let input_major_projections = model_extensions.input_major_projections;
    let mut used_input_major = BTreeSet::new();
    let mut bind_projection = |role: &LinearWeights, used: &mut BTreeSet<String>| {
        let orientation = weight_orientation(&input_major_projections, role);
        if orientation == WeightOrientation::InputOutput {
            used_input_major.insert(role.weight.clone());
        }
        bind_affine(&def.tensors, role, orientation, used)
    };
    if let Some(projections) = &model_extensions.embedding_projections {
        let input = bind_projection(&projections.input, &mut used)?;
        let output = bind_projection(&projections.output, &mut used)?;
        require(
            "embedding projections",
            input.input_width() == embedding_width
                && input.output_width() == def.hidden
                && output.input_width() == def.hidden
                && output.output_width() == embedding_width,
            "input and output projections must map the original embedding width to and from decoder hidden width",
        )?;
    } else {
        require(
            &def.weights.embedding,
            embedding_width == def.hidden,
            "embedding width must equal hidden width unless explicit input and output projections are supplied",
        )?;
    }
    let output = bind_projection(&def.weights.output, &mut used)?;
    let (output_vocab, output_width) = (output.output_width(), output.input_width());
    require(
        "output projection",
        output_width == embedding_width && output_vocab <= input_vocab,
        "output must project the effective embedding width to actual admitted vocabulary IDs",
    )?;
    let mut layers = Vec::with_capacity(def.layers.len());
    for (ordinal, layer) in def.layers.into_iter().enumerate() {
        let finish = match layer.finish {
            FinishDefinition::FeedForward {
                weights,
                norm,
                post_norm,
                declared_width,
            } => {
                for slot in [&norm, &post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                let (mlp, width) = feed_forward_with(
                    &def.tensors,
                    &weights,
                    def.activation,
                    def.hidden,
                    &mut used,
                    &mut bind_projection,
                )?;
                require(
                    "declared feed forward",
                    declared_width.is_none_or(|declared| declared == width),
                    &format!(
                        "layer {ordinal}: declared feed-forward width {declared_width:?} differs from actual FFN width {width}"
                    ),
                )?;
                ResolvedFinish::FeedForward {
                    norm,
                    post_norm,
                    mlp: Box::new(mlp),
                }
            }
            FinishDefinition::PreserveInput => {
                require(
                    "preserved hidden residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: PreserveInput requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                ResolvedFinish::PreserveInput
            }
        };
        let attention = match layer.attention {
            AttentionDefinition::Causal(attention) => {
                let w = &attention;
                if let Some(limit) = w.qkv_clip {
                    require(
                        "QKV clip",
                        limit.is_finite() && limit >= 0.,
                        &format!(
                            "layer {ordinal}: actual symmetric QKV clip limit {limit:?} must be finite and nonnegative; use None to disable clipping"
                        ),
                    )?;
                }
                let qh = attention.query_heads;
                let kh = attention.kv_heads;
                require(
                    "attention heads",
                    qh > 0 && kh > 0 && qh % kh == 0,
                    "query/KV heads must be positive and integrally grouped",
                )?;
                let projection =
                    source_projection_with(&def.tensors, &w.qkv, &mut used, &mut bind_projection)?;
                let [q, k, v] = projection.output_widths();
                let qi = projection.input_width();
                require(
                    "query/key/value",
                    qi == def.hidden && q % qh == 0 && k % kh == 0 && v % kh == 0,
                    "projection inputs or output/head grouping disagree",
                )?;
                let width = q / qh;
                let value_width = v / kh;
                let q_val = qh * value_width;
                require(
                    "head width",
                    width > 0 && k / kh == width && value_width > 0,
                    "complete Q/K head widths must match and Q/K/V head widths must be positive",
                )?;
                if let QueryKeyNorm::PerHeadRms {
                    query,
                    key,
                    epsilon,
                }
                | QueryKeyNorm::PerHeadOffsetRms {
                    query,
                    key,
                    epsilon,
                    ..
                } = &w.query_key_norm
                {
                    require(
                        "query/key norm epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "per-head RMS epsilon must be finite and positive",
                    )?;
                    if let QueryKeyNorm::PerHeadOffsetRms { offset, .. } = &w.query_key_norm {
                        require(
                            "query/key RMS scale offset",
                            offset.is_finite(),
                            "per-head RMS offset must be finite",
                        )?;
                    }
                    for role in [query, key] {
                        require(
                            role,
                            shape(&def.tensors, role)? == [width],
                            "per-head query/key RMS scale must have exactly one value per head feature",
                        )?;
                        used.insert(role.clone());
                    }
                }
                let single_head_layer_norm = single_head_layer_norms.remove(&ordinal);
                require(
                    "query/key LayerNorm",
                    single_head_layer_norm.is_none()
                        || matches!(&w.query_key_norm, QueryKeyNorm::None),
                    &format!(
                        "layer {ordinal}: declare either a single-side scale or paired query/key normalization, not both"
                    ),
                )?;
                if let Some((scales, epsilon)) =
                    per_head_layer_scales(&w.query_key_norm, single_head_layer_norm.as_ref())
                {
                    require(
                        "query/key LayerNorm epsilon",
                        epsilon.is_finite() && epsilon > 0.,
                        "centered per-head normalization requires finite positive epsilon",
                    )?;
                    for (role, heads) in scales.into_iter().zip([qh, kh]) {
                        let Some(role) = role else { continue };
                        require(
                            role,
                            shape(&def.tensors, role)? == [heads, width],
                            "original head-specific LayerNorm scale must be [actual heads,head width]",
                        )?;
                        used.insert(role.to_owned());
                    }
                }
                if let QueryKeyNorm::FullRms {
                    query,
                    key,
                    epsilon,
                } = &w.query_key_norm
                {
                    require(
                        "full query/key RMS epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "full-width RMS normalization requires finite positive source epsilon",
                    )?;
                    for (role, extent) in [(query, q), (key, k)] {
                        require(
                            role,
                            shape(&def.tensors, role)? == [extent],
                            "full query/key RMS scales must match the entire actual projection width before head reshape",
                        )?;
                        used.insert(role.clone());
                    }
                }
                let ext = attention_extensions.remove(&ordinal).unwrap_or_default();
                let rotary_width = match (&def.position, ext.rotary) {
                    (_, LayerRotary::None) => None,
                    (PositionEncoding::Rotary { .. }, _) => {
                        if let LayerRotary::Custom { base, scale, .. } = ext.rotary {
                            require(
                                "custom layer rotary",
                                base.is_finite() && base > 0. && scale.is_finite() && scale > 0.,
                                "custom per-layer rotary requires finite positive base and scale",
                            )?;
                        }
                        let prefix = attention.rotary_width.unwrap_or(width);
                        require(
                            "rotary width",
                            prefix > 0 && prefix <= width && prefix.is_multiple_of(2),
                            "rotary prefix must be positive, even and no wider than the actual head",
                        )?;
                        Some(prefix)
                    }
                    (PositionEncoding::None, _) => {
                        require(
                            "position encoding",
                            attention.rotary_width.is_none(),
                            &format!(
                                "layer {ordinal}: no positional transform cannot consume rotary width {:?}; remove the incompatible rotary fact",
                                attention.rotary_width
                            ),
                        )?;
                        None
                    }
                    (PositionEncoding::LearnedAbsolute { .. }, _) => {
                        require(
                            "learned position policy",
                            attention.rotary_width.is_none(),
                            "learned absolute positions cannot declare a rotary prefix; remove the incompatible rotary fact",
                        )?;
                        None
                    }
                };
                if let Some(sinks) = &ext.sinks {
                    require(
                        sinks,
                        shape(&def.tensors, sinks)? == [qh],
                        "attention sinks must have one scalar logit per query head",
                    )?;
                    used.insert(sinks.clone());
                }
                if let Some(gate) = &ext.attn_gate {
                    let gate = bind_projection(gate, &mut used)?;
                    let (go, gi) = (gate.output_width(), gate.input_width());
                    require(
                        "attention gate",
                        gi == def.hidden && (go == q_val || go == qh),
                        "attention output gate must project residual hidden width to attention value width or query head count",
                    )?;
                }
                if let Some(sub_norm) = &ext.attention_sub_norm {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        sub_norm,
                        q_val,
                        &mut used,
                    )?;
                }
                if let Some(v_scale) = ext.attention_value_scale {
                    require(
                        "attention value scale",
                        v_scale.is_finite(),
                        "attention value scale must be finite",
                    )?;
                }
                if let Some(loop_norm) = &ext.loop_post_norm {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        loop_norm,
                        def.hidden,
                        &mut used,
                    )?;
                }
                if let Some(norm) = &ext.attention_residual_norm {
                    require(
                        "attention residual normalization",
                        layer.residual == ResidualKind::Sequential
                            && matches!(&finish, ResolvedFinish::FeedForward { .. })
                            && !ext.router_from_block_input,
                        "attention residual normalization requires the sequential attention/FFN path",
                    )?;
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        norm,
                        def.hidden,
                        &mut used,
                    )?;
                }
                if let Some((key, epsilon)) = &ext.weightless_q_weighted_k_rms {
                    require(
                        "query/key norm epsilon",
                        epsilon.is_finite() && *epsilon > 0.,
                        "per-head RMS epsilon must be finite and positive",
                    )?;
                    require(
                        key,
                        shape(&def.tensors, key)? == [width],
                        "per-head key RMS scale must have exactly one value per head feature",
                    )?;
                    used.insert(key.clone());
                }
                if let Some(post_qk) = &ext.post_rotary_qk_norm {
                    match post_qk {
                        QueryKeyNorm::PerHeadRms {
                            query,
                            key,
                            epsilon,
                        }
                        | QueryKeyNorm::PerHeadOffsetRms {
                            query,
                            key,
                            epsilon,
                            ..
                        } => {
                            require(
                                "post-rotary query/key norm epsilon",
                                epsilon.is_finite() && *epsilon > 0.,
                                "post-rotary per-head RMS epsilon must be finite and positive",
                            )?;
                            if let QueryKeyNorm::PerHeadOffsetRms { offset, .. } = post_qk {
                                require(
                                    "post-rotary query/key RMS scale offset",
                                    offset.is_finite(),
                                    "per-head RMS offset must be finite",
                                )?;
                            }
                            for role in [query, key] {
                                require(
                                    role,
                                    shape(&def.tensors, role)? == [width],
                                    "post-rotary per-head RMS scales must match head width",
                                )?;
                                used.insert(role.clone());
                            }
                        }
                        QueryKeyNorm::FullRms {
                            query,
                            key,
                            epsilon,
                        } => {
                            require(
                                "post-rotary full query/key RMS epsilon",
                                epsilon.is_finite() && *epsilon > 0.,
                                "post-rotary full-width RMS epsilon must be finite and positive",
                            )?;
                            for (role, extent) in [(query, q), (key, k)] {
                                require(
                                    role,
                                    shape(&def.tensors, role)? == [extent],
                                    "post-rotary full query/key RMS scales must match projection width",
                                )?;
                                used.insert(role.clone());
                            }
                        }
                        QueryKeyNorm::PerHeadLayer { .. } | QueryKeyNorm::None => {}
                    }
                }
                if let Some(tuning) = ext.temp_tuning {
                    require(
                        "attention temperature tuning",
                        tuning.scale.is_finite()
                            && tuning.floor_scale.is_finite()
                            && tuning.floor_scale > 0.,
                        "attention temperature tuning requires finite scale and positive floor_scale",
                    )?;
                }
                require(
                    "declared head width",
                    attention.declared_key_width.is_none_or(|n| n == width)
                        && attention
                            .declared_value_width
                            .is_none_or(|n| n == value_width),
                    "declared head geometry differs from source projections",
                )?;
                let output = bind_projection(&attention.output, &mut used)?;
                let (o, oi) = (output.output_width(), output.input_width());
                require(
                    "attention output",
                    o == def.hidden && oi == q_val,
                    "attention projection does not match concatenated value heads/residual width",
                )?;

                require(
                    "residual normalization",
                    match layer.residual {
                        ResidualKind::Sequential => true,
                        ResidualKind::ParallelSharedNorm => {
                            w.norm.is_some()
                                && matches!(&finish, ResolvedFinish::FeedForward { norm: None, .. })
                        }
                        ResidualKind::ParallelDualNorm => {
                            w.norm.is_some()
                                && matches!(
                                    &finish,
                                    ResolvedFinish::FeedForward { norm: Some(_), .. }
                                )
                        }
                    },
                    &format!(
                        "layer {ordinal}: actual {:?} requires its declared complete causal/FFN normalization sources",
                        layer.residual
                    ),
                )?;
                for slot in [&w.norm, &w.post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                let (window, slopes) = match &attention.mask {
                    CausalMaskPolicy::AppendOrder { window } => (*window, None),
                    CausalMaskPolicy::AppendLinearBias { slopes } => (None, Some(slopes)),
                    CausalMaskPolicy::PositionOrder { window, slopes } => {
                        (*window, slopes.as_ref())
                    }
                    CausalMaskPolicy::PrefixWindow { prefix, window } => {
                        nn::PrefixWindowMask::new(*prefix, *window)?;
                        (Some(*window), None)
                    }
                    CausalMaskPolicy::Chunked { chunk_size } => {
                        ChunkedAttentionMask::new(*chunk_size)?;
                        (Some(*chunk_size), None)
                    }
                };
                require(
                    "local attention window",
                    window.is_none_or(|n| n > 0 && i64::try_from(n).is_ok()),
                    &format!(
                        "layer {ordinal}: window {window:?} must be absent or positive and fit int64"
                    ),
                )?;
                if let Some(slopes) = slopes {
                    require(
                        "position bias head slopes",
                        slopes.len() == qh,
                        &format!(
                            "layer {ordinal}: {} slopes differ from actual {qh} query heads",
                            slopes.len()
                        ),
                    )?;
                    if let Some((index, value)) =
                        slopes.iter().enumerate().find(|(_, v)| !v.is_finite())
                    {
                        return Err(invalid(
                            "position bias head slopes",
                            format!(
                                "layer {ordinal}: slope {index} of {} is {value}; supply finite actual coefficients",
                                slopes.len()
                            ),
                        ));
                    }
                }
                let use_factors = !matches!(
                    ext.rotary,
                    LayerRotary::None
                        | LayerRotary::Custom {
                            use_model_factors: false,
                            ..
                        }
                );
                if use_factors
                    && let (PositionEncoding::Rotary { factors, .. }, Some(rotary_width)) =
                        (&def.position, rotary_width)
                {
                    for factor in factors.source_keys() {
                        require(
                            factor,
                            shape(&def.tensors, factor)? == [rotary_width / 2],
                            "rotary factors must have one value per consuming pair",
                        )?;
                        used.insert(factor.into());
                    }
                }

                ResolvedAttention::Causal(Box::new(ResolvedCausalAttention {
                    definition: *attention,
                    single_head_layer_norm,
                    extensions: ext,
                    projection,
                    rotary_width,
                    head_width: width,
                    value_width,
                }))
            }
            AttentionDefinition::Projection {
                norm,
                projection,
                post_norm,
            } => {
                require(
                    "projection residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: Projection requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                let module = bind_projection(&projection, &mut used)?;
                let (rows, columns) = (module.output_width(), module.input_width());
                require(
                    &projection.weight,
                    rows == def.hidden && columns == def.hidden,
                    &format!(
                        "layer {ordinal}: actual projection [{rows},{columns}] must map hidden width {} to itself",
                        def.hidden
                    ),
                )?;
                for slot in [&norm, &post_norm].into_iter().flatten() {
                    validate_normalization_slot(
                        &def.tensors,
                        def.normalization,
                        slot,
                        def.hidden,
                        &mut used,
                    )?;
                }
                ResolvedAttention::Projection {
                    norm,
                    projection,
                    post_norm,
                }
            }
            AttentionDefinition::Absent => {
                require(
                    "absent attention residual",
                    layer.residual == ResidualKind::Sequential,
                    &format!(
                        "layer {ordinal}: Absent attention requires Sequential, actual {:?}",
                        layer.residual
                    ),
                )?;
                ResolvedAttention::Absent
            }
        };
        layers.push(DenseLayer {
            residual: layer.residual,
            attention,
            finish,
        });
    }
    if let Some((&layer, _)) = single_head_layer_norms.first_key_value() {
        return Err(invalid(
            "query/key LayerNorm",
            format!(
                "layer {layer} has a single-side scale but is not a declared causal layer; attach it only to its original causal projection"
            ),
        ));
    }
    if let Some((&layer, _)) = attention_extensions.first_key_value() {
        return Err(invalid(
            "attention extensions",
            format!("layer {layer} has attention extensions but is not a declared causal layer"),
        ));
    }
    if let PositionEncoding::LearnedAbsolute {
        embedding,
        index_offset,
    } = &def.position
    {
        let rows = def.max_sequence_length.checked_add(*index_offset).ok_or_else(|| {
            invalid(embedding, "learned position context plus index offset overflows; restore the original table geometry")
        })?;
        require(
            embedding,
            shape(&def.tensors, embedding)? == [rows, def.hidden],
            "learned position table must preserve the full original [source_context + index_offset, hidden] geometry; do not drop reserved rows or truncate to the task context cap",
        )?;
        used.insert(embedding.clone());
    }
    for key in def.tensors.keys() {
        require(
            key,
            used.contains(key),
            "initializer has no semantic role in the selected dense topology",
        )?;
    }
    if let Some(key) = input_major_projections.difference(&used_input_major).next() {
        return Err(invalid(
            key,
            "input-major orientation does not name a dense projection role; declare it on an original rank-two linear weight",
        ));
    }
    Ok(ResolvedDenseModel {
        normalization: def.normalization,
        embedding_norm: model_extensions.embedding_norm,
        embedding_projections: model_extensions.embedding_projections,
        post_norm_epsilon,
        embedding_gain: def.embedding_gain,
        embedding_gain_rounding,
        residual_gain: def.residual_gain,
        logits_gain: def.logits_gain,
        max_sequence_length: def.max_sequence_length,
        input_vocab,
        output_vocab,
        layers,
        epsilon: def.epsilon,
        position: def.position,
        attention_scale: def.attention_scale,
        attention_softcap: def.attention_softcap,
        final_softcap: def.final_softcap,
        weights: def.weights,
        tensors: def.tensors,
        input_major_projections,
    })
}
