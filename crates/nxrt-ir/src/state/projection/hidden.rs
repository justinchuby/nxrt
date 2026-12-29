//! Prove the batch and time axes of interleaved tensor programs.
//! The caller still executes the complete computation and checks its outputs.
use super::*;

/// A feed can determine the batch and time axes even when later rows
/// influence earlier values. Keep that distinction at every shared node.
#[derive(Clone)]
pub(super) struct Origin {
    pub(super) feed: ValueId,
    pub(super) prefix: Prefix,
}

#[derive(Clone, Copy)]
struct Reader {
    query: ValueId,
    scores: Option<ValueId>,
    // Only an unmasked read of a single growing version can inherit
    // prefix safety. Query, K and V still need the same row origin.
    causal_step: Option<Pair>,
}

#[derive(Clone, Copy)]
enum Path {
    Feed(ValueId),
    Context(Reader),
    Rows(ValueId),
    Join(ValueId, ValueId),
    PackedAttention(ValueId),
}

pub(in crate::state) struct Origins {
    // Only contexts of admitted reads can introduce a history dependency.
    queries: HashMap<ValueId, Reader>,
    pub(super) projected: HashMap<ValueId, Origin>,
    hidden: HashMap<ValueId, Origin>,
}

impl Origins {
    pub(in crate::state) fn new(ops: &[KvOp<KvSource>]) -> Self {
        let mut imports = HashSet::new();
        let mut appends = HashMap::new();
        let mut queries = HashMap::new();
        for &op in ops {
            match op {
                KvOp::Import { state, .. } => {
                    imports.insert(state);
                }
                KvOp::Update {
                    past,
                    next,
                    step,
                    write: KvWrite::Append,
                } if imports.contains(&past) => {
                    appends.insert(next, step);
                }
                KvOp::Attention {
                    state,
                    output,
                    query,
                    scores,
                    mask,
                    options,
                    alignment,
                } => {
                    let causal_step = if mask.is_none()
                        && options.visibility.excludes_future()
                        && matches!(
                            alignment,
                            KvAlignment::End | KvAlignment::AfterPast | KvAlignment::Start
                        ) {
                        appends.get(&state).copied()
                    } else {
                        None
                    };
                    queries.insert(
                        output,
                        Reader {
                            query,
                            scores: scores.map(|(id, _)| id),
                            causal_step,
                        },
                    );
                }
                _ => {}
            }
        }
        Self {
            queries,
            projected: HashMap::new(),
            hidden: HashMap::new(),
        }
    }

    /// A pointwise gate preserves the context axes when the reduction
    /// belongs to that same reader and the only other term is per head.
    /// The tensor stage still executes the subtraction, sigmoid and product.
    fn context_reader(&self, g: &Graph, id: ValueId) -> Option<Reader> {
        if let Some(reader) = self.queries.get(&id) {
            return Some(*reader);
        }
        let mul = node(g, id, "Mul")?;
        let [Some(context), Some(gate)] = mul.inputs() else {
            return None;
        };
        let reader = self.queries.get(context)?;
        let scores = reader.scores?;
        let sigmoid = node(g, *gate, "Sigmoid")?;
        let [Some(delta)] = sigmoid.inputs() else {
            return None;
        };
        let sub = node(g, *delta, "Sub")?;
        let [Some(z), Some(sink)] = sub.inputs() else {
            return None;
        };
        if ![mul, sigmoid, sub].iter().all(|n| n.attributes.is_empty())
            || reduced_scores(g, *z)? != scores
            || g.value(id).tensor_shape()? != g.value(*context).tensor_shape()?
        {
            return None;
        }
        let [_, Dim::Static(heads), _, _] = g.value(id).tensor_shape()?[..] else {
            return None;
        };
        let (parameter, dims) = reshape(g, *sink, 4)?;
        (dims == [1, i64::try_from(heads).ok()?, 1, 1] && parameter_dims(g, parameter)? == [heads])
            .then_some(Reader {
                causal_step: None,
                ..*reader
            })
    }

    /// For a direct append with P old rows and T new ones, Q=K=V in
    /// row count makes the end-aligned frontier P+i. Start alignment
    /// is even stricter. Reject any dependence on later rows, including
    /// through a gated score reduction or an unproven position producer.
    fn context_origin(&self, reader: Reader) -> Option<Origin> {
        let query = self.projected.get(&reader.query)?;
        let prefix = reader.causal_step.and_then(|step| {
            let mut feeds = query.prefix.clone()?;
            for id in step {
                let input = self.projected.get(&id)?;
                if input.feed != query.feed {
                    return None;
                }
                feeds = combine(Some(feeds), &input.prefix)?;
            }
            Some(feeds)
        });
        Some(Origin {
            feed: query.feed,
            prefix,
        })
    }

    /// All paths through a pointwise join must preserve axes from the
    /// same concrete feed. Equal symbolic declarations alone cannot prove
    /// a broadcast safe. Cache only complete proofs and avoid recursion.
    pub(super) fn resolve(&mut self, g: &Graph, start: ValueId) -> Option<Origin> {
        if let Some(origin) = self.hidden.get(&start) {
            return Some(origin.clone());
        }
        let mut pending = vec![(start, None)];
        let mut visited = HashSet::new();
        while let Some((id, finish)) = pending.pop() {
            if self.hidden.contains_key(&id) {
                continue;
            }
            let path = if let Some(path) = finish {
                path
            } else {
                if !visited.insert(id) {
                    return None;
                }
                let path = self.path(g, id)?;
                // Resolve each input before its user. A mixed sibling cannot
                // revoke a separate local proof for their common input.
                if let Path::Rows(x) | Path::PackedAttention(x) | Path::Join(x, _) = path {
                    pending.push((id, Some(path)));
                    pending.push((x, None));
                    if let Path::Join(_, y) = path {
                        pending.push((y, None));
                    }
                    continue;
                }
                path
            };
            let origin = match path {
                Path::Feed(feed) => Origin {
                    feed,
                    prefix: Some(Arc::default()),
                },
                Path::Context(reader) => self.context_origin(reader)?,
                Path::Rows(x) => self.hidden.get(&x)?.clone(),
                Path::PackedAttention(q) => Origin {
                    feed: self.hidden.get(&q)?.feed,
                    prefix: None,
                },
                Path::Join(x, y) => {
                    let left = self.hidden.get(&x)?;
                    let right = self.hidden.get(&y)?;
                    if left.feed != right.feed {
                        return None;
                    }
                    Origin {
                        feed: left.feed,
                        prefix: combine(left.prefix.clone(), &right.prefix),
                    }
                }
            };
            self.hidden.insert(id, origin);
        }
        self.hidden.get(&start).cloned()
    }

    fn path(&self, g: &Graph, id: ValueId) -> Option<Path> {
        let v = g.value(id);
        let [b, t, i] = v.tensor_shape()?[..] else {
            return None;
        };
        let width = i.as_static()?;
        if width == 0 || v.tensor_dtype() != Some(DataType::Float32) || g.is_initializer(id) {
            return None;
        }
        if v.is_graph_input() && v.producer().is_none() {
            return Some(Path::Feed(id));
        }
        let op = g.node(v.producer()?);
        if !standard_output(op, id) {
            return None;
        }
        match (op.op_type.as_str(), op.inputs()) {
            ("Gather", _) => indices(g, op, [b, t], width, DataType::Float32).map(Path::Feed),
            ("Cast", _) => {
                let rows = widened_input(g, id)?;
                let x = g.value(rows);
                let gather = g.node(x.producer()?);
                if x.is_graph_input()
                    || g.is_initializer(rows)
                    || gather.op_type != "Gather"
                    || !standard_output(gather, rows)
                {
                    return None;
                }
                indices(g, gather, [b, t], width, x.tensor_dtype()?).map(Path::Feed)
            }
            ("Reshape", _) => {
                let (split, dims) = reshape(g, id, 3)?;
                let [0, 0, n] = dims[..] else {
                    return None;
                };
                if usize::try_from(n).ok()? != width {
                    return None;
                }
                if let Some(slice) = node(g, split, "Slice") {
                    return grouped_features(g, slice, [b, t], width).map(Path::Rows);
                }
                let context = swap_time_and_heads(g, split)?;
                let reader = self.context_reader(g, context)?;
                let [batch, h, time, d] = g.value(context).tensor_shape()?[..] else {
                    return None;
                };
                if [batch, time] != [b, t] || h.as_static()?.checked_mul(d.as_static()?)? != width {
                    return None;
                }
                let [qb, qh, qt, _] = g.value(reader.query).tensor_shape()?[..] else {
                    return None;
                };
                if [qb, qh, qt] != [b, h, t] {
                    return None;
                }
                Some(Path::Context(reader))
            }
            ("Gemm", _) => {
                let (x, [batch, time, _]) = gemm_input(g, id, width)?;
                if [batch, time] != [b, t] {
                    return None;
                }
                Some(Path::Rows(x))
            }
            ("Attention", _) => {
                packed_attention_query(g, op, [b, t], width).map(Path::PackedAttention)
            }
            ("Slice", _) => feature_slice(g, op, &[b, t], width).map(Path::Rows),
            (_, [Some(x), Some(y)]) if pointwise_join(op) => {
                let mut rows = [None; 2];
                for (slot, &src) in rows.iter_mut().zip([x, y]) {
                    if let Some(dims) = parameter_dims(g, src) {
                        if dims != [width] {
                            return None;
                        }
                    } else {
                        if g.value(src).tensor_shape()? != v.tensor_shape()? {
                            return None;
                        }
                        *slot = Some(src);
                    }
                }
                match rows {
                    [Some(x), Some(y)] => Some(Path::Join(x, y)),
                    [Some(x), None] | [None, Some(x)] => Some(Path::Rows(x)),
                    _ => None,
                }
            }
            (_, [Some(x), rest @ ..]) if preserves_hidden(g, op, rest, width) => {
                if g.value(*x).tensor_shape()? != v.tensor_shape()? {
                    return None;
                }
                Some(Path::Rows(*x))
            }
            _ => None,
        }
    }
}

fn pointwise_join(op: &Node) -> bool {
    match op.op_type.as_str() {
        "Add" | "Mul" => op.attributes.is_empty(),
        "SwiGLU" => op
            .attributes
            .iter()
            .all(|(k, v)| k == "alpha" && v.as_float().is_some_and(f32::is_finite)),
        "GeGLU" => op
            .attributes
            .iter()
            .all(|(k, v)| k == "approximate" && matches!(v.as_str(), Some("none" | "tanh"))),
        _ => false,
    }
}

/// Packed Attention determines the output's batch and row count from Q,
/// not from the memory sequence or visibility tensor.
fn packed_attention_query(g: &Graph, op: &Node, axes: [Dim; 2], width: usize) -> Option<ValueId> {
    let [Some(q), Some(k), Some(v), tail @ ..] = op.inputs() else {
        return None;
    };
    if tail.len() > 1 {
        return None;
    }
    let packed = |id| {
        let value = g.value(id);
        let [batch, seq, features] = value.tensor_shape()?[..] else {
            return None;
        };
        let features = features.as_static()?;
        (value.tensor_dtype() == Some(DataType::Float32) && features > 0)
            .then_some((batch, seq, features))
    };
    let (bq, tq, wq) = packed(*q)?;
    let (bk, tk, wk) = packed(*k)?;
    let (bv, tv, wv) = packed(*v)?;
    let heads = |name| {
        usize::try_from(op.attr(name)?.as_int()?)
            .ok()
            .filter(|&n| n > 0)
    };
    let (hq, hkv) = (heads("q_num_heads")?, heads("kv_num_heads")?);
    if [bq, tq] != axes
        || bk != bq
        || bv != bq
        || tk != tv
        || !hq.is_multiple_of(hkv)
        || !wq.is_multiple_of(hq)
        || !wk.is_multiple_of(hkv)
        || !wv.is_multiple_of(hkv)
        || wq / hq != wk / hkv
        || hq.checked_mul(wv / hkv)? != width
        || !op.attributes.iter().all(|(k, v)| match k.as_str() {
            "q_num_heads" | "kv_num_heads" => true,
            "scale" => v.as_float().is_some_and(|x| x.is_finite() && x > 0.),
            "is_causal" => matches!(v.as_int(), Some(0 | 1)),
            _ => false,
        })
    {
        return None;
    }
    Some(*q)
}

/// A literal unit-step slice of the feature axis keeps the batch and row axes.
fn feature_slice(g: &Graph, op: &Node, prefix: &[Dim], width: usize) -> Option<ValueId> {
    let [Some(x), Some(start), Some(end), Some(axis)] = op.inputs() else {
        return None;
    };
    if !op.attributes.is_empty() {
        return None;
    }
    let one = |id| {
        let WeightRef::Inline(v) = immutable(g, id)? else {
            return None;
        };
        if v.dtype != DataType::Int64 || v.dims != [1] {
            return None;
        }
        Some(i64::from_le_bytes(v.data.as_ref().try_into().ok()?))
    };
    let (start, end) = (
        usize::try_from(one(*start)?).ok()?,
        usize::try_from(one(*end)?).ok()?,
    );
    let value = g.value(*x);
    let (features, leading) = value.tensor_shape()?.split_last()?;
    let axis = one(*axis)?;
    ((axis == -1 || usize::try_from(axis).ok()? == prefix.len())
        && leading == prefix
        && value.tensor_dtype() == Some(DataType::Float32)
        && start < end
        && end <= features.as_static()?
        && end - start == width)
        .then_some(*x)
}

/// [B,T,G*F] -> [B,T,G,F] -> slice final field -> [B,T,G*D].
/// Both views must copy B and T literally. Slicing groups or tokens
/// instead could mix rows even when the final annotation looks correct.
pub(super) fn grouped_features(
    g: &Graph,
    slice: &Node,
    [b, t]: [Dim; 2],
    width: usize,
) -> Option<ValueId> {
    let grouped = slice.inputs().first().copied().flatten()?;
    let (packed, dims) = reshape(g, grouped, 4)?;
    let [0, 0, groups, fields] = dims[..] else {
        return None;
    };
    let (groups, fields) = (usize::try_from(groups).ok()?, usize::try_from(fields).ok()?);
    if groups == 0
        || !width.is_multiple_of(groups)
        || g.value(slice.outputs().first().copied().flatten()?)
            .tensor_shape()?
            .as_slice()
            != [b, t, Dim::Static(groups), Dim::Static(width / groups)]
        || g.value(packed).tensor_shape()?.as_slice()
            != [b, t, Dim::Static(groups.checked_mul(fields)?)]
        || g.value(grouped).tensor_shape()?.as_slice()
            != [b, t, Dim::Static(groups), Dim::Static(fields)]
    {
        return None;
    }
    feature_slice(g, slice, &[b, t, Dim::Static(groups)], width / groups)?;
    Some(packed)
}

/// Axis-zero Gather preserves both index axes and adds only the
/// immutable table's feature dimension. Do not read index or table data.
fn indices(g: &Graph, op: &Node, axes: [Dim; 2], width: usize, dtype: DataType) -> Option<ValueId> {
    let [Some(table), Some(indices)] = op.inputs() else {
        return None;
    };
    let table = immutable(g, *table)?;
    let ids = g.value(*indices);
    if !op
        .attributes
        .iter()
        .all(|(name, v)| name == "axis" && matches!(v.as_int(), Some(0 | -2)))
        || table.dtype() != dtype
        || !matches!(table.dims(), [rows, d] if *rows > 0 && *d == width)
        || !ids.is_graph_input()
        || ids.producer().is_some()
        || g.is_initializer(*indices)
        || !matches!(ids.tensor_dtype(), Some(DataType::Int32 | DataType::Int64))
        || ids.tensor_shape()?.as_slice() != axes
    {
        return None;
    }
    Some(*indices)
}

/// The result must retain every input axis. No feature parameter may
/// expand the batch or time axes. Execution still uses the original node.
fn preserves_hidden(g: &Graph, op: &Node, rest: &[Option<ValueId>], width: usize) -> bool {
    match (op.op_type.as_str(), rest) {
        ("Clip", [Some(lo), Some(hi)]) => {
            op.attributes.is_empty()
                && [lo, hi]
                    .into_iter()
                    .all(|id| parameter_dims(g, *id).is_some_and(<[usize]>::is_empty))
        }
        ("Relu" | "Sigmoid" | "Tanh", []) => op.attributes.is_empty(),
        ("Swish", []) => op
            .attributes
            .iter()
            .all(|(k, v)| k == "alpha" && v.as_float().is_some()),
        ("Gelu", []) => op
            .attributes
            .iter()
            .all(|(k, v)| k == "approximate" && matches!(v.as_str(), Some("none" | "tanh"))),
        ("RMSNormalization", [Some(_)]) | ("LayerNormalization", [Some(_)] | [Some(_), _]) => {
            op.attributes.iter().all(|(key, v)| match key.as_str() {
                "axis" => matches!(v.as_int(), Some(-1 | 2)),
                "epsilon" => v.as_float().is_some_and(|e| e.is_finite() && e >= 0.),
                "stash_type" => v.as_int() == Some(1),
                _ => false,
            }) && rest.iter().flatten().all(|&id| {
                parameter_dims(g, id).is_some_and(|dims| {
                    dims == [width] || (op.op_type == "RMSNormalization" && dims.is_empty())
                })
            })
        }

        _ => false,
    }
}

#[test]
fn packed_attention_inherits_only_query_rows() {
    let mut graph = Graph::new();
    let batch = Dim::Static(2);
    let text = Dim::Static(3);
    let audio = Dim::Static(5);
    let mut value = |name, b, t, width| {
        graph.create_named_value(name, DataType::Float32, vec![b, t, Dim::Static(width)])
    };
    let q = value("q", batch, text, 8);
    let k = value("k", batch, audio, 4);
    let v = value("v", batch, audio, 6);
    let wrong_batch = value("wrong_batch", Dim::Static(1), audio, 6);
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![],
    );
    node.attributes
        .insert("q_num_heads".into(), Attribute::Int(4));
    node.attributes
        .insert("kv_num_heads".into(), Attribute::Int(2));
    assert_eq!(
        packed_attention_query(&graph, &node, [batch, text], 12),
        Some(q)
    );
    assert!(packed_attention_query(&graph, &node, [batch, audio], 12).is_none());
    assert!(packed_attention_query(&graph, &node, [batch, text], 8).is_none());
    let mut invalid = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(wrong_batch)],
        vec![],
    );
    invalid.attributes = node.attributes;
    assert!(packed_attention_query(&graph, &invalid, [batch, text], 12).is_none());
}

#[test]
fn shared_input_keeps_its_own_prefix_proof_across_attention_joins() {
    let mut graph = Graph::new();
    let mut value = |name| {
        graph.create_named_value(name, DataType::Float32, vec![1.into(), 3.into(), 4.into()])
    };
    let feed = value("feed");
    let other = value("other");
    let local = value("local");
    let context = value("context");
    let joined = value("joined");
    let independent = value("independent");
    let mismatch = value("mismatch");
    graph.add_input(feed);
    graph.add_input(other);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(feed)], vec![local]));
    let mut reader = Node::new(NodeId(0), "Attention", vec![Some(local); 3], vec![context]);
    for name in ["q_num_heads", "kv_num_heads"] {
        reader.attributes.insert(name.into(), Attribute::Int(2));
    }
    graph.insert_node(reader);
    for (x, y, out) in [
        (context, local, joined),
        (feed, local, independent),
        (other, local, mismatch),
    ] {
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(y)],
            vec![out],
        ));
    }

    for order in [[joined, independent], [independent, joined]] {
        let mut origins = Origins::new(&[]);
        for id in order {
            let proof = origins.resolve(&graph, id).unwrap();
            assert_eq!(proof.feed, feed);
            assert_eq!(proof.prefix.is_some(), id == independent);
        }
        assert!(origins.resolve(&graph, mismatch).is_none());
        assert!(origins.resolve(&graph, local).unwrap().prefix.is_some());
    }
}

#[test]
fn causal_prefix_requires_matching_rows_and_observed_append() {
    let past = KvSource::Native(ValueId(0));
    let next = KvSource::Native(ValueId(1));
    let [query, k, v, output, feed, other] = [2, 3, 4, 5, 6, 7].map(ValueId);
    let import = KvOp::Import {
        state: past,
        capacity: 8,
    };
    let append = KvOp::Update {
        past,
        next,
        step: [k, v],
        write: KvWrite::Append,
    };
    let read = |state, alignment, mask, visibility| KvOp::Attention {
        state,
        query,
        mask,
        alignment,
        options: KvAttentionOptions {
            visibility,
            ..Default::default()
        },
        scores: None,
        output,
    };
    let causal = KvVisibility {
        causal: true,
        ..Default::default()
    };
    let prove = |ops: &[KvOp<KvSource>], key_feed, value_prefix: Prefix| {
        let mut origins = Origins::new(ops);
        for (id, root, prefix) in [
            (query, feed, Some(Arc::new(vec!["q_pos".into()]))),
            (k, key_feed, Some(Arc::new(vec!["k_pos".into()]))),
            (v, feed, value_prefix),
        ] {
            origins.projected.insert(id, Origin { feed: root, prefix });
        }
        let origin = origins.context_origin(origins.queries[&output]).unwrap();
        assert_eq!(origin.feed, feed);
        origin.prefix
    };
    let known = || Some(Arc::new(vec!["q_pos".into(), "v_pos".into()]));
    let end = KvAlignment::End;
    for alignment in [end, KvAlignment::AfterPast, KvAlignment::Start] {
        let window = KvVisibility {
            right: Some(0),
            ..Default::default()
        };
        for visibility in [causal, window] {
            let ops = [import, append, read(next, alignment, None, visibility)];
            assert_eq!(
                prove(&ops, feed, known()).unwrap().as_slice(),
                ["q_pos", "k_pos", "v_pos"]
            );
            assert!(prove(&ops, other, known()).is_none());
            assert!(prove(&ops, feed, None).is_none());
        }
    }
    for reader in [
        read(past, end, None, causal),
        read(next, KvAlignment::External(other), None, causal),
        read(next, end, Some(other), causal),
        read(
            next,
            end,
            None,
            KvVisibility {
                right: Some(1),
                ..Default::default()
            },
        ),
    ] {
        assert!(prove(&[import, append, reader], feed, known()).is_none());
    }
    let last = KvSource::Native(other);
    let again = KvOp::Update {
        past: next,
        next: last,
        step: [k, v],
        write: KvWrite::Append,
    };
    assert!(
        prove(
            &[import, append, again, read(last, end, None, causal)],
            feed,
            known()
        )
        .is_none()
    );
}
