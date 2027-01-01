//! Compose fixed-state proposals with verification. Each component keeps its
//! own symbol scope and the two proposal steps share one initializer table.
use super::*;
use device_sampler::transition::{TOKEN, append, selection_graph};
use nxrt_ir::{Attribute, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape};

fn port(g: &Graph, ids: &[ValueId], name: &str) -> anyhow::Result<ValueId> {
    ids.iter()
        .copied()
        .find(|&v| g.value(v).name.as_deref() == Some(name))
        .with_context(|| format!("component lacks port {name}"))
}

fn input(g: &Graph, name: &str) -> anyhow::Result<ValueId> {
    port(g, g.inputs(), name)
}

fn concat(g: &mut Graph, at: ValueId, values: &[ValueId], axis: i64) {
    let mut n = Node::new(
        NodeId(0),
        "Concat",
        values.iter().copied().map(Some).collect(),
        vec![at],
    );
    n.attributes.insert("axis".into(), Attribute::Int(axis));
    g.insert_node(n);
}

fn last(g: &mut Graph, x: ValueId, index: ValueId, name: &str) -> anyhow::Result<ValueId> {
    let v = g.value(x);
    let mut shape = v.shape().to_vec();
    anyhow::ensure!(shape.len() >= 2, "feedback needs a sequence axis");
    shape[1] = Dim::Static(1);
    let y = g.create_named_value(name, v.dtype(), shape);
    let mut n = Node::new(NodeId(0), "Gather", vec![Some(x), Some(index)], vec![y]);
    n.attributes.insert("axis".into(), Attribute::Int(1));
    g.insert_node(n);
    Ok(y)
}

fn copy_step(
    g: &mut Graph,
    src: &Graph,
    mut map: HashMap<ValueId, ValueId>,
    prefix: &str,
) -> anyhow::Result<HashMap<ValueId, ValueId>> {
    let mut symbols = HashMap::new();
    for (id, v) in src.values().iter() {
        if map.contains_key(&id) {
            continue;
        }
        let name = if src.inputs().contains(&id) || src.outputs().contains(&id) {
            format!(
                "{prefix}{}",
                v.name.as_deref().context("unnamed component port")?
            )
        } else {
            format!("{prefix}v_{}", id.0)
        };
        let shape = v
            .shape()
            .iter()
            .map(|d| match d {
                Dim::Static(_) => *d,
                Dim::Symbolic(s) => {
                    Dim::Symbolic(*symbols.entry(*s).or_insert_with(|| g.create_symbol(None)))
                }
            })
            .collect();
        let next = g.create_named_value(
            name,
            v.tensor_dtype().context("component expects tensor edges")?,
            shape,
        );
        if let Some(w) = src.initializer(id) {
            g.set_initializer(next, w.clone());
        }
        if src.inputs().contains(&id) {
            g.add_input(next);
        }
        map.insert(id, next);
    }
    for id in src.topological_order()? {
        let mut n = src.node(id).clone();
        n.set_inputs(n.inputs().iter().map(|v| v.map(|x| map[&x])).collect());
        n.set_outputs(n.outputs().iter().map(|v| v.map(|x| map[&x])).collect());
        n.name.clear();
        g.insert_node(n);
    }
    Ok(map)
}

pub(super) struct Ports<'a> {
    token: &'a str,
    scores: &'a str,
    states: &'a HashMap<String, String>,
}

impl<'a> Ports<'a> {
    pub(super) fn from_session(s: &'a NativeDecodeSession) -> anyhow::Result<Self> {
        Ok(Self {
            token: s
                .step_input_name(NativeStepInputSource::TokenIds)
                .context("component needs a token input")?,
            scores: &s.logits,
            states: &s.present_to_past,
        })
    }
}

pub(super) fn compose(
    mut g: Graph,
    mut src: Graph,
    target: &Ports<'_>,
    peer: &Ports<'_>,
    plan: Plan,
    hidden: &str,
    activation: &str,
) -> anyhow::Result<Graph> {
    anyhow::ensure!(
        src.subgraphs().is_empty()
            && src.sparse_initializers().is_empty()
            && !g.values().values().any(|v| v
                .name
                .as_deref()
                .is_some_and(|n| n.starts_with("__nxrt_peer_"))),
        "connected profile requires flat, disjoint ports"
    );
    for (domain, version) in src.opset_imports() {
        anyhow::ensure!(
            g.opset_import(domain).is_none_or(|v| v == *version),
            "incompatible component opsets"
        );
        g.set_opset_import(domain, *version);
    }
    append(&mut g, target.scores, &plan.build(true)?)?;
    append(
        &mut src,
        peer.scores,
        &selection_graph(plan.vocab, None, Some(&[]))?,
    )?;
    let mut outputs = src.outputs().to_vec();
    outputs.pop();
    let feedback = outputs.pop().context("missing proposal feedback")?;
    src.set_outputs(outputs.clone());
    let first = copy_step(&mut g, &src, HashMap::new(), FIRST)?;
    let mut out = g.outputs().to_vec();
    out.extend(outputs.iter().map(|id| first[id]));
    let minus = g.create_named_value("__nxrt_peer_minus", DataType::Int64, static_shape([1]));
    g.set_initializer(
        minus,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], (-1i64).to_le_bytes().to_vec()).into(),
        ),
    );
    let seed = input(&src, peer.token)?;
    let anchor = last(&mut g, first[&seed], minus, "__nxrt_peer_anchor")?;
    let mut tokens = vec![anchor, first[&feedback]];
    if plan.rows == 3 {
        let mut map = src
            .initializers()
            .keys()
            .map(|&id| (id, first[&id]))
            .collect::<HashMap<_, _>>();
        for (output, past) in peer.states {
            let before = input(&src, past)?;
            let after = port(&src, &outputs, output)?;
            anyhow::ensure!(
                nxrt_ir::as_static_shape(src.value(before).shape()).is_some()
                    && src.value(before).shape() == src.value(after).shape(),
                "proposal feedback needs fixed state"
            );
            map.insert(before, first[&after]);
        }
        map.insert(seed, first[&feedback]);
        let h = last(
            &mut g,
            first[&port(&src, &outputs, activation)?],
            minus,
            "__nxrt_peer_hidden",
        )?;
        map.insert(input(&src, hidden)?, h);
        let second = copy_step(&mut g, &src, map, SECOND)?;
        tokens.push(second[&feedback]);
        out.push(second[&port(&src, &outputs, TOKEN)?]);
    }
    let ids = input(&g, target.token)?;
    let proposals = input(&g, DRAFT)?;
    g.retain_inputs(|id| id != ids && id != proposals);
    concat(&mut g, ids, &tokens, 1);
    let sentinel = g.create_named_value("__nxrt_peer_end", DataType::Int64, static_shape([1, 1]));
    g.set_initializer(
        sentinel,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1, 1], (-1i64).to_le_bytes().to_vec())
                .into(),
        ),
    );
    tokens.push(sentinel);
    concat(&mut g, proposals, &tokens[1..], 0);
    g.set_outputs(out);
    Ok(g)
}

#[cfg(test)]
pub(crate) fn check(
    prepare: &impl Fn(Graph) -> anyhow::Result<InferenceSession>,
) -> anyhow::Result<()> {
    use nxrt_mobius::builder::{GraphBuilder, Input, Limits};
    let component = |rows: usize, feedback: bool| -> anyhow::Result<Graph> {
        let mut b = GraphBuilder::new(Limits {
            max_nodes: 20,
            max_inline_bytes: 256,
        });
        let token = b.input("ids", DataType::Int64, static_shape([1, rows]))?;
        let bins = b.input("bins", DataType::Float32, static_shape([1, 1, 8]))?;
        let offset = b.input("offset", DataType::Float32, static_shape([1, rows, 1]))?;
        let mut op = b.ops();
        let f = op.cast(&token, DataType::Float32)?;
        let x = op.reshape_to(&f, &[1, rows as i64, 1])?;
        let next = op.add(&x, &offset)?;
        let delta = op.sub(&bins, &next)?;
        let mag = op.unary("Abs", &delta)?;
        let scores = op.unary("Neg", &mag)?;
        let state = op.onnx("Mul", &[(&offset).into(), Input::F32(1.)], &[])?;
        b.output("scores", &scores)?;
        if feedback {
            b.output("hidden", &state)?;
        }
        Ok(b.finish()?)
    };
    let states = HashMap::new();
    let ports = Ports {
        token: "ids",
        scores: "scores",
        states: &states,
    };
    for rows in [2, 3] {
        let graph = compose(
            component(rows, false)?,
            component(1, true)?,
            &ports,
            &ports,
            Plan {
                presence_slots: 0,
                rows,
                vocab: 8,
                policy: None,
            },
            "offset",
            "hidden",
        )?;
        let mut session = prepare(graph)?;
        let bins = Tensor::from_f32(&[1, 1, 8], &[0., 1., 2., 3., 4., 5., 6., 7.])?;
        let seed = Tensor::from_i64(&[1, 1], &[1])?;
        let offset = Tensor::from_f32(&[1, 1, 1], &[1.])?;
        for rejected in 0..rows {
            let mut deltas = vec![1.; rows];
            if rejected < rows - 1 {
                deltas[rejected] = 2.;
            }
            let shifts = Tensor::from_f32(&[1, rows, 1], &deltas)?;
            let mut feeds = vec![
                ("bins", &bins),
                ("offset", &shifts),
                ("__nxrt_peer_a_bins", &bins),
                ("__nxrt_peer_a_ids", &seed),
                ("__nxrt_peer_a_offset", &offset),
            ];
            if rows == 3 {
                feeds.push(("__nxrt_peer_b_bins", &bins));
            }
            let result = session.run(&feeds)?;
            assert_eq!(
                result[0].to_vec_i64(),
                [
                    rejected as i64,
                    (2 + rejected + usize::from(rejected < rows - 1)) as i64
                ]
            );
            assert_eq!(result[1].to_vec_i64(), [2]);
            if rows == 3 {
                assert_eq!(result[3].to_vec_i64(), [3]);
            }
        }
    }
    Ok(())
}
