//! Tensor-only execution. Resolve source names once and preserve all
//! original binding guards even when the EP rewrites the tensor graph.
use super::*;

pub(super) enum Wider {
    Source(
        Box<Graph>,
        NativeKvInput,
        Arc<WeightStore>,
        ExecutionProviderOrder,
    ),
    Prepared(Box<Projection>),
}

impl Wider {
    pub(super) fn new(
        graph: Graph,
        input: NativeKvInput,
        weights: Arc<WeightStore>,
        providers: ExecutionProviderOrder,
    ) -> Self {
        Self::Source(Box::new(graph), input, weights, providers)
    }
    pub(super) fn ready(&self) -> bool {
        matches!(self, Self::Prepared(_))
    }
    pub(super) fn prepare(&mut self) -> Result<&mut Projection> {
        if let Self::Source(graph, input, weights, providers) = self {
            let admitted =
                state::NativeKvGraph::new((**graph).clone(), &[*input]).map_err(rejected)?;
            let plan = Projection::new(admitted, &[*input], weights.clone(), providers.clone())?;
            *self = Self::Prepared(Box::new(plan));
        }
        let Self::Prepared(p) = self else {
            unreachable!("prepared above")
        };
        Ok(p)
    }
}

pub(super) struct Projection {
    session: InferenceSession,
    pub(super) plan: KvPlan,
    feeds: HashMap<ValueId, [String; 2]>,
}

impl Projection {
    pub(super) fn new(
        admitted: state::NativeKvGraph,
        inputs: &[NativeKvInput],
        weights: Arc<WeightStore>,
        providers: ExecutionProviderOrder,
    ) -> Result<Self> {
        let projected = admitted.lower().map_err(rejected)?;
        let feeds = inputs
            .iter()
            .map(|binding| {
                let id = binding.input;
                (
                    id,
                    projected.ports[&id].map(|p| {
                        projected
                            .graph
                            .value(p)
                            .name
                            .clone()
                            .expect("named tensor projection")
                    }),
                )
            })
            .collect();
        let expected_names = projected
            .graph
            .outputs()
            .iter()
            .map(|&id| projected.graph.value(id).name.clone().unwrap())
            .collect::<Vec<_>>();
        let session = InferenceSession::builder()
            .execution_providers(providers)
            .model_graph(projected.graph, weights)
            .build()?;
        if !session
            .outputs()
            .iter()
            .map(|o| &o.name)
            .eq(&expected_names)
        {
            return Err(rejected(
                "tensor preparation changed output order, preserve the KV projection signature"
                    .into(),
            ));
        }

        Ok(Self {
            session,
            plan: projected.plan,
            feeds,
        })
    }

    pub(super) fn invoke(
        &mut self,
        outputs: &[InvocationPort],
        tensors: &[(&str, &Tensor)],
        states: &HashMap<ValueId, &StateValue>,
        expected: &HashMap<ValueId, KvHistory>,
        selected: Option<&HashSet<ValueId>>,
    ) -> Result<InvocationOutputs> {
        let mut exported = HashMap::new();
        for (&id, state) in states {
            if state.dense().is_none() {
                exported.insert(id, state.export()?);
            }
        }
        let mut args = tensors.to_vec();
        for (&id, state) in states {
            let pair = state.dense().unwrap_or_else(|| &exported[&id]);
            for (name, t) in self.feeds[&id].iter().zip(pair) {
                args.push((name, t));
            }
        }
        let mut values = self.session.run(&args)?.into_iter();
        let mut next = || {
            values.next().ok_or_else(|| {
                rejected("incomplete tensor projection, check provider output arity".into())
            })
        };
        let mut result = InvocationOutputs::default();
        for port in outputs {
            if let Some(version) = port.lineage {
                let root = version.root;
                let source = states[&root];
                let pair = [next()?, next()?];
                if selected.is_some_and(|ids| !ids.contains(&port.id)) {
                    // Validate even a discarded branch, without charging the
                    // state store for a version nobody can observe.
                    let history = if port.id == root {
                        source.history()
                    } else {
                        expected[&port.id]
                    };
                    value::check_pair(history, &pair)?;
                    continue;
                }
                let version = if port.id == root {
                    // An unchanged input is already an immutable snapshot.
                    // Do not charge the store for a second copy of its pages.
                    source.clone()
                } else {
                    source.owner().create(expected[&port.id], pair)?
                };
                result.states.insert(port.name.clone(), version);
            } else {
                result.tensors.insert(port.name.clone(), next()?);
            }
        }
        if values.next().is_some() {
            return Err(rejected(
                "unexpected tensor result, check provider output arity".into(),
            ));
        }
        Ok(result)
    }
}
