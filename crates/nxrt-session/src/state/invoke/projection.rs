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
    pub(super) kv_plan: Option<KvPlan>,
    feeds: HashMap<ValueId, Vec<String>>,
}

fn projection_names(graph: &Graph, ids: &[ValueId]) -> Vec<String> {
    ids.iter()
        .map(|&p| {
            graph
                .value(p)
                .name
                .clone()
                .expect("named tensor projection")
        })
        .collect()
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
                    projection_names(&projected.graph, &projected.ports[&id]),
                )
            })
            .collect();
        Self::prepare(
            projected.graph,
            weights,
            providers,
            feeds,
            Some(projected.plan),
        )
    }

    pub(super) fn bundles(
        admitted: state::NativeBundleGraph,
        weights: Arc<WeightStore>,
        providers: ExecutionProviderOrder,
    ) -> Result<Self> {
        let projected = admitted.lower().map_err(rejected)?;
        let feeds = projected
            .ports
            .iter()
            .filter(|(id, _)| projected.plan.version(**id).is_some_and(|v| v.root == **id))
            .map(|(&id, ids)| (id, projection_names(&projected.graph, ids)))
            .collect();
        Self::prepare(projected.graph, weights, providers, feeds, None)
    }

    fn prepare(
        graph: Graph,
        weights: Arc<WeightStore>,
        providers: ExecutionProviderOrder,
        feeds: HashMap<ValueId, Vec<String>>,
        kv_plan: Option<KvPlan>,
    ) -> Result<Self> {
        let expected_names = graph
            .outputs()
            .iter()
            .map(|&id| graph.value(id).name.clone().unwrap())
            .collect::<Vec<_>>();
        let session = InferenceSession::builder()
            .execution_providers(providers)
            .model_graph(graph, weights)
            .build()?;
        if !session
            .outputs()
            .iter()
            .map(|o| &o.name)
            .eq(&expected_names)
        {
            return Err(rejected(
                "tensor preparation changed output order, preserve the state projection signature"
                    .into(),
            ));
        }

        Ok(Self {
            session,
            kv_plan,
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
            let fields = state.dense().unwrap_or_else(|| &exported[&id]);
            for (name, t) in self.feeds[&id].iter().zip(fields) {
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
                let discarded = selected.is_some_and(|ids| !ids.contains(&port.id));
                if let Some(binding) = source.bundle() {
                    let fields = (0..binding.spec.fields.len())
                        .map(|_| next())
                        .collect::<Result<Vec<_>>>()?;
                    if discarded || port.id == root {
                        binding.check(&fields)?;
                        if !discarded {
                            result.states.insert(port.name.clone(), source.clone());
                        }
                    } else {
                        result
                            .states
                            .insert(port.name.clone(), binding.retain(fields)?);
                    }
                    continue;
                }
                let pair = [next()?, next()?];
                if discarded {
                    // Validate even a discarded branch, without charging the
                    // state store for a version nobody can observe.
                    let history = if port.id == root {
                        source.history()?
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
                    source.kv_owner()?.create(expected[&port.id], pair)?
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
