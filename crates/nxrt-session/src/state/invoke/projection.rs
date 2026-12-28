//! Tensor-only execution. Resolve source names once and preserve all
//! original binding guards even when the EP rewrites the tensor graph.
use super::*;

pub(super) enum Wider {
    Source(Box<InvocationGraph>, Arc<WeightStore>, SessionResources),
    Prepared(Box<Projection>),
}

impl Wider {
    pub(super) fn new(
        graph: InvocationGraph,
        weights: Arc<WeightStore>,
        resources: SessionResources,
    ) -> Self {
        Self::Source(Box::new(graph), weights, resources)
    }
    pub(super) fn graph(&self) -> Option<&Graph> {
        match self {
            Self::Source(..) => None,
            Self::Prepared(p) => Some(p.graph()),
        }
    }
    pub(super) fn prepare(&mut self) -> Result<&mut Projection> {
        if let Self::Source(graph, weights, resources) = self {
            // Retain the original on preparation failure so a later call can retry.
            let plan = Projection::new((**graph).clone(), weights.clone(), resources)?;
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
    pub(super) kv_plan: Option<Arc<KvPlan>>,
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
    pub(super) fn graph(&self) -> &Graph {
        self.session.graph()
    }

    pub(super) fn new(
        admitted: InvocationGraph,
        weights: Arc<WeightStore>,
        resources: &SessionResources,
    ) -> Result<Self> {
        let projected = admitted.lower().map_err(rejected)?;
        let graph = projected.graph;
        let mut feeds = HashMap::new();
        for (&id, fields) in projected
            .kv_ports
            .iter()
            .map(|(id, pair)| (id, pair.as_slice()))
            .chain(
                projected
                    .bundle_ports
                    .iter()
                    .map(|(id, fields)| (id, fields.as_slice())),
            )
        {
            if projected
                .plan
                .schema()
                .version(id)
                .is_some_and(|v| v.root == id)
            {
                feeds.insert(id, projection_names(&graph, fields));
            }
        }
        let kv_plan = projected.plan.kv_guards();
        let session = crate::state::prepare_tensor(resources.builder(), graph, weights)?;
        Ok(Self {
            session,
            kv_plan,
            feeds,
        })
    }

    pub(super) fn invoke(
        &mut self,
        outputs: &[InvocationPort],
        tensors: StateInputs<'_>,
        states: &HashMap<ValueId, &StateValue>,
        expected: &HashMap<ValueId, KvHistory>,
        selected: Option<&HashSet<ValueId>>,
        staging: Option<&crate::HostTensorAllocator>,
    ) -> Result<InvocationOutputs> {
        // Check every retained successor before exporting any parent. A
        // discarded output incurs no storage obligation, even on a full pool.
        if !expected.is_empty() {
            for port in outputs {
                if let Some(version) = port.lineage
                    && port.id != version.root
                    && selected.is_none_or(|ids| ids.contains(&port.id))
                    && let Some(&next) = expected.get(&port.id)
                {
                    states[&version.root].check_projected_growth(next)?;
                }
            }
        }
        let mut exported = HashMap::new();
        // Two inputs can pin one immutable parent and still produce
        // independent successors. Only share read-only feeds for this call.
        for state in states.values() {
            if state.dense().is_none()
                && let std::collections::hash_map::Entry::Vacant(entry) =
                    exported.entry(state.snapshot_key())
            {
                let allocator = staging.ok_or_else(|| rejected(
                    "stored KV projection requires Host staging, supply InvocationSession::set_state_allocator or a Host-accessible provider".into()
                ))?;
                entry.insert(state.export_in(allocator)?);
            }
        }
        let mut args = tensors
            .arguments(tensors.iter().len() + self.feeds.values().map(Vec::len).sum::<usize>());
        for (name, value) in tensors.iter() {
            args.push(name, value)?;
        }
        for (&id, state) in states {
            let fields = state
                .dense()
                .unwrap_or_else(|| &exported[&state.snapshot_key()]);
            for (name, t) in self.feeds[&id].iter().zip(fields) {
                args.push(name, Input::Tensor(t))?;
            }
        }
        let mut values = self
            .session
            .exec
            .run_input_values(args.region())?
            .into_iter();
        let mut next = || {
            values.next().ok_or_else(|| {
                rejected("incomplete tensor projection, check provider output arity".into())
            })
        };
        let mut result = InvocationOutputs::default();
        for port in outputs {
            if let Some(version) = port.lineage {
                let mut field = || {
                    next()?.into_tensor().ok_or_else(|| {
                        rejected(format!(
                            "projected field of state {:?} must be a tensor, check the provider output signature",
                            port.name
                        ))
                    })
                };
                let root = version.root;
                let source = states[&root];
                let discarded = selected.is_some_and(|ids| !ids.contains(&port.id));
                if let Some(binding) = source.bundle() {
                    let fields = (0..binding.spec.fields.len())
                        .map(|_| field())
                        .collect::<Result<Vec<_>>>()?;
                    let prior = port.prior(source, |name| {
                        tensors.iter().find_map(|(n, t)| (n == name).then_some(t))
                    })?;
                    if discarded || port.id == root {
                        binding.check(fields.iter().map(Input::Tensor), Some(prior))?;
                        if !discarded {
                            result.states.insert(port.name.clone(), source.clone());
                        }
                    } else {
                        result
                            .states
                            .insert(port.name.clone(), binding.retain(fields, Some(prior))?);
                    }
                    continue;
                }
                let pair = [field()?, field()?];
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
                    source.projected_result(
                        exported.get(&source.snapshot_key()),
                        expected[&port.id],
                        pair,
                    )?
                };
                result.states.insert(port.name.clone(), version);
            } else {
                let value = next()?;
                port.check_output(&value)?;
                result.outputs.insert(port.name.clone(), value);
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
