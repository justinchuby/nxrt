//! Two source conventions, one logical invocation signature.
use super::*;

/// Explicitly group graph-local ports in [key, value] order. The caller
/// supplies logical names, sharing authority and capacity. Omitting the
/// successor requires a proven read-only history.
#[derive(Clone)]
pub struct TensorKvBinding<'a> {
    pub input: &'a str,
    pub past: state::Pair,
    pub present: Option<(&'a str, state::Pair)>,
    pub owner: KvOwner,
}

#[derive(Clone)]
pub(super) enum InvocationGraph {
    Native(state::NativeStateGraph),
    Paired(state::RecognizedKvGraph),
}
impl InvocationGraph {
    fn source(&self) -> (&Graph, &state::NativeStatePlan) {
        match self {
            Self::Native(g) => (g.graph(), g.plan()),
            Self::Paired(g) => (g.graph(), g.plan()),
        }
    }
    pub(super) fn partition_kv_rows(&self) -> Option<state::KvRowPartition<'_>> {
        match self {
            Self::Native(g) => g.partition_kv_rows(),
            Self::Paired(g) => g.partition_kv_rows(),
        }
    }
    pub(super) fn lower(self) -> std::result::Result<state::StateTensorGraph, String> {
        match self {
            Self::Native(g) => g.lower(),
            Self::Paired(g) => Ok(g.into_tensor()),
        }
    }
}

// Keys take the caller's logical name. Their companion V ports are
// suppressed only after recognition proves both lanes of every pair.
type PortNames<'a> = HashMap<ValueId, Option<&'a str>>;

fn ports(
    graph: &Graph,
    ids: &[ValueId],
    output: bool,
    schema: &state::NativeSchema,
    aliases: &PortNames<'_>,
    resolve: impl Fn(ValueId) -> Option<(NativeStateVersion, StateRequirements)>,
) -> Result<Vec<InvocationPort>> {
    let mut names = HashSet::new();
    ids.iter()
        .filter(|&&id| !matches!(aliases.get(&id), Some(None)))
        .map(|&id| {
            let value = graph.value(id);
            let name = aliases
                .get(&id)
                .and_then(|name| *name)
                .map(str::to_owned)
                .or_else(|| value.name.clone())
                .filter(|n| !n.is_empty())
                .ok_or_else(|| {
                    rejected(format!(
                        "give public graph port {id:?} a name before invocation"
                    ))
                })?;
            if !names.insert(name.clone()) {
                return Err(rejected(format!(
                    "duplicate invocation port {name:?}, supply unique logical names"
                )));
            }
            let state = resolve(id);
            let lineage = state.as_ref().map(|(v, _)| *v);
            let kind = if let Some((_, requirements)) = state {
                let logical = aliases.contains_key(&id).then(state::kv_cache_type);
                let ty = logical
                    .as_ref()
                    .or(value.declared_type.as_ref())
                    .and_then(|t| t.opaque_type())
                    .expect("validated opaque value");
                InvocationType::State {
                    domain: ty.domain.clone(),
                    name: ty.name.clone(),
                    requirements,
                }
            } else if output && let Some(ty) = CollectionType::declared(value) {
                InvocationType::Collection(ty)
            } else {
                let dtype = value.tensor_dtype().ok_or_else(|| {
                    rejected(format!(
                        "port {name:?} needs a tensor or supported opaque state type. Only outputs may also declare tensor sequences or sequences of Float32 maps keyed by String or Int64"
                    ))
                })?;
                InvocationType::Tensor {
                    dtype,
                    shape: value.tensor_shape().cloned(),
                }
            };
            Ok(InvocationPort {
                id,
                name,
                kind,
                lineage,
                append: schema.bundle_append(id).map(|a| {
                    (
                        a.axis,
                        graph.value(a.step).name.clone().expect("named public step"),
                    )
                }),
            })
        })
        .collect()
}

impl InvocationSession {
    /// Supply one owner per opaque input by its original graph name. This
    /// authorizes sharing but never establishes an output-to-input mapping.
    /// Pass an EP order alone or [`SessionResources`] to opt tensor stages
    /// into the same weight group as sibling sessions.
    pub fn new(
        graph: Graph,
        weights: Arc<WeightStore>,
        resources: impl Into<SessionResources>,
        bindings: &[(&str, impl Clone + Into<StateOwner>)],
    ) -> Result<Self> {
        let mut owners = HashMap::new();
        let mut inputs = Vec::new();
        let by_name = graph
            .inputs()
            .iter()
            .enumerate()
            .filter_map(|(index, &id)| Some((graph.try_value(id)?.name.clone()?, index)))
            .collect::<HashMap<_, _>>();
        if by_name.len() != graph.inputs().len() {
            return Err(rejected("give each invocation input a unique name".into()));
        }
        for (name, owner) in bindings {
            let index = by_name.get(*name).ok_or_else(|| {
                rejected(format!(
                    "unknown state input {name:?}, supply a declared opaque port"
                ))
            })?;
            let input = graph.inputs()[*index];
            let owner = owner.clone().into();
            if let StateOwner::Kv(kv) = &owner {
                inputs.push(NativeKvInput {
                    input,
                    capacity: kv.capacity(),
                });
            }
            if owners.insert(input, owner).is_some() {
                return Err(rejected(format!(
                    "duplicate owner for input {name:?}, bind it once"
                )));
            }
        }
        let admitted = state::NativeStateGraph::new(graph, &inputs).map_err(rejected)?;
        Self::prepare(
            InvocationGraph::Native(admitted),
            weights,
            resources.into(),
            owners,
            &HashMap::new(),
        )
    }

    /// Invoke a proven tensor graph with the same state values and slots as
    /// a native graph. An unproven binding fails without preparing an EP.
    /// A declined row program executes the original tensor operators.
    pub fn from_tensor_kv(
        graph: Graph,
        weights: Arc<WeightStore>,
        resources: impl Into<SessionResources>,
        bindings: &[TensorKvBinding<'_>],
    ) -> Result<Self> {
        let mut owners = HashMap::new();
        let mut aliases = HashMap::new();
        let mut pairs = Vec::with_capacity(bindings.len());
        for b in bindings {
            aliases.insert(b.past[0], Some(b.input));
            aliases.insert(b.past[1], None);
            if let Some((name, pair)) = b.present {
                aliases.insert(pair[0], Some(name));
                aliases.insert(pair[1], None);
            }
            owners.insert(b.past[0], StateOwner::Kv(b.owner.clone()));
            pairs.push(state::KvBinding {
                past: b.past,
                present: b.present.map(|(_, pair)| pair),
                capacity: b.owner.capacity(),
            });
        }
        let admitted = state::RecognizedKvGraph::new(graph, &pairs).map_err(rejected)?;
        Self::prepare(
            InvocationGraph::Paired(admitted),
            weights,
            resources.into(),
            owners,
            &aliases,
        )
    }

    fn prepare(
        admitted: InvocationGraph,
        weights: Arc<WeightStore>,
        resources: SessionResources,
        mut owners: HashMap<ValueId, StateOwner>,
        aliases: &PortNames<'_>,
    ) -> Result<Self> {
        let (in_ports, out_ports) = Self::signature(&admitted, aliases, &owners)?;
        let by_name = in_ports
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.clone(), i))
            .collect();
        // Row stages exchange tensors only. Keep collection producers in
        // the complete projected graph, including their state dependencies.
        let tensor_stages = !out_ports
            .iter()
            .any(|p| matches!(p.kind, InvocationType::Collection(_)));
        let row_stores = tensor_stages
            && admitted.source().1.kv().is_some()
            && owners.values().all(|owner| match owner {
                StateOwner::Kv(kv) => kv.supports_rows(),
                StateOwner::Bundle(_) => true,
            });
        // Read-only banks participate in the same row graph without
        // having to offer a write operation.
        let replacements = match &admitted {
            InvocationGraph::Paired(graph) if row_stores => graph.replacements().filter(|split| {
                split.writes.iter().all(|write| {
                    matches!(owners.get(&write.past), Some(StateOwner::Kv(kv)) if kv.supports_replacements())
                })
            }),
            _ => None,
        };
        let select = |graph: &InvocationGraph| {
            Rows::select(graph, &out_ports, &resources, &weights, &owners)
        };
        // A split is all or nothing. If a reader cannot be claimed, retain
        // the original graph with all scatter and attention edges together.
        let bound_by_source = replacements
            .as_ref()
            .is_some_and(|split| split.readers_bound_by_source);
        let (writes, direct) = match replacements {
            Some(state::KvReplacements {
                writes,
                readers: None,
                ..
            }) => (Some(writes), None),
            Some(state::KvReplacements {
                writes,
                readers: Some(readers),
                ..
            }) => {
                let rows = select(&InvocationGraph::Paired(readers))?;
                (rows.is_some().then_some(writes), rows)
            }
            None if row_stores => (None, select(&admitted)?),
            None => (None, None),
        };
        let order = &resources.providers;
        let (fixed, state_allocator) = if let Some(options) = &resources.fixed_bundles
            && let InvocationGraph::Native(graph) = &admitted
            && !owners.is_empty()
            && graph.plan().kv().is_none()
        {
            let plan =
                fixed::Fixed::prepare(graph, &resources, options, &in_ports, &out_ports, &owners)?;
            (Some(Box::new(plan)), Some(options.host.clone()))
        } else {
            let state_allocator = std::iter::once(&order.primary)
                .chain(&order.additional)
                .find(|p| p.device_id().is_host_accessible())
                .map(|p| crate::HostTensorAllocator::new(p.clone()))
                .transpose()?;
            (None, state_allocator)
        };
        let mut bindings = HashMap::with_capacity(owners.len());
        for port in &in_ports {
            if let Some(owner) = owners.remove(&port.id) {
                let input = SharedStateInput::bind(port, owner, admitted.source().1.schema())?;
                bindings.insert(port.id, input);
            }
        }
        let execution = if let Some(plan) = fixed {
            Execution::Fixed(plan)
        } else if state_allocator.is_some()
            && matches!(&admitted, InvocationGraph::Native(graph) if graph.only_bundle_appends())
        {
            Execution::Appends
        } else if let Some(writes) = writes {
            let plan = admitted
                .source()
                .1
                .kv_guards()
                .expect("proven fixed writes");
            let readers = direct.map(|rows| {
                Box::new(replacement::Readers {
                    bound_by_source,
                    rows,
                    wider: Wider::new(admitted, weights, resources),
                })
            });
            Execution::Replacements {
                plan,
                writes,
                readers,
            }
        } else if let Some(rows) = direct {
            let wider = rows
                .dynamic_rows()
                .then(|| Wider::new(admitted, weights, resources));
            Execution::Rows {
                rows: Box::new(rows),
                wider,
            }
        } else {
            let projection = Projection::new(admitted, weights, &resources)?;
            Execution::Tensor(Box::new(projection))
        };
        Ok(Self {
            inputs: in_ports,
            by_name,
            outputs: out_ports,
            bindings,
            state_allocator,
            execution,
        })
    }

    fn signature(
        admitted: &InvocationGraph,
        aliases: &PortNames<'_>,
        owners: &HashMap<ValueId, StateOwner>,
    ) -> Result<(Vec<InvocationPort>, Vec<InvocationPort>)> {
        let (graph, plan) = admitted.source();
        let schema = plan.schema();
        let kv = plan.kv();
        let mut specs = HashMap::new();
        for &id in graph.inputs() {
            let requirements = match (schema.version(id), owners.get(&id)) {
                (None, None) => continue,
                (Some(_), None) if matches!(aliases.get(&id), Some(None)) => continue,
                (Some(_), Some(StateOwner::Bundle(_))) => {
                    let spec = schema.bundle_spec(id).ok_or_else(|| {
                        rejected(format!(
                            "expected a TensorBundle input at {id:?}, check the bound owner"
                        ))
                    })?;
                    StateRequirements::Bundle(Arc::new(spec.clone()))
                }
                (Some(_), Some(StateOwner::Kv(owner))) => {
                    let constraints = kv.and_then(|k| k.requirements(id)).ok_or_else(|| {
                        rejected(format!(
                            "expected a KVCache input at {id:?}, check the bound owner"
                        ))
                    })?;
                    StateRequirements::Kv {
                        capacity: owner.capacity(),
                        constraints,
                    }
                }
                _ => {
                    return Err(rejected(format!(
                        "input {:?} requires exactly one matching owner for an opaque port and none for a tensor",
                        graph.value(id).name
                    )));
                }
            };
            specs.insert(id, requirements);
        }
        let resolve = |id| {
            let v = schema.version(id)?;
            Some((v, specs[&v.root].clone()))
        };
        Ok((
            ports(graph, graph.inputs(), false, schema, aliases, resolve)?,
            ports(graph, graph.outputs(), true, schema, aliases, resolve)?,
        ))
    }
}
