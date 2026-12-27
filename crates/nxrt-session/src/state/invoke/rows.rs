//! One provider claim and one publication boundary across dependent appends.
//! Check source guards globally, then bind each batch as its rows become ready.
mod compute;
use super::*;
use crate::state::region::Offer;
use compute::TensorStage;
use nxrt_ir::state::{
    BoundKvRows, KvRowCounts, KvRowMask, KvRowOperand, KvRowWiring, kv_mask_axes,
};
use smallvec::SmallVec;
use std::num::NonZeroUsize;

pub(super) struct Rows {
    // A public Host loan used as a replacement field must be copied
    // under the authority of the selected row provider.
    provider: crate::Provider,
    pub(super) plan: Arc<KvPlan>,
    groups: Vec<Group>,
    replacements: HashMap<ValueId, Vec<KvRowOperand>>,
    private_fields: HashSet<ValueId>,
    waves: Vec<Wave>,
    consumers: Option<TensorStage>,
    all_chunks: bool,
    direct: bool,
}

struct Wave {
    regions: std::ops::Range<usize>,
    projections: Option<TensorStage>,
    release: Vec<ValueId>,
}

struct Group {
    chunks: bool,
    program: StateProgram<KvRowRegion>,
    wiring: KvRowWiring,
    successor_port: Option<usize>,
    // A context consumed by a replacement must stay available until all
    // tuple checks finish. Otherwise write directly into the named result.
    result_ports: Vec<Option<usize>>,
}

struct Operands<'a> {
    count: NonZeroUsize,
    past: &'a StateValue,
    history: KvHistory,
    rows: SmallVec<(&'a str, &'a [f32]), 4>,
    masks: SmallVec<(&'a str, KvRowMask<'a>), 1>,
}

impl Group {
    fn observed(&self) -> ValueId {
        self.wiring.successor.unwrap_or(self.wiring.history)
    }

    fn fields<'a>(
        &'a self,
        states: &'a HashMap<ValueId, &StateValue>,
    ) -> impl Iterator<Item = (&'a str, &'a Tensor)> {
        self.program.region().fields().iter().map(|field| {
            let tuple = states[&field.root]
                .dense()
                .expect("validated incoming tuple");
            (field.name.as_str(), &tuple[field.index])
        })
    }

    fn prepare<'a>(
        &'a self,
        feeds: &Feeds<'a>,
        states: &'a HashMap<ValueId, &StateValue>,
        projected: &'a HashMap<ValueId, Tensor>,
        counts: &KvRowCounts,
    ) -> Result<Operands<'a>> {
        let count = match counts {
            KvRowCounts::Uniform(n) => *n,
            KvRowCounts::ByVersion(values) => values[&self.observed()],
        };
        let past = states[&self.wiring.history];
        let history = past.history()?;
        let region = self.program.region();
        let public = self.wiring.feeds.iter().map(|name| {
            (
                name.as_str(),
                feeds.named[name.as_str()].expect("validated tensor feed"),
            )
        });
        let mut rows = SmallVec::new();
        let mut masks = SmallVec::new();
        let projections = self
            .wiring
            .projections
            .iter()
            .map(|(name, id)| (name.as_str(), Input::Tensor(&projected[id]), true));
        for (name, t, computed) in public
            .chain(
                self.fields(states)
                    .map(|(name, t)| (name, Input::Tensor(t))),
            )
            .map(|(name, t)| (name, t, false))
            .chain(projections)
        {
            if region.is_mask(name) {
                let mask = match (t.dtype(), t.shape()) {
                    (DataType::Int64, &[1]) => {
                        KvRowMask::ValidLength(t.bytes()?.try_into().map_err(|_| {
                            rejected(format!("nonpad_kv_seqlen {name:?} needs one INT64"))
                        })?)
                    }
                    (DataType::Int32, &[b, l]) => {
                        let (data, extra) = t.bytes()?.as_chunks::<4>();
                        if !extra.is_empty() {
                            return Err(rejected(format!("incomplete INT32 coordinates {name:?}")));
                        }
                        KvRowMask::Coordinates([b, 1, 1, l], data)
                    }
                    (dtype @ (DataType::Bool | DataType::Float32), dims) => {
                        let axes = kv_mask_axes(dims, 1).ok_or_else(|| rejected(format!(
                            "score {name:?} needs a scalar or one to four axes ending in key length, got {dims:?}"
                        )))?;
                        if dtype == DataType::Bool {
                            KvRowMask::Boolean(axes, t.bytes()?)
                        } else {
                            KvRowMask::Additive(axes, t.fp32(name)?)
                        }
                    }
                    _ => {
                        return Err(rejected(format!(
                            "score {name:?} requires Boolean or FP32, INT32 [B,L] coordinates or INT64 [1] valid length, got {:?} {:?}",
                            t.dtype(),
                            t.shape()
                        )));
                    }
                };
                masks.push((name, mask));
            } else {
                if computed {
                    let shape = region
                        .operand_shape(name, history, count)
                        .expect("validated projection");
                    if t.dtype() != DataType::Float32 || t.shape() != shape {
                        return Err(rejected(format!(
                            "projected row {name:?} requires FP32 {shape:?}, got {:?} {:?}, preserve head and feature axes",
                            t.dtype(),
                            t.shape()
                        )));
                    }
                }
                rows.push((name, t.fp32(name)?));
            }
        }
        Ok(Operands {
            count,
            past,
            history,
            rows,
            masks,
        })
    }

    fn bind<'a>(&'a self, args: &'a Operands<'_>) -> Result<BoundKvRows<'a>> {
        let h = args.history;
        self.program
            .region()
            .bind_chunk(
                h,
                args.count,
                KvRowInputs {
                    rows: &args.rows,
                    masks: &args.masks,
                },
            )
            .map_err(rejected)
    }
}

impl Rows {
    pub(super) fn select(
        graph: &InvocationGraph,
        outputs: &[InvocationPort],
        resources: &SessionResources,
        weights: &Arc<WeightStore>,
        owners: &HashMap<ValueId, StateOwner>,
    ) -> Result<Option<Self>> {
        let Some(partition) = graph.partition_kv_rows() else {
            return Ok(None);
        };
        let (regions, wirings): (Vec<_>, Vec<_>) = partition.regions.into_iter().unzip();
        let output_index = outputs
            .iter()
            .enumerate()
            .map(|(index, port)| (port.id, index))
            .collect::<HashMap<_, _>>();
        // Negotiate one EP for the entire graph. Only the provider and
        // store for the observed version have to support its chunk width.
        let stores = wirings
            .iter()
            .map(|w| {
                // A fixed-bank reader can observe a writer's public successor.
                let id = w.history;
                let owner = owners.get(&id).or_else(|| {
                    let root = outputs[*output_index.get(&id)?].lineage?.root;
                    owners.get(&root)
                });
                matches!(owner, Some(StateOwner::Kv(kv)) if kv.supports_chunks())
            })
            .collect::<Vec<_>>();
        let providers = &resources.providers;
        let mut order = std::iter::once(&providers.primary).chain(&providers.additional);
        let Some((offer, chunks, provider)) = order.find_map(|provider| {
            let ep = provider.as_ref();
            let chunks = regions
                .iter()
                .zip(&stores)
                .map(|(region, &store)| {
                    let supported = store && ep.supports_kv_chunks(region);
                    (supported || region.required_rows().is_none_or(|n| n.get() == 1))
                        .then_some(supported)
                })
                .collect::<Option<Vec<_>>>()?;
            let offer = Offer::probe_one(&regions, ep, ep.kv_row_compiler()).ok()?;
            Some((offer, chunks, provider))
        }) else {
            return Ok(None);
        };
        let all_chunks = chunks.iter().all(|&supported| supported);
        // A public tensor produced before the reader must survive until
        // all outputs are collected, even for a single wave.
        let direct = partition.replacements.is_empty()
            && partition.consumers.is_none()
            && partition.waves.len() == 1
            && partition.waves[0].projections.as_ref().is_none_or(|stage| {
                !stage
                    .outputs()
                    .iter()
                    .any(|id| output_index.contains_key(id))
            });
        // Once all consumers have run, a private computed value with
        // exactly one destination can move into that field. Other results
        // must remain available for public outputs or sibling replacements.
        let mut shared = HashSet::new();
        let mut private_fields = HashSet::new();
        for operand in partition.replacements.values().flatten() {
            if let KvRowOperand::Computed(id) = operand
                && !output_index.contains_key(id)
                && !private_fields.insert(*id)
            {
                shared.insert(*id);
            }
        }
        private_fields.retain(|id| !shared.contains(id));
        let groups = offer
            .compile_all(regions)?
            .into_iter()
            .zip(wirings)
            .zip(chunks)
            .map(|((program, wiring), chunks)| Group {
                chunks,
                program,
                successor_port: wiring.successor.map(|id| output_index[&id]),
                result_ports: wiring
                    .outputs
                    .iter()
                    .map(|id| output_index.get(id).copied())
                    .collect(),
                wiring,
            })
            .collect();
        let prepare = |stage| TensorStage::new(stage, resources, weights.clone());
        let waves = partition
            .waves
            .into_iter()
            .map(|wave| {
                Ok(Wave {
                    regions: wave.regions,
                    projections: wave.projections.map(prepare).transpose()?,
                    release: wave.release,
                })
            })
            .collect::<Result<_>>()?;
        let consumers = partition.consumers.map(prepare).transpose()?;
        Ok(Some(Self {
            provider: Arc::clone(provider),
            plan: partition.plan,
            groups,
            replacements: partition.replacements,
            private_fields,
            waves,
            consumers,
            all_chunks,
            direct,
        }))
    }

    pub(super) fn provider(&self) -> &str {
        self.groups[0].program.provider()
    }

    pub(super) fn needs_dimension_join(&self) -> bool {
        self.waves.len() > 1 || self.consumers.is_some()
    }

    pub(super) fn dynamic_rows(&self) -> bool {
        self.groups
            .iter()
            .any(|g| g.program.region().dynamic_rows())
    }

    pub(super) fn direct_counts(&self, rows: Option<KvRowCounts>) -> Option<KvRowCounts> {
        rows.filter(|counts| match counts {
            KvRowCounts::Uniform(n) => n.get() == 1 || self.all_chunks,
            KvRowCounts::ByVersion(values) => self.groups.iter().all(|g| {
                values
                    .get(&g.observed())
                    .is_some_and(|n| n.get() == 1 || g.chunks)
            }),
        })
    }

    pub(super) fn invoke(
        &mut self,
        outputs: &[InvocationPort],
        feeds: &Feeds<'_>,
        states: &HashMap<ValueId, &StateValue>,
        expected: &HashMap<ValueId, KvHistory>,
        selected: Option<&HashSet<ValueId>>,
        counts: KvRowCounts,
    ) -> Result<InvocationOutputs> {
        let mut computed = HashMap::new();
        let mut result = InvocationOutputs::default();
        let direct = self.direct;
        for wave in &mut self.waves {
            if let Some(stage) = &mut wave.projections {
                let rows = stage.run(feeds.source, |op| operand(op, feeds, states, &computed))?;
                computed.extend(stage.outputs.iter().copied().zip(rows));
            }
            let groups = &self.groups[wave.regions.clone()];
            let args = groups
                .iter()
                .map(|g| g.prepare(feeds, states, &computed, &counts))
                .collect::<Result<SmallVec<_, 1>>>()?;
            let ready = groups
                .iter()
                .zip(&args)
                .map(|(g, args)| Ok((g, args.past, g.bind(args)?)))
                .collect::<Result<SmallVec<_, 1>>>()?;
            let mut pending = SmallVec::<(_, _), 2>::new();
            for (group, past, bound) in ready {
                let wiring = &group.wiring;
                // All groups have been validated. A write with neither a
                // reader nor a selected successor has no observable effect.
                if let (Some(ids), Some(next)) = (selected, wiring.successor)
                    && wiring.outputs.is_empty()
                    && !ids.contains(&next)
                {
                    continue;
                }
                let (next, contexts) = past.dispatch_rows(
                    &group.program,
                    &bound,
                    wiring.successor.map(|id| expected[&id]),
                )?;
                if let Some(next) = next {
                    let index = group.successor_port.expect("proven append output");
                    result.states.insert(outputs[index].name.clone(), next);
                }
                for (((&id, port), data), shape) in wiring
                    .outputs
                    .iter()
                    .zip(&group.result_ports)
                    .zip(contexts)
                    .zip(bound.output_shapes())
                {
                    let tensor = Tensor::from_f32(&shape, &data)?;
                    if !direct {
                        pending.push((id, tensor));
                    } else if let Some(index) = port {
                        result
                            .outputs
                            .insert(outputs[*index].name.clone(), SessionOutput::Tensor(tensor));
                    }
                }
            }
            drop(args);
            computed.extend(pending);
            for id in &wave.release {
                computed.remove(id);
            }
        }
        if direct {
            return Ok(result);
        }
        if let Some(stage) = &mut self.consumers {
            let values = stage.run(feeds.source, |op| operand(op, feeds, states, &computed))?;
            computed.extend(stage.outputs.iter().copied().zip(values));
        }
        // Detach retained fields from public tensors, prior state and each
        // other before handing any of them to the caller.
        for port in outputs {
            let Some(operands) = self.replacements.get(&port.id) else {
                continue;
            };
            let prior = states[&port.lineage.expect("tuple lineage").root];
            let binding = prior.bundle().expect("validated tuple");
            let transition = port.prior(prior, |name| feeds.named.get(name).copied().flatten())?;
            if selected.is_some_and(|ids| !ids.contains(&port.id)) {
                let sources = operands
                    .iter()
                    .map(|op| operand(op, feeds, states, &computed));
                binding.check(sources, Some(transition))?;
            } else {
                let fields = operands
                    .iter()
                    .map(|op| -> Result<Tensor> {
                        if let KvRowOperand::Computed(id) = op
                            && self.private_fields.contains(id)
                        {
                            return Ok(computed.remove(id).expect("single retained field"));
                        }
                        operand(op, feeds, states, &computed).detach(&self.provider)
                    })
                    .collect::<Result<Vec<_>>>()?;
                result
                    .states
                    .insert(port.name.clone(), binding.retain(fields, Some(transition))?);
            }
        }
        for port in outputs {
            if port.lineage.is_none() {
                result.outputs.insert(
                    port.name.clone(),
                    SessionOutput::Tensor(computed.remove(&port.id).expect("proven tensor result")),
                );
            }
        }
        Ok(result)
    }
}

fn operand<'a>(
    op: &KvRowOperand,
    feeds: &Feeds<'a>,
    states: &HashMap<ValueId, &'a StateValue>,
    computed: &'a HashMap<ValueId, Tensor>,
) -> Input<'a> {
    match op {
        KvRowOperand::Computed(id) => Input::Tensor(&computed[id]),
        KvRowOperand::Field { root, index } => {
            Input::Tensor(&states[root].dense().expect("tuple")[*index])
        }
        KvRowOperand::Feed(name) => feeds.named[name.as_str()].expect("tensor feed"),
    }
}
