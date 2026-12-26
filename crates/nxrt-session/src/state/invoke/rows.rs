//! One provider claim and one publication boundary across dependent appends.
//! Check source guards globally, then bind each batch as its rows become ready.
mod compute;
use super::*;
use crate::state::region::Offer;
use compute::TensorStage;
use nxrt_ir::state::{BoundKvRows, KvRowOperand, KvRowWiring};
use smallvec::SmallVec;

pub(super) struct Rows {
    pub(super) plan: Arc<KvPlan>,
    groups: Vec<Group>,
    replacements: HashMap<ValueId, Vec<KvRowOperand>>,
    waves: Vec<Wave>,
    consumers: Option<TensorStage>,
}

struct Wave {
    regions: std::ops::Range<usize>,
    projections: Option<TensorStage>,
    release: Vec<ValueId>,
}

struct Group {
    program: StateProgram<KvRowRegion>,
    wiring: KvRowWiring,
    successor_port: usize,
    // A context consumed by a replacement must stay available until all
    // tuple checks finish. Otherwise write directly into the named result.
    context_ports: Vec<Option<usize>>,
}

struct Operands<'a> {
    past: &'a StateValue,
    history: KvHistory,
    rows: SmallVec<[(&'a str, &'a [f32]); 4]>,
    masks: SmallVec<[(&'a str, &'a [u8]); 1]>,
}

impl Group {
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
        feeds: &HashMap<&str, Option<&'a Tensor>>,
        states: &'a HashMap<ValueId, &StateValue>,
        projected: &'a HashMap<ValueId, Tensor>,
    ) -> Result<Operands<'a>> {
        let past = states[&self.wiring.history];
        let history = past.history()?;
        let region = self.program.region();
        let public = self.wiring.feeds.iter().map(|name| {
            (
                name.as_str(),
                feeds[name.as_str()].expect("validated tensor feed"),
            )
        });
        let mut rows = SmallVec::new();
        let mut masks = SmallVec::new();
        for (name, t) in public.chain(self.fields(states)) {
            if t.dtype == DataType::Bool {
                masks.push((name, t.try_as_host_bytes()?));
            } else {
                rows.push((name, fp32(name, t)?));
            }
        }
        for (name, id) in &self.wiring.projections {
            let row = &projected[id];
            let shape = region
                .operand_shape(name, history)
                .expect("validated projection");
            if row.dtype != DataType::Float32 || row.shape != shape {
                return Err(rejected(format!(
                    "projected row {name:?} requires FP32 {shape:?}, got {:?} {:?}, preserve head and feature axes",
                    row.dtype, row.shape
                )));
            }
            rows.push((name.as_str(), fp32(name, row)?));
        }
        Ok(Operands {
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
            .bind(
                h.length,
                h.heads,
                h.key_width,
                h.value_width,
                KvRowInputs {
                    rows: &args.rows,
                    masks: &args.masks,
                },
            )
            .map_err(rejected)
    }
}

fn fp32<'a>(name: &str, tensor: &'a Tensor) -> Result<&'a [f32]> {
    tensor.try_as_slice_f32().ok_or_else(|| {
        rejected(format!(
            "KV row {name:?} requires aligned Host FP32 storage"
        ))
    })
}

impl Rows {
    pub(super) fn select(
        graph: &state::NativeStateGraph,
        providers: &ExecutionProviderOrder,
        weights: &Arc<WeightStore>,
    ) -> Result<Option<Self>> {
        let Some(partition) = graph.partition_kv_rows() else {
            return Ok(None);
        };
        let (regions, wirings): (Vec<_>, Vec<_>) = partition.regions.into_iter().unzip();
        let order = std::iter::once(&providers.primary)
            .chain(&providers.additional)
            .map(|p| p.as_ref())
            .collect::<Vec<_>>();
        let Some(offer) = Offer::probe(&regions, &order).program else {
            return Ok(None);
        };
        let output_index = graph
            .graph()
            .outputs()
            .iter()
            .copied()
            .enumerate()
            .map(|(index, id)| (id, index))
            .collect::<HashMap<_, _>>();
        let groups = offer
            .compile_all(regions)?
            .into_iter()
            .zip(wirings)
            .map(|(program, wiring)| Group {
                program,
                successor_port: output_index[&wiring.successor],
                context_ports: wiring
                    .contexts
                    .iter()
                    .map(|id| output_index.get(id).copied())
                    .collect(),
                wiring,
            })
            .collect();
        let prepare = |stage| TensorStage::new(stage, providers.clone(), weights.clone());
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
            plan: partition.plan,
            groups,
            replacements: partition.replacements,
            waves,
            consumers,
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

    // The full source plan has already checked geometry, masks and capacity.
    pub(super) fn accepts(
        &self,
        feeds: &HashMap<&str, Option<&Tensor>>,
        states: &HashMap<ValueId, &StateValue>,
    ) -> bool {
        // A tensor used only after attention (e.g. a scalar index) does
        // not determine row geometry.
        self.groups
            .iter()
            .flat_map(|g| g.wiring.feeds.iter().map(String::as_str))
            .chain(
                self.waves
                    .iter()
                    .filter_map(|w| w.projections.as_ref())
                    .flat_map(TensorStage::feed_names),
            )
            .map(|name| feeds[name].expect("row input"))
            .chain(
                self.groups
                    .iter()
                    .flat_map(|g| g.fields(states).map(|(_, t)| t)),
            )
            .all(|t| matches!(t.shape.as_slice(), [1, 1, _] | [1, _, 1, _]))
    }

    pub(super) fn invoke(
        &mut self,
        outputs: &[InvocationPort],
        feeds: &HashMap<&str, Option<&Tensor>>,
        states: &HashMap<ValueId, &StateValue>,
        expected: &HashMap<ValueId, KvHistory>,
        selected: Option<&HashSet<ValueId>>,
    ) -> Result<InvocationOutputs> {
        let mut computed = HashMap::new();
        let mut result = InvocationOutputs::default();
        let direct =
            self.replacements.is_empty() && self.consumers.is_none() && self.waves.len() == 1;
        for wave in &mut self.waves {
            if let Some(stage) = &mut wave.projections {
                let rows = stage.run(|op| operand(op, feeds, states, &computed))?;
                computed.extend(stage.outputs.iter().copied().zip(rows));
            }
            let groups = &self.groups[wave.regions.clone()];
            let args = groups
                .iter()
                .map(|g| g.prepare(feeds, states, &computed))
                .collect::<Result<SmallVec<[_; 1]>>>()?;
            let ready = groups
                .iter()
                .zip(&args)
                .map(|(g, args)| Ok((g, args.past, g.bind(args)?)))
                .collect::<Result<SmallVec<[_; 1]>>>()?;
            let mut pending = SmallVec::<[(_, _); 2]>::new();
            for (group, past, bound) in ready {
                let wiring = &group.wiring;
                let (next, contexts) =
                    past.advance(&group.program, &bound, expected[&wiring.successor])?;
                result
                    .states
                    .insert(outputs[group.successor_port].name.clone(), next);
                let shape = [1, bound.region().query_heads(), 1, bound.value_width()];
                for ((&id, port), data) in wiring
                    .contexts
                    .iter()
                    .zip(&group.context_ports)
                    .zip(contexts)
                {
                    let tensor = Tensor::from_f32(&shape, &data)?;
                    if !direct {
                        pending.push((id, tensor));
                    } else if let Some(index) = port {
                        result.tensors.insert(outputs[*index].name.clone(), tensor);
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
            let values = stage.run(|op| operand(op, feeds, states, &computed))?;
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
            let sources = operands
                .iter()
                .map(|op| operand(op, feeds, states, &computed));
            if selected.is_some_and(|ids| !ids.contains(&port.id)) {
                binding.check(sources, prior.dense())?;
            } else {
                let fields = sources
                    .map(Tensor::try_clone)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                result
                    .states
                    .insert(port.name.clone(), binding.retain(fields, prior.dense())?);
            }
        }
        for port in outputs {
            if port.lineage.is_none() {
                result.tensors.insert(
                    port.name.clone(),
                    computed.remove(&port.id).expect("proven tensor result"),
                );
            }
        }
        Ok(result)
    }
}

fn operand<'a>(
    op: &KvRowOperand,
    feeds: &HashMap<&str, Option<&'a Tensor>>,
    states: &HashMap<ValueId, &'a StateValue>,
    computed: &'a HashMap<ValueId, Tensor>,
) -> &'a Tensor {
    match op {
        KvRowOperand::Computed(id) => &computed[id],
        KvRowOperand::Field { root, index } => &states[root].dense().expect("tuple")[*index],
        KvRowOperand::Feed(name) => feeds[name.as_str()].expect("tensor feed"),
    }
}
