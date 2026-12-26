//! The EP handles only the append and its readers. Any tuple reads and
//! replacements stay with the invocation, under the same publication ticket.
mod compute;
use super::*;
use compute::Producers;
use nxrt_ir::state::{KvRowOperand, KvRowWiring};

pub(super) struct Rows {
    pub(super) program: StateProgram<KvRowRegion>,
    wiring: Option<KvRowWiring>,
    producers: Option<Producers>,
}

impl Rows {
    pub(super) fn select(
        graph: &state::NativeStateGraph,
        providers: &ExecutionProviderOrder,
        weights: &Arc<WeightStore>,
    ) -> Result<Option<Self>> {
        let (region, wiring, projections) = if let Some(region) = graph.kv_row_region() {
            (region, None, None)
        } else if let Some(partition) = graph.partition_kv_rows() {
            (
                partition.region,
                Some(partition.wiring),
                partition.projections,
            )
        } else {
            return Ok(None);
        };
        let order = std::iter::once(&providers.primary)
            .chain(&providers.additional)
            .map(|p| p.as_ref())
            .collect::<Vec<_>>();
        let Some(program) = StateProgram::select(region, &order)?.program else {
            return Ok(None);
        };
        let producers = projections
            .map(|p| Producers::new(p, providers.clone(), weights.clone()))
            .transpose()?;
        Ok(Some(Self {
            program,
            wiring,
            producers,
        }))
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

    // Called only after the source plan has checked rank, actual extents,
    // row agreement, capacity and mask visibility for all operands.
    pub(super) fn accepts(
        &self,
        tensors: &[(&str, &Tensor)],
        states: &HashMap<ValueId, &StateValue>,
    ) -> bool {
        !self.program.region().dynamic_rows()
            || tensors
                .iter()
                .map(|(_, t)| *t)
                .chain(self.fields(states).map(|(_, t)| t))
                // Public hidden vectors use [B,T,I]. Direct rows, masks
                // and field operands use [B,H,T,D].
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
        let (past, successor) = match &self.wiring {
            Some(w) => (states[&w.history], w.successor),
            None => (
                *states.values().next().expect("single history"),
                outputs.last().expect("closed successor").id,
            ),
        };
        let h = past.history()?;
        let region = self.program.region();
        let projection_outputs = self
            .producers
            .as_mut()
            .map(|p| p.run(feeds, region, h))
            .transpose()?
            .unwrap_or_default();
        let projected = self
            .producers
            .iter()
            .flat_map(|p| p.names())
            .zip(&projection_outputs);
        let public = feeds
            .iter()
            .filter_map(|(&name, &t)| Some((name, t?)))
            .filter(|(name, _)| {
                self.producers
                    .as_ref()
                    .is_none_or(|p| !p.private_inputs.contains(*name))
            });
        let mut rows = Vec::new();
        let mut masks = Vec::new();
        for (name, t) in public.chain(self.fields(states)).chain(projected) {
            if t.dtype == DataType::Bool {
                masks.push((name, t.try_as_host_bytes()?));
            } else {
                rows.push((
                    name,
                    t.try_as_slice_f32().ok_or_else(|| {
                        rejected(format!(
                            "KV row {name:?} requires aligned Host FP32 storage"
                        ))
                    })?,
                ));
            }
        }
        let bound = region
            .bind(
                h.length,
                h.heads,
                h.key_width,
                h.value_width,
                KvRowInputs {
                    rows: &rows,
                    masks: &masks,
                },
            )
            .map_err(rejected)?;
        let (next, contexts) = past.advance(&self.program, &bound, expected[&successor])?;
        let contexts = contexts
            .into_iter()
            .map(|data| Tensor::from_f32(&[1, region.query_heads(), 1, h.value_width], &data));
        let mut result = InvocationOutputs::default();
        let Some(wiring) = &self.wiring else {
            for (port, data) in outputs.iter().zip(contexts) {
                result.tensors.insert(port.name.clone(), data?);
            }
            result
                .states
                .insert(outputs.last().unwrap().name.clone(), next);
            return Ok(result);
        };

        let mut computed = HashMap::new();
        for (&id, data) in wiring.contexts.iter().zip(contexts) {
            computed.insert(id, data?);
        }
        // Detach retained fields from public tensors, prior state and each
        // other before handing any of them to the caller.
        for port in outputs {
            let Some(operands) = wiring.replacements.get(&port.id) else {
                continue;
            };
            let prior = states[&port.lineage.expect("tuple lineage").root];
            let binding = prior.bundle().expect("validated tuple");
            let sources = operands.iter().map(|operand| match operand {
                KvRowOperand::Context(id) => &computed[id],
                KvRowOperand::Projection(index) => &projection_outputs[*index],
                KvRowOperand::Field { root, index } => {
                    &states[root].dense().expect("tuple")[*index]
                }
                KvRowOperand::Feed(name) => feeds[name.as_str()].expect("tensor feed"),
            });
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
            if port.id == successor {
                result.states.insert(port.name.clone(), next.clone());
            } else if port.lineage.is_none() {
                result.tensors.insert(
                    port.name.clone(),
                    computed.remove(&port.id).expect("proven context"),
                );
            }
        }
        Ok(result)
    }
}
