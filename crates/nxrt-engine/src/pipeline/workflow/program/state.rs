//! Prove state lineage at binding and keep candidate slots private to a turn.
use super::*;
use nxrt_session::{
    SessionOutput,
    state::{
        BoundInvocation, InvocationPort, InvocationSession, InvocationType, SlotBinding,
        StateSlots, StateValue,
    },
};

pub(super) struct Stateful {
    pub(super) signatures: Names<Signature>,
    pub(super) invocations: Vec<Option<BoundInvocation>>,
    pub(super) slots: Option<Arc<StateSlots>>,
}

fn ports(items: &[InvocationPort]) -> Result<Names<TensorType>> {
    let mut result = Names::new();
    for p in items {
        match &p.kind {
            InvocationType::Tensor { dtype, shape } => {
                let t = tensor_type(
                    *dtype,
                    shape.as_deref().with_context(|| {
                        format!("{} needs a known rank, supply a tensor signature", p.name)
                    })?,
                )?;
                ensure!(
                    result.insert(p.name.clone(), t).is_none(),
                    "duplicate tensor port {}, give ports distinct names",
                    p.name
                );
            }
            InvocationType::Collection(_) => {
                bail!("port {} is a collection, supply a tensor program", p.name)
            }
            InvocationType::State { .. } => {}
        }
    }
    Ok(result)
}

impl Stateful {
    pub(super) fn bind(
        doc: &Document,
        mut sessions: Names<InvocationSession>,
        mut initial: Names<StateValue>,
        allocator: &HostTensorAllocator,
    ) -> Result<Self> {
        let mut signatures = Names::new();
        let mut invocations = Vec::with_capacity(doc.components.len());
        for (key, c) in &doc.components {
            let Some(mut session) = sessions.remove(key) else {
                invocations.push(None);
                continue;
            };
            ensure!(
                matches!(c, Component::Graph { .. }),
                "components.{key}: bind a graph to a graph declaration"
            );
            session.set_state_allocator(allocator.clone());
            let bindings: Vec<_> = c
                .slots()
                .iter()
                .map(|(slot, p)| SlotBinding {
                    slot,
                    input: &p.input,
                    successor: p.successor.as_deref(),
                })
                .collect();
            let bound = session
                .bind_slots(&bindings)
                .with_context(|| format!("components.{key}: select proven state successors"))?;
            let session = bound.session();
            let mut sig = Signature {
                inputs: ports(session.inputs())?,
                outputs: ports(session.outputs())?,
                ..Default::default()
            };
            for b in bindings {
                let port = session
                    .inputs()
                    .iter()
                    .find(|p| p.name == b.input)
                    .context("state input missing after binding")?;
                let InvocationType::State { domain, name, .. } = &port.kind else {
                    bail!("{} must be an opaque input", b.input)
                };
                let opaque_type = format!("{domain}.{name}");
                ensure!(
                    doc.state[b.slot].r#type == opaque_type,
                    "components.{key}.slots.{} requires {opaque_type}, match the graph state type",
                    b.slot
                );
                sig.state_inputs.insert(
                    b.input.to_owned(),
                    Transition {
                        opaque_type,
                        successor: b.successor.map(str::to_owned),
                    },
                );
                if !initial.contains_key(b.slot) {
                    ensure!(
                        doc.state[b.slot].initial == Initial::Empty,
                        "state.{} requires a prepared initial value, supply it when binding",
                        b.slot
                    );
                    initial.insert(
                        b.slot.to_owned(),
                        session.empty(b.input).with_context(|| {
                            format!("state.{}: cannot create empty state", b.slot)
                        })?,
                    );
                }
            }
            signatures.insert(key.clone(), sig);
            invocations.push(Some(bound));
        }
        ensure!(
            sessions.is_empty(),
            "unknown state components {:?}, use declared component keys",
            sessions.keys()
        );
        ensure!(
            initial.keys().all(|k| doc.state.contains_key(k)),
            "supply only declared state slots"
        );
        let slots = if initial.is_empty() {
            None
        } else {
            Some(Arc::new(StateSlots::new(
                &initial
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.clone()))
                    .collect::<Vec<_>>(),
            )?))
        };
        Ok(Self {
            signatures,
            invocations,
            slots,
        })
    }
}

pub(super) fn invoke(
    bound: &mut BoundInvocation,
    slots: &mut Option<Arc<StateSlots>>,
    feeds: &[(&str, &Tensor)],
    names: &[String],
) -> Result<Vec<Tensor>> {
    let mut results = bound.apply(
        slots
            .as_mut()
            .context("provide state before executing this component")?,
        feeds,
    )?;
    names
        .iter()
        .map(|name| match results.remove(name) {
            Some(SessionOutput::Tensor(t)) => Ok(t),
            _ => bail!("missing tensor output {name}, check the prepared graph"),
        })
        .collect()
}
