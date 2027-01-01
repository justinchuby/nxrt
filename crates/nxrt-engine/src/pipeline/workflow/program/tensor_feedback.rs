//! A borrowed driver keeps one committed set of explicit tensor successors.
//! The program and the caller share immutable tensor owners across turns.
use super::*;
use nxrt_metadata::{
    ShapeRecurrence, StateUpdate,
    program::feedback::{CONTRACT, Feedback, Initial},
};

pub(super) fn support(contract: &str, view: &Interface, programs: &Names<Program>) -> Outcome<()> {
    if contract != CONTRACT {
        return Err(Issue::Unavailable(format!(
            "register an application driver implementing {contract}"
        )));
    }
    let feedback = Feedback::decode(view, programs).map_err(|e| Issue::Invalid(e.to_string()))?;
    let program = &programs[&view.programs.as_ref().unwrap()["advance"]];
    for (name, binding) in feedback.bindings {
        let hint = &binding.hints;
        if binding.initial == Initial::Zeros {
            crate::application::feedback_dtype(&name, program.inputs[&name].dtype)
                .map_err(|e| Issue::Unavailable(e.to_string()))?;
        }
        bound(&name, hint.recurrence.as_ref())?;
        if !matches!(hint.update, None | Some(StateUpdate::Replace))
            || hint.layout.as_deref().is_some_and(|x| x != "contiguous")
            || hint.batch_layout.is_some()
        {
            return Err(Issue::Unavailable(format!(
                "bindings.{name}: select a contiguous replacement without a batching override or use explicit program calls"
            )));
        }
    }
    Ok(())
}

fn bound(name: &str, recurrence: Option<&ShapeRecurrence>) -> Outcome<Option<(usize, usize)>> {
    match recurrence {
        None | Some(ShapeRecurrence::Invariant) => Ok(None),
        Some(ShapeRecurrence::Bounded { axis, max }) => {
            let limit = max
                .parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| {
                    Issue::Unavailable(format!(
                        "bindings.{name}: choose a positive integer extent limit, got {max:?}"
                    ))
                })?;
            Ok(Some((*axis, limit)))
        }
        _ => Err(Issue::Unavailable(format!(
            "bindings.{name}: select invariant or bounded feedback"
        ))),
    }
}

pub struct TensorFeedback<'a> {
    runtime: &'a mut ProgramRuntime,
    state: FeedbackState,
}

pub(crate) struct FeedbackState {
    initial: String,
    advance: String,
    feedback: Feedback,
    history: Names<Arc<Tensor>>,
}

impl ProgramRuntime {
    /// Start an isolated explicit tensor sequence. Dropping it releases its
    /// feedback references. Caller-held results remain independently valid.
    pub fn tensor_feedback(&mut self, key: &str) -> Result<TensorFeedback<'_>> {
        Ok(TensorFeedback {
            state: self.feedback_state(key)?,
            runtime: self,
        })
    }

    pub(crate) fn feedback_state(&self, key: &str) -> Result<FeedbackState> {
        self.resolved
            .interfaces()
            .get(key)
            .with_context(|| format!("interfaces.{key}: select a declared feedback interface"))?
            .as_ref()
            .map_err(Clone::clone)?;
        let doc = self.resolved.declaration().document();
        let view = &doc.interfaces[key];
        let feedback = Feedback::decode(view, &doc.programs)?;
        let roles = view
            .programs
            .as_ref()
            .context("feedback requires initial and advance roles")?;
        Ok(FeedbackState {
            initial: roles["initial"].clone(),
            advance: roles["advance"].clone(),
            feedback,
            history: Names::new(),
        })
    }
}

impl TensorFeedback<'_> {
    pub fn run(
        &mut self,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        self.state.run(self.runtime, inputs, budget, cancelled, Ok)
    }
}

impl FeedbackState {
    /// Publish the new history only once the caller accepts the entire result.
    pub(crate) fn run<T>(
        &mut self,
        runtime: &mut ProgramRuntime,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
        accept: impl FnOnce(Committed) -> Result<T>,
    ) -> Result<T> {
        let mut feeds = inputs
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect::<Names<_>>();
        let program = &runtime.resolved.declaration().document().programs[&self.advance];
        let first = self.history.is_empty();
        let mut shapes = Names::new();
        let mut remaining = budget.bytes;
        for (name, binding) in &self.feedback.bindings {
            let bound = bound(name, binding.hints.recurrence.as_ref())?;
            if !first || binding.initial != Initial::Input {
                ensure!(
                    !feeds.contains_key(name),
                    "inputs.{name}: omit managed feedback or start a fresh sequence"
                );
            }
            if let Some(value) = self.history.get(name) {
                feeds.insert(name.clone(), value.clone());
            } else if binding.initial == Initial::Zeros {
                let input = &program.inputs[name];
                let shape = input
                    .shape
                    .iter()
                    .map(|d| match d {
                        Dim::Fixed(n) => usize::try_from(*n),
                        Dim::Symbol(_) => Ok(0),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let dtype = crate::application::feedback_dtype(name, input.dtype)?;
                let size = nxrt_ir::checked_expected_bytes(dtype, &shape)
                    .with_context(|| format!("inputs.{name}: zero initialization size overflow"))?;
                remaining = remaining.checked_sub(size).with_context(|| {
                    format!("inputs.{name}: zero initialization exceeds the byte budget")
                })?;
                let tensor = runtime.allocator.zeros(dtype, shape)?;
                feeds.insert(name.clone(), Arc::new(tensor));
            }
            if let Some(value) = feeds.get(name) {
                if let Some((axis, max)) = bound {
                    ensure!(
                        value.shape.get(axis).is_some_and(|n| *n <= max),
                        "inputs.{name}: expected axis {axis} <= {max}"
                    );
                }
                shapes.insert(name.clone(), value.shape.clone());
            }
        }
        let entry = if first { &self.initial } else { &self.advance };
        let result = runtime.run_shared(entry, feeds, budget, cancelled)?;
        let mut next = Names::new();
        for (name, binding) in &self.feedback.bindings {
            let successor = &result.values[&binding.output];
            let bound = bound(name, binding.hints.recurrence.as_ref())?;
            for (axis, &n) in successor.shape.iter().enumerate() {
                if let Some((_, limit)) = bound.filter(|(i, _)| *i == axis) {
                    ensure!(
                        n <= limit,
                        "bindings.{name}: axis {axis} extent {n} exceeds {limit}"
                    );
                } else if let Some(before) = shapes.get(name) {
                    ensure!(
                        before.get(axis) == Some(&n),
                        "bindings.{name}: invariant axis {axis} changed to {n}"
                    );
                }
            }
            next.insert(name.clone(), successor.clone());
        }
        let published = accept(result)?;
        self.history = next;
        Ok(published)
    }
}
