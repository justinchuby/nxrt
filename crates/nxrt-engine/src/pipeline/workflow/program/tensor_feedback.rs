//! A borrowed driver keeps one committed set of explicit tensor successors.
//! The program and the caller share immutable tensor owners across turns.
use super::*;
use nxrt_metadata::{
    ShapeRecurrence, StateUpdate,
    program::feedback::{CONTRACT, Feedback},
};

pub(super) fn support(contract: &str, view: &Interface, programs: &Names<Program>) -> Outcome<()> {
    if contract != CONTRACT {
        return Err(Issue::Unavailable(format!(
            "register an application driver implementing {contract}"
        )));
    }
    let feedback = Feedback::decode(view, programs).map_err(|e| Issue::Invalid(e.to_string()))?;
    for (name, binding) in feedback.bindings {
        let hint = &binding.hints;
        if !matches!(hint.recurrence, None | Some(ShapeRecurrence::Invariant))
            || !matches!(hint.update, None | Some(StateUpdate::Replace))
            || hint.layout.as_deref().is_some_and(|x| x != "contiguous")
            || hint.batch_layout.is_some()
        {
            return Err(Issue::Unavailable(format!(
                "bindings.{name}: select an invariant contiguous replacement without a batching override or use explicit program calls"
            )));
        }
    }
    Ok(())
}

pub struct TensorFeedback<'a> {
    runtime: &'a mut ProgramRuntime,
    initial: String,
    advance: String,
    feedback: Feedback,
    history: Names<Arc<Tensor>>,
}

impl ProgramRuntime {
    /// Start an isolated explicit tensor sequence. Dropping it releases its
    /// feedback references. Caller-held results remain independently valid.
    pub fn tensor_feedback(&mut self, key: &str) -> Result<TensorFeedback<'_>> {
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
        Ok(TensorFeedback {
            initial: roles["initial"].clone(),
            advance: roles["advance"].clone(),
            feedback,
            history: Names::new(),
            runtime: self,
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
        let mut feeds = inputs
            .into_iter()
            .map(|(name, value)| (name, Arc::new(value)))
            .collect::<Names<_>>();
        for (name, value) in &self.history {
            ensure!(
                !feeds.contains_key(name),
                "inputs.{name}: omit managed feedback or start a fresh sequence"
            );
            feeds.insert(name.clone(), value.clone());
        }
        let entry = if self.history.is_empty() {
            &self.initial
        } else {
            &self.advance
        };
        let result = self
            .runtime
            .execute(entry, None, feeds, budget, cancelled, None)?;
        // Every successor is a required materialized output checked before
        // the frame publishes. Install the complete set together.
        self.history = self
            .feedback
            .bindings
            .iter()
            .map(|(name, b)| (name.clone(), result.values[&b.output].clone()))
            .collect();
        Ok(result)
    }
}
