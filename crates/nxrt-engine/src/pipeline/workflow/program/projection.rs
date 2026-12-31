use super::*;
use nxrt_session::state::SnapshotIdentity;

/// One explicit evaluation with fixed tensor arguments. Drop the handle to
/// release its outputs. Source guards do not keep old state snapshots alive.
pub struct RetainedProjection {
    owner: Arc<()>,
    sources: Names<SnapshotIdentity>,
    values: Names<Arc<Tensor>>,
}

impl ProgramRuntime {
    /// Retain a read-only graph program's materialized results for reuse.
    /// Evaluate again for different arguments or after replacing a source.
    pub fn retain_projection(
        &mut self,
        key: &str,
        inputs: Names<Tensor>,
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<RetainedProjection> {
        let plan = self.resolved.program(key)?;
        let doc = self.resolved.declaration().document();
        ensure!(
            doc.programs[key]
                .outputs
                .values()
                .all(|p| p.family == Family::Materialized),
            "programs.{key}: projections require materialized outputs"
        );
        let mut sources = Names::new();
        for id in &plan.components {
            let (name, status) = &self.resolved.components()[id.0];
            let sig = status.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
            let component = &doc.components[name];
            ensure!(
                matches!(component, Component::Graph { .. })
                    && sig.effects.is_empty()
                    && sig.state_inputs.values().all(|p| p.successor.is_none()),
                "components.{name}: projections require read-only graphs without effects"
            );
            for slot in component.slots().keys() {
                sources.insert(slot.clone(), self.state(slot)?.identity());
            }
        }
        ensure!(
            !sources.is_empty(),
            "programs.{key}: projection requires a source slot"
        );
        let values = self.run(key, inputs, budget, cancelled)?.values;
        Ok(RetainedProjection {
            owner: self.owner.clone(),
            sources,
            values,
        })
    }

    /// Feed selected (projection output, consumer input) pairs by shared
    /// reference. Validate every linked source before entering the consumer.
    pub fn run_with_projection(
        &mut self,
        key: &str,
        inputs: Names<Tensor>,
        projection: &RetainedProjection,
        bindings: &[(&str, &str)],
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Committed> {
        ensure!(
            Arc::ptr_eq(&self.owner, &projection.owner),
            "foreign projection"
        );
        for (slot, identity) in &projection.sources {
            ensure!(
                identity.matches(self.state(slot)?),
                "state.{slot}: source changed, evaluate the projection again"
            );
        }
        ensure!(!bindings.is_empty(), "bind at least one projection output");
        let mut feeds: Names<_> = inputs.into_iter().map(|(k, v)| (k, Arc::new(v))).collect();
        for &(output, input) in bindings {
            let value = projection
                .values
                .get(output)
                .with_context(|| format!("missing projection output {output}"))?;
            ensure!(
                feeds.insert(input.into(), value.clone()).is_none(),
                "duplicate input {input}"
            );
        }
        self.execute(key, None, feeds, budget, cancelled, None)
    }
}
