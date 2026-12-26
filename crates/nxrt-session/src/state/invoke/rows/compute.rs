//! Execute an ordinary tensor fragment with normal placement and shared
//! weights. Its inputs never grant access to a history or a mutable store.
use super::*;

pub(super) struct TensorStage {
    session: InferenceSession,
    inputs: Vec<(String, KvRowOperand)>,
    pub(super) outputs: Vec<ValueId>,
}

impl TensorStage {
    pub(super) fn new(
        stage: state::KvTensorStage<'_>,
        providers: ExecutionProviderOrder,
        weights: Arc<WeightStore>,
    ) -> Result<Self> {
        let graph = stage.materialize().map_err(|err| {
            rejected(format!(
                "cannot prepare tensor stage for source outputs {:?}: {err}",
                stage.outputs()
            ))
        })?;
        let names = |ids: &[ValueId]| {
            ids.iter()
                .map(|&id| {
                    graph
                        .value(id)
                        .name
                        .clone()
                        .expect("named tensor stage boundary")
                })
                .collect::<Vec<_>>()
        };
        let inputs = names(graph.inputs());
        let outputs = names(graph.outputs());
        let ids = stage.outputs().to_vec();
        let session = InferenceSession::builder()
            .execution_providers(providers)
            .model_graph(graph, weights)
            .build()?;
        crate::state::require_explicit_state(&session)?;
        if !session.inputs().iter().map(|p| &p.name).eq(&inputs)
            || !session.outputs().iter().map(|p| &p.name).eq(&outputs)
        {
            return Err(rejected(format!(
                "tensor stage boundary changed during preparation, preserve inputs {inputs:?} and outputs {outputs:?} in order"
            )));
        }
        Ok(Self {
            session,
            inputs: inputs.into_iter().zip(stage.inputs).collect(),
            outputs: ids,
        })
    }

    pub(super) fn feed_names(&self) -> impl Iterator<Item = &str> {
        self.inputs.iter().filter_map(|(_, op)| match op {
            KvRowOperand::Feed(name) => Some(name.as_str()),
            _ => None,
        })
    }

    pub(super) fn run<'a>(
        &mut self,
        resolve: impl Fn(&KvRowOperand) -> &'a Tensor,
    ) -> Result<Vec<Tensor>> {
        let args = self
            .inputs
            .iter()
            .map(|(name, source)| (name.as_str(), resolve(source)))
            .collect::<Vec<_>>();
        let results = self.session.run(&args)?;
        if results.len() != self.session.outputs().len() {
            return Err(rejected(format!(
                "expected {} tensor stage outputs, got {}, preserve every declared result",
                self.session.outputs().len(),
                results.len()
            )));
        }
        Ok(results)
    }
}
