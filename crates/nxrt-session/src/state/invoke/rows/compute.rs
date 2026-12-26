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
        let ids = stage.outputs().to_vec();
        let session = crate::state::prepare_tensor(
            InferenceSession::builder().execution_providers(providers),
            graph,
            weights,
        )?;
        let inputs = session
            .inputs()
            .iter()
            .map(|p| p.name.clone())
            .zip(stage.inputs)
            .collect();
        Ok(Self {
            session,
            inputs,
            outputs: ids,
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
