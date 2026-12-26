//! Run the original tensor producers through normal placement. This
//! session sees no KV ports and cannot materialize or advance history.
use super::*;

pub(super) struct Producers {
    session: InferenceSession,
    inputs: Vec<String>,
}

impl Producers {
    pub(super) fn new(
        graph: Graph,
        providers: ExecutionProviderOrder,
        weights: Arc<WeightStore>,
    ) -> Result<Self> {
        let names = |ids: &[ValueId]| {
            ids.iter()
                .map(|&id| {
                    graph
                        .value(id)
                        .name
                        .clone()
                        .expect("named projection boundary")
                })
                .collect::<Vec<_>>()
        };
        let inputs = names(graph.inputs());
        let outputs = names(graph.outputs());
        let session = InferenceSession::builder()
            .execution_providers(providers)
            .model_graph(graph, weights)
            .build()?;
        crate::state::require_explicit_state(&session)?;
        if !session.inputs().iter().map(|p| &p.name).eq(&inputs)
            || !session.outputs().iter().map(|p| &p.name).eq(&outputs)
        {
            return Err(rejected(format!(
                "row projection boundary changed during preparation, preserve inputs {inputs:?} and outputs {outputs:?} in order"
            )));
        }
        Ok(Self { session, inputs })
    }

    pub(super) fn run(&mut self, feeds: &HashMap<&str, Option<&Tensor>>) -> Result<Vec<Tensor>> {
        let args = self
            .inputs
            .iter()
            .map(|name| {
                (
                    name.as_str(),
                    feeds[name.as_str()].expect("validated projection feed"),
                )
            })
            .collect::<Vec<_>>();
        let projected = self.session.run(&args)?;
        if projected.len() != self.session.outputs().len() {
            return Err(rejected(format!(
                "expected {} projected rows, got {}, preserve every row output",
                self.session.outputs().len(),
                projected.len()
            )));
        }
        Ok(projected)
    }
}
