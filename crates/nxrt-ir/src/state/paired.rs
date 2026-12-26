//! Opt-in logical calling convention for a proven tensor graph. No graph
//! rewrite, opaque opset import or persistent state is implied by recognition.
use super::*;

#[derive(Clone)]
pub struct RecognizedKvGraph {
    graph: Graph,
    plan: NativeStatePlan,
    ports: HashMap<ValueId, Pair>,
}

impl RecognizedKvGraph {
    pub fn new(graph: Graph, bindings: &[KvBinding]) -> Result<Self, String> {
        let kv = recognize_kv(&graph, bindings).ok_or_else(||error(
            "cannot prove all K/V bindings, check input and successor order, capacity and operators or use the tensor interface"
        ))?;
        let plan = NativeStatePlan::recognized(&graph, kv)?;
        let mut names = HashSet::new();
        for &id in graph.outputs() {
            let name = graph.value(id).name.as_deref().unwrap_or_default();
            if name.is_empty() || !names.insert(name) {
                return Err(error(format!(
                    "give tensor output {id:?} a unique name for projection"
                )));
            }
        }
        let mut ports = HashMap::new();
        let mut outputs = HashSet::new();
        for b in bindings {
            ports.insert(b.past[0], b.past);
            if let Some(pair) = b.present {
                outputs.extend(pair);
                ports.insert(pair[0], pair);
            }
        }
        // An extra tensor consumer remains executable in the original graph.
        // A direct export of an undeclared version has no logical port here.
        if let Some(id) = graph
            .outputs()
            .iter()
            .find(|&&id| plan.schema().version(id).is_some() && !outputs.contains(&id))
        {
            return Err(error(format!(
                "unbound state projection {id:?}, expose a complete successor or use tensor feedback"
            )));
        }
        Ok(Self { graph, plan, ports })
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn plan(&self) -> &NativeStatePlan {
        &self.plan
    }

    pub fn partition_kv_rows(&self) -> Option<KvRowPartition<'_>> {
        KvRowPartition::prepare(&self.graph, &self.plan)
    }

    /// The projection ABI expands each logical output at its key position
    /// into K followed by V, even when the source interleaves or reverses them.
    pub fn into_tensor(self) -> StateTensorGraph {
        let Self {
            mut graph,
            plan,
            ports,
        } = self;
        let mut outputs = Vec::with_capacity(graph.outputs().len());
        for &id in graph.outputs() {
            if let Some(pair) = ports.get(&id) {
                outputs.extend(pair);
            } else if plan.schema().version(id).is_none() {
                outputs.push(id);
            }
        }
        graph.set_outputs(outputs);
        StateTensorGraph {
            graph,
            plan,
            kv_ports: ports,
            bundle_ports: HashMap::new(),
        }
    }
}
