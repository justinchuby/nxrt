//! A logical graph owns semantic state; compiled shape plans only borrow it.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, ExecutionProvider, NodeRunState};
use nxrt_ir::{Graph, GraphAttribute, NodeId};

use crate::selected::Executor;

use crate::{
    NodeExecutionStateGraphStep, NodeExecutionStatePath, NodeStateVisitResult, RuntimeError,
    RuntimeResult as Result, is_control_flow_op,
};

pub type StateVisitor<'a> =
    dyn FnMut(&NodeExecutionStatePath, &dyn NodeRunState) -> NodeStateVisitResult + 'a;

/// A scoped plan can retain state across shape changes. A certified flat
/// stateless plan has no registry and rejects every mutable kernel binding.
pub struct NodeRunStateRegistry {
    declarations: Declarations,
    states: Mutex<BTreeMap<NodeId, Arc<dyn NodeRunState>>>,
}

enum Declarations {
    // Capture the source schema separately from the mutable live codec.
    Complete(BTreeMap<NodeId, &'static str>),
    // Ordinary execution can discover a codec on a source node only.
    Unknown(BTreeSet<NodeId>),
}

impl NodeRunStateRegistry {
    pub(crate) fn bind(
        registry: Option<&Self>,
        node: NodeId,
        initial: Arc<dyn NodeRunState>,
    ) -> nxrt_ep_api::Result<Arc<dyn NodeRunState>> {
        let undeclared = || {
            EpError::KernelFailed(format!(
                "node #{} was declared stateless but its kernel bound mutable state; implement the provider's semantic inventory before executing this plan",
                node.0
            ))
        };
        let registry = registry.ok_or_else(undeclared)?;
        match &registry.declarations {
            Declarations::Complete(schemas) => {
                let schema = schemas.get(&node).ok_or_else(undeclared)?;
                if *schema != initial.portable_schema() {
                    return Err(EpError::KernelFailed(format!(
                        "node #{} kernel state schema '{}' differs from logical schema '{schema}'; preserve semantic state identity in provider rewrites",
                        node.0,
                        initial.portable_schema()
                    )));
                }
            }
            Declarations::Unknown(ids) if !ids.contains(&node) => {
                return Err(EpError::KernelFailed(format!(
                    "mutable compiled node #{} has no logical source identity; preserve semantic-node provenance in provider rewrites",
                    node.0
                )));
            }
            Declarations::Unknown(_) => {}
        }
        let mut states = registry.states.lock().map_err(|_| EpError::KernelFailed(
            "logical semantic-state registry is poisoned; reload this session before executing or restoring it".into()))?;
        // A complete inventory constructed every state at admission. Only
        // unknown inventories may discover a codec when a kernel binds.
        if let Some(existing) = states.get(&node) {
            if existing.portable_schema() != initial.portable_schema() {
                return Err(EpError::KernelFailed(format!(
                    "node #{} compiled state schema '{}' differs from its retained schema '{}'; preserve logical semantic-state codec identity across shape plans",
                    node.0,
                    initial.portable_schema(),
                    existing.portable_schema()
                )));
            }
            return Ok(Arc::clone(existing));
        }
        states.insert(node, Arc::clone(&initial));
        Ok(initial)
    }
}

struct InventoryFailure {
    node: NodeExecutionStatePath,
    source: Arc<EpError>,
}

/// The root owns this complete tree even when no branch or shape plan exists.
/// ChildExecutor and compiled variants share a scope, never copy its states.
pub struct NodeStateScope {
    path: Arc<[NodeExecutionStateGraphStep]>,
    provider: Arc<dyn ExecutionProvider>,
    execution_provider: Mutex<Option<Arc<dyn ExecutionProvider>>>,
    imports: HashMap<String, u64>,
    registry: Arc<NodeRunStateRegistry>,
    children: BTreeMap<(NodeId, GraphAttribute), Arc<NodeStateScope>>,
    failure: Option<InventoryFailure>,
    mixed_placement: Mutex<bool>,
}

/// Collect only actual codecs. Do not allocate a path, ID set, import
/// table or scope until a codec, unknown inventory or nested graph needs it.
struct Inventory {
    states: BTreeMap<NodeId, Arc<dyn NodeRunState>>,
    failure: Option<(NodeId, EpError)>,
}

impl Inventory {
    fn query(
        graph: &Graph,
        inherited: &HashMap<String, u64>,
        provider: &dyn ExecutionProvider,
    ) -> Self {
        let mut states = BTreeMap::new();
        let mut failure = None;
        let mut claims = None;
        for (id, node) in graph.nodes().iter() {
            let native_control = is_control_flow_op(&node.op_type, node.domain())
                && claims
                    .get_or_insert_with(|| nxrt_ep_api::GraphKernelClaims::query(provider, graph))
                    .as_ref()
                    .is_ok_and(|claims| !claims.contains(id));
            if native_control {
                continue;
            }
            // GraphProto bodies inherit their model imports. Per-node local
            // function provenance remains authoritative over that table.
            let opset = node
                .local_opset()
                .or_else(|| inherited.get(node.domain()).copied());
            let outcome = opset.ok_or_else(|| EpError::KernelFailed(format!(
                "semantic node '{}' ({}::{}) has no imported opset; declare its model domain before capturing state", node.name, node.domain(), node.op_type)))
                .and_then(|opset| {
                    // Containers are executed directly, even in a mixed plan.
                    // Their values belong to this call. No provider kernel
                    // exists to own or restore state between invocations.
                    if nxrt_ep_api::capability::is_container_op(&node.op_type, node.domain()) {
                        Ok(None)
                    } else {
                        provider.create_node_run_state(node, opset)
                    }
                });
            match outcome {
                Ok(Some(state)) => {
                    states.insert(id, Arc::from(state));
                }
                Ok(None) => {}
                Err(source) => {
                    if failure.is_none() {
                        failure = Some((id, source));
                    }
                }
            }
        }
        Self { states, failure }
    }
}

impl NodeStateScope {
    /// A top-level flat executor never shares a template across provider
    /// selections. Nested templates still need a scope even when empty.
    pub(crate) fn for_executor(
        graph: &Graph,
        provider: &Arc<dyn ExecutionProvider>,
    ) -> Option<Arc<Self>> {
        let imports = graph.opset_imports();
        let inventory = Inventory::query(graph, imports, provider.as_ref());
        if graph.subgraphs().is_empty()
            && inventory.failure.is_none()
            && inventory.states.is_empty()
        {
            return None;
        }
        Some(Self::build(
            graph,
            imports,
            Arc::clone(provider),
            Arc::from([]),
            inventory,
        ))
    }

    pub fn root(graph: &Graph, provider: Arc<dyn ExecutionProvider>) -> Arc<Self> {
        let imports = graph.opset_imports();
        let inventory = Inventory::query(graph, imports, provider.as_ref());
        Self::build(graph, imports, provider, Arc::from([]), inventory)
    }
    fn build(
        graph: &Graph,
        inherited: &HashMap<String, u64>,
        provider: Arc<dyn ExecutionProvider>,
        path: Arc<[NodeExecutionStateGraphStep]>,
        inventory: Inventory,
    ) -> Arc<Self> {
        let failure = inventory.failure.map(|(node, source)| InventoryFailure {
            node: NodeExecutionStatePath {
                graphs: Arc::clone(&path),
                node,
            },
            source: Arc::new(source),
        });
        // Unknown inventory remains usable for ordinary execution but can
        // never certify a portable boundary.
        let registry = Arc::new(NodeRunStateRegistry {
            declarations: if failure.is_some() {
                Declarations::Unknown(graph.nodes().keys().collect())
            } else {
                Declarations::Complete(
                    inventory
                        .states
                        .iter()
                        .map(|(&id, state)| (id, state.portable_schema()))
                        .collect(),
                )
            },
            states: Mutex::new(inventory.states),
        });
        let imports = inherited.clone();
        let children = graph
            .subgraphs()
            .iter()
            .map(|(key, body)| {
                let mut next = path.to_vec();
                next.push(NodeExecutionStateGraphStep {
                    owner: key.0,
                    attribute: key.1.clone(),
                });
                (
                    key.clone(),
                    Self::build(
                        body,
                        &imports,
                        Arc::clone(&provider),
                        next.into(),
                        Inventory::query(body, &imports, provider.as_ref()),
                    ),
                )
            })
            .collect();
        Arc::new(Self {
            path,
            provider,
            execution_provider: Mutex::new(None),
            imports,
            registry,
            children,
            failure,
            mixed_placement: Mutex::new(false),
        })
    }
    pub fn registry(&self) -> &Arc<NodeRunStateRegistry> {
        &self.registry
    }

    pub fn child(&self, key: &(NodeId, GraphAttribute)) -> Result<Arc<Self>> {
        self.children.get(key).map(Arc::clone).ok_or_else(|| RuntimeError::UnsupportedExecutionState {
            reason: format!("compiled subgraph node#{}/{} has no logical source scope; preserve graph-attribute provenance in provider rewrites", key.0.0, key.1),
        })
    }
    pub fn ensure_provider(&self, provider: &Arc<dyn ExecutionProvider>) -> Result<()> {
        if Arc::ptr_eq(&self.provider, provider) {
            return Ok(());
        }
        let mut selected = self.execution_provider.lock().map_err(|_| {
            RuntimeError::Internal(
                "logical provider-state selection is poisoned; reload this session".into(),
            )
        })?;
        if selected
            .as_ref()
            .is_some_and(|selected| Arc::ptr_eq(selected, provider))
        {
            return Ok(());
        }
        let empty = self
            .registry
            .states
            .lock()
            .map_err(|_| {
                RuntimeError::Internal(
                    "logical semantic-state registry is poisoned; reload this session".into(),
                )
            })?
            .is_empty();
        if empty {
            // Ordinary shape fallback remains valid before any semantic state
            // exists. It invalidates portable inventory instead of certifying
            // the original provider's declaration on a different owner.
            *selected = Some(Arc::clone(provider));
            return Ok(());
        }
        Err(RuntimeError::UnsupportedExecutionState {
            reason: format!(
                "logical graph state belongs to provider '{}' {:?}, but this shape plan selected '{}' {:?}; implement an explicit provider-state transfer before sharing this scope",
                self.provider.name(),
                self.provider.device_id(),
                provider.name(),
                provider.device_id()
            ),
        })
    }
    pub fn mark_mixed_placement(&self) -> Result<()> {
        *self.mixed_placement.lock().map_err(|_| {
            RuntimeError::Internal(
                "logical mixed-provider selection is poisoned; reload this session".into(),
            )
        })? = true;
        Ok(())
    }
    pub(crate) fn ensure_inventory(&self, require_empty: bool) -> Result<()> {
        if *self.mixed_placement.lock().map_err(|_| {
            RuntimeError::Internal(
                "logical mixed-provider selection is poisoned; reload this session".into(),
            )
        })? {
            return Err(RuntimeError::UnsupportedExecutionState {
                reason: format!(
                    "logical graph scope {:?} executed across multiple providers; supply complete provider-state transfer participants before portable capture or restore",
                    self.path
                ),
            });
        }
        if let Some(selected) = self
            .execution_provider
            .lock()
            .map_err(|_| {
                RuntimeError::Internal(
                    "logical provider-state selection is poisoned; reload this session".into(),
                )
            })?
            .as_ref()
        {
            return Err(RuntimeError::UnsupportedExecutionState {
                reason: format!(
                    "logical template provider '{}' changed to '{}' during shape placement; resolve the new provider's complete inventory before portable capture or restore",
                    self.provider.name(),
                    selected.name()
                ),
            });
        }
        if let Some(failure) = &self.failure {
            return Err(RuntimeError::NodeExecutionStateInventory {
                node: failure.node.clone(),
                source: Arc::clone(&failure.source),
            });
        }
        let states = self.registry.states.lock().map_err(|_| RuntimeError::Internal(
            "logical semantic-state registry is poisoned; reload the session before capture or restore".into()))?;
        if require_empty && let Some((&node, state)) = states.first_key_value() {
            let path = NodeExecutionStatePath {
                graphs: Arc::clone(&self.path),
                node,
            };
            return Err(RuntimeError::UnsupportedExecutionState {
                reason: format!(
                    "implicit node state at {path} ({}) on '{}' prevents stateless execution; supply explicit state ports or use ordinary execution with codec capture and restore",
                    state.portable_schema(),
                    self.provider.name()
                ),
            });
        }
        drop(states);
        for child in self.children.values() {
            child.ensure_inventory(require_empty)?;
        }
        Ok(())
    }
    pub fn visit_live(&self, visitor: &mut StateVisitor<'_>) -> Result<()> {
        self.ensure_inventory(false)?;
        self.visit_live_admitted(visitor)
    }

    fn visit_live_admitted(&self, visitor: &mut StateVisitor<'_>) -> Result<()> {
        let states = self.registry.states.lock().map_err(|_| RuntimeError::Internal(
            "logical semantic-state registry is poisoned; reload the session before capture or restore".into()))?;
        for (&node, state) in states.iter() {
            let path = NodeExecutionStatePath {
                graphs: Arc::clone(&self.path),
                node,
            };
            visitor(&path, state.as_ref()).map_err(|source| {
                RuntimeError::ExecutionStateVisitor {
                    node: path.clone(),
                    source,
                }
            })?;
        }
        drop(states);
        for child in self.children.values() {
            child.visit_live_admitted(visitor)?;
        }
        Ok(())
    }
    pub fn visit_initial(&self, graph: &Graph, visitor: &mut StateVisitor<'_>) -> Result<()> {
        self.ensure_inventory(false)?;
        self.visit_initial_admitted(graph, visitor)
    }

    fn visit_initial_admitted(&self, graph: &Graph, visitor: &mut StateVisitor<'_>) -> Result<()> {
        let states = self.registry.states.lock().map_err(|_| RuntimeError::Internal(
            "logical semantic-state registry is poisoned; reload the session before initial capture".into()))?;
        for &node in states.keys() {
            let path = NodeExecutionStatePath {
                graphs: Arc::clone(&self.path),
                node,
            };
            let state = self.initial_codec(graph, &path, states[&node].portable_schema())?;
            visitor(&path, state.as_ref()).map_err(|source| {
                RuntimeError::ExecutionStateVisitor {
                    node: path.clone(),
                    source,
                }
            })?;
        }
        drop(states);
        for (key, child) in &self.children {
            let graph = graph.subgraphs().get(key).ok_or_else(|| {
                RuntimeError::Internal(format!(
                    "logical subgraph node#{}/{} is missing; preserve source graph provenance",
                    key.0.0, key.1
                ))
            })?;
            child.visit_initial_admitted(graph, visitor)?;
        }
        Ok(())
    }

    fn initial_codec(
        &self,
        graph: &Graph,
        path: &NodeExecutionStatePath,
        expected_schema: &str,
    ) -> Result<Box<dyn NodeRunState>> {
        let source = graph.nodes().get(path.node).ok_or_else(|| RuntimeError::UnsupportedExecutionState {
                reason: format!("logical state {path} is missing from its original graph; preserve node provenance before initial capture"),
            })?;
        let opset = source
            .local_opset()
            .or_else(|| self.imports.get(source.domain()).copied())
            .ok_or_else(|| {
                RuntimeError::Internal(format!(
                    "initial state {path} has no opset after inventory admission; reload the model"
                ))
            })?;
        let state = self.provider.create_node_run_state(source, opset)
                .map_err(|source| RuntimeError::NodeExecutionStateInventory { node: path.clone(), source: Arc::new(source) })?
                .ok_or_else(|| RuntimeError::Internal(format!("provider changed mutable {path} to stateless after inventory admission; reload the model")))?;
        if state.portable_schema() != expected_schema {
            return Err(RuntimeError::UnsupportedExecutionState {
                reason: format!(
                    "initial codec for {path} changed from '{expected_schema}' to '{}'; reload with a provider preserving logical codec identity",
                    state.portable_schema()
                ),
            });
        }
        Ok(state)
    }
}

/// Collect a flat cover before lending any codecs. Live handles stay private
/// and cannot outlive exclusive access to every contributing executor.
#[derive(Default)]
pub struct RegionNodeStates<'a> {
    states: BTreeMap<NodeId, Arc<dyn NodeRunState>>,
    borrowed: std::marker::PhantomData<&'a mut Executor>,
}

impl<'a> RegionNodeStates<'a> {
    pub fn add_live(
        &mut self,
        executor: &'a mut Executor,
        source: impl Fn(NodeId, &Graph) -> Result<NodeId>,
    ) -> Result<()> {
        self.add(executor, source, false)
    }

    pub fn add_initial(
        &mut self,
        executor: &Executor,
        source: impl Fn(NodeId, &Graph) -> Result<NodeId>,
    ) -> Result<()> {
        self.add(executor, source, true)
    }

    fn add(
        &mut self,
        executor: &Executor,
        source: impl Fn(NodeId, &Graph) -> Result<NodeId>,
        initial: bool,
    ) -> Result<()> {
        let Some(scope) = executor.node_state_scope() else {
            return Ok(());
        };
        scope.ensure_inventory(false)?;
        // Routed extraction only maps root nodes. Never flatten a private
        // graph attribute into its owner's address.
        for child in scope.children.values() {
            child.ensure_inventory(true)?;
        }
        let states = scope.registry.states.lock().map_err(|_| RuntimeError::Internal(
            "logical semantic-state registry is poisoned; reload the session before visiting region state".into()))?;
        for (&local, state) in states.iter() {
            let node = source(local, executor.graph())?;
            let std::collections::btree_map::Entry::Vacant(slot) = self.states.entry(node) else {
                return Err(RuntimeError::UnsupportedExecutionState {
                    reason: format!(
                        "multiple region codecs claim source node #{}; preserve one owner per semantic node",
                        node.0
                    ),
                });
            };
            slot.insert(if initial {
                let path = NodeExecutionStatePath {
                    graphs: Arc::clone(&scope.path),
                    node: local,
                };
                Arc::from(scope.initial_codec(executor.graph(), &path, state.portable_schema())?)
            } else {
                Arc::clone(state)
            });
        }
        Ok(())
    }

    pub fn visit(self, visitor: &mut StateVisitor<'_>) -> Result<()> {
        for (node, state) in self.states {
            let path = NodeExecutionStatePath {
                graphs: Arc::from([]),
                node,
            };
            visitor(&path, state.as_ref())
                .map_err(|source| RuntimeError::ExecutionStateVisitor { node: path, source })?;
        }
        Ok(())
    }
}
